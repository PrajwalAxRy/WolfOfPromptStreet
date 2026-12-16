"""Score Portfolio Manager price targets against subsequent price action.

Walks every ``reports/**/run_stats.json`` produced by ``save_report_to_disk``,
pulls the ``decision`` block written there (Fix 7 capture), and computes two
signals for each run:

- ``reached_base``: whether the realized close ever crossed ``target_base``
  in the window from ``trade_date`` to the earlier of (trade_date + horizon)
  or "now". For Sell/Underweight calls the cross is downward; for Buy /
  Overweight it is upward; for Hold the field is omitted (no directional
  target).
- ``progress_proxy``: ``(price_now - price_at_decision) / (target_base -
  price_at_decision)``. A value of 1.0 means the target is fully achieved,
  0.0 means no movement, negative means the price moved the wrong way.
  This is the near-term read for targets that have not yet had time to mature.

Output is a sortable Markdown table at ``reports/target_accuracy_<utc>.md``
(or the path passed via ``--out``). The script is concurrency-safe — it
only reads ``run_stats.json`` files and writes one fresh output file — so
it can run while the live CLI is producing new reports.

This is the half of Fix 7 / D4 that does NOT depend on the library memory
loop (see decision 14), which means the CLI batches (where most real
runs happen) actually get scored.

Usage:

    uv run python scripts/score_target_accuracy.py [--reports-root reports/] [--out PATH]
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import logging
import re
import sys
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

# yfinance is only imported lazily so a missing dep gives a clear message
# rather than blowing up at import time.

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data discovery
# ---------------------------------------------------------------------------


def _find_run_stats(reports_root: Path) -> list[Path]:
    """Return every ``run_stats.json`` under ``reports_root`` (sorted)."""
    return sorted(reports_root.rglob("run_stats.json"))


def _load_decision(stats_path: Path) -> Optional[dict]:
    """Return the ``decision`` block from a ``run_stats.json``, or ``None``.

    Older runs (pre-Fix 7) didn't write a decision block, so missing or
    empty blocks are skipped without warning — they were never meant to
    be scoreable.
    """
    try:
        payload = json.loads(stats_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.debug("score: skipping %s (%s)", stats_path, exc)
        return None
    decision = payload.get("decision")
    if not isinstance(decision, dict):
        return None
    return decision


def _infer_ticker(stats_path: Path, decision: dict) -> str:
    """Prefer the decision's own ticker; fall back to the parent dir name."""
    ticker = decision.get("ticker")
    if isinstance(ticker, str) and ticker:
        return ticker
    return stats_path.parent.name


# ---------------------------------------------------------------------------
# Horizon parsing
# ---------------------------------------------------------------------------


# Recognises "3-6 months", "6 months", "12m", "2 years", "1y". The first
# match wins; ranges resolve to the midpoint so the as-of date is a single
# concrete day rather than another range.
_HORIZON_RE = re.compile(
    r"(?P<lo>\d+(?:\.\d+)?)\s*(?:[-–to]+\s*(?P<hi>\d+(?:\.\d+)?)\s*)?"
    r"(?P<unit>months?|m|years?|yrs?|y)\b",
    re.IGNORECASE,
)


def _horizon_to_days(horizon: Optional[str]) -> Optional[int]:
    """Convert a free-text horizon to a number of calendar days, or ``None``.

    Returns ``None`` when the horizon is missing or unparseable — callers
    treat that as "score against today's price" rather than refusing to
    grade the run.
    """
    if not horizon:
        return None
    match = _HORIZON_RE.search(horizon)
    if not match:
        return None
    lo = float(match.group("lo"))
    hi = float(match.group("hi")) if match.group("hi") else lo
    midpoint = (lo + hi) / 2.0
    unit = match.group("unit").lower()
    if unit.startswith("y"):
        return int(round(midpoint * 365))
    return int(round(midpoint * 30))


# ---------------------------------------------------------------------------
# Price fetch (yfinance, no caching — single offline pass)
# ---------------------------------------------------------------------------


def _price_window(ticker: str, start: str, end: str) -> Optional[pd.DataFrame]:
    """Return the OHLCV window ``[start, end]`` (inclusive on both sides).

    ``end`` is widened by one day because yfinance treats it as exclusive.
    Returns ``None`` on any fetch error so the rest of the score pass keeps
    running through a vendor hiccup.
    """
    try:
        import yfinance as yf  # noqa: WPS433 — local import keeps top-level lean
    except ImportError:
        print(
            "score_target_accuracy: yfinance is required for live price fetches "
            "(`uv add yfinance`).",
            file=sys.stderr,
        )
        return None

    try:
        end_dt = _dt.datetime.strptime(end, "%Y-%m-%d") + _dt.timedelta(days=1)
        df = yf.Ticker(ticker).history(
            start=start,
            end=end_dt.strftime("%Y-%m-%d"),
            auto_adjust=True,
        )
        if df is None or df.empty:
            return None
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        return df
    except Exception as exc:
        logger.debug("score: price fetch failed for %s [%s..%s]: %s", ticker, start, end, exc)
        return None


# ---------------------------------------------------------------------------
# Per-run scoring
# ---------------------------------------------------------------------------


_BULLISH = {"Buy", "Overweight"}
_BEARISH = {"Sell", "Underweight"}


def _reached_target(
    closes: pd.Series, rating: Optional[str], target_base: float,
) -> Optional[bool]:
    """Did the close cross ``target_base`` in the realized window?

    Direction is inferred from the rating: bullish ratings cross *upward*,
    bearish ratings cross *downward*. Hold returns ``None`` — there is no
    directional target to check against.
    """
    if rating in _BULLISH:
        return bool((closes >= target_base).any())
    if rating in _BEARISH:
        return bool((closes <= target_base).any())
    return None


def _progress_proxy(
    price_now: float, price_at_decision: float, target_base: float,
) -> Optional[float]:
    """Return ``(now - decision) / (target - decision)`` or ``None``.

    Undefined when target equals the decision price (a degenerate Hold-like
    target Fix 5 should have already nulled).
    """
    denom = target_base - price_at_decision
    if denom == 0:
        return None
    return (price_now - price_at_decision) / denom


def score_one(stats_path: Path, today: _dt.date) -> Optional[dict]:
    """Score a single ``run_stats.json``; return ``None`` if not scoreable.

    A run is scoreable when the decision block has ``price_at_decision``,
    ``price_target_base``, ``rating``, and ``trade_date`` all populated.
    Hold-rated runs are still walked so they appear in the output with
    ``reached_base = n/a``; truly scoring them remains future work.
    """
    decision = _load_decision(stats_path)
    if decision is None:
        return None

    trade_date = decision.get("trade_date")
    rating = decision.get("rating")
    target_base = decision.get("price_target_base")
    price_at_decision = decision.get("price_at_decision")
    if not (trade_date and rating and target_base is not None and price_at_decision is not None):
        return None

    ticker = _infer_ticker(stats_path, decision)
    horizon_days = _horizon_to_days(decision.get("horizon"))

    # Window: [trade_date, min(trade_date + horizon, today)] — never look
    # past today, even when the horizon hasn't matured yet.
    try:
        start_date = _dt.datetime.strptime(trade_date, "%Y-%m-%d").date()
    except ValueError:
        return None
    if horizon_days:
        end_date = min(start_date + _dt.timedelta(days=horizon_days), today)
    else:
        end_date = today

    df = _price_window(ticker, trade_date, end_date.isoformat())
    if df is None or df.empty:
        return None

    price_now = float(df["Close"].iloc[-1])
    reached = _reached_target(df["Close"], rating, float(target_base))
    progress = _progress_proxy(price_now, float(price_at_decision), float(target_base))
    is_mature = horizon_days is not None and (today >= start_date + _dt.timedelta(days=horizon_days))

    return {
        "ticker": ticker,
        "trade_date": trade_date,
        "horizon_days": horizon_days,
        "rating": rating,
        "decision_status": decision.get("decision_status"),
        "price_at_decision": float(price_at_decision),
        "price_target_base": float(target_base),
        "price_now": price_now,
        "implied_return": decision.get("implied_return"),
        "realized_return": price_now / float(price_at_decision) - 1.0,
        "progress_proxy": progress,
        "reached_base": reached,
        "matured": is_mature,
        "report_path": str(stats_path.parent),
    }


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------


def _fmt_pct(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:+.1f}%"


def _fmt_float(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    return f"{value:.2f}"


def _fmt_bool(value: Optional[bool]) -> str:
    if value is None:
        return "n/a"
    return "yes" if value else "no"


def _render_markdown(rows: list[dict], generated_at: _dt.datetime) -> str:
    if not rows:
        return (
            "# Target Accuracy Report\n\n"
            f"Generated: {generated_at.strftime('%Y-%m-%d %H:%M:%S UTC')}\n\n"
            "No scoreable runs found. A run is scoreable when its "
            "`run_stats.json` has a `decision` block with `price_at_decision`, "
            "`price_target_base`, `rating`, and `trade_date` populated "
            "(Fix 7 capture — only runs after the foundation landed).\n"
        )

    lines = [
        "# Target Accuracy Report",
        "",
        f"Generated: {generated_at.strftime('%Y-%m-%d %H:%M:%S UTC')}  |  "
        f"Scoreable runs: {len(rows)}",
        "",
        "| Ticker | Trade date | Rating | Status | Price@dec | Target | "
        "Now | Implied | Realized | Progress | Reached | Matured |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in rows:
        lines.append(
            "| {ticker} | {trade_date} | {rating} | {status} | "
            "{p_dec} | {p_tgt} | {p_now} | "
            "{implied} | {realized} | {progress} | {reached} | {matured} |".format(
                ticker=row["ticker"],
                trade_date=row["trade_date"],
                rating=row["rating"],
                status=row.get("decision_status") or "n/a",
                p_dec=_fmt_float(row["price_at_decision"]),
                p_tgt=_fmt_float(row["price_target_base"]),
                p_now=_fmt_float(row["price_now"]),
                implied=_fmt_pct(row.get("implied_return")),
                realized=_fmt_pct(row["realized_return"]),
                progress=_fmt_pct(row["progress_proxy"]) if row["progress_proxy"] is not None else "n/a",
                reached=_fmt_bool(row["reached_base"]),
                matured=_fmt_bool(row["matured"]),
            )
        )

    matured_rows = [r for r in rows if r["matured"]]
    if matured_rows:
        hit_rate = sum(1 for r in matured_rows if r["reached_base"]) / len(matured_rows)
        lines.extend([
            "",
            f"Matured runs: {len(matured_rows)}  |  Hit rate: {hit_rate * 100:.0f}%",
        ])

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _parse_args(argv: Iterable[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--reports-root", type=Path,
        default=Path(__file__).resolve().parent.parent / "reports",
        help="Directory tree to walk for run_stats.json files (default ./reports).",
    )
    parser.add_argument(
        "--out", type=Path, default=None,
        help="Output markdown path. Default: reports/target_accuracy_<utc>.md",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Verbose logging (per-file decisions to stderr).",
    )
    return parser.parse_args(list(argv))


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = _parse_args(argv if argv is not None else sys.argv[1:])
    if args.verbose:
        logging.basicConfig(level=logging.INFO, format="%(message)s")

    reports_root = args.reports_root
    if not reports_root.is_dir():
        print(f"Not a directory: {reports_root}", file=sys.stderr)
        return 1

    stats_files = _find_run_stats(reports_root)
    today = _dt.datetime.now(_dt.timezone.utc).date()

    rows: list[dict] = []
    for stats_path in stats_files:
        row = score_one(stats_path, today)
        if row is not None:
            rows.append(row)
        elif args.verbose:
            logger.info("score: skipped %s (not scoreable)", stats_path)

    # Sort by ticker then trade date so the same ticker's runs appear together.
    rows.sort(key=lambda r: (r["ticker"], r["trade_date"]))

    out_path = args.out or (
        reports_root / f"target_accuracy_{today.strftime('%Y%m%d')}.md"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        _render_markdown(rows, _dt.datetime.now(_dt.timezone.utc)),
        encoding="utf-8",
    )

    print(f"Wrote {out_path}")
    print(f"  scoreable: {len(rows)} / scanned: {len(stats_files)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
