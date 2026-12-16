"""Reconstruct a batch ``summary.md`` from on-disk per-ticker artifacts.

The interactive CLI writes ``summary.md`` only at the very end of a batch
(``write_batch_summary`` in ``cli/main.py``). If a batch is interrupted —
e.g. a worker wedges on a stalled LLM call and the process is killed — that
final write never happens even though every finished ticker already has its
``run_stats.json`` and ``5_portfolio/decision.md`` persisted on disk.

This script rebuilds the same ``summary.md`` purely from those persisted
files, so a crashed/partial batch still gets its roll-up. The markdown is
produced by :mod:`tradingagents.reporting.batch_summary` so the file is
byte-identical in shape to what the live CLI writer would have produced.

For historical batches written before Fix 7 capture (no ``decision`` block
in ``run_stats.json``), ``--backfill-price`` fetches the actual close on
the analysis date via yfinance and writes it back into the file — so
those old runs still get a ``Price`` column in the regenerated summary.
Pure additive: never overwrites a price that is already there.

Usage:
    python scripts/regenerate_batch_summary.py [BATCH_DIR] [--backfill-price]

If ``BATCH_DIR`` is omitted, the most recent ``reports/Batch_*`` directory is
used.
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Optional

# Per-ticker heartbeat logs (status.json / activity.log) live here, one dir per
# ticker+date. Import lazily-safe: fall back to the documented default path if
# the package can't be imported (e.g. running the script in isolation).
try:
    from tradingagents.default_config import DEFAULT_CONFIG

    _LOGS_ROOT = Path(DEFAULT_CONFIG["results_dir"])
except Exception:  # pragma: no cover - defensive fallback
    _LOGS_ROOT = Path(os.path.expanduser("~")) / ".tradingagents" / "logs"

from tradingagents.reporting import batch_summary as batch_summary_mod

logger = logging.getLogger(__name__)


def _format_elapsed(seconds: float) -> str:
    """Format a seconds duration as MM:SS (mirrors cli.main._format_elapsed)."""
    seconds = max(0, int(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def _latest_batch_dir(reports_root: Path) -> Optional[Path]:
    candidates = sorted(
        (p for p in reports_root.glob("Batch_*") if p.is_dir()),
        key=lambda p: p.name,
    )
    return candidates[-1] if candidates else None


def _analysis_date_from_name(batch_dir: Path) -> str:
    """Derive YYYY-MM-DD from a ``Batch_YYYYMMDD_HHMMSS`` directory name."""
    match = re.search(r"Batch_(\d{4})(\d{2})(\d{2})_", batch_dir.name)
    if match:
        return f"{match.group(1)}-{match.group(2)}-{match.group(3)}"
    return "unknown"


def _elapsed_from_activity_log(ticker: str, analysis_date: str) -> Optional[float]:
    """Return the actual compute seconds for a ticker's *last* run, or None.

    ``run_stats.json``'s ``duration_seconds`` is unreliable for batches: the
    stats handler's clock starts when its context is built (all contexts are
    built up-front, in one main-thread pass), so a ticker that ran in a later
    worker wave has its queue-wait time folded into the duration.

    The per-ticker heartbeat ``activity.log`` is the honest source. It's
    append-only and can hold several runs of the same ticker+date, so we take
    the window from the *last* ``Market Analyst -> in_progress`` event (the
    start of the most recent run) to the final logged event.
    """
    log_path = _LOGS_ROOT / ticker / analysis_date / "activity.log"
    if not log_path.exists():
        return None
    try:
        lines = [ln.strip() for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    except OSError:
        return None
    if not lines:
        return None

    start_idxs = [i for i, ln in enumerate(lines) if "Market Analyst -> in_progress" in ln]
    if not start_idxs:
        return None

    def _ts(line: str) -> Optional[datetime.datetime]:
        token = line.split(" ", 1)[0]
        try:
            return datetime.datetime.strptime(token, "%Y-%m-%dT%H:%M:%S")
        except ValueError:
            return None

    start = _ts(lines[start_idxs[-1]])
    end = _ts(lines[-1])
    if start is None or end is None:
        return None
    return max(0.0, (end - start).total_seconds())


def _read_rating(decision_path: Path) -> Optional[str]:
    """Pull the decision rating out of a portfolio decision file.

    Structured decisions lead with ``**Rating**: X``. When the portfolio
    manager's structured-output call fails and it falls back to free text, the
    rating instead lands in the header (e.g.
    ``## Final Trading Decision for NVDA: **Overweight**``). Handle both so a
    free-text fallback run is still reported as completed rather than slipping
    into the incomplete bucket.
    """
    try:
        text = decision_path.read_text(encoding="utf-8")
    except OSError:
        return None
    match = re.search(r"\*\*Rating\*\*:\s*(.+)", text)
    if match:
        return match.group(1).strip()
    # Free-text fallback: "... Final Trading Decision ...: **<rating>**".
    match = re.search(r"Final Trading Decision[^\n*]*\*\*([^*\n]+)\*\*", text)
    return match.group(1).strip() if match else None


def _backfill_price_for(ticker: str, analysis_date: str) -> Optional[float]:
    """Fetch the close on ``analysis_date`` for ``ticker`` (yfinance)."""
    try:
        import yfinance as yf
    except ImportError:
        logger.warning("regenerate: yfinance not installed; skipping price backfill")
        return None
    try:
        start = datetime.datetime.strptime(analysis_date, "%Y-%m-%d")
        end = start + datetime.timedelta(days=7)
        df = yf.Ticker(ticker).history(
            start=start.strftime("%Y-%m-%d"),
            end=end.strftime("%Y-%m-%d"),
            auto_adjust=True,
        )
        if df is None or df.empty:
            return None
        return float(df["Close"].iloc[0])
    except Exception as exc:
        logger.warning("regenerate: price backfill failed for %s on %s: %s", ticker, analysis_date, exc)
        return None


def _build_row(ticker_dir: Path, analysis_date: str, *, backfill_price: bool) -> dict:
    """Translate a single per-ticker directory into a normalized summary row."""
    ticker = ticker_dir.name
    stats_path = ticker_dir / "run_stats.json"
    decision_path = ticker_dir / "5_portfolio" / "decision.md"

    stats: dict = {}
    if stats_path.exists():
        try:
            stats = json.loads(stats_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            stats = {}

    tokens = stats.get("tokens_in", 0) + stats.get("tokens_out", 0)
    cost = stats.get("estimated_cost_usd", 0.0) or 0.0
    cost_partial = not stats.get("cost_complete", True)

    elapsed = _elapsed_from_activity_log(ticker, analysis_date)
    if elapsed is not None:
        elapsed_str = _format_elapsed(elapsed)
    elif stats.get("duration_seconds"):
        elapsed_str = _format_elapsed(stats["duration_seconds"]) + "*"
    else:
        elapsed_str = "-"

    decision_block = stats.get("decision") if isinstance(stats.get("decision"), dict) else None
    rating_from_meta = decision_block.get("rating") if decision_block else None
    rating_from_md = _read_rating(decision_path)
    rating = rating_from_meta or rating_from_md

    price = decision_block.get("price_at_decision") if decision_block else None
    target = decision_block.get("price_target_base") if decision_block else None
    horizon = decision_block.get("horizon") if decision_block else None
    decision_status = decision_block.get("decision_status") if decision_block else None

    if backfill_price and price is None:
        price = _backfill_price_for(ticker, analysis_date)
        if price is not None:
            _persist_backfilled_price(stats_path, stats, ticker, analysis_date, price)

    if rating:
        status = batch_summary_mod.STATUS_COMPLETED
    else:
        status = batch_summary_mod.STATUS_INCOMPLETE

    return {
        "ticker": ticker,
        "rating": rating,
        "decision_status": decision_status,
        "price": price,
        "target": target,
        "horizon": horizon,
        "status": status,
        "elapsed_str": elapsed_str,
        "tokens": tokens,
        "cost": cost,
        "cost_partial": cost_partial,
        "error": None,
    }


def _persist_backfilled_price(
    stats_path: Path,
    stats: dict,
    ticker: str,
    analysis_date: str,
    price: float,
) -> None:
    """Write a minimal ``decision`` block back into ``run_stats.json``.

    Only writes when the file already exists (we don't create a new one
    just to hold a backfilled price), and only fills the price field —
    everything else stays None so a future writer can't mistake the
    backfill for a real PM decision capture.
    """
    if not stats_path.exists():
        return
    decision = stats.setdefault("decision", {})
    if decision.get("price_at_decision") is not None:
        return  # somebody else filled it first; respect that
    decision.setdefault("ticker", ticker)
    decision.setdefault("trade_date", analysis_date)
    decision["price_at_decision"] = price
    decision["_backfilled_price"] = True
    try:
        stats_path.write_text(json.dumps(stats, indent=2, default=str), encoding="utf-8")
    except OSError as exc:
        logger.warning("regenerate: failed to persist backfilled price for %s: %s", ticker, exc)


def regenerate(batch_dir: Path, *, backfill_price: bool = False) -> Path:
    ticker_dirs = sorted(p for p in batch_dir.iterdir() if p.is_dir())
    analysis_date = _analysis_date_from_name(batch_dir)
    rows = [
        _build_row(ticker_dir, analysis_date, backfill_price=backfill_price)
        for ticker_dir in ticker_dirs
    ]

    summary_md = batch_summary_mod.format_batch_summary(
        rows,
        analysis_date=analysis_date,
        generated_at=datetime.datetime.now(),
        regenerated=True,
    )
    summary_path = batch_dir / "summary.md"
    summary_path.write_text(summary_md, encoding="utf-8")

    completed = sum(1 for r in rows if r["status"] == batch_summary_mod.STATUS_COMPLETED)
    incomplete = sum(1 for r in rows if r["status"] == batch_summary_mod.STATUS_INCOMPLETE)
    print(f"Wrote {summary_path}")
    print(f"  completed: {completed}/{len(rows)}  incomplete: {incomplete}")
    return summary_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("batch_dir", type=Path, nargs="?", default=None,
                        help="Path to the batch directory (default: latest reports/Batch_*).")
    parser.add_argument("--backfill-price", action="store_true",
                        help=(
                            "For tickers whose run_stats.json has no decision.price_at_decision "
                            "(pre-Fix 7 runs), fetch the close on the analysis date via yfinance "
                            "and persist it back into the file."
                        ))
    args = parser.parse_args()

    if args.batch_dir is None:
        reports_root = Path(__file__).resolve().parent.parent / "reports"
        batch_dir = _latest_batch_dir(reports_root)
        if batch_dir is None:
            print("No reports/Batch_* directory found.", file=sys.stderr)
            return 1
    else:
        batch_dir = args.batch_dir

    if not batch_dir.is_dir():
        print(f"Not a directory: {batch_dir}", file=sys.stderr)
        return 1

    regenerate(batch_dir, backfill_price=args.backfill_price)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
