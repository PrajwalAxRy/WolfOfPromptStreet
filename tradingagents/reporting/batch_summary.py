"""Shared formatter for batch ``summary.md`` files.

Two writers produce the batch roll-up: ``cli.main.write_batch_summary``
(live, when a CLI batch finishes) and ``scripts/regenerate_batch_summary.py``
(reconstruction from disk when a batch crashed mid-run). They previously
duplicated the table shape, the sorting, and the footer aggregations — and
drifted apart, with the live writer missing the columns the regenerate
script added later.

This module owns the markdown formatting only. Each caller builds a list of
normalized :class:`SummaryRow` dicts from its own source (live ``RunContext``
objects vs on-disk files) and translates its caller-specific status vocab
into the common one defined here. That keeps the formatter pure-functional
and trivially unit-testable.

Required row keys are documented on :func:`format_batch_summary`. Missing
optional keys render as ``n/a`` so a row with no decision metadata (an
older run, or one that failed before the PM node) still appears honestly.
"""

from __future__ import annotations

import datetime as _dt
from typing import Any, Iterable, Mapping, Optional


# Common row-level status vocab. Callers map their own labels (CLI:
# completed/error/timeout; regenerate: completed/incomplete) into one of these.
STATUS_COMPLETED = "completed"
STATUS_INCOMPLETE = "incomplete"
STATUS_ERROR = "error"
# A run that exceeded ``config['analysis_timeout_s']`` and was aborted
# mid-stream. Distinct from ``error`` so readers can tell "the provider
# blew up" apart from "we asked the run to stop".
STATUS_TIMEOUT = "timeout"

# Decision-level status (Fix 6 / E2) — comes straight from run_stats.json's
# ``decision.decision_status`` field, no remapping needed.
DECISION_OK = "ok"
DECISION_FALLBACK = "fallback_freetext"
DECISION_UNRESOLVED = "unresolved"


# Canonical sort order so the same batch always ranks top-to-bottom by
# conviction. Tickers without a parseable rating land at the bottom.
_RATING_ORDER: dict[str, int] = {
    "Buy": 0,
    "Overweight": 1,
    "Hold": 2,
    "Underweight": 3,
    "Sell": 4,
}
_RATING_ORDER_DEFAULT = 99


_BULLISH = {"Buy", "Overweight"}
_BEARISH = {"Sell", "Underweight"}


# ---------------------------------------------------------------------------
# Row helpers
# ---------------------------------------------------------------------------


def compute_upside(price: Optional[float], target: Optional[float]) -> Optional[float]:
    """Return ``target/price - 1`` or ``None`` when either input is missing."""
    if price is None or target is None:
        return None
    try:
        price_f = float(price)
        target_f = float(target)
    except (TypeError, ValueError):
        return None
    if price_f == 0:
        return None
    return target_f / price_f - 1.0


def consistency_flag(rating: Optional[str], upside: Optional[float]) -> str:
    """``"!"`` when the rating's direction disagrees with the upside sign.

    Hold and any row without a numeric upside (no target, or no verified
    price) are exempt — they have no direction to disagree with.
    """
    if rating is None or upside is None:
        return ""
    if rating == "Hold":
        return ""
    if rating in _BULLISH and upside <= 0:
        return "!"
    if rating in _BEARISH and upside >= 0:
        return "!"
    return ""


# ---------------------------------------------------------------------------
# Field formatters
# ---------------------------------------------------------------------------


def _fmt_money(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    try:
        return f"${float(value):,.2f}"
    except (TypeError, ValueError):
        return "n/a"


def _fmt_pct(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value) * 100:+.1f}%"
    except (TypeError, ValueError):
        return "n/a"


def _fmt_int(value: Any) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "0"


def _fmt_cost(value: Any, partial: bool = False) -> str:
    try:
        rendered = f"${float(value):,.4f}"
    except (TypeError, ValueError):
        rendered = "n/a"
    return rendered + (" (partial)" if partial else "")


def _row_sort_key(row: Mapping[str, Any]) -> tuple:
    """Sort key: rating order → upside desc → ticker for stable tiebreak."""
    rating = row.get("rating")
    rating_idx = _RATING_ORDER.get(rating, _RATING_ORDER_DEFAULT)
    upside = compute_upside(row.get("price"), row.get("target"))
    # Negate upside so larger upsides come first inside the same rating
    # bucket. ``None`` upsides sort after numeric ones via the secondary key.
    upside_key = -upside if upside is not None else float("inf")
    return (rating_idx, upside_key, row.get("ticker") or "")


# ---------------------------------------------------------------------------
# Footer aggregates
# ---------------------------------------------------------------------------


def _aggregate_footer(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows_list = list(rows)
    total = len(rows_list)
    completed_rows = [r for r in rows_list if r.get("status") == STATUS_COMPLETED]
    error_rows = [r for r in rows_list if r.get("status") == STATUS_ERROR]
    incomplete_rows = [r for r in rows_list if r.get("status") == STATUS_INCOMPLETE]
    timeout_rows = [r for r in rows_list if r.get("status") == STATUS_TIMEOUT]

    rating_counts: dict[str, int] = {}
    for r in completed_rows:
        rating = r.get("rating") or "n/a"
        rating_counts[rating] = rating_counts.get(rating, 0) + 1

    total_tokens = sum(int(r.get("tokens") or 0) for r in rows_list)
    total_cost = sum(float(r.get("cost") or 0.0) for r in rows_list)
    flagged = sum(
        1
        for r in completed_rows
        if consistency_flag(r.get("rating"), compute_upside(r.get("price"), r.get("target")))
    )

    return {
        "total": total,
        "completed": len(completed_rows),
        "incomplete": len(incomplete_rows),
        "errors": len(error_rows),
        "timeouts": len(timeout_rows),
        "rating_counts": rating_counts,
        "total_tokens": total_tokens,
        "total_cost": total_cost,
        "avg_cost_per_ticker": total_cost / total if total else 0.0,
        "flagged_rows": flagged,
    }


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def format_batch_summary(
    rows: Iterable[Mapping[str, Any]],
    *,
    analysis_date: str,
    generated_at: Optional[_dt.datetime] = None,
    regenerated: bool = False,
) -> str:
    """Render a batch ``summary.md`` from normalized row dicts.

    Required row keys:
    - ``ticker``: str
    - ``status``: one of :data:`STATUS_COMPLETED`, :data:`STATUS_INCOMPLETE`,
      :data:`STATUS_ERROR`

    Optional row keys (rendered as ``n/a`` when missing):
    - ``rating``: ``"Buy" | "Overweight" | "Hold" | "Underweight" | "Sell"``
      or ``None`` for unresolved rows
    - ``decision_status``: ``"ok" | "fallback_freetext" | "unresolved"``
      (Fix 6 — the structured PM status, distinct from the row-level status)
    - ``price``: verified ``price_at_decision`` from the persisted snapshot.
      Never re-fetched live; if a historical batch lacks the persisted
      price, leave this ``None`` rather than back-filling with today's
      close, or the roll-up will contradict the decision.md.
    - ``target``: ``price_target_base`` from the persisted decision block
    - ``horizon``: ``time_horizon`` string from the persisted decision block
    - ``elapsed_str``: pre-formatted "MM:SS" (callers decide whether to
      append "*" for fallback / partial sources)
    - ``tokens``: total tokens for the run (int)
    - ``cost``: estimated USD cost (float)
    - ``cost_partial``: bool — appends "(partial)" to the cost cell
    - ``error``: str — surfaced under the Failures section for error rows
    """
    if generated_at is None:
        generated_at = _dt.datetime.now()
    rows_list = sorted(list(rows), key=_row_sort_key)

    lines = [
        "# Batch Analysis Summary",
        "",
        f"Analysis date: {analysis_date}",
        f"Generated: {generated_at.strftime('%Y-%m-%d %H:%M:%S')}"
        + (" (reconstructed from disk)" if regenerated else ""),
        "",
        (
            "| Ticker | Decision | Price | Target | Upside% | Horizon | "
            "Status | Elapsed | Tokens | Est. Cost (USD) |"
        ),
        "|---|---|---:|---:|---:|---|---|---|---:|---:|",
    ]

    for row in rows_list:
        ticker = row.get("ticker") or "?"
        rating = row.get("rating")
        upside = compute_upside(row.get("price"), row.get("target"))
        flag = consistency_flag(rating, upside)

        if row.get("status") == STATUS_ERROR:
            decision_cell = "FAILED"
        elif row.get("status") == STATUS_TIMEOUT:
            decision_cell = "TIMEOUT"
        else:
            decision_cell = (rating or "-") + (f" {flag}" if flag else "")

        decision_status = row.get("decision_status") or "-"
        status_cell = (
            f"{row.get('status')} / {decision_status}"
            if row.get("status") == STATUS_COMPLETED and decision_status != "-"
            else row.get("status") or "?"
        )

        lines.append(
            "| {ticker} | {decision} | {price} | {target} | {upside} | "
            "{horizon} | {status} | {elapsed} | {tokens} | {cost} |".format(
                ticker=ticker,
                decision=decision_cell,
                price=_fmt_money(row.get("price")),
                target=_fmt_money(row.get("target")),
                upside=_fmt_pct(upside),
                horizon=row.get("horizon") or "n/a",
                status=status_cell,
                elapsed=row.get("elapsed_str") or "-",
                tokens=_fmt_int(row.get("tokens")),
                cost=_fmt_cost(row.get("cost"), bool(row.get("cost_partial"))),
            )
        )

    # Error / timeout / incomplete notes sections (kept additive in shape
    # so callers already grepping for "## Failures" / "## Incomplete" keep
    # working).
    error_rows = [r for r in rows_list if r.get("status") == STATUS_ERROR]
    timeout_rows = [r for r in rows_list if r.get("status") == STATUS_TIMEOUT]
    incomplete_rows = [r for r in rows_list if r.get("status") == STATUS_INCOMPLETE]
    if error_rows:
        lines.extend(["", "## Failures", ""])
        for r in error_rows:
            note = f"- **{r.get('ticker', '?')}**: {r.get('error') or 'unknown error'}"
            lines.append(note)
    if timeout_rows:
        lines.extend(["", "## Timeouts", ""])
        for r in timeout_rows:
            note = (
                f"- **{r.get('ticker', '?')}**: "
                f"{r.get('error') or 'exceeded analysis_timeout_s'}"
            )
            lines.append(note)
    if incomplete_rows:
        lines.extend(["", "## Incomplete", ""])
        for r in incomplete_rows:
            lines.append(
                f"- **{r.get('ticker', '?')}**: no portfolio decision on disk "
                f"(run did not finish)"
            )

    # Footer aggregates.
    agg = _aggregate_footer(rows_list)
    lines.extend([
        "",
        "## Aggregates",
        "",
        f"- Tickers: {agg['total']} (completed {agg['completed']}, "
        f"incomplete {agg['incomplete']}, errors {agg['errors']}, "
        f"timeouts {agg['timeouts']})",
    ])
    if agg["rating_counts"]:
        rating_dist = ", ".join(
            f"{name}: {count}"
            for name, count in sorted(
                agg["rating_counts"].items(),
                key=lambda kv: _RATING_ORDER.get(kv[0], _RATING_ORDER_DEFAULT),
            )
        )
        lines.append(f"- Rating distribution: {rating_dist}")
    lines.extend([
        f"- Total tokens: {agg['total_tokens']:,}",
        f"- Total est. cost: ${agg['total_cost']:,.4f}  "
        f"(avg ${agg['avg_cost_per_ticker']:,.4f}/ticker)",
        f"- Directionally inconsistent rows (`!`): {agg['flagged_rows']}",
    ])

    if regenerated:
        lines.extend([
            "",
            "_Elapsed is the per-ticker compute window from the heartbeat "
            "activity log. A `*` marks a fallback to run_stats duration, which "
            "for batches includes queue-wait time._",
        ])

    return "\n".join(lines) + "\n"
