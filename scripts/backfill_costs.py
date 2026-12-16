"""Backfill estimated cost into existing ``run_stats`` artifacts.

Run-stats are written once, at analysis time, using whatever pricing table
shipped then. When a model's price is added *after* a run (e.g. ``gpt-5.5``),
the already-persisted ``run_stats.json`` keeps its stale ``null`` cost and the
report shows ``$0.0000`` forever, because reports are never recalculated.

This one-off, idempotent script recomputes cost from the *already-stored* token
counts using the current pricing table, then rewrites the per-ticker
``run_stats.json`` / ``run_stats.md`` and each affected batch ``summary.md`` --
but only for files whose numbers actually change, so already-complete runs
(e.g. Claude batches) are left untouched.

Usage:
    python scripts/backfill_costs.py [REPORTS_DIR]

If ``REPORTS_DIR`` is omitted, the repo's ``reports/`` directory is used.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure the repo root is importable so ``scripts.*`` resolves regardless of how
# this file is invoked (``scripts/`` is not an installed package).
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tradingagents.graph.stats import (
    _UNKNOWN_MODEL,
    format_run_stats_markdown,
)
from tradingagents.llm_clients.pricing import (
    PRICING_LAST_UPDATED,
    compute_cost,
)

# Reuse the batch-summary rebuilder so summaries stay byte-identical to a
# normal regeneration (same Elapsed/heartbeat handling, same layout).
from scripts.regenerate_batch_summary import regenerate as regenerate_batch_summary


def _recompute_cost_fields(stats: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy of ``stats`` with cost fields recomputed from token counts.

    Mirrors ``StatsCallbackHandler.get_stats`` so the backfilled values are
    identical to what a fresh run would have written under current pricing.
    """
    per_model: Dict[str, Dict[str, int]] = stats.get("per_model") or {}

    cost_complete = True
    total_cost = 0.0
    per_model_costs: Dict[str, Optional[float]] = {}
    unknown_models: List[str] = []
    for model, bucket in per_model.items():
        cost = compute_cost(
            model,
            int(bucket.get("tokens_in", 0) or 0),
            int(bucket.get("tokens_out", 0) or 0),
        )
        per_model_costs[model] = cost
        if cost is None:
            cost_complete = False
            if model != _UNKNOWN_MODEL:
                unknown_models.append(model)
        else:
            total_cost += cost

    updated = dict(stats)
    updated["per_model_costs"] = per_model_costs
    updated["estimated_cost_usd"] = total_cost
    updated["cost_complete"] = cost_complete
    updated["unknown_priced_models"] = unknown_models
    updated["pricing_last_updated"] = PRICING_LAST_UPDATED
    return updated


def _cost_fields_changed(before: Dict[str, Any], after: Dict[str, Any]) -> bool:
    # Deliberately excludes ``pricing_last_updated``: a pure date stamp bump with
    # identical dollar figures is not a reason to rewrite an already-correct
    # report (keeps Claude-only / already-complete runs untouched).
    keys = (
        "per_model_costs",
        "estimated_cost_usd",
        "cost_complete",
        "unknown_priced_models",
    )
    return any(before.get(k) != after.get(k) for k in keys)


def backfill(reports_dir: Path) -> int:
    stats_paths = sorted(reports_dir.glob("**/run_stats.json"))
    if not stats_paths:
        print(f"No run_stats.json found under {reports_dir}")
        return 0

    updated_files = 0
    touched_batches: Dict[Path, None] = {}

    for stats_path in stats_paths:
        try:
            stats = json.loads(stats_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"  skip (unreadable): {stats_path} ({exc})")
            continue

        updated = _recompute_cost_fields(stats)
        if not _cost_fields_changed(stats, updated):
            continue

        stats_path.write_text(
            json.dumps(updated, indent=2, default=str), encoding="utf-8"
        )
        md_path = stats_path.with_name("run_stats.md")
        md_path.write_text(format_run_stats_markdown(updated), encoding="utf-8")
        updated_files += 1

        old_cost = stats.get("estimated_cost_usd", 0.0) or 0.0
        new_cost = updated["estimated_cost_usd"]
        print(
            f"  updated {stats_path.parent.name}: "
            f"${old_cost:,.4f} -> ${new_cost:,.4f}"
        )

        # Record the owning Batch_* directory (if this run lives in one) so we
        # can regenerate its summary afterwards.
        for parent in stats_path.parents:
            if parent.name.startswith("Batch_") and parent.parent == reports_dir:
                touched_batches.setdefault(parent, None)
                break

    for batch_dir in touched_batches:
        regenerate_batch_summary(batch_dir)

    print(
        f"\nDone. Updated {updated_files} run_stats file(s); "
        f"regenerated {len(touched_batches)} batch summary file(s)."
    )
    return 0


def main() -> int:
    if len(sys.argv) > 1:
        reports_dir = Path(sys.argv[1])
    else:
        reports_dir = Path(__file__).resolve().parent.parent / "reports"

    if not reports_dir.is_dir():
        print(f"Not a directory: {reports_dir}", file=sys.stderr)
        return 1

    return backfill(reports_dir)


if __name__ == "__main__":
    raise SystemExit(main())
