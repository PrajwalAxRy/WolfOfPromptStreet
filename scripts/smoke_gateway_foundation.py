"""Live foundation smoke test: runs the full graph on AMD/today through
the same code path the CLI uses, without the questionary prompts.

This validates that ``stream_graph_into_buffer`` correctly:
- builds the verified-figures snapshot before the graph starts;
- threads ``quant_context`` through ``create_initial_state``;
- has every downstream agent see the rendered Verified Key Figures block.

Decision 8 in the plan: ~$6-8 of real API spend on the internal
gateway. Defaults below match the "balanced" Sonnet 4.6 quick + deep
configuration (the explicit ~$6-8 default from decision 8). Override
via CLI flags if you want to test cheaper / heavier model pairs.

Usage:

    uv run python scripts/smoke_gateway_foundation.py

Environment requirements (see docs/providers/gateway.md):
    LLM_GATEWAY_KEY=<subscription key>
    GATEWAY_TLS_VERIFY=false        # optional, only if corp CA isn't trusted
"""

from __future__ import annotations

import argparse
import datetime
import sys
from pathlib import Path

# Make ``cli`` and ``tradingagents`` importable when this script is run
# directly via ``python scripts/...``. ``uv run`` already handles this
# by installing the package in editable mode, but be belt-and-braces.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv  # noqa: E402
load_dotenv(REPO_ROOT / ".env")

from cli.models import AnalystType  # noqa: E402
from cli.main import (  # noqa: E402
    _build_initial_quant_context_for_cli,
    build_run_context,
    save_report_to_disk,
    stream_graph_into_buffer,
)


def _today() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ticker", default="AMD", help="Ticker to analyze (default AMD).")
    parser.add_argument("--date", default=_today(), help="Trade date YYYY-MM-DD (default today).")
    parser.add_argument(
        "--quick-model", default="claude-sonnet-4-6",
        help="Quick-thinking model on gateway_anthropic (default claude-sonnet-4-6).",
    )
    parser.add_argument(
        "--deep-model", default="claude-sonnet-4-6",
        help="Deep-thinking model on gateway_anthropic (default claude-sonnet-4-6).",
    )
    parser.add_argument(
        "--research-depth", type=int, default=1,
        help="Debate / risk-discussion rounds (default 1 — minimum cost).",
    )
    parser.add_argument(
        "--analysts", default="market,social,news,fundamentals",
        help="Comma-separated analyst keys (default all four).",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()

    analyst_lookup = {a.value: a for a in AnalystType}
    try:
        selected = [analyst_lookup[a.strip()] for a in args.analysts.split(",") if a.strip()]
    except KeyError as exc:
        print(f"Unknown analyst key: {exc}. Valid: {list(analyst_lookup)}", file=sys.stderr)
        return 2

    selections = {
        "analysis_date": args.date,
        "analysts": selected,
        "research_depth": args.research_depth,
        # Quick role
        "quick_think_provider": "gateway_anthropic",
        "quick_think_backend_url": "https://llm-gateway.example.com/Anthropic",
        "shallow_thinker": args.quick_model,
        "quick_think_effort": None,
        # Deep role
        "deep_think_provider": "gateway_anthropic",
        "deep_think_backend_url": "https://llm-gateway.example.com/Anthropic",
        "deep_thinker": args.deep_model,
        "deep_think_effort": None,
        # Legacy single-provider mirrors
        "llm_provider": "gateway_anthropic",
        "backend_url": "https://llm-gateway.example.com/Anthropic",
        "output_language": "English",
    }

    print(f"[smoke] Building run context for {args.ticker} on {args.date}...")
    ctx = build_run_context(args.ticker, selections, checkpoint=False)

    # Sanity-print the snapshot before the LLM phase so a snapshot failure
    # is visible up front rather than hidden behind 10 minutes of agents.
    qc = _build_initial_quant_context_for_cli(ctx)
    snap = qc.get("snapshot") if isinstance(qc, dict) else None
    if snap:
        print("[smoke] Snapshot built:")
        print(
            f"        price={snap.get('current_price')}  "
            f"sector={snap.get('sector')!r} ({snap.get('sector_etf')})  "
            f"regime={snap.get('regime_tag')!r}"
        )
    else:
        print("[smoke] WARNING: snapshot is empty; graph will run with n/a figures.")

    print("[smoke] Streaming the graph (this is the expensive part)...")
    final_state, decision = stream_graph_into_buffer(ctx, on_chunk=None)
    ctx.final_state = final_state
    ctx.decision = decision

    save_path = Path("reports") / f"{args.ticker}_smoke_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    report_path = save_report_to_disk(
        final_state, args.ticker, save_path, stats=ctx.stats_handler.get_stats(),
    )

    stats = ctx.stats_handler.get_stats()
    print()
    print("[smoke] ===== RESULTS =====")
    print(f"[smoke] Decision: {decision}")
    print(f"[smoke] Report:   {report_path}")
    print(f"[smoke] Tokens:   in={stats.get('tokens_in', 0):,}  out={stats.get('tokens_out', 0):,}")
    print(f"[smoke] Est cost: ${stats.get('estimated_cost_usd', 0.0):,.4f}")

    # Quick post-mortem checks for the foundation acceptance criteria.
    final_md = final_state.get("final_trade_decision", "")
    trader_md = final_state.get("trader_investment_plan", "")
    print()
    print("[smoke] ===== FOUNDATION CHECKS =====")
    print(f"[smoke] trader plan contains '**Action**': {'**Action**' in trader_md}")
    print(f"[smoke] PM markdown contains '**Rating**': {'**Rating**' in final_md}")
    # quant_context made it through to the final state.
    qc_final = final_state.get("quant_context") or {}
    snap_final = qc_final.get("snapshot") if isinstance(qc_final, dict) else None
    print(f"[smoke] final quant_context has snapshot: {snap_final is not None}")
    if snap_final:
        print(
            f"[smoke]   verified price: {snap_final.get('current_price')}  "
            f"regime: {snap_final.get('regime_tag')!r}"
        )
    print(f"[smoke] trader_entry_price written to ledger: "
          f"{qc_final.get('trader_entry_price') is not None}")

    if ctx.graph.heartbeat_handler is not None:
        ctx.graph.heartbeat_handler.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
