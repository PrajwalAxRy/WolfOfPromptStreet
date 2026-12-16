"""Stats callback handler tracking LLM calls, tool calls, tokens, and cost.

Originally lived under ``cli/stats_handler.py``; promoted to the library so the
Python API (``TradingAgentsGraph``) can collect the same metrics without
importing CLI code.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage
from langchain_core.outputs import LLMResult

from tradingagents.llm_clients.pricing import (
    PRICING_LAST_UPDATED,
    compute_cost,
)


_UNKNOWN_MODEL = "unknown"


def _extract_model_name(
    serialized: Optional[Dict[str, Any]], kwargs: Dict[str, Any]
) -> str:
    """Best-effort extraction of a model id from LangChain callback inputs."""
    invocation_params = kwargs.get("invocation_params") or {}
    for key in ("model", "model_name", "model_id"):
        value = invocation_params.get(key)
        if value:
            return str(value)
    if serialized:
        inner = serialized.get("kwargs") or {}
        for key in ("model", "model_name", "deployment_name"):
            value = inner.get(key)
            if value:
                return str(value)
    return _UNKNOWN_MODEL


class StatsCallbackHandler(BaseCallbackHandler):
    """Tracks LLM call counts, tool call counts, token usage, and est. cost."""

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._start_time = time.monotonic()
        self.llm_calls = 0
        self.tool_calls = 0
        self.tokens_in = 0
        self.tokens_out = 0
        # Per-model totals: model -> {calls, tokens_in, tokens_out}
        self.per_model: Dict[str, Dict[str, int]] = {}
        # Map LangChain run_id -> model name captured at start, consumed at end.
        self._pending: Dict[UUID, str] = {}

    # ----- LLM lifecycle -------------------------------------------------

    def _record_start(
        self,
        serialized: Optional[Dict[str, Any]],
        kwargs: Dict[str, Any],
    ) -> None:
        run_id = kwargs.get("run_id")
        model = _extract_model_name(serialized, kwargs)
        with self._lock:
            self.llm_calls += 1
            bucket = self.per_model.setdefault(
                model, {"calls": 0, "tokens_in": 0, "tokens_out": 0}
            )
            bucket["calls"] += 1
            if isinstance(run_id, UUID):
                self._pending[run_id] = model

    def on_llm_start(
        self,
        serialized: Dict[str, Any],
        prompts: List[str],
        **kwargs: Any,
    ) -> None:
        self._record_start(serialized, kwargs)

    def on_chat_model_start(
        self,
        serialized: Dict[str, Any],
        messages: List[List[Any]],
        **kwargs: Any,
    ) -> None:
        self._record_start(serialized, kwargs)

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        try:
            generation = response.generations[0][0]
        except (IndexError, TypeError):
            return

        usage_metadata = None
        if hasattr(generation, "message"):
            message = generation.message
            if isinstance(message, AIMessage) and hasattr(message, "usage_metadata"):
                usage_metadata = message.usage_metadata

        if not usage_metadata:
            return

        tokens_in = int(usage_metadata.get("input_tokens", 0) or 0)
        tokens_out = int(usage_metadata.get("output_tokens", 0) or 0)
        run_id = kwargs.get("run_id")

        with self._lock:
            self.tokens_in += tokens_in
            self.tokens_out += tokens_out
            model = self._pending.pop(run_id, None) if isinstance(run_id, UUID) else None
            if model is None:
                model = _UNKNOWN_MODEL
            bucket = self.per_model.setdefault(
                model, {"calls": 0, "tokens_in": 0, "tokens_out": 0}
            )
            bucket["tokens_in"] += tokens_in
            bucket["tokens_out"] += tokens_out

    # ----- Tool lifecycle ------------------------------------------------

    def on_tool_start(
        self,
        serialized: Dict[str, Any],
        input_str: str,
        **kwargs: Any,
    ) -> None:
        with self._lock:
            self.tool_calls += 1

    # ----- Aggregation helpers ------------------------------------------

    def get_duration_seconds(self) -> float:
        return max(0.0, time.monotonic() - self._start_time)

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            per_model = {model: dict(stats) for model, stats in self.per_model.items()}

        # Compute per-model cost outside the lock (no shared state mutation).
        cost_complete = True
        total_cost = 0.0
        per_model_costs: Dict[str, Optional[float]] = {}
        unknown_models: List[str] = []
        for model, bucket in per_model.items():
            cost = compute_cost(model, bucket["tokens_in"], bucket["tokens_out"])
            per_model_costs[model] = cost
            if cost is None:
                cost_complete = False
                if model != _UNKNOWN_MODEL:
                    unknown_models.append(model)
            else:
                total_cost += cost

        return {
            "llm_calls": self.llm_calls,
            "tool_calls": self.tool_calls,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "duration_seconds": self.get_duration_seconds(),
            "per_model": per_model,
            "per_model_costs": per_model_costs,
            "estimated_cost_usd": total_cost if cost_complete else total_cost,
            "cost_complete": cost_complete,
            "unknown_priced_models": unknown_models,
            "pricing_last_updated": PRICING_LAST_UPDATED,
        }


# ----- Markdown rendering ------------------------------------------------


def _format_tokens(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return str(n)


def _format_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds}s"
    minutes, secs = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m {secs}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes}m {secs}s"


def format_run_stats_markdown(stats: Dict[str, Any]) -> str:
    """Render a run-stats summary as a markdown section."""
    duration = _format_duration(stats.get("duration_seconds", 0.0))
    tokens_in = stats.get("tokens_in", 0)
    tokens_out = stats.get("tokens_out", 0)
    total_tokens = tokens_in + tokens_out

    lines: List[str] = []
    lines.append("## Run Stats")
    lines.append("")
    lines.append(f"- **Duration:** {duration}")
    lines.append(
        f"- **LLM calls:** {stats.get('llm_calls', 0)} | "
        f"**Tool calls:** {stats.get('tool_calls', 0)}"
    )
    lines.append(
        f"- **Tokens:** {_format_tokens(tokens_in)} in / "
        f"{_format_tokens(tokens_out)} out "
        f"(total {_format_tokens(total_tokens)})"
    )

    cost = stats.get("estimated_cost_usd", 0.0)
    if stats.get("cost_complete"):
        cost_line = f"- **Estimated cost (USD):** ${cost:,.4f}"
    else:
        unknown = stats.get("unknown_priced_models") or []
        suffix = (
            f" \u2014 pricing unknown for: {', '.join(sorted(set(unknown)))}"
            if unknown
            else " \u2014 some calls had no model metadata"
        )
        cost_line = (
            f"- **Estimated cost (USD):** ${cost:,.4f} (partial){suffix}"
        )
    lines.append(cost_line)

    last_updated = stats.get("pricing_last_updated")
    if last_updated:
        lines.append(f"  - _Rates as of {last_updated}; estimate only._")

    per_model = stats.get("per_model") or {}
    per_model_costs = stats.get("per_model_costs") or {}
    if per_model:
        lines.append("")
        lines.append("### Per-model breakdown")
        lines.append("")
        lines.append("| Model | Calls | Tokens in | Tokens out | Est. cost (USD) |")
        lines.append("|---|---:|---:|---:|---:|")
        for model in sorted(per_model.keys()):
            bucket = per_model[model]
            cost_val = per_model_costs.get(model)
            cost_str = f"${cost_val:,.4f}" if cost_val is not None else "N/A"
            lines.append(
                f"| `{model}` | {bucket['calls']} | "
                f"{bucket['tokens_in']:,} | {bucket['tokens_out']:,} | {cost_str} |"
            )

    lines.append("")
    return "\n".join(lines)
