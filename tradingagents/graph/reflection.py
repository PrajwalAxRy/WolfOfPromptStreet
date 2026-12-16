# TradingAgents/graph/reflection.py

from typing import Any, Optional


class Reflector:
    """Handles reflection on trading decisions."""

    def __init__(self, quick_thinking_llm: Any):
        """Initialize the reflector with an LLM."""
        self.quick_thinking_llm = quick_thinking_llm
        self.log_reflection_prompt = self._get_log_reflection_prompt()

    def _get_log_reflection_prompt(self) -> str:
        """Concise prompt for reflect_on_final_decision (Phase B log entries).

        Produces 2-4 sentences of plain prose — compact enough to be re-injected
        into future agent prompts without bloating the context window.
        """
        return (
            "You are a trading analyst reviewing your own past decision now that the outcome is known.\n"
            "Write exactly 2-4 sentences of plain prose (no bullets, no headers, no markdown).\n\n"
            "Cover in order:\n"
            "1. Was the directional call correct? (cite the alpha figure)\n"
            "2. Which part of the investment thesis held or failed?\n"
            "3. One concrete lesson to apply to the next similar analysis.\n"
            "4. If target signals are provided (target_base / progress_proxy / "
            "reached_base), say one sentence on whether the price target is "
            "tracking, over- or under-shooting.\n\n"
            "Be specific and terse. Your output will be stored verbatim in a decision log "
            "and re-read by future analysts, so every word must earn its place."
        )

    def reflect_on_final_decision(
        self,
        final_decision: str,
        raw_return: float,
        alpha_return: float,
        target_signals: Optional[dict] = None,
    ) -> str:
        """Single reflection call on the final trade decision with outcome context.

        Used by Phase B deferred reflection. The final_trade_decision already
        synthesises all analyst insights, so no separate market context is
        needed.  When ``target_signals`` is supplied (Fix 7 D4 library-loop
        extension), the reflection also grades the price target against the
        realized window.
        """
        outcome_parts = [
            f"Raw return: {raw_return:+.1%}",
            f"Alpha vs SPY: {alpha_return:+.1%}",
        ]
        if target_signals:
            base = target_signals.get("target_base")
            price_at_decision = target_signals.get("price_at_decision")
            progress = target_signals.get("progress_proxy")
            reached = target_signals.get("reached_base")
            outcome_parts.append("")
            outcome_parts.append("Target signals:")
            if price_at_decision is not None:
                outcome_parts.append(f"- price_at_decision: {price_at_decision}")
            if base is not None:
                outcome_parts.append(f"- target_base: {base}")
            if progress is not None:
                outcome_parts.append(f"- progress_proxy: {progress:+.1%}")
            if reached is not None:
                outcome_parts.append(f"- reached_base: {'yes' if reached else 'no'}")
        outcome_block = "\n".join(outcome_parts)

        messages = [
            ("system", self.log_reflection_prompt),
            (
                "human",
                f"{outcome_block}\n\nFinal Decision:\n{final_decision}",
            ),
        ]
        return self.quick_thinking_llm.invoke(messages).content
