"""Portfolio Manager: synthesises the risk-analyst debate into the final decision.

The PM is the only structured-output agent that does post-hoc validation of
its own numbers against a code-computed source of truth (the Verified Key
Figures snapshot built at run start).  When the model emits a price target
whose direction disagrees with its rating — Buy with a target below the
current price, Sell with a target above it, Hold with a target equal to the
current price — the PM re-asks the structured call exactly once with an
explicit correction instruction.  If the second answer still violates, the
target is nulled (a no-target decision is honest; a contradictory target is
not) and ``decision_status`` records what happened.

The node returns three pieces of state the rest of the system consumes:

- ``final_trade_decision`` — the rendered markdown (downstream display /
  memory log / saved report read this; shape is unchanged from before so
  ``_read_rating`` and external parsers keep working).
- ``quant_context`` — augmented with ``pm_price_target_base`` so the same
  ledger that carried trader entry/stop also carries the PM's final target.
- ``decision_meta`` — a structured dict capturing the full decision
  (rating, full target range, current price, implied return, status). The
  CLI / library run drivers write it into ``run_stats.json`` (Fix 7) and
  the batch summary formatter (Fix 8) reads it without re-parsing markdown.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from tradingagents.agents.schemas import (
    PortfolioDecision,
    PortfolioRating,
    QuantContext,
    render_pm_decision,
    render_quant_context,
)
from tradingagents.agents.utils.agent_utils import (
    build_instrument_context,
    get_language_instruction,
)
from tradingagents.agents.utils.rating import parse_rating
from tradingagents.agents.utils.structured import (
    STATUS_FALLBACK_FREETEXT,
    STATUS_OK,
    bind_structured,
    invoke_structured_or_freetext,
)

logger = logging.getLogger(__name__)


# Status returned in ``decision_meta["decision_status"]``.
STATUS_UNRESOLVED = "unresolved"


def _build_pm_prompt(
    state: dict,
    quant_block: str,
    correction: Optional[str] = None,
) -> str:
    """Build the Portfolio Manager prompt.

    Factored out so the Fix 5 re-ask path can re-send the *same* base prompt
    with a correction appended, rather than reconstructing two slightly
    different versions and risking drift between the original and the re-ask.
    """
    instrument_context = build_instrument_context(state["company_of_interest"])
    history = state["risk_debate_state"]["history"]
    research_plan = state["investment_plan"]
    trader_plan = state["trader_investment_plan"]

    past_context = state.get("past_context", "")
    lessons_line = (
        f"- Lessons from prior decisions and outcomes:\n{past_context}\n"
        if past_context
        else ""
    )

    quant_section = f"\n{quant_block}\n" if quant_block else ""
    correction_section = (
        f"\n\n---\n\n**Correction required (re-ask):** {correction}\n"
        if correction
        else ""
    )

    return f"""As the Portfolio Manager, synthesize the risk analysts' debate and deliver the final trading decision.

{instrument_context}
{quant_section}
---

**Rating Scale** (use exactly one):
- **Buy**: Strong conviction to enter or add to position
- **Overweight**: Favorable outlook, gradually increase exposure
- **Hold**: Maintain current position, no action needed
- **Underweight**: Reduce exposure, take partial profits
- **Sell**: Exit position or avoid entry

**Context:**
- Research Manager's investment plan: **{research_plan}**
- Trader's transaction proposal: **{trader_plan}**
{lessons_line}
**Risk Analysts Debate History:**
{history}

---

Be decisive and ground every conclusion in specific evidence from the analysts.{get_language_instruction()}{correction_section}"""


# Tolerance for the "Hold with target == current price" check (Fix 5 / D3).
# Floating-point equality is too strict; anything inside ±0.5% of the
# current price is effectively a degenerate "no view" target.
_HOLD_EQUALITY_TOLERANCE = 0.005


def _direction_violation(
    rating: PortfolioRating, target_base: float, current_price: float,
) -> Optional[str]:
    """Return a human-readable correction string when target_base contradicts the rating.

    Returns ``None`` when the direction is internally consistent (or cannot
    be checked because either input is missing — callers handle that case
    before calling this).  The returned string is appended to the re-ask
    prompt verbatim, so it must read as a clear instruction to the model.
    """
    if rating in (PortfolioRating.BUY, PortfolioRating.OVERWEIGHT):
        if target_base <= current_price:
            return (
                f"Your rating is {rating.value}, which implies upside, but the "
                f"target_base ({target_base}) is at or below the current price "
                f"({current_price:.2f}). Either raise target_base above the "
                f"current price so it is directionally consistent with the "
                f"rating, or change the rating, or set target_base to null."
            )
    elif rating in (PortfolioRating.SELL, PortfolioRating.UNDERWEIGHT):
        if target_base >= current_price:
            return (
                f"Your rating is {rating.value}, which implies downside, but "
                f"the target_base ({target_base}) is at or above the current "
                f"price ({current_price:.2f}). Either lower target_base below "
                f"the current price so it is directionally consistent with "
                f"the rating, or change the rating, or set target_base to null."
            )
    elif rating == PortfolioRating.HOLD:
        # D3: a point target equal to the current price is meaningless —
        # it conveys no view. Require the range to carry the conviction, or
        # leave target_base null.
        if (
            current_price > 0
            and abs(target_base - current_price) / current_price < _HOLD_EQUALITY_TOLERANCE
        ):
            return (
                f"Your rating is Hold but target_base ({target_base}) is "
                f"essentially equal to the current price ({current_price:.2f}). "
                f"A point target at the current price conveys no view; either "
                f"express your scenarios through target_bear / target_bull "
                f"only and set target_base to null, or move target_base far "
                f"enough away from the current price that it is meaningful."
            )
    return None


def _verified_price(state: dict) -> Optional[float]:
    """Return the snapshot's current price (or ``None`` when unavailable)."""
    qc = state.get("quant_context") or {}
    snap = qc.get("snapshot") if isinstance(qc, dict) else None
    if not snap:
        return None
    try:
        price = snap.get("current_price")
        return float(price) if price is not None else None
    except (TypeError, ValueError):
        return None


def _build_decision_meta(
    parsed: Optional[PortfolioDecision],
    rating_str: Optional[str],
    current_price: Optional[float],
    implied_return: Optional[float],
    decision_status: str,
) -> dict[str, Any]:
    """Pack the structured decision into a flat dict for run_stats / summary.

    Keeping this in a single place (vs scattering ``final_state["..."]``
    derivations across save_report_to_disk and the batch summary) means
    the Fix 8 formatter doesn't have to re-parse the rendered markdown
    just to discover the target range or the validation status.
    """
    meta: dict[str, Any] = {
        "rating": rating_str,
        "target_base": None,
        "target_bear": None,
        "target_bull": None,
        "target_method": None,
        "target_assumptions": None,
        "time_horizon": None,
        "current_price": current_price,
        "implied_return": implied_return,
        "decision_status": decision_status,
    }
    if parsed is not None:
        meta["target_base"] = parsed.target_base
        meta["target_bear"] = parsed.target_bear
        meta["target_bull"] = parsed.target_bull
        if parsed.target_method is not None:
            meta["target_method"] = parsed.target_method.value
        meta["target_assumptions"] = parsed.target_assumptions
        meta["time_horizon"] = parsed.time_horizon
    return meta


def create_portfolio_manager(llm):
    structured_llm = bind_structured(llm, PortfolioDecision, "Portfolio Manager")

    def portfolio_manager_node(state) -> dict:
        risk_debate_state = state["risk_debate_state"]
        quant_context = state.get("quant_context") or {}
        quant_block = render_quant_context(quant_context)

        prompt = _build_pm_prompt(state, quant_block)
        result = invoke_structured_or_freetext(
            structured_llm,
            llm,
            prompt,
            render_pm_decision,
            "Portfolio Manager",
        )

        parsed: Optional[PortfolioDecision] = result.parsed
        rendered = result.text

        # ---- Fix 5: direction validation + one re-ask -----------------------
        current_price = _verified_price(state)
        # We can only validate when we have BOTH a verified price AND a
        # parsed PortfolioDecision with a target_base. Re-asks are also
        # impossible without a structured binding, since the plan forbids
        # asking the model to "correct" prose it generated freely.
        can_validate = (
            current_price is not None
            and parsed is not None
            and parsed.target_base is not None
            and structured_llm is not None
        )
        if can_validate:
            violation = _direction_violation(
                parsed.rating, parsed.target_base, current_price,
            )
            if violation is not None:
                logger.warning(
                    "Portfolio Manager: target direction violation (%s, target=%s, "
                    "price=%.2f); re-asking once.",
                    parsed.rating.value, parsed.target_base, current_price,
                )
                correction_prompt = _build_pm_prompt(
                    state, quant_block, correction=violation,
                )
                try:
                    re_parsed = structured_llm.invoke(correction_prompt)
                    re_violation = (
                        _direction_violation(
                            re_parsed.rating,
                            re_parsed.target_base,
                            current_price,
                        )
                        if re_parsed.target_base is not None
                        else None
                    )
                    if re_violation is None:
                        parsed = re_parsed  # corrected; adopt it whole
                    else:
                        logger.warning(
                            "Portfolio Manager: re-ask still violated direction "
                            "(%s, target=%s, price=%.2f); nulling target_base.",
                            re_parsed.rating.value,
                            re_parsed.target_base,
                            current_price,
                        )
                        parsed = re_parsed
                        parsed.target_base = None
                except Exception as exc:
                    logger.warning(
                        "Portfolio Manager: re-ask invocation failed (%s); "
                        "nulling target_base on original decision.",
                        exc,
                    )
                    parsed.target_base = None

        # ---- Implied return + re-render -------------------------------------
        implied_return: Optional[float] = None
        if (
            parsed is not None
            and parsed.target_base is not None
            and current_price is not None
            and current_price > 0
        ):
            implied_return = parsed.target_base / current_price - 1.0

        if parsed is not None:
            # Re-render so the final markdown reflects any validation
            # mutation (nulled target, or the re-ask replacement) plus the
            # implied-return line. When validation didn't touch anything,
            # this is identical to the helper's original render output.
            rendered = render_pm_decision(parsed, implied_return=implied_return)

        # ---- Fix 6: decision_status -----------------------------------------
        if result.status == STATUS_OK and parsed is not None:
            decision_status = STATUS_OK
            rating_str: Optional[str] = parsed.rating.value
        else:
            # Free-text fallback path. Try to recover a rating from the prose;
            # if even that fails the run is genuinely unresolved (do NOT
            # silently coerce to Hold — that was the pre-Fix-6 behaviour).
            recovered = parse_rating(rendered, default=None)
            if recovered is not None:
                decision_status = STATUS_FALLBACK_FREETEXT
                rating_str = recovered
            else:
                decision_status = STATUS_UNRESOLVED
                rating_str = None

        # ---- Fix 4: write PM target to the quant_context ledger -------------
        updated_qc = dict(quant_context)
        if parsed is not None and parsed.target_base is not None:
            updated_qc["pm_price_target_base"] = parsed.target_base

        decision_meta = _build_decision_meta(
            parsed=parsed,
            rating_str=rating_str,
            current_price=current_price,
            implied_return=implied_return,
            decision_status=decision_status,
        )

        new_risk_debate_state = {
            "judge_decision": rendered,
            "history": risk_debate_state["history"],
            "aggressive_history": risk_debate_state["aggressive_history"],
            "conservative_history": risk_debate_state["conservative_history"],
            "neutral_history": risk_debate_state["neutral_history"],
            "latest_speaker": "Judge",
            "current_aggressive_response": risk_debate_state["current_aggressive_response"],
            "current_conservative_response": risk_debate_state["current_conservative_response"],
            "current_neutral_response": risk_debate_state["current_neutral_response"],
            "count": risk_debate_state["count"],
        }

        return {
            "risk_debate_state": new_risk_debate_state,
            "final_trade_decision": rendered,
            "quant_context": updated_qc,
            "decision_meta": decision_meta,
        }

    return portfolio_manager_node
