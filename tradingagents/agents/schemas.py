"""Pydantic schemas used by agents that produce structured output.

The framework's primary artifact is still prose: each agent's natural-language
reasoning is what users read in the saved markdown reports and what the
downstream agents read as context.  Structured output is layered onto the
three decision-making agents (Research Manager, Trader, Portfolio Manager)
so that:

- Their outputs follow consistent section headers across runs and providers
- Each provider's native structured-output mode is used (json_schema for
  OpenAI/xAI, response_schema for Gemini, tool-use for Anthropic)
- Schema field descriptions become the model's output instructions, freeing
  the prompt body to focus on context and the rating-scale guidance
- A render helper turns the parsed Pydantic instance back into the same
  markdown shape the rest of the system already consumes, so display,
  memory log, and saved reports keep working unchanged
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Shared rating types
# ---------------------------------------------------------------------------


class PortfolioRating(str, Enum):
    """5-tier rating used by the Research Manager and Portfolio Manager."""

    BUY = "Buy"
    OVERWEIGHT = "Overweight"
    HOLD = "Hold"
    UNDERWEIGHT = "Underweight"
    SELL = "Sell"


class TraderAction(str, Enum):
    """3-tier transaction direction used by the Trader.

    The Trader's job is to translate the Research Manager's investment plan
    into a concrete transaction proposal: should the desk execute a Buy, a
    Sell, or sit on Hold this round.  Position sizing and the nuanced
    Overweight / Underweight calls happen later at the Portfolio Manager.
    """

    BUY = "Buy"
    HOLD = "Hold"
    SELL = "Sell"


class TargetMethod(str, Enum):
    """Primary valuation approach behind a Portfolio Manager price target.

    The model picks the methodology that most influences ``target_base``.
    "Blended" is reserved for cases where two or more methods carry roughly
    equal weight — picking a single label when one method dominates makes
    the downstream scoring (Fix 7) sharper.
    """

    MULTIPLE = "Multiple"
    DCF = "DCF"
    TECHNICAL = "Technical"
    BLENDED = "Blended"


# ---------------------------------------------------------------------------
# Research Manager
# ---------------------------------------------------------------------------


class ResearchPlan(BaseModel):
    """Structured investment plan produced by the Research Manager.

    Hand-off to the Trader: the recommendation pins the directional view,
    the rationale captures which side of the bull/bear debate carried the
    argument, and the strategic actions translate that into concrete
    instructions the trader can execute against.
    """

    recommendation: PortfolioRating = Field(
        description=(
            "The investment recommendation. Exactly one of Buy / Overweight / "
            "Hold / Underweight / Sell. Reserve Hold for situations where the "
            "evidence on both sides is genuinely balanced; otherwise commit to "
            "the side with the stronger arguments."
        ),
    )
    rationale: str = Field(
        description=(
            "Conversational summary of the key points from both sides of the "
            "debate, ending with which arguments led to the recommendation. "
            "Speak naturally, as if to a teammate."
        ),
    )
    strategic_actions: str = Field(
        description=(
            "Concrete steps for the trader to implement the recommendation, "
            "including position sizing guidance consistent with the rating."
        ),
    )


def render_research_plan(plan: ResearchPlan) -> str:
    """Render a ResearchPlan to markdown for storage and the trader's prompt context."""
    return "\n".join([
        f"**Recommendation**: {plan.recommendation.value}",
        "",
        f"**Rationale**: {plan.rationale}",
        "",
        f"**Strategic Actions**: {plan.strategic_actions}",
    ])


# ---------------------------------------------------------------------------
# Trader
# ---------------------------------------------------------------------------


class TraderProposal(BaseModel):
    """Structured transaction proposal produced by the Trader.

    The trader reads the Research Manager's investment plan and the analyst
    reports, then turns them into a concrete transaction: what action to
    take, the reasoning that justifies it, and the practical levels for
    entry, stop-loss, and sizing.
    """

    action: TraderAction = Field(
        description="The transaction direction. Exactly one of Buy / Hold / Sell.",
    )
    reasoning: str = Field(
        description=(
            "The case for this action, anchored in the analysts' reports and "
            "the research plan. Two to four sentences."
        ),
    )
    entry_price: Optional[float] = Field(
        default=None,
        description="Optional entry price target in the instrument's quote currency.",
    )
    stop_loss: Optional[float] = Field(
        default=None,
        description="Optional stop-loss price in the instrument's quote currency.",
    )
    position_sizing: Optional[str] = Field(
        default=None,
        description="Optional sizing guidance, e.g. '5% of portfolio'.",
    )


def render_trader_proposal(proposal: TraderProposal) -> str:
    """Render a TraderProposal to markdown.

    The trailing ``FINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL**`` line is
    preserved for backward compatibility with the analyst stop-signal text
    and any external code that greps for it.
    """
    parts = [
        f"**Action**: {proposal.action.value}",
        "",
        f"**Reasoning**: {proposal.reasoning}",
    ]
    if proposal.entry_price is not None:
        parts.extend(["", f"**Entry Price**: {proposal.entry_price}"])
    if proposal.stop_loss is not None:
        parts.extend(["", f"**Stop Loss**: {proposal.stop_loss}"])
    if proposal.position_sizing:
        parts.extend(["", f"**Position Sizing**: {proposal.position_sizing}"])
    parts.extend([
        "",
        f"FINAL TRANSACTION PROPOSAL: **{proposal.action.value.upper()}**",
    ])
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Portfolio Manager
# ---------------------------------------------------------------------------


class PortfolioDecision(BaseModel):
    """Structured output produced by the Portfolio Manager.

    The model fills every field as part of its primary LLM call; no separate
    extraction pass is required. Field descriptions double as the model's
    output instructions, so the prompt body only needs to convey context and
    the rating-scale guidance.
    """

    rating: PortfolioRating = Field(
        description=(
            "The final position rating. Exactly one of Buy / Overweight / Hold / "
            "Underweight / Sell, picked based on the analysts' debate."
        ),
    )
    executive_summary: str = Field(
        description=(
            "A concise action plan covering entry strategy, position sizing, "
            "key risk levels, and time horizon. Two to four sentences."
        ),
    )
    investment_thesis: str = Field(
        description=(
            "Detailed reasoning anchored in specific evidence from the analysts' "
            "debate. If prior lessons are referenced in the prompt context, "
            "incorporate them; otherwise rely solely on the current analysis."
        ),
    )
    target_base: Optional[float] = Field(
        default=None,
        description=(
            "Most-likely 12-month fair-value target in the instrument's quote "
            "currency. Anchor on the Verified Key Figures block and the rating "
            "scale: this is the price you expect the instrument to reach, NOT "
            "an entry, staging, stop, or accumulation level. It must be "
            "directionally consistent with the rating — above the current "
            "price for Buy/Overweight, below it for Sell/Underweight. For "
            "Hold, do NOT set target_base equal to the current price; either "
            "express the view through target_bear/target_bull or leave "
            "target_base null. If a clear re-rating regime is in effect, do "
            "not collapse target_base to normalized fair value — blend it "
            "between target_bear and target_bull. If you cannot satisfy this, "
            "leave target_base null rather than emitting a meaningless number."
        ),
    )
    target_bear: Optional[float] = Field(
        default=None,
        description=(
            "Downside-scenario fair-value target in the quote currency: the "
            "normalized-multiple fair value the stock would trade at if the "
            "current regime / sentiment premium fully unwinds. Lower bound "
            "of the target range."
        ),
    )
    target_bull: Optional[float] = Field(
        default=None,
        description=(
            "Upside-scenario fair-value target in the quote currency: the "
            "regime-continuation value if the current multiple holds or "
            "expands further (justified by the regime_tag and the news / "
            "sentiment context). Upper bound of the target range."
        ),
    )
    target_method: Optional[TargetMethod] = Field(
        default=None,
        description=(
            "Primary valuation approach behind target_base: Multiple (P/E, "
            "EV/EBITDA, EV/Sales etc.), DCF, Technical (chart-based), or "
            "Blended when two or more methods carry roughly equal weight."
        ),
    )
    target_assumptions: Optional[str] = Field(
        default=None,
        description=(
            "One to three sentences naming the key assumptions behind "
            "target_base: which multiple / discount rate / chart level, and "
            "which Verified Key Figures (or analyst-report numbers) it is "
            "anchored on. Future analysts will use this to stress-test the "
            "target, so be concrete."
        ),
    )
    time_horizon: Optional[str] = Field(
        default=None,
        description="Optional recommended holding period, e.g. '3-6 months'.",
    )


# ---------------------------------------------------------------------------
# Quant context: deterministic market snapshot + model-proposed numbers
# ---------------------------------------------------------------------------


class MarketSnapshot(BaseModel):
    """Verified, deterministic market figures computed once by code.

    Populated by :func:`tradingagents.dataflows.snapshot.build_market_snapshot`
    at the start of a run, before any agent fires. Every field is optional
    because vendor calls can fail per-field (and that is acceptable: a
    missing field renders as ``n/a`` rather than blocking the run).

    The technical fields (current_price, 52w hi/lo, SMA50/200, ATR14) come
    from the cached OHLCV window used by the Market Analyst, so the
    snapshot is internally consistent with what the indicators show.
    The valuation fields come from yfinance ``.info`` (live, not strictly
    point-in-time — A2 is out of scope). The sector/regime fields are
    Tier 1 of the regime-aware upside work (Fix 9).
    """

    as_of_date: str

    # Technicals from OHLCV (auto-adjusted close window)
    current_price: Optional[float] = None
    currency: Optional[str] = None
    week52_high: Optional[float] = None
    week52_low: Optional[float] = None
    sma_50: Optional[float] = None
    sma_200: Optional[float] = None
    atr_14: Optional[float] = None

    # Valuation from .info
    market_cap: Optional[float] = None
    pe_ttm: Optional[float] = None
    forward_pe: Optional[float] = None
    eps_ttm: Optional[float] = None
    ebitda: Optional[float] = None
    free_cash_flow: Optional[float] = None

    # Sector / regime context (Tier 1)
    sector: Optional[str] = None
    industry: Optional[str] = None
    sector_etf: Optional[str] = None
    sector_etf_ret_3m: Optional[float] = None
    sector_etf_ret_6m: Optional[float] = None
    sector_etf_above_200dma: Optional[bool] = None
    rs_vs_sector_6m: Optional[float] = None
    rs_vs_spy_6m: Optional[float] = None
    regime_tag: Optional[str] = None


class QuantContext(BaseModel):
    """Numbers ledger that travels with the run.

    Carries the verified market snapshot (computed once at run start) plus
    any model-proposed numbers that downstream agents need to see. Stored
    in :class:`AgentState` as a plain dict so LangGraph node updates merge
    by replacement: a writer reads the existing dict, updates its keys,
    and returns the whole dict.
    """

    snapshot: Optional[MarketSnapshot] = None

    # Model proposals — clearly NOT verified facts. Render labels them.
    trader_entry_price: Optional[float] = None
    trader_stop_loss: Optional[float] = None
    pm_price_target_base: Optional[float] = None


def _fmt_money(value: Optional[float]) -> str:
    """Render a price-like number as ``$NN.NN`` or ``n/a``.

    Used for prices, SMAs, and ATR — figures the model will reason about
    arithmetically. Two decimals matches the precision the Market Analyst
    sees in its CSV inputs.
    """
    if value is None:
        return "n/a"
    return f"${value:,.2f}"


def _fmt_large(value: Optional[float]) -> str:
    """Render a large absolute number using a T/B/M suffix.

    Used for market cap, EBITDA, and FCF, where the model only needs the
    order of magnitude to anchor its reasoning.
    """
    if value is None:
        return "n/a"
    abs_v = abs(value)
    if abs_v >= 1e12:
        return f"${value / 1e12:.1f}T"
    if abs_v >= 1e9:
        return f"${value / 1e9:.1f}B"
    if abs_v >= 1e6:
        return f"${value / 1e6:.1f}M"
    return f"${value:,.0f}"


def _fmt_ratio(value: Optional[float], decimals: int = 1) -> str:
    """Render a unitless number (P/E, EPS) with controlled precision."""
    if value is None:
        return "n/a"
    return f"{value:.{decimals}f}"


def _fmt_pct(value: Optional[float]) -> str:
    """Render a fraction (e.g. ``0.34``) as a signed percentage (``+34%``)."""
    if value is None:
        return "n/a"
    return f"{value * 100:+.0f}%"


def render_quant_context(qc: Optional[dict | "QuantContext"]) -> str:
    """Render the quant_context ledger to a compact Verified Key Figures block.

    The block is injected verbatim into every price-reasoning prompt so
    each agent sees the *same* numbers anchored in *code-computed* facts,
    not in earlier prose. Decision 3: the "verified" and "model-proposed"
    halves are visually separated so the model never mistakes a trader
    entry for a verified price.

    Accepts either a :class:`QuantContext` instance or a plain dict
    (the shape stored on :class:`AgentState`); returns an empty string
    when there is nothing to render at all.
    """
    if qc is None:
        return ""

    if isinstance(qc, dict):
        if not qc:
            return ""
        try:
            qc_obj = QuantContext.model_validate(qc)
        except Exception:
            return ""
    else:
        qc_obj = qc

    snap = qc_obj.snapshot
    lines: list[str] = []

    if snap is not None:
        lines.append(f"**Verified Key Figures (as of {snap.as_of_date}):**")
        currency = f" ({snap.currency})" if snap.currency else ""
        lines.append(
            "- Current price: "
            f"{_fmt_money(snap.current_price)}{currency} | "
            f"52w: {_fmt_money(snap.week52_low)}-{_fmt_money(snap.week52_high)} | "
            f"50DMA {_fmt_money(snap.sma_50)} | 200DMA {_fmt_money(snap.sma_200)} | "
            f"ATR(14) {_fmt_money(snap.atr_14)}"
        )
        lines.append(
            "- Market cap: "
            f"{_fmt_large(snap.market_cap)} | "
            f"P/E (TTM) {_fmt_ratio(snap.pe_ttm)} | "
            f"Fwd P/E {_fmt_ratio(snap.forward_pe)} | "
            f"EPS {_fmt_ratio(snap.eps_ttm, 2)} | "
            f"EBITDA {_fmt_large(snap.ebitda)} | "
            f"FCF {_fmt_large(snap.free_cash_flow)}"
        )

        # Sector / regime line (Tier 1). Only render when we have a tag —
        # otherwise the line is noisy n/a's and the model gains nothing.
        if snap.regime_tag or snap.sector_etf:
            sector_label = (
                f"{snap.sector} ({snap.sector_etf})"
                if snap.sector and snap.sector_etf
                else (snap.sector or snap.sector_etf or "n/a")
            )
            above_label = (
                "above 200DMA"
                if snap.sector_etf_above_200dma is True
                else "below 200DMA"
                if snap.sector_etf_above_200dma is False
                else "200DMA n/a"
            )
            lines.append(
                "- Sector: "
                f"{sector_label} | "
                f"sector 6m {_fmt_pct(snap.sector_etf_ret_6m)} ({above_label}) | "
                f"RS vs sector {_fmt_pct(snap.rs_vs_sector_6m)} | "
                f"RS vs SPY {_fmt_pct(snap.rs_vs_spy_6m)} | "
                f"regime: {snap.regime_tag or 'n/a'}"
            )
    else:
        lines.append("**Verified Key Figures:** unavailable for this run.")

    proposals: list[str] = []
    if qc_obj.trader_entry_price is not None:
        proposals.append(f"entry {_fmt_money(qc_obj.trader_entry_price)}")
    if qc_obj.trader_stop_loss is not None:
        proposals.append(f"stop {_fmt_money(qc_obj.trader_stop_loss)}")
    if qc_obj.pm_price_target_base is not None:
        proposals.append(f"PM target base {_fmt_money(qc_obj.pm_price_target_base)}")

    if proposals:
        lines.append("")
        lines.append("**Model proposals (NOT verified):**")
        lines.append("- " + " | ".join(proposals))

    return "\n".join(lines)


def render_pm_decision(
    decision: PortfolioDecision,
    implied_return: Optional[float] = None,
) -> str:
    """Render a PortfolioDecision back to the markdown shape the rest of the system expects.

    Memory log, CLI display, and saved report files all read this markdown,
    so the rendered output preserves the exact section headers (``**Rating**``,
    ``**Executive Summary**``, ``**Investment Thesis**``, ``**Price Target**``)
    that downstream parsers and the report writers already handle.

    The ``**Price Target**:`` line sources from the new ``target_base`` field
    (Fix 4) but its rendered shape is unchanged from when the schema had a
    flat ``price_target`` — that keeps ``_read_rating`` in the regenerate
    summary script and any external grep-based parsers working without
    migration. The new ``**Target Range**`` / ``**Target Assumptions**`` /
    ``**Implied Return**`` lines are additive and only emit when the data
    is present.
    """
    parts = [
        f"**Rating**: {decision.rating.value}",
        "",
        f"**Executive Summary**: {decision.executive_summary}",
        "",
        f"**Investment Thesis**: {decision.investment_thesis}",
    ]
    if decision.target_base is not None:
        parts.extend(["", f"**Price Target**: {decision.target_base}"])
    if (
        decision.target_bear is not None
        or decision.target_bull is not None
        or decision.target_base is not None
    ):
        bear = "n/a" if decision.target_bear is None else f"{decision.target_bear}"
        base = "n/a" if decision.target_base is None else f"{decision.target_base}"
        bull = "n/a" if decision.target_bull is None else f"{decision.target_bull}"
        method = (
            f" ({decision.target_method.value})"
            if decision.target_method is not None
            else ""
        )
        parts.extend(["", f"**Target Range**: {bear} / {base} / {bull}{method}"])
    if decision.target_assumptions:
        parts.extend(["", f"**Target Assumptions**: {decision.target_assumptions}"])
    if implied_return is not None:
        parts.extend(["", f"**Implied Return**: {implied_return * 100:+.1f}%"])
    if decision.time_horizon:
        parts.extend(["", f"**Time Horizon**: {decision.time_horizon}"])
    return "\n".join(parts)
