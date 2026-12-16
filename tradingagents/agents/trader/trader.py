"""Trader: turns the Research Manager's investment plan into a concrete transaction proposal."""

from __future__ import annotations

import functools

from langchain_core.messages import AIMessage

from tradingagents.agents.schemas import (
    TraderProposal,
    render_quant_context,
    render_trader_proposal,
)
from tradingagents.agents.utils.agent_utils import build_instrument_context
from tradingagents.agents.utils.structured import (
    bind_structured,
    invoke_structured_or_freetext,
)


def create_trader(llm):
    structured_llm = bind_structured(llm, TraderProposal, "Trader")

    def trader_node(state, name):
        company_name = state["company_of_interest"]
        instrument_context = build_instrument_context(company_name)
        investment_plan = state["investment_plan"]

        # Inject the verified-figures block so the trader's entry/stop
        # are anchored to code-computed prices, not parsed prose. The
        # block visibly separates verified facts from earlier proposals.
        quant_context = state.get("quant_context") or {}
        quant_block = render_quant_context(quant_context)
        quant_section = (
            f"\n\n---\n\n{quant_block}\n\n---\n\n"
            f"Anchor your entry and stop-loss prices on the verified figures above "
            f"(current price, 52-week range, ATR). Do not invent prices that "
            f"contradict these numbers."
            if quant_block
            else ""
        )

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a trading agent analyzing market data to make investment decisions. "
                    "Based on your analysis, provide a specific recommendation to buy, sell, or hold. "
                    "Anchor your reasoning in the analysts' reports and the research plan."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Based on a comprehensive analysis by a team of analysts, here is an investment "
                    f"plan tailored for {company_name}. {instrument_context} This plan incorporates "
                    f"insights from current technical market trends, macroeconomic indicators, and "
                    f"social media sentiment. Use this plan as a foundation for evaluating your next "
                    f"trading decision.\n\nProposed Investment Plan: {investment_plan}{quant_section}\n\n"
                    f"Leverage these insights to make an informed and strategic decision."
                ),
            },
        ]

        result = invoke_structured_or_freetext(
            structured_llm,
            llm,
            messages,
            render_trader_proposal,
            "Trader",
        )
        trader_plan = result.text

        # Write the trader's entry/stop into the quant_context ledger so
        # the risk debate and PM see them as labeled model proposals
        # (NOT verified facts). On a free-text fallback no parsed object
        # exists, so we leave the ledger untouched rather than guessing.
        updated_qc = dict(quant_context)
        if result.parsed is not None:
            if result.parsed.entry_price is not None:
                updated_qc["trader_entry_price"] = result.parsed.entry_price
            if result.parsed.stop_loss is not None:
                updated_qc["trader_stop_loss"] = result.parsed.stop_loss

        return {
            "messages": [AIMessage(content=trader_plan)],
            "trader_investment_plan": trader_plan,
            "sender": name,
            "quant_context": updated_qc,
        }

    return functools.partial(trader_node, name="Trader")
