# TradingAgents — Agents Layer Index

Detailed class/function inventory for `tradingagents/agents/`.

---

## `tradingagents/agents/__init__.py`

Re-exports all agent factory functions and state types via `__all__`: `AgentState`, `InvestDebateState`, `RiskDebateState`, `create_msg_delete`, and all `create_*` factories.

---

## `tradingagents/agents/schemas.py`

Pydantic schemas and markdown renderers for structured agent outputs.

**Classes:**
- `PortfolioRating` — 5-tier string Enum: `Buy / Overweight / Hold / Underweight / Sell` (shared by Research Manager and Portfolio Manager)
- `TraderAction` — 3-tier string Enum: `Buy / Hold / Sell`
- `ResearchPlan` — Research Manager output: `recommendation`, `rationale`, `strategic_actions`
- `TraderProposal` — Trader output: `action`, `reasoning`, optional `entry_price`, `stop_loss`, `position_sizing`
- `PortfolioDecision` — Portfolio Manager output: `rating`, `executive_summary`, `investment_thesis`, optional `price_target`, `time_horizon`

**Functions:**
- `render_research_plan(plan)` — renders `ResearchPlan` to markdown
- `render_trader_proposal(proposal)` — renders `TraderProposal`; preserves the `FINAL TRANSACTION PROPOSAL: **...**` line that downstream parsers consume
- `render_pm_decision(decision)` — renders `PortfolioDecision` with canonical `**Rating**`, `**Executive Summary**`, `**Investment Thesis**` headers used by the memory log and CLI

---

## Analysts (`tradingagents/agents/analysts/`)

All analyst factories follow the same pattern: bind tools to LLM → run against `state["messages"]` → write a `*_report` field when no tool calls remain. No structured output; free-text reports.

| File | Factory | Tools bound | Output field |
|---|---|---|---|
| `market_analyst.py` | `create_market_analyst(llm)` | `get_stock_data`, `get_indicators` | `market_report` |
| `news_analyst.py` | `create_news_analyst(llm)` | `get_news`, `get_global_news` | `news_report` |
| `social_media_analyst.py` | `create_social_media_analyst(llm)` | `get_news` | `sentiment_report` |
| `fundamentals_analyst.py` | `create_fundamentals_analyst(llm)` | `get_fundamentals`, `get_balance_sheet`, `get_cashflow`, `get_income_statement` | `fundamentals_report` |

**Market analyst note:** instructs LLM to pick up to 8 complementary indicators from: `close_50_sma`, `close_200_sma`, `close_10_ema`, `macd`, `macds`, `macdh`, `rsi`, `boll`, `boll_ub`, `boll_lb`, `atr`, `vwma`.

---

## Researchers (`tradingagents/agents/researchers/`)

Both researchers run the bull/bear investment debate. They read all four analyst reports plus debate history and append arguments to `investment_debate_state`.

| File | Factory | Output fields |
|---|---|---|
| `bull_researcher.py` | `create_bull_researcher(llm)` | `investment_debate_state.history`, `bull_history`, `current_response` |
| `bear_researcher.py` | `create_bear_researcher(llm)` | `investment_debate_state.history`, `bear_history` |

---

## Managers (`tradingagents/agents/managers/`)

### `research_manager.py` — `create_research_manager(llm)`
Uses `bind_structured(llm, ResearchPlan)` → `invoke_structured_or_freetext`. Writes rendered plan to `investment_debate_state.judge_decision` and `investment_plan`.

### `portfolio_manager.py` — `create_portfolio_manager(llm)`
Uses `bind_structured(llm, PortfolioDecision)`. Injects optional `past_context` from memory log. Writes rendered decision to `final_trade_decision` and `risk_debate_state.judge_decision`.

---

## Risk Debaters (`tradingagents/agents/risk_mgmt/`)

Three debaters rotate (Aggressive → Conservative → Neutral) for `max_risk_discuss_rounds` cycles before the Portfolio Manager judges.

| File | Factory | Output fields |
|---|---|---|
| `aggressive_debator.py` | `create_aggressive_debator(llm)` | `risk_debate_state.aggressive_history`, `latest_speaker = "Aggressive"` |
| `conservative_debator.py` | `create_conservative_debator(llm)` | `risk_debate_state.conservative_history`, `current_conservative_response` |
| `neutral_debator.py` | `create_neutral_debator(llm)` | `risk_debate_state.neutral_history`, `current_neutral_response` |

---

## Trader (`tradingagents/agents/trader/trader.py`)

**`create_trader(llm)`** — uses `bind_structured(llm, TraderProposal)`. Reads `investment_plan` from state, builds system+user message pair with instrument context, returns updates for `messages`, `trader_investment_plan`, `sender`. Returned via `functools.partial(name="Trader")`.

---

## Shared Utilities (`tradingagents/agents/utils/`)

### `agent_states.py` — State TypedDicts

- `InvestDebateState` — bull/bear debate: per-side history, judge decision, round count
- `RiskDebateState` — risk debate: per-analyst history, `latest_speaker`, current responses, round count
- `AgentState` — top-level graph state (extends `MessagesState`): ticker, trade date, all four analyst reports, both debate states, `investment_plan`, `trader_investment_plan`, `final_trade_decision`, `past_context`

### `agent_utils.py` — Shared helpers + tool re-exports

- `get_language_instruction()` — returns "Write your entire response in X" suffix when `output_language` config is non-English
- `build_instrument_context(ticker)` — sentence instructing agents to preserve exchange-suffixed tickers in tool calls
- `create_msg_delete()` — LangGraph node that clears messages and inserts `HumanMessage("Continue")` for Anthropic compatibility

Re-exports all tool wrappers from a single location: `get_stock_data`, `get_indicators`, `get_fundamentals`, `get_balance_sheet`, `get_cashflow`, `get_income_statement`, `get_news`, `get_insider_transactions`, `get_global_news`.

### `structured.py` — Structured output helpers

- `bind_structured(llm, schema, agent_name)` — returns `llm.with_structured_output(schema)` or `None` on `NotImplementedError`
- `invoke_structured_or_freetext(structured_llm, plain_llm, prompt, render, agent_name)` — runs structured call, falls back to `plain_llm.invoke(prompt).content` on any exception

**Always use these helpers** — never call `with_structured_output` directly in agent factories.

### `memory.py` — `TradingMemoryLog`

Append-only markdown decision log with atomic writes (`os.replace`). Separator: `<!-- ENTRY_END -->`.

Key methods:
- `store_decision(ticker, trade_date, final_trade_decision)` — appends pending entry; idempotent
- `get_past_context(ticker, n_same, n_cross)` — returns same-ticker history + cross-ticker reflections for PM prompt injection
- `update_with_outcome(ticker, trade_date, raw_return, alpha_return, holding_days, reflection)` — atomically replaces pending tag, appends `REFLECTION:` section
- `batch_update_with_outcomes(updates)` — atomic multi-update in one file read+write
- `load_entries()` / `get_pending_entries()` — parsing helpers

### `rating.py`

- `parse_rating(text, default="Hold")` — two-pass extractor: looks for `Rating: X` label first, then any 5-tier word
- `RATINGS_5_TIER` — `("Buy", "Overweight", "Hold", "Underweight", "Sell")`

### Tool wrappers

| File | Tools |
|---|---|
| `core_stock_tools.py` | `get_stock_data(symbol, start_date, end_date)` |
| `technical_indicators_tools.py` | `get_indicators(symbol, indicator, curr_date, look_back_days=30)` — splits comma-separated indicators |
| `fundamental_data_tools.py` | `get_fundamentals`, `get_balance_sheet`, `get_cashflow`, `get_income_statement` |
| `news_data_tools.py` | `get_news`, `get_global_news`, `get_insider_transactions` |

All are `@tool`-decorated and delegate to `route_to_vendor(...)` in `dataflows/interface.py`.
