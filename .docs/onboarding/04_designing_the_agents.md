# Chapter 4 — Designing the Agents

> **Where we are:** we know the problem (ch 1), the finance (ch 2), and the LLM/agent vocabulary (ch 3). It's time to design the agents themselves.
>
> **Where we're going by the end of this chapter:** you'll know every agent in the system — its role, its inputs, its outputs, its prompt, its schema (if any), its failure modes — and you'll be able to draw the topology from memory. Chapter 5 will then wire them together.

We design them in the order they were added to the project, because that order also reflects increasing dependency: each agent only consumes outputs from the agents that came before it.

## 4.1 The full topology, at a glance

```mermaid
flowchart TD
    START([START]) --> MA[Market Analyst]
    MA -.tool calls.-> MT[tools_market]
    MT --> MA
    MA --> MCM[Msg Clear Market]
    MCM --> SA[Social Analyst]
    SA -.tool calls.-> ST[tools_social]
    ST --> SA
    SA --> MCS[Msg Clear Social]
    MCS --> NA[News Analyst]
    NA -.tool calls.-> NT[tools_news]
    NT --> NA
    NA --> MCN[Msg Clear News]
    MCN --> FA[Fundamentals Analyst]
    FA -.tool calls.-> FT[tools_fundamentals]
    FT --> FA
    FA --> MCF[Msg Clear Fundamentals]
    MCF --> BULL[Bull Researcher]
    BULL <-->|debate, max_debate_rounds| BEAR[Bear Researcher]
    BULL --> RM[Research Manager]
    BEAR --> RM
    RM --> TR[Trader]
    TR --> AG[Aggressive Analyst]
    AG <-->|debate, max_risk_discuss_rounds| CO[Conservative Analyst]
    CO <-->|...| NE[Neutral Analyst]
    AG --> PM[Portfolio Manager]
    CO --> PM
    NE --> PM
    PM --> END([END])
```

11 agents total: 4 analysts, 2 researchers, 1 research manager, 1 trader, 3 risk debators, 1 portfolio manager. Plus four `Msg Clear` housekeeping nodes and four ToolNodes.

The full graph wiring is in [setup.py](../../tradingagents/graph/setup.py); we dissect it in [chapter 5](05_orchestration_with_langgraph.md). For now, focus on the agents.

## 4.2 The agent factory pattern

Every agent in the codebase follows the same shape. Look at the simplest one ([market_analyst.py](../../tradingagents/agents/analysts/market_analyst.py)) and you'll see:

```python
def create_market_analyst(llm):
    def market_analyst_node(state):
        # ... build prompt, call llm.bind_tools(tools), invoke ...
        return {"messages": [result], "market_report": report}
    return market_analyst_node
```

A factory function takes an LLM and returns a node function. The node function takes the shared `AgentState` and returns a partial state update (LangGraph merges it into the live state).

All agent factories are re-exported from [agents/__init__.py](../../tradingagents/agents/__init__.py) so `setup.py` can import them with one wildcard.

## 4.3 The four Analysts

### Order matters (a little)

Analysts run **sequentially** by default: Market → Social → News → Fundamentals. Each writes to its own field on the state (`market_report`, `sentiment_report`, `news_report`, `fundamentals_report`). They do **not** read each other's reports — each writes independently. So you could in principle parallelise them, but sequencing is simpler to reason about and lets the rich-CLI render progress in a deterministic order. (Parallelising is in [chapter 14](14_future_plans.md) as a future improvement.)

Why this order? It's the same order a human analyst would do it: get the price picture first, then the local sentiment, then the macro context, then the fundamentals. That gives the bull/bear debate maximum context.

### Each analyst's loop

Within an analyst, the structure is:

```
Analyst → (tools? → ToolNode → Analyst) repeat → Msg Clear → next analyst
```

The conditional logic that drives this loop is in [conditional_logic.py:14](../../tradingagents/graph/conditional_logic.py#L14):

```python
def should_continue_market(self, state):
    if state["messages"][-1].tool_calls:
        return "tools_market"
    return "Msg Clear Market"
```

If the analyst's last message had `tool_calls`, run the tools and come back. Otherwise, the analyst is done — write the report and clear the message buffer.

### The "Msg Clear" node

After every analyst, a `create_msg_delete()` node ([agent_utils.py:45](../../tradingagents/agents/utils/agent_utils.py#L45)) wipes the entire message history and inserts a single `HumanMessage("Continue")`:

```python
def create_msg_delete():
    def delete_messages(state):
        messages = state["messages"]
        removal_operations = [RemoveMessage(id=m.id) for m in messages]
        placeholder = HumanMessage(content="Continue")
        return {"messages": removal_operations + [placeholder]}
    return delete_messages
```

**Why this exists** (this is *not* cosmetic):

- The next analyst doesn't need the previous analyst's tool conversation; only the report (which is on its own state field).
- Anthropic's API rejects message lists that don't start with a `user` message. After we strip everything, the placeholder ensures the next analyst's first call has a valid history shape.

⚠️ **Don't delete this as "dead code".** It looks like it does nothing, but it's the difference between "Anthropic works" and "Anthropic 400s on every run".

### Agent #1 — Market Analyst

| Field | Value |
|---|---|
| File | [analysts/market_analyst.py](../../tradingagents/agents/analysts/market_analyst.py) |
| Role | Pick up to 8 complementary technical indicators and write a trend / momentum / volatility report. |
| Model | `quick_thinking_llm` |
| Tools | `get_stock_data`, `get_indicators` |
| Reads | `state["company_of_interest"]`, `state["trade_date"]` |
| Writes | `state["market_report"]` |
| Schema | None — free-text markdown |
| Failure modes | Indicator name typos (LLM invents `boll_upper` instead of `boll_ub`); forgets to call `get_stock_data` first; picks redundant indicators (rsi + stochrsi); writes the report inside a tool call instead of as the final message |

**Full prompt:** see [lines 23–47](../../tradingagents/agents/analysts/market_analyst.py#L23). The key sections:

1. **Indicator menu** (the long enumerated list with categories: moving averages, MACD, momentum, volatility, volume). The LLM must pick names from this exact list because they are passed as parameters into `get_indicators`.
2. **"Up to 8" rule** with "avoid redundancy" guidance.
3. **Order constraint**: "call `get_stock_data` first to retrieve the CSV needed to generate indicators" — `stockstats` needs the OHLCV cached before it can compute indicators.
4. **Output requirement**: a detailed prose report ending with a Markdown table summarising key points.

**Finance reasoning (why this prompt, not another):**
- We deliberately don't tell the LLM *which* indicators to pick — different markets call for different signals (a trending stock wants moving averages; a sideways stock wants Bollinger Bands).
- We cap at 8 because more indicators = redundant signal + longer report = lower signal density.
- We enumerate the menu in the prompt rather than letting the LLM free-form name indicators because `stockstats` only knows specific names; `boll_ub` works, "upper bollinger" does not.

### Agent #2 — Social Media Analyst

| Field | Value |
|---|---|
| File | [analysts/social_media_analyst.py](../../tradingagents/agents/analysts/social_media_analyst.py) |
| Role | Read company-specific news / social sentiment over the past week, summarise. |
| Model | `quick_thinking_llm` |
| Tools | `get_news` |
| Reads | `state["company_of_interest"]`, `state["trade_date"]` |
| Writes | `state["sentiment_report"]` |
| Schema | None |
| Failure modes | LLM gets a thin news return and writes a one-line report; LLM hallucinates social posts when the news API has no data |

**Full prompt:** see [lines 16–18](../../tradingagents/agents/analysts/social_media_analyst.py#L16). The framing is "social media + company-specific news + sentiment" — the LLM is told to look at "all sources possible". In practice the only tool available is `get_news`, so the social-media framing is aspirational; the substantive output is news-driven.

**Why this is a separate agent from News Analyst:** the framing of the prompt biases the LLM differently — Social asks "what are people saying about *this* company" while News asks "what is happening in the world that affects this trade". Same tool family, different lens. Two prompts producing two reports gives the bull/bear debate more material than one.

### Agent #3 — News Analyst

| Field | Value |
|---|---|
| File | [analysts/news_analyst.py](../../tradingagents/agents/analysts/news_analyst.py) |
| Role | Macro / world / sector news summary. |
| Model | `quick_thinking_llm` |
| Tools | `get_news`, `get_global_news`, `get_insider_transactions` |
| Reads | `state["company_of_interest"]`, `state["trade_date"]` |
| Writes | `state["news_report"]` |
| Schema | None |
| Failure modes | Pulls too much news, reports become unfocused; LLM ignores macro and just rehashes company news |

**Full prompt:** see [lines 22–24](../../tradingagents/agents/analysts/news_analyst.py#L22). It explicitly distinguishes `get_news` (company-specific) from `get_global_news` (macroeconomic), nudging the LLM towards a wider lens.

### Agent #4 — Fundamentals Analyst

| Field | Value |
|---|---|
| File | [analysts/fundamentals_analyst.py](../../tradingagents/agents/analysts/fundamentals_analyst.py) |
| Role | Read the three financial statements + a comprehensive fundamentals call, summarise quality / valuation. |
| Model | `quick_thinking_llm` |
| Tools | `get_fundamentals`, `get_balance_sheet`, `get_cashflow`, `get_income_statement` |
| Reads | `state["company_of_interest"]`, `state["trade_date"]` |
| Writes | `state["fundamentals_report"]` |
| Schema | None |
| Failure modes | LLM glosses statements without computing ratios; LLM trusts stale data from yfinance during after-hours updates |

**Full prompt:** see [lines 27–30](../../tradingagents/agents/analysts/fundamentals_analyst.py#L27).

**Finance reasoning:** we deliberately do *not* hard-code which ratios to compute. A high-growth tech name needs P/S and gross margin trajectory; a utility needs P/B and dividend coverage. We let the LLM choose what's salient given the data it pulls.

## 4.4 The Researchers

After the four analysts have produced their reports, the workflow enters the **investment debate**: Bull and Bear, alternating, for `max_debate_rounds` rounds. Each researcher reads all four reports plus the full debate history.

### Agent #5 — Bull Researcher

| Field | Value |
|---|---|
| File | [researchers/bull_researcher.py](../../tradingagents/agents/researchers/bull_researcher.py) |
| Role | Argue the case **for** investing. |
| Model | `quick_thinking_llm` |
| Tools | None — argues from the analyst reports |
| Reads | All four reports + `investment_debate_state` (history + last bear response) |
| Writes | `investment_debate_state.bull_history`, `current_response`, `count` |
| Schema | None |
| Failure modes | LLM produces a balanced argument instead of a one-sided one; LLM ignores the bear's last argument and just lists facts |

**Full prompt:** [lines 15–32](../../tradingagents/agents/researchers/bull_researcher.py#L15). The prompt's structure deliberately mirrors a real research-meeting back-and-forth:

1. **"You are a Bull Analyst advocating for investing."** Persona pin.
2. **Five focus areas** — growth, competitive advantages, positive indicators, **bear counterpoints**, engagement style.
3. **"Engagement: ... debating effectively rather than just listing data"** — pulls the LLM towards a conversational, argumentative voice rather than a bullet list.
4. **All four reports** + the debate history + the most recent bear argument as context.

**Finance reasoning:** by forcing one-sided advocacy, we get a stronger statement of the bull thesis than any "balanced" prompt would produce. The Research Manager later weighs the two. This is the multi-agent debate pattern in action — specialisation produces better arguments than a generalist.

### Agent #6 — Bear Researcher

Symmetric to Bull. File: [bear_researcher.py](../../tradingagents/agents/researchers/bear_researcher.py). Same inputs, opposite stance, writes to `bear_history`.

**Why two agents instead of one with a "now do the bear case" follow-up turn?** Because two agents can be assigned different LLMs in principle, run with different temperatures, and most importantly: two agents force two clean prompts that we can tune independently. With one agent doing both turns, the Bull-then-Bear sequence subtly drifts towards centrist, which loses the value of debate.

### Looping

The debate count increments by 1 each time either researcher speaks. The conditional logic ([conditional_logic.py:46](../../tradingagents/graph/conditional_logic.py#L46)):

```python
def should_continue_debate(self, state):
    if state["investment_debate_state"]["count"] >= 2 * self.max_debate_rounds:
        return "Research Manager"
    if state["investment_debate_state"]["current_response"].startswith("Bull"):
        return "Bear Researcher"
    return "Bull Researcher"
```

Default `max_debate_rounds=1` → 2 turns total (Bull, Bear). Crank to 3 for a slower, deeper debate at 6× the cost.

## 4.5 The Research Manager

### Agent #7 — Research Manager

| Field | Value |
|---|---|
| File | [managers/research_manager.py](../../tradingagents/agents/managers/research_manager.py) |
| Role | Read the bull/bear debate, deliver an actionable investment plan. |
| Model | **`deep_thinking_llm`** |
| Tools | None |
| Reads | `investment_debate_state.history`, `company_of_interest` |
| Writes | `state["investment_plan"]`, `investment_debate_state.judge_decision` |
| Schema | **`ResearchPlan`** ([schemas.py:61](../../tradingagents/agents/schemas.py#L61)) |
| Failure modes | Defaults to "Hold" when the debate was decisive (we counter this with explicit prompt language); structured output fails on a weak provider (we fall back to free-text — see [structured.py](../../tradingagents/agents/utils/structured.py)) |

**Full prompt:** [lines 22–40](../../tradingagents/agents/managers/research_manager.py#L22). Notable elements:

- **5-tier rating scale**: `Buy / Overweight / Hold / Underweight / Sell`. Same scale used by the Portfolio Manager — see [rating.py](../../tradingagents/agents/utils/rating.py) for the canonical vocabulary.
- **Anti-Hold language**: "Commit to a clear stance whenever the debate's strongest arguments warrant one; reserve Hold for situations where the evidence on both sides is genuinely balanced." LLMs default to safe middling answers; we explicitly pull them off the fence.
- **Structured output** via `with_structured_output(ResearchPlan)`. Schema:

```python
class ResearchPlan(BaseModel):
    recommendation: PortfolioRating  # Buy / Overweight / Hold / Underweight / Sell
    rationale: str                    # which arguments led to the recommendation
    strategic_actions: str            # concrete steps for the trader
```

The schema's field descriptions double as the model's output instructions — this is why the prompt body can be relatively short.

**Why deep_thinking_llm:** synthesising a multi-round debate into a calibrated rating is genuinely hard. The Research Manager and the Portfolio Manager are the only agents we route to the expensive model — everywhere else `quick_thinking_llm` is fine.

## 4.6 The Trader

### Agent #8 — Trader

| Field | Value |
|---|---|
| File | [trader/trader.py](../../tradingagents/agents/trader/trader.py) |
| Role | Translate the investment plan into a concrete transaction proposal (Buy / Hold / Sell + entry / stop / sizing). |
| Model | `quick_thinking_llm` |
| Tools | None — works from plan + analyst reports |
| Reads | `state["investment_plan"]`, `state["company_of_interest"]` |
| Writes | `state["trader_investment_plan"]` |
| Schema | **`TraderProposal`** ([schemas.py:109](../../tradingagents/agents/schemas.py#L109)) |
| Failure modes | LLM contradicts the Research Manager's rating; LLM omits entry/stop levels for an Overweight call |

**Schema:**

```python
class TraderProposal(BaseModel):
    action: TraderAction              # Buy / Hold / Sell  (3-tier, simpler than the 5-tier rating)
    reasoning: str
    entry_price: Optional[float]
    stop_loss: Optional[float]
    position_sizing: Optional[str]
```

Three observations:

1. **3-tier scale here, not 5-tier.** The Trader's job is "should the desk execute this round" — Buy / Hold / Sell — not "what weight should the position carry". The 5-tier nuance happens upstream at the Research Manager and downstream at the Portfolio Manager.
2. **Optional levels.** A Hold doesn't need entry / stop / sizing. We don't force the model to invent them.
3. **The render helper appends `FINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL**`** ([schemas.py:159](../../tradingagents/agents/schemas.py#L159)). This is for backwards compatibility with the analyst stop-signal text — the analyst prompts include "if you see this string, stop" and external scripts grep for it. Don't touch the format unless you change the prompts too.

## 4.7 The Risk Debate (3-way)

Now the trader's plan is fed to three risk debators. They argue, round-robin, until `max_risk_discuss_rounds * 3` turns elapse.

### Agent #9 — Aggressive Analyst

| Field | Value |
|---|---|
| File | [risk_mgmt/aggressive_debator.py](../../tradingagents/agents/risk_mgmt/aggressive_debator.py) |
| Role | Champion high-reward / high-risk. Push back on conservative caution. |
| Model | `quick_thinking_llm` |
| Tools | None |
| Reads | trader plan + four analyst reports + risk debate state |
| Writes | `risk_debate_state.aggressive_history`, etc. |
| Schema | None |
| Failure modes | Drifts into reckless takes; ignores the trader's actual proposal |

**Full prompt:** [lines 19–31](../../tradingagents/agents/risk_mgmt/aggressive_debator.py#L19).

### Agent #10 — Conservative Analyst

Symmetric to Aggressive. File: [conservative_debator.py](../../tradingagents/agents/risk_mgmt/conservative_debator.py). Persona: "protect assets, minimize volatility, ensure steady reliable growth."

### Agent #11 — Neutral Analyst

The tiebreaker. File: [neutral_debator.py](../../tradingagents/agents/risk_mgmt/neutral_debator.py). Persona: "balanced perspective, weighing both."

### Why three debators, not two?

Two debators (aggressive vs conservative) tend to ping-pong — each entrenches their position. A third *neutral* analyst forces both extremes to address the moderate position too, which improves calibration. This is empirically supported by the multi-agent debate literature (e.g., Du et al. 2023).

### Looping

```python
def should_continue_risk_analysis(self, state):
    if state["risk_debate_state"]["count"] >= 3 * self.max_risk_discuss_rounds:
        return "Portfolio Manager"
    if state["risk_debate_state"]["latest_speaker"].startswith("Aggressive"):
        return "Conservative Analyst"
    if state["risk_debate_state"]["latest_speaker"].startswith("Conservative"):
        return "Neutral Analyst"
    return "Aggressive Analyst"
```

`max_risk_discuss_rounds=1` → 3 turns total (one each). 2 → 6 turns. Etc.

## 4.8 The Portfolio Manager

### Agent #12 (the synthesiser) — Portfolio Manager

| Field | Value |
|---|---|
| File | [managers/portfolio_manager.py](../../tradingagents/agents/managers/portfolio_manager.py) |
| Role | Synthesise risk debate + investment plan + trader proposal + **memory of past decisions** into the final rating. |
| Model | **`deep_thinking_llm`** |
| Tools | None |
| Reads | `risk_debate_state`, `investment_plan`, `trader_investment_plan`, **`past_context`** |
| Writes | `state["final_trade_decision"]`, `risk_debate_state.judge_decision` |
| Schema | **`PortfolioDecision`** ([schemas.py:171](../../tradingagents/agents/schemas.py#L171)) |
| Failure modes | Underweights past lessons; overweights past lessons; defaults to Hold despite a strong debate |

**Schema:**

```python
class PortfolioDecision(BaseModel):
    rating: PortfolioRating              # Buy / Overweight / Hold / Underweight / Sell
    executive_summary: str
    investment_thesis: str
    price_target: Optional[float]
    time_horizon: Optional[str]
```

**Full prompt:** [lines 42–64](../../tradingagents/agents/managers/portfolio_manager.py#L42). Notable:

- **Memory injection**: if `past_context` is non-empty (i.e., this isn't the first run for this ticker), the prompt includes "Lessons from prior decisions and outcomes". This is the **only** place the memory log feeds back into the live agent loop. See [chapter 7](07_rag_and_memory.md) for how `past_context` is built.
- **Same 5-tier rating** as the Research Manager, with the same anti-Hold framing.
- **`get_language_instruction()`** is appended only here (and in analysts) so the **final, user-facing** decision can be rendered in non-English when configured. Internal debate stays in English. See [agent_utils.py:23](../../tradingagents/agents/utils/agent_utils.py#L23).

## 4.9 The convention you'll repeat in every new agent

If you add a 12th agent tomorrow, follow this template:

```python
def create_my_new_agent(llm):
    def my_new_agent_node(state):
        instrument_context = build_instrument_context(state["company_of_interest"])  # ticker rule
        prompt = f"""...{instrument_context}...{state[...some upstream output...]}..."""
        response = llm.invoke(prompt)
        return {"some_state_field": response.content}
    return my_new_agent_node
```

Then:
1. Re-export from [agents/__init__.py](../../tradingagents/agents/__init__.py).
2. Add a field to [agent_states.py](../../tradingagents/agents/utils/agent_states.py) (the typed state).
3. Add a node + edges to [graph/setup.py](../../tradingagents/graph/setup.py).
4. If the agent uses tools: add a ToolNode in [trading_graph.py:155](../../tradingagents/graph/trading_graph.py#L155).
5. If the agent emits a structured artefact: add a Pydantic schema to [schemas.py](../../tradingagents/agents/schemas.py) and use `bind_structured` / `invoke_structured_or_freetext`.
6. Add a test in [tests/](../../tests/) using the `mock_llm_client` fixture.

## 4.10 Failure-mode recap

| Agent | Most common real-world failure |
|---|---|
| Market Analyst | Indicator name typo, hangs the run mid-tool call |
| Social Media Analyst | Thin news return → one-line report |
| News Analyst | Pulls too much news → unfocused report |
| Fundamentals Analyst | Skips ratio computation, just paraphrases statements |
| Bull / Bear Researcher | Drifts to centrist; ignores opponent's last argument |
| Research Manager | Defaults to Hold despite decisive debate; structured-output failure on weak provider |
| Trader | Contradicts Research Manager's rating; missing entry/stop |
| Aggressive / Conservative / Neutral | Reckless / overcautious / wishy-washy respectively |
| Portfolio Manager | Over- or under-weights past lessons; structured-output failure |

We mitigate each in two ways:

1. **Prompt-level**: explicit anti-Hold language for managers; persona-pinning for debators; "use this exact ticker" for analysts.
2. **Code-level**: structured-output fallback to free-text (`structured.py`); deterministic rating extraction (`parse_rating`); checkpointing so a failed mid-run can resume.

## 4.11 What's next

You now have the agents. The next problem is **wiring them up**: the shared state, the graph edges, the conditional routing, the tool nodes, the checkpointer.

Turn to [05_orchestration_with_langgraph.md](05_orchestration_with_langgraph.md). It's where everything in this chapter clicks into a runnable pipeline.

## Learn more

- **Re-read the prompts side-by-side** in [agents/](../../tradingagents/agents/). You'll absorb the patterns faster than from any external resource.
- **Multi-Agent Debate Improves Reasoning** (Du et al., 2023) — the empirical case for the bull/bear and 3-way risk debate.
- **Constitutional AI** (Bai et al., 2022) — for the persona-pinning techniques in our debator prompts.
- **Anthropic's "Effective Prompts for Agentic Systems"** — practical advice on prompt structure that we (loosely) follow here.
- **The TradingAgents paper** (Xiao et al., 2024) — the original agent design, useful for cross-checking what we kept and what we changed.
