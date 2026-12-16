# Chapter 5 — Orchestration with LangGraph

> **Where we are:** the agents exist (chapter 4). Each is a function `state → partial-state-update`. None of them know about each other.
>
> **Where we're going by the end of this chapter:** the agents are wired into a single graph, with conditional routing, looping debates, parallel-ish progress, optional checkpointing, and streaming. You'll know exactly what `propagate(ticker, date)` does, end to end.

## 5.1 The shape of one run

The user's interaction is

```python
ta = TradingAgentsGraph(config=config)
state, signal = ta.propagate("NVDA", "2026-05-08")
```

What that triggers, in order ([trading_graph.py:265](../../tradingagents/graph/trading_graph.py#L265)):

```mermaid
sequenceDiagram
    participant U as User
    participant TG as TradingAgentsGraph
    participant ML as TradingMemoryLog
    participant CP as Checkpointer
    participant LG as LangGraph
    participant FS as Filesystem

    U->>TG: propagate("NVDA", "2026-05-08")
    TG->>ML: _resolve_pending_entries("NVDA")
    ML-->>TG: (memory log updated with realised returns)
    opt checkpoint_enabled
      TG->>CP: get_checkpointer / setup SqliteSaver
    end
    TG->>ML: get_past_context("NVDA")
    ML-->>TG: past_context (string)
    TG->>LG: graph.invoke(initial_state)
    loop for each node
      LG->>LG: run node, merge state
    end
    LG-->>TG: final_state
    TG->>FS: write full_states_log_<date>.json
    TG->>ML: store_decision (pending entry)
    opt checkpoint_enabled
      TG->>CP: clear_checkpoint
    end
    TG-->>U: (state, "Buy/Hold/Sell")
```

The `propagate` method is short. The substantive work happens inside `graph.invoke(...)`.

## 5.2 The shared state

Everything that flows between agents lives on a typed object: `AgentState` ([agent_states.py:46](../../tradingagents/agents/utils/agent_states.py#L46)).

```python
class AgentState(MessagesState):
    company_of_interest: str
    trade_date: str
    sender: str

    market_report: str
    sentiment_report: str
    news_report: str
    fundamentals_report: str

    investment_debate_state: InvestDebateState
    investment_plan: str

    trader_investment_plan: str

    risk_debate_state: RiskDebateState
    final_trade_decision: str

    past_context: str
```

`MessagesState` is the LangGraph-provided base that adds `messages: list[BaseMessage]` and a built-in **reducer** that appends new messages instead of replacing. Without the reducer, two agents writing to `messages` would clobber each other.

`InvestDebateState` and `RiskDebateState` are nested TypedDicts holding the rolling debate transcripts, the per-side histories, the latest response, the round counter, and the judge's eventual decision. Each debator updates its slice; the manager later writes `judge_decision`.

**Initial state** is built by `Propagator.create_initial_state` ([propagation.py:18](../../tradingagents/graph/propagation.py#L18)): all reports empty, both debate states zeroed, `past_context` injected from the memory log, one initial human message holding the ticker.

## 5.3 The graph, in code

The graph is constructed once at `TradingAgentsGraph.__init__` and (unless checkpointing is enabled) compiled once.

```python
self.workflow = self.graph_setup.setup_graph(selected_analysts)
self.graph = self.workflow.compile()
```

`setup_graph` ([graph/setup.py:29](../../tradingagents/graph/setup.py#L29)) does five things:

1. **Create analyst nodes**, one per selected analyst (you can pass `selected_analysts=["market", "news"]` to skip social and fundamentals).
2. **Create the rest of the nodes** (researchers, manager, trader, risk, PM) — these are fixed.
3. **Add nodes to the workflow**.
4. **Add edges**:
   - Linear chain through the analysts.
   - Each analyst has a conditional edge: `tools_<analyst>` if there are tool calls, otherwise `Msg Clear <analyst>`.
   - Bull and Bear loop with conditional edge → Research Manager when count is high enough.
   - Research Manager → Trader → Aggressive Analyst.
   - Aggressive ↔ Conservative ↔ Neutral round-robin → Portfolio Manager when count is high enough.
   - Portfolio Manager → END.
5. Return the workflow.

The conditional logic functions live in [conditional_logic.py](../../tradingagents/graph/conditional_logic.py) and are dispatched dynamically: `getattr(self.conditional_logic, f"should_continue_{analyst_type}")`.

## 5.4 Why this graph shape and not another

Three real questions you'll ask the first time you read `setup.py`:

### Q1. Why are the analysts sequential and not parallel?

They could be. They write to disjoint state fields (`market_report`, `sentiment_report`, `news_report`, `fundamentals_report`). LangGraph supports parallel "fan-out" via multiple edges from one node.

We picked sequential because:

- The CLI streams progress to a Rich-rendered live panel. Sequential ordering gives a deterministic "Market done → Social started" flow that's easier to read.
- Parallel runs make API rate limits more likely to bite all at once.
- The total wall time is dominated by the manager and risk debate (which use the deep model), not by analyst sequencing.

If we ever rebuild the CLI for true parallelism, this is the easiest change in the codebase. See [chapter 14](14_future_plans.md).

### Q2. Why does the debate use a *count* counter and string-prefix checks?

The conditional logic looks like this:

```python
if state["investment_debate_state"]["count"] >= 2 * self.max_debate_rounds:
    return "Research Manager"
if state["investment_debate_state"]["current_response"].startswith("Bull"):
    return "Bear Researcher"
return "Bull Researcher"
```

It checks who spoke last by looking at the prefix of `current_response`, which is built as `f"Bull Analyst: {response.content}"` in the bull node. This is a tiny convention coupling between the debator nodes and the conditional logic — change the prefix in one place and you'd silently loop the wrong way. Worth knowing.

### Q3. Why does the risk debate alternate Aggressive → Conservative → Neutral and not pair-wise?

Because three debators round-robin gives every persona a shot at countering the previous turn. Pair-wise (e.g., Aggressive vs Conservative only, with Neutral commenting at the end) was the v0 design — the round-robin produced more balanced final decisions in practice.

## 5.5 Tool nodes

Each analyst has its own pre-built `ToolNode` (LangGraph's wrapper that takes a list of `@tool`-decorated functions and dispatches the LLM's `tool_calls`). They live in `TradingAgentsGraph._create_tool_nodes` ([trading_graph.py:155](../../tradingagents/graph/trading_graph.py#L155)):

```python
return {
    "market":       ToolNode([get_stock_data, get_indicators]),
    "social":       ToolNode([get_news]),
    "news":         ToolNode([get_news, get_global_news, get_insider_transactions]),
    "fundamentals": ToolNode([get_fundamentals, get_balance_sheet,
                              get_cashflow, get_income_statement]),
}
```

This is also our **permission matrix in code** — see [chapter 6](06_data_and_tools.md) for the table form.

When the Market Analyst's LLM emits `tool_call(get_stock_data, {symbol: "NVDA", ...})`, LangGraph routes through the conditional edge to `tools_market`, which invokes the tool, packages the result back as a `ToolMessage`, and the next edge sends control back to "Market Analyst". The analyst sees the tool result and either calls another tool or writes the final report.

## 5.6 The Msg Clear node, again

After every analyst finishes (no more tool calls), the analyst → `Msg Clear <X>` edge fires. The clear node ([agent_utils.py:45](../../tradingagents/agents/utils/agent_utils.py#L45)):

```python
def delete_messages(state):
    messages = state["messages"]
    removal_operations = [RemoveMessage(id=m.id) for m in messages]
    placeholder = HumanMessage(content="Continue")
    return {"messages": removal_operations + [placeholder]}
```

`RemoveMessage(id=...)` is a LangGraph protocol message — the reducer interprets it as "delete the message with this ID from the running list". Net effect: the message buffer goes from `[system, human, ai_with_tool_call, tool_result, ai_with_report, ...]` to `[human("Continue")]` before the next analyst runs.

Three reasons this exists:

1. **Anthropic compatibility** — the API requires non-empty user-leading message history.
2. **Token economy** — without clearing, the next analyst would see all four prior analysts' tool conversations.
3. **Clean state** — each analyst is logically independent; the messages list shouldn't accumulate across them.

Repeating from chapter 4: **don't delete this node as "dead code"**.

## 5.7 Quick LLM vs. deep LLM

```python
deep_client  = create_llm_client(provider, deep_think_llm,  ..., **llm_kwargs)
quick_client = create_llm_client(provider, quick_think_llm, ..., **llm_kwargs)

self.deep_thinking_llm  = deep_client.get_llm()
self.quick_thinking_llm = quick_client.get_llm()
```

| Agent | LLM |
|---|---|
| All four analysts | quick |
| Bull / Bear | quick |
| **Research Manager** | **deep** |
| Trader | quick |
| Aggressive / Conservative / Neutral | quick |
| **Portfolio Manager** | **deep** |

The synthesisers get the expensive model; the producers get the cheap one. This is **the** cost lever in the codebase — switching just `deep_think_llm` to a smaller model is the first thing to try if cost is too high.

The `_get_provider_kwargs` method ([trading_graph.py:133](../../tradingagents/graph/trading_graph.py#L133)) gates provider-specific reasoning controls:
- Google: `thinking_level` (high / minimal / etc.)
- OpenAI: `reasoning_effort` (medium / high / low)
- Anthropic: `effort` (high / medium / low)

These are off by default. Turn them on if you want the deep model to think harder, at higher cost.

## 5.8 Streaming vs. invoking

`propagate` calls one of two LangGraph entry points depending on `debug`:

```python
if self.debug:
    trace = []
    for chunk in self.graph.stream(init_agent_state, **args):
        if chunk["messages"]:
            chunk["messages"][-1].pretty_print()
            trace.append(chunk)
    final_state = trace[-1]
else:
    final_state = self.graph.invoke(init_agent_state, **args)
```

- **`graph.stream(...)`** yields one chunk per node execution. The CLI uses this (via callbacks) to render a live progress panel as the run advances.
- **`graph.invoke(...)`** runs the whole graph and returns the final state.

Same final result; different progress visibility. The `args` come from `Propagator.get_graph_args()`:

```python
return {
    "stream_mode": "values",   # yield the full state each step (vs. "updates" or "messages")
    "config": {"recursion_limit": 100},
}
```

The recursion limit is LangGraph's safety net — if your conditional edges accidentally loop forever, it fails after 100 steps. We set it generously.

## 5.9 Checkpointing (opt-in resume)

When `config["checkpoint_enabled"] = True`, the workflow is **recompiled** with a `SqliteSaver`:

```python
saver = self._checkpointer_ctx.__enter__()
self.graph = self.workflow.compile(checkpointer=saver)
```

A SQLite database per ticker is created at `~/.tradingagents/cache/checkpoints/<TICKER>.db` ([checkpointer.py:19](../../tradingagents/graph/checkpointer.py#L19)). After every node, the full state is serialised into the DB.

The **thread ID** is `sha256(f"{ticker.upper()}:{date}").hexdigest()[:16]`, so:

- Same ticker, same date → same thread → resume from last node.
- Same ticker, different date → different thread → fresh start.
- Different tickers → different DB files (no contention if you parallelise across tickers).

On a successful run, `clear_checkpoint(...)` deletes the rows for the current thread so a future re-run on the same date doesn't accidentally pick up stale state.

**When to turn it on:** you're hitting expensive deep-LLM calls and the run is occasionally crashing on a network blip mid-debate. With checkpointing, the next run resumes from the failed node instead of replaying every analyst from scratch.

**When to leave it off:** ordinary local development. The crash recovery cost is rarely worth the SQLite I/O on every node.

## 5.10 What the final state looks like

After `graph.invoke(...)` returns, the final state has every field populated. `_log_state` ([trading_graph.py:350](../../tradingagents/graph/trading_graph.py#L350)) writes a JSON dump:

```
~/.tradingagents/logs/<TICKER>/TradingAgentsStrategy_logs/full_states_log_<DATE>.json
```

Schema:

```json
{
  "company_of_interest": "NVDA",
  "trade_date": "2026-05-08",
  "market_report": "...",
  "sentiment_report": "...",
  "news_report": "...",
  "fundamentals_report": "...",
  "investment_debate_state": {
    "bull_history": "...",
    "bear_history": "...",
    "history": "...",
    "current_response": "...",
    "judge_decision": "..."
  },
  "trader_investment_decision": "...",
  "risk_debate_state": {
    "aggressive_history": "...",
    "conservative_history": "...",
    "neutral_history": "...",
    "history": "...",
    "judge_decision": "..."
  },
  "investment_plan": "...",
  "final_trade_decision": "..."
}
```

This is the **reasoning trace** mentioned in chapter 1's success criteria. Anyone debugging a wrong decision starts here.

The ticker is sanitised through `safe_ticker_component` ([dataflows/utils.py:16](../../tradingagents/dataflows/utils.py#L16)) before being joined into the path — preventing a maliciously named ticker from escaping the results directory. (Same security control is applied in `_db_path` for the checkpoint DB.)

## 5.11 The pending decision is logged

After saving the JSON, `propagate` calls `memory_log.store_decision(...)` ([memory.py:31](../../tradingagents/agents/utils/memory.py#L31)). That writes a "pending" entry to the markdown decision log. The next time we run for the same ticker, `_resolve_pending_entries` ([trading_graph.py:229](../../tradingagents/graph/trading_graph.py#L229)) fetches the realised return and rewrites the entry as resolved, with a reflection from the Reflector. Full mechanics are covered in [chapter 7](07_rag_and_memory.md).

## 5.12 Signal extraction (the return value)

`propagate` returns `(state, processed_signal)`. The signal is a single string from `process_signal(final_state["final_trade_decision"])` ([signal_processing.py:29](../../tradingagents/graph/signal_processing.py#L29)) which is a deterministic regex-based parse of the rendered Portfolio Manager markdown ([rating.py](../../tradingagents/agents/utils/rating.py)).

Because the PM uses structured output that always renders `**Rating**: X`, no extra LLM call is needed. The `SignalProcessor` class still exists for backwards compatibility with callers that expect that interface.

## 5.13 The whole run, in pseudocode

```python
def propagate(ticker, date):
    resolve_pending_entries(ticker)              # update memory log with realised returns
    if checkpoint_enabled:
        attach_checkpointer(ticker)
    past_context = memory_log.get_past_context(ticker)
    initial_state = create_initial_state(ticker, date, past_context)

    # The whole graph:
    # Market Analyst (loop with tools) -> Msg Clear
    # Social Analyst (loop with tools) -> Msg Clear
    # News Analyst (loop with tools) -> Msg Clear
    # Fundamentals Analyst (loop with tools) -> Msg Clear
    # Bull <-> Bear (max_debate_rounds * 2 turns)
    # Research Manager (structured output)
    # Trader (structured output)
    # Aggressive -> Conservative -> Neutral round-robin (max_risk_discuss_rounds * 3 turns)
    # Portfolio Manager (structured output, reads past_context)
    final_state = graph.invoke(initial_state)

    log_state_json(date, final_state)            # full reasoning trace
    memory_log.store_decision(ticker, date, final_state["final_trade_decision"])
    if checkpoint_enabled:
        clear_checkpoint(ticker, date)
    return final_state, process_signal(final_state["final_trade_decision"])
```

That's everything. Read chapter 4 + chapter 5 together and you understand the entire orchestration layer.

## 5.14 What's next

Several agents call tools. Those tools wrap data vendors (yfinance, Alpha Vantage). The next chapter catalogues every tool, every parameter, every vendor, every rate limit, and the permission matrix.

Turn to [06_data_and_tools.md](06_data_and_tools.md).

## Learn more

- **LangGraph "Quickstart" + "How-to: Add custom state"** ([langchain-ai.github.io/langgraph](https://langchain-ai.github.io/langgraph)) — the official docs are short, read them.
- **LangGraph checkpointers** — covers SqliteSaver, MemorySaver, and Postgres-backed savers.
- **State reducers** in LangGraph — required reading if you ever want to add a new state field that should append (like `messages`) instead of overwrite.
- **The "stream_mode"** docs — `"values"` vs `"updates"` vs `"messages"` matters when you wire up a UI.
