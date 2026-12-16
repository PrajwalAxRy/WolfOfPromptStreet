# Chapter 14 — Future Plans

> **Where we are:** the end of the guide. You understand the system, can navigate it, can extend it, and can deploy it.
>
> **Where we're going by the end of this chapter:** a deliberately curated set of improvements — three on the technical side, three on the financial side — each with rationale, sketch, files affected, effort estimate, and risks. Pick one as your second PR.

This chapter is a roadmap, not a backlog. Items here have been considered, framed, and judged worth doing — but deliberately deferred to keep the v0 system focused.

If you ship one of these, update this chapter to mark it done and explain what surprised you.

## 14.1 Technical Improvement #1 — Parallel analysts

**Status:** straightforward.

**Today.** The four analysts run sequentially: Market → Social → News → Fundamentals. Each waits for the previous one to finish.

**Goal.** Run them concurrently. They write to disjoint state fields (`market_report`, `sentiment_report`, `news_report`, `fundamentals_report`) so there's no contention.

**Why we picked sequential v0.** Two reasons (chapter 5 §5.4):
- The CLI's Rich-rendered live panel is easier to read with a deterministic ordering.
- Parallel runs trigger provider rate limits all at once.

Both reasons are tractable. The Rich panel can render concurrent agents in separate columns; rate limits can be smoothed with a small concurrency cap.

**Sketch.**

```python
# In setup.py, instead of:
workflow.add_edge("Market Analyst", "Msg Clear market")
workflow.add_edge("Msg Clear market", "Social Analyst")
# ...

# Use a fan-out from START with a join node before Bull/Bear:
for analyst in selected_analysts:
    workflow.add_edge(START, f"{analyst.title()} Analyst")
    # tools loop and msg-clear unchanged
    workflow.add_edge(f"Msg Clear {analyst}", "AnalystJoin")

workflow.add_node("AnalystJoin", lambda state: state)   # noop barrier
workflow.add_edge("AnalystJoin", "Bull Researcher")
```

LangGraph runs nodes whose dependencies are satisfied in parallel automatically.

**Files.**
- [tradingagents/graph/setup.py](../../tradingagents/graph/setup.py) — restructure the analyst edges.
- [tradingagents/graph/conditional_logic.py](../../tradingagents/graph/conditional_logic.py) — analyst conditions unchanged.
- [cli/stats_handler.py](../../cli/stats_handler.py) — render concurrent agents (the bigger UX work).

**Effort.** Half a day for the graph change, two days for the CLI rendering.

**Risks.**
- **Rate limit.** Solve with a per-provider semaphore in the LLM client.
- **Cost.** Parallel runs concentrate spend in a window — the budget *per ticker* is identical, but bursty.
- **CLI complexity.** Rich's layout system handles this, but it's a UX redesign, not a tweak.

**When to do it.** When wall-clock time per `propagate(...)` matters more than UX clarity — e.g. once you're running 100+ tickers/day in batch.

## 14.2 Technical Improvement #2 — Embedding-based memory retrieval

**Status:** sketched in chapter 7 §7.10.

**Today.** Past-context retrieval is "most recent N same-ticker + N cross-ticker". Chronological. No semantic matching.

**Goal.** Retrieve the *most relevant* past lessons by semantic similarity to the current run's analyst output.

**Why we picked tier 0 v0.** The corpus is small (one markdown file, ~50 entries per active ticker), and the access pattern (filter by ticker, sort by date) is trivially served by deterministic slicing. Embeddings would add infrastructure (vector store, embedding model, drift management) for marginal gain.

**Sketch.**

```python
# At memory log write time:
def store_decision(self, ticker, trade_date, final_trade_decision):
    super().store_decision(ticker, trade_date, final_trade_decision)
    embedding = embed(final_trade_decision)
    self.vector_store.add(
        id=f"{ticker}:{trade_date}",
        embedding=embedding,
        metadata={"ticker": ticker, "date": trade_date},
    )

# At read time:
def get_past_context(self, ticker, current_run_summary):
    query_emb = embed(current_run_summary)
    same_ticker_hits = self.vector_store.query(
        embedding=query_emb,
        filter={"ticker": ticker},
        k=5,
    )
    cross_ticker_hits = self.vector_store.query(
        embedding=query_emb,
        filter={"ticker": {"$ne": ticker}},
        k=3,
    )
    # Format as before, with similarity score in the tag
```

**Files.**
- New `tradingagents/memory/embedding_store.py` — wrap Chroma/pgvector/FAISS.
- [tradingagents/agents/utils/memory.py](../../tradingagents/agents/utils/memory.py) — extend `store_decision` and `get_past_context`.
- [tradingagents/graph/trading_graph.py](../../tradingagents/graph/trading_graph.py) — pass the analyst summary into `get_past_context`.

**Effort.** Three to five days, dominated by picking a vector store and validating embedding model.

**Risks.**
- **Cost.** One embedding call per run + per write. Usually < $0.001/run with `text-embedding-3-small`.
- **Drift.** When you change embedding models, all stored vectors are stale and must be re-computed. Build a `re-embed` migration script from day one.
- **Determinism.** Deterministic slicing was easy to reason about. Semantic retrieval is "approximately right" — write tests that assert specific high-priority entries are retrieved.

**When to do it.** When the memory log per ticker grows past ~50 resolved entries and "most recent 5" is leaving relevant context behind.

## 14.3 Technical Improvement #3 — Structured observability and trace export

**Status:** loosely scoped.

**Today.** Logs go to stderr. The state JSON is the only structured artefact. There's no per-node timing, no token-budget tracking, no easy way to ask "which agent took the longest yesterday across all runs?"

**Goal.** Emit per-node spans (timing, tokens, model used, fallback fired y/n) to OpenTelemetry. Enable LangSmith integration as an opt-in.

**Sketch.**

```python
# Wrap graph.stream() in trading_graph.py:
import time, opentelemetry.trace as otel

tracer = otel.get_tracer(__name__)

def propagate(self, ticker, date):
    with tracer.start_as_current_span("propagate", attributes={"ticker": ticker, "date": date}):
        for chunk in self.graph.stream(initial_state, **args):
            with tracer.start_as_current_span(chunk["name"]) as span:
                span.set_attribute("input_tokens", chunk.get("input_tokens", 0))
                span.set_attribute("output_tokens", chunk.get("output_tokens", 0))
                # ...
```

LangSmith is an environment-variable opt-in (`LANGSMITH_API_KEY`); LangChain emits all the right traces automatically when it's set.

**Files.**
- [tradingagents/graph/trading_graph.py](../../tradingagents/graph/trading_graph.py) — wrap the stream loop.
- New `tradingagents/observability.py` — span helpers, optional OTel exporter setup.
- [pyproject.toml](../../pyproject.toml) — add `opentelemetry-api` as an optional dependency.

**Effort.** Two days for OTel; LangSmith opt-in is one line.

**Risks.**
- **Dependency creep.** OTel pulls in protobuf and grpcio; keep it optional.
- **PII / cost.** Trace payloads can include prompts and responses. Confirm your trace destination is private before exporting analyst outputs.

**When to do it.** When you have multiple users, multiple machines, or multiple runs/day and you can't answer "what changed?" by reading logs.

## 14.4 Financial Improvement #1 — Position sizing as an explicit output

**Status:** the most-requested addition.

**Today.** The Portfolio Manager outputs a 5-tier rating (Buy / Overweight / Hold / Underweight / Sell). The Trader outputs a 3-tier action (BUY / HOLD / SELL). Neither outputs a *size* — what fraction of the portfolio to allocate.

**Goal.** Add `target_weight: float ∈ [0, 1]` to the `PortfolioDecision` schema. Make the PM justify the size based on conviction, risk, and (eventually) portfolio context.

**Sketch.**

```python
# In schemas.py:
class PortfolioDecision(BaseModel):
    rating:        Literal["Buy","Overweight","Hold","Underweight","Sell"]
    target_weight: float = Field(ge=0.0, le=1.0)
    confidence:    float = Field(ge=0.0, le=1.0)
    rationale:     str
    risk_factors:  list[str]
```

**Why it matters.** A "Buy" with 0.5% target weight is very different from a "Buy" with 5% target weight. The current rating-only output forces the user to do that sizing themselves — defeating part of the purpose.

**Files.**
- [tradingagents/agents/schemas.py](../../tradingagents/agents/schemas.py) — schema + render helper.
- [tradingagents/agents/managers/portfolio_manager.py](../../tradingagents/agents/managers/portfolio_manager.py) — prompt update teaching the model to justify the weight (volatility, conviction, correlation with existing book).
- [tradingagents/agents/utils/rating.py](../../tradingagents/agents/utils/rating.py) — extract weight too.
- Tests for the new schema field.

**Effort.** Two days for the schema + prompt. The harder work is the calibration: across 50 tickers, do the weights make sense relative to each other?

**Risks.**
- **Calibration drift.** LLMs are bad at consistent numerical outputs. The PM might give every ticker 5% regardless of actual conviction.
- **Fairness across tickers.** Without portfolio context (which ticker do you already own?), "5% weight" is per-decision, not portfolio-aware. See improvement #2.

**When to do it.** Soon. This is low effort, high user value.

## 14.5 Financial Improvement #2 — Portfolio-aware decisions

**Status:** larger lift.

**Today.** Each `propagate(ticker, date)` is independent. The system has no idea what other positions you hold.

**Goal.** Pass a `current_portfolio: dict[ticker, weight]` into the call. The PM should consider:
- **Concentration.** "You already have 30% in chip stocks; even though NVDA is a Buy, downsize the recommendation."
- **Correlation.** "Your existing AAPL position is highly correlated with this MSFT pick; treat them partially as one position."
- **Risk budget.** "Total portfolio beta is already 1.5; another high-beta name puts you over the line."

**Sketch.**

1. New top-level argument: `propagate(ticker, date, current_portfolio=None)`.
2. Threaded into `AgentState` as `current_portfolio_summary` (a string the PM reads).
3. PM prompt updated with a section: "Given the current portfolio, adjust your sizing recommendation accordingly."
4. New helper `summarise_portfolio(positions) → str` that computes concentration, correlation, and beta — pulled from a small shared library.

**Files.**
- [tradingagents/graph/trading_graph.py](../../tradingagents/graph/trading_graph.py) — new arg.
- [tradingagents/graph/propagation.py](../../tradingagents/graph/propagation.py) — initial state.
- [tradingagents/agents/utils/agent_states.py](../../tradingagents/agents/utils/agent_states.py) — new state field.
- [tradingagents/agents/managers/portfolio_manager.py](../../tradingagents/agents/managers/portfolio_manager.py) — prompt.
- New `tradingagents/portfolio/summary.py` — helpers.

**Effort.** A week. Most of the work is in the portfolio summary helpers, which need real correlation/beta data.

**Risks.**
- **Scope creep.** This is the on-ramp to becoming a portfolio optimiser. Stay focused on per-decision *adjustment*, not full optimisation.
- **Data dependencies.** Correlation and beta need historical price data — extends the dataflow layer.

**When to do it.** After improvement #1. Until you have explicit weights, portfolio-awareness has nothing to adjust.

## 14.6 Financial Improvement #3 — Backtesting harness

**Status:** explicitly out of scope in v0 (chapter 1 §1.3).

**Today.** You can run on historical dates, but yfinance returns whatever data is current as of fetch time, not as of the trade date. Look-ahead bias.

**Goal.** Point-in-time data: when you run `propagate("NVDA", "2025-01-15")`, the analysts see only the data that existed on 2025-01-15 — same news, same fundamentals filings, same prices.

**Sketch.**

The hard part isn't the code; it's the data. You need:

- **Historical news with publication timestamps** (for filtering by date).
- **Point-in-time fundamentals** (filings as-of a given date, not the latest revision).
- **Survivorship-bias-free price data** (delisted companies still in the universe).

Vendors that provide this: Polygon, Refinitiv (Eikon), Bloomberg. None are cheap.

The code change once the data is in place:

- New vendor (e.g. `polygon_pit.py`) that takes `as_of_date` everywhere.
- New config knob `point_in_time: bool` that swaps in the PIT vendor.
- A backtest runner: `for date in trading_days: propagate(ticker, date, point_in_time=True)` — collect the decisions, then evaluate against forward returns.

**Files.**
- New `tradingagents/dataflows/polygon_pit.py` (or your PIT vendor).
- [tradingagents/dataflows/interface.py](../../tradingagents/dataflows/interface.py) — new vendor in `VENDOR_METHODS`.
- New `scripts/backtest.py` — the runner.
- Possibly a new top-level `tradingagents/backtest/` module for evaluation metrics (Sharpe, max drawdown, hit rate).

**Effort.** Weeks, mostly on data sourcing and evaluation methodology.

**Risks.**
- **Cost.** PIT data subscriptions are $$$.
- **Bias.** Even with PIT data, agent prompts might encode 2026 hindsight ("everyone knows AI is hot"). The model itself is trained on data through its cutoff.
- **Survivorship.** If you backtest on the S&P 500 *as of today*, you've excluded everything that got delisted — a classic bias.

**When to do it.** When someone is willing to actually act on the system's recommendations and wants out-of-sample performance numbers first.

## 14.7 Honourable mentions

Worth mentioning, not full sketches:

- **Streaming token-by-token to the CLI.** The CLI today shows section-level progress. Per-token streaming would give the analyst's report flowing live. UX polish.
- **Per-tool result caching.** `requests-cache` on the dataflow layer. Cuts cost during prompt-iteration loops dramatically. (Chapter 6 §6.10 mentioned this.)
- **A web UI.** Streamlit or Next.js, displaying the same JSON state log as nicely-rendered cards. Lowers the barrier for non-technical users.
- **A Python SDK shape.** Today's library entry is `TradingAgentsGraph(config=...).propagate(...)`. A nicer surface — `tradingagents.analyse("NVDA")` — would help adoption.
- **A "Why did you change your mind?" agent.** When `propagate("NVDA", today)` disagrees with `propagate("NVDA", yesterday)`, generate a reflection on what new information drove the change.

## 14.8 The principle behind picking what to do next

A trick from the original author:

> Each item here was deliberately deferred from v0. When picking the next thing to ship, ask: *what is the cheapest experiment I can run to know if this is worth doing?* For most items above, the answer is "a one-day spike with hard-coded inputs". Build the spike. If it changes a decision in a way you find more credible, productionise it. If it doesn't, you've spent a day, not a week.

That's the principle. There will always be more agents to add, more data to pull in, more orchestration patterns to try. The system is good when each addition makes a real decision visibly more credible — and silent when it doesn't.

## 14.9 The end of the guide

You've reached the end of the linear path. From here:

- **Pick something from this chapter** and ship it as your next PR.
- **Re-read [chapter 4](04_designing_the_agents.md) and [chapter 5](05_orchestration_with_langgraph.md)** as a pair — together they're the heart of the system, and they reward a second pass after you've shipped at least one change.
- **Read [chapter 12](12_debugging_playbook.md) defensively** when you're on call — it's the chapter people skip until something is broken at 2am.

If a section was wrong, unclear, or out of date when you read it, fix it. This guide is checked into the repo for exactly that reason.

## Learn more

- **The original [TradingAgents paper](https://arxiv.org/abs/2412.20138)** — re-read it now that you understand the codebase. Compare what we built to what they proposed; the gap is often where the future-work items come from.
- **[LangGraph examples](https://github.com/langchain-ai/langgraph/tree/main/examples)** — patterns for parallel fan-out, hierarchical agents, and persistence we don't use yet.
- **[Reflexion](https://arxiv.org/abs/2303.11366)**, again — the multi-trial loop is something we deliberately haven't built. Worth knowing what's there if/when you want it.
- **Backtesting equity strategies** — Andrew Lo's *Adaptive Markets*, or the more practical *Algorithmic Trading* (Chan). Background reading before you build the harness in §14.6.
- **OpenTelemetry Python** — when you do improvement #3.

Good luck. Ship something.
