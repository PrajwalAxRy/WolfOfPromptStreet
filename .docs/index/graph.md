# TradingAgents — Graph Layer Index

Detailed class/function inventory for `tradingagents/graph/`.

---

## `tradingagents/graph/__init__.py`

Exports: `TradingAgentsGraph`, `ConditionalLogic`, `GraphSetup`, `Propagator`, `Reflector`, `SignalProcessor`.

---

## `trading_graph.py` — `TradingAgentsGraph`

**Top-level orchestrator.** Owns LLM clients, graph setup, memory log, and checkpointing. Primary public API: `propagate(ticker, date)`.

**Constructor:** builds quick/deep LLMs via `create_llm_client`, instantiates all sub-components.

**Key methods:**
- `propagate(company_name, trade_date)` — main entry; compiles graph (with or without checkpointer), runs it, stores memory entry, returns `(final_state, signal)`
- `_run_graph(...)` — executes graph stream, logs state JSON, stores memory entry, clears checkpoint on success
- `_fetch_returns(ticker, trade_date, holding_days=5)` — yfinance raw return + SPY-relative alpha for reflection
- `_resolve_pending_entries(ticker)` — reflects on prior pending memory decisions and batch-writes outcomes
- `_get_provider_kwargs()` — provider-specific thinking/effort kwargs from config
- `_create_tool_nodes()` — builds `ToolNode` per analyst category
- `_log_state(trade_date, final_state)` — writes structured JSON snapshot to `<results_dir>/<ticker>/TradingAgentsStrategy_logs/`
- `process_signal(full_signal)` — delegates to `SignalProcessor`

**Tool category → analyst mapping:**
- `market` → stock data + indicators
- `social` → news
- `news` → news + global news + insider transactions
- `fundamentals` → overview + balance sheet + cash flow + income statement

---

## `setup.py` — `GraphSetup`

**Constructs the LangGraph `StateGraph`.** Adds all nodes and wires edges.

**Nodes added:**
- `{Market,Social,News,Fundamentals} Analyst` + `Msg Clear *` + `tools_*` (per analyst)
- `Bull Researcher`, `Bear Researcher`, `Research Manager`
- `Trader`
- `Aggressive Analyst`, `Conservative Analyst`, `Neutral Analyst`
- `Portfolio Manager`

All agent nodes come from `create_*` factories in `tradingagents.agents`.

---

## `conditional_logic.py` — `ConditionalLogic`

**Edge-routing predicates** for LangGraph transitions.

Constructor takes `max_debate_rounds` and `max_risk_discuss_rounds` from config.

**Routing rules:**
- Analyst tool loop: `should_continue_{market,social,news,fundamentals}` — loop back to tools if last message has tool calls, else advance
- Bull/Bear debate: routes between researchers until `2 × max_debate_rounds` messages, then to `Research Manager`
- Risk debate: rotates `Aggressive → Conservative → Neutral` until `3 × max_risk_discuss_rounds`, then to `Portfolio Manager`

**When adding a new analyst:** add a `should_continue_<name>` method here and wire it in `setup.py`.

---

## `propagation.py` — `Propagator`

**Initialises `AgentState`** and graph-invocation arguments.

- `create_initial_state(ticker, trade_date, past_context)` — builds the empty `AgentState` dict with zeroed debate substates
- Returns `stream_mode` and `recursion_limit` config for graph runs

---

## `reflection.py` — `Reflector`

**Post-trade reflection** using a quick-thinking LLM.

- `reflect_on_final_decision(final_decision, raw_return, alpha_return)` — prompts LLM to produce a 2–4 sentence prose lesson; return value goes into the memory log `REFLECTION:` section

---

## `signal_processing.py` — `SignalProcessor`

Thin wrapper over `parse_rating` — kept for backwards compatibility.

- `process_signal(text)` — delegates to `tradingagents.agents.utils.rating.parse_rating`
- LLM constructor argument accepted but unused

---

## `checkpointer.py` — SQLite Checkpointing

Per-ticker SQLite databases in `<data_cache_dir>/checkpoints/<TICKER>.db`.

**Functions:**
- `_db_path(data_dir, ticker)` — returns DB path, creates directory
- `thread_id(ticker, date)` — deterministic 16-char SHA-256 thread ID for a ticker+date pair
- `get_checkpointer(data_dir, ticker)` — context manager yielding a configured `SqliteSaver`
- `has_checkpoint(data_dir, ticker, date)` — True if a resumable checkpoint exists
- `checkpoint_step(data_dir, ticker, date)` — returns latest checkpoint step or None
- `clear_all_checkpoints(data_dir)` — deletes all checkpoint DBs; returns count deleted
- `clear_checkpoint(data_dir, ticker, date)` — removes rows for one thread only

Ticker is validated via `safe_ticker_component` before use in file path.

---

## `stats.py` — `StatsCallbackHandler` + Markdown Renderer

LangChain `BaseCallbackHandler` aggregating live run metrics, plus a markdown renderer used when persisting stats alongside reports.

**Class `StatsCallbackHandler`:**
- Hooks: `on_llm_start`, `on_chat_model_start`, `on_llm_end`, `on_tool_start`
- Tracks total `llm_calls`, `tool_calls`, `tokens_in`, `tokens_out`, run duration, and a per-model breakdown of `{calls, tokens_in, tokens_out}`
- `get_stats()` → dict including `per_model`, `per_model_costs`, `estimated_cost_usd`, `cost_complete`, `unknown_priced_models`, `pricing_last_updated`
- Pricing lookup delegates to `tradingagents.llm_clients.pricing.compute_cost`

**Function `format_run_stats_markdown(stats)`:** renders the `## Run Stats` markdown section (duration, totals, cost, per-model table). Used by both the CLI report-saving path and `TradingAgentsGraph._log_state` to persist `run_stats.md` alongside the state log.
