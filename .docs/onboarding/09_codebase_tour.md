# Chapter 9 — Codebase Tour

> **Where we are:** the conceptual stack is in your head (chapters 1–8). Now the file layout.
>
> **Where we're going by the end of this chapter:** you'll know where every concept from chapters 1–8 lives in the tree, which files you'll touch routinely, which you should leave alone, and where to put new code so it doesn't break the pattern. Treat this chapter as a map, not a reading list — skim once, then come back for navigation.

## 9.1 Top-level layout

```
TradingAgents/
├── cli/                    # Typer CLI app — interactive run, model picker
├── tradingagents/          # The actual package
│   ├── agents/             # Per-agent prompt + node function
│   ├── dataflows/          # Vendor implementations + routing
│   ├── graph/              # Orchestrator (LangGraph)
│   ├── llm_clients/        # Provider abstraction
│   ├── default_config.py   # Defaults; merged with user overrides
│   └── __init__.py
├── tests/                  # pytest suite + conftest fixtures
├── scripts/                # Standalone utilities (smoke tests, ad-hoc tools)
├── docs/onboarding/        # This guide
├── assets/                 # CLI Rich screenshots, demo gifs
├── reports/                # Per-run report directories (committed examples)
├── main.py                 # Minimal scripted entry point
├── pyproject.toml          # Package metadata + pytest config
├── docker-compose.yml      # Container orchestration
├── Dockerfile              # Image build
├── .env.example            # Env-var template
├── CLAUDE.md               # Project conventions for Claude Code
└── README.md               # User-facing readme

# LLM-gateway notes moved to docs/providers/gateway.md
```

The package boundary is `tradingagents/`; everything inside is what gets installed via `pip install .`. The CLI is its own top-level package (`cli/`) imported by the entry point in `pyproject.toml`.

## 9.2 The hot files

If you read four files, read these.

| File | Why |
|---|---|
| [tradingagents/graph/trading_graph.py](../../tradingagents/graph/trading_graph.py) | The orchestrator. `propagate(ticker, date)` is here; tool nodes; reflection; checkpoint dance. |
| [tradingagents/graph/setup.py](../../tradingagents/graph/setup.py) | Where the LangGraph workflow is constructed. The shape of the system. |
| [tradingagents/agents/utils/agent_states.py](../../tradingagents/agents/utils/agent_states.py) | The `AgentState` typed dict — the common vocabulary of the run. |
| [tradingagents/dataflows/interface.py](../../tradingagents/dataflows/interface.py) | The vendor router. Extends to add a new vendor. |

If you read four more:

| File | Why |
|---|---|
| [tradingagents/agents/utils/memory.py](../../tradingagents/agents/utils/memory.py) | Memory log — atomic write, two-phase lifecycle, past-context formatting. |
| [tradingagents/llm_clients/factory.py](../../tradingagents/llm_clients/factory.py) | Provider dispatch. |
| [tradingagents/agents/utils/structured.py](../../tradingagents/agents/utils/structured.py) | The structured-output / free-text fallback contract. |
| [tradingagents/default_config.py](../../tradingagents/default_config.py) | Every config knob the system has, with comments. |

That's eight files for ~80% of comprehension.

## 9.3 The agent tree

```
tradingagents/agents/
├── analysts/
│   ├── market_analyst.py          # OHLCV + technical indicators
│   ├── social_media_analyst.py    # News with social-sentiment lens
│   ├── news_analyst.py            # Macro + corporate actions
│   └── fundamentals_analyst.py    # Balance sheet, cash flow, income
├── researchers/
│   ├── bull_researcher.py         # Bull case (one-sided)
│   └── bear_researcher.py         # Bear case (one-sided)
├── managers/
│   ├── research_manager.py        # Synthesises bull/bear, structured
│   └── portfolio_manager.py       # Final 5-tier rating, structured, reads past_context
├── trader/
│   └── trader.py                  # Concrete plan, structured 3-tier proposal
├── risk_mgmt/
│   ├── aggresive_debator.py       # (sic — preserved typo from upstream)
│   ├── conservative_debator.py
│   └── neutral_debator.py
├── schemas.py                      # Pydantic schemas for structured agents
└── utils/
    ├── agent_states.py             # AgentState, InvestDebateState, RiskDebateState
    ├── agent_utils.py              # Shared helpers (Msg Clear, build_instrument_context)
    ├── core_stock_tools.py         # @tool get_stock_data
    ├── technical_indicators_tools.py # @tool get_indicators
    ├── fundamental_data_tools.py   # @tool get_fundamentals/balance/cashflow/income
    ├── news_data_tools.py          # @tool get_news/global_news/insider
    ├── memory.py                   # TradingMemoryLog
    ├── rating.py                   # parse_rating regex
    └── structured.py               # bind_structured / invoke_structured_or_freetext
```

The pattern: **one file per agent**, each exporting a factory `create_<agent>_node(llm, ...)` that returns the LangGraph node function. Chapter 4 covers each in detail.

`schemas.py` collects every Pydantic model in one file rather than co-locating with the agent. Trade-off: easier to scan all schemas at once vs harder to find the schema while reading the agent. We chose the former because cross-agent schema consistency (e.g. the rating enums) is easier to enforce when they share a file.

## 9.4 The graph tree

```
tradingagents/graph/
├── trading_graph.py        # TradingAgentsGraph orchestrator
├── setup.py                # GraphSetup — wires nodes and edges
├── conditional_logic.py    # should_continue_<analyst>, debate counters
├── propagation.py          # Propagator — initial state + graph args
├── reflection.py           # Reflector — post-trade reflection LLM call
├── signal_processing.py    # SignalProcessor — extract Buy/Hold/Sell from PM markdown
└── checkpointer.py         # SqliteSaver lifecycle (path, thread_id, clear_checkpoint)
```

These are the parts of the system that *frame* the agents but aren't agents themselves. Chapter 5 dissects each.

## 9.5 The dataflows tree

```
tradingagents/dataflows/
├── interface.py            # VENDOR_METHODS, route_to_vendor, get_vendor
├── config.py               # get_config wrapper for active config
├── utils.py                # safe_ticker_component, formatting helpers
├── y_finance.py            # yfinance: stock, fundamentals, balance/cashflow/income, insiders
├── yfinance_news.py        # yfinance: news
├── stockstats_utils.py     # Local indicator computation (RSI, MACD, Bollinger, ATR, VWMA)
├── alpha_vantage.py        # Alpha Vantage: dispatch into the four sub-modules
├── alpha_vantage_common.py # Shared helpers, AlphaVantageRateLimitError
├── alpha_vantage_stock.py
├── alpha_vantage_indicator.py
├── alpha_vantage_fundamentals.py
└── alpha_vantage_news.py
```

Adding a vendor = new file (`polygon.py`) + new entries in `VENDOR_METHODS`. That's the entire surface.

## 9.6 The LLM clients tree

```
tradingagents/llm_clients/
├── factory.py              # create_llm_client(provider, model, ...)
├── base_client.py          # BaseLLMClient ABC
├── openai_client.py        # NormalizedChatOpenAI + DeepSeekChatOpenAI subclass
├── anthropic_client.py     # NormalizedChatAnthropic
├── gateway_client.py           # GatewayAnthropicClient (custom auth + TLS opt-out)
├── azure_client.py         # AzureOpenAIClient
├── google_client.py        # GoogleClient (Gemini)
├── model_catalog.py        # MODEL_OPTIONS dict
└── validators.py           # validate_model warning
```

The factory dispatches; each `*_client.py` is one provider. New provider = new file + one branch in factory. Chapter 8 walks through it.

## 9.7 The CLI tree

```
cli/
├── main.py                 # Typer app — entry point `tradingagents analyze`
├── models.py               # CLI-specific types (e.g. selected provider/model)
├── utils.py                # Prompt helpers, shared CLI logic
├── config.py               # Build TradingAgentsGraph config from CLI answers
├── stats_handler.py        # Live stats panel for the run
├── announcements.py        # Welcome banner, version notice
└── static/                 # ASCII art / Rich layout assets
```

The CLI is a single Typer command (`analyze`), interactive: it prompts for ticker, date, provider, models, optional flags. The output is rendered with Rich — live progress panel as the run streams.

`stats_handler.py` is what listens for LangGraph stream events and updates the panel. This is also where `--checkpoint` and `--clear-checkpoints` are wired.

## 9.8 The tests tree

```
tests/
├── conftest.py             # Autouse fixtures: placeholder API keys, mock_llm_client
├── test_signal_processing.py
├── test_memory_log.py
├── test_safe_ticker_component.py
├── test_ticker_symbol_handling.py
├── test_checkpoint_resume.py
├── test_structured_agents.py
├── test_model_validation.py
├── test_deepseek_reasoning.py
└── test_google_api_key.py
```

Coverage focuses on the boundary code: signal extraction regex, memory log atomicity, ticker safety, checkpoint round-trips, structured-output schemas, model-name validation. Agent prompts aren't unit-tested — they're qualitative and tested via the smoke script.

The autouse fixture in `conftest.py` sets dummy values for *every* provider API key. This is critical: without it, importing `factory.py` (or anything that transitively imports a provider client) would fail in CI when no keys are set. Chapter 10 covers the test layout in more detail.

## 9.9 Files that look important but you should leave alone

| File | Why hands-off |
|---|---|
| `build/` | pip's build output; auto-regenerated. Never edit. Add to `.gitignore` if you see local pollution. |
| `tradingagents.egg-info/` | Same — installer metadata. |
| `cli/__pycache__/` and similar | Compiled bytecode. Never edit. |
| `tradingagents/agents/utils/agent_utils.py:45` `delete_messages` | The "Msg Clear" placeholder. **Required for Anthropic.** Looks like dead code; it isn't. |
| `tradingagents/dataflows/utils.py:safe_ticker_component` | Security-critical. Don't loosen the regex without a security review (chapter 12). |
| `_InsecureChatAnthropic` in `gateway_client.py` | TLS opt-out path. The override structure is dictated by LangChain internals. Don't refactor for elegance. |

## 9.10 The `.env` layout

Template at [.env.example](../../.env.example):

```bash
# LLM Providers (set the one you use)
OPENAI_API_KEY=
GOOGLE_API_KEY=
ANTHROPIC_API_KEY=
XAI_API_KEY=
DEEPSEEK_API_KEY=
DASHSCOPE_API_KEY=        # Qwen
ZHIPU_API_KEY=            # GLM
OPENROUTER_API_KEY=
# Internal LLM Gateway (provider: gateway_anthropic)
LLM_GATEWAY_KEY=

# Optional vendor keys
ALPHA_VANTAGE_API_KEY=

# Optional config overrides
TRADINGAGENTS_RESULTS_DIR=
TRADINGAGENTS_CACHE_DIR=
TRADINGAGENTS_MEMORY_LOG_PATH=

# Optional: LLM gateway TLS opt-out (defensive opt-in only)
GATEWAY_TLS_VERIFY=true
```

Set only what you use. The factory fails at `.get_llm()` time with a clear "X env var not set" message — not at import time, so missing keys don't break the rest of the system.

## 9.11 Where outputs go

Two distinct output paths:

```
~/.tradingagents/
├── logs/
│   └── <TICKER>/
│       └── TradingAgentsStrategy_logs/
│           └── full_states_log_<DATE>.json     # Per-run state dump (chapter 5)
├── cache/
│   └── checkpoints/
│       └── <TICKER>.db                         # Optional SqliteSaver per ticker (chapter 5)
└── memory/
    └── trading_memory.md                       # Append-only decision log (chapter 7)
```

All three roots are configurable via env vars (see §9.10). In Docker, the compose file mounts a named volume at `/home/appuser/.tradingagents` so these persist across container runs (chapter 13).

A second human-readable output path: `reports/` at the repo root. The CLI optionally writes per-section markdown reports (`1_analysts/`, `2_research/`, `3_trading/`, `4_risk/`, `5_portfolio/`) into a timestamped directory there. These are the artefacts you'd share with a stakeholder.

## 9.12 Naming conventions you should follow

- **Snake_case for files and functions**, PascalCase for classes. Standard PEP 8.
- **One agent per file.** Don't bundle two agents into one file even if they're tiny.
- **Tools live under `agents/utils/`**, named `<category>_tools.py`. Keeps them out of `dataflows/` (which is vendor-side).
- **Vendor implementations live under `dataflows/`**, prefixed by vendor name (`alpha_vantage_*.py`).
- **Schemas in `agents/schemas.py`**, render helpers next to them.
- **Test files** mirror the file under test: `test_<module>.py` for `<module>.py`. Not strict, but a useful default.

## 9.13 Where to put a new thing

| Adding... | Goes in... |
|---|---|
| A new analyst | `tradingagents/agents/analysts/<name>_analyst.py` + new branch in `setup.py` + new ToolNode entry |
| A new tool an existing agent should call | `tradingagents/agents/utils/<category>_tools.py` (extend the matching file) + new entry in `VENDOR_METHODS` |
| A new vendor for an existing tool | `tradingagents/dataflows/<vendor>.py` + entries in `VENDOR_METHODS` (chapter 11) |
| A new LLM provider | `tradingagents/llm_clients/<provider>_client.py` + branch in `factory.py` + entry in `MODEL_OPTIONS` (chapter 8) |
| A new schema | `tradingagents/agents/schemas.py` + `render_*` helper |
| A new debate role | New file in `agents/risk_mgmt/` + node and edges in `setup.py` + new state field in `RiskDebateState` |
| A new config flag | `default_config.py` (with a comment explaining the flag) |
| A test | `tests/test_<thing>.py` |
| A standalone script | `scripts/<name>.py` |

## 9.14 Where NOT to put things

| Don't put... | ...here |
|---|---|
| Vendor-specific code | …in the `@tool` definitions. They should always call `route_to_vendor`. |
| Provider-specific kwargs | …in the generic OpenAI client. Subclass like `DeepSeekChatOpenAI` does. |
| Past-context retrieval logic | …in the analyst factories. Only the PM should see past context. |
| Rate-limit retry logic | …inside the agent loop. Let the vendor raise; let the router fall back. |
| LLM calls | …in the dataflow layer. Tools are deterministic Python. The LLM lives in agents. |

## 9.15 One-screen mental model

When you sit down to make a change, ask yourself:

1. **Is this an agent change** (prompt, schema, behaviour)? → `tradingagents/agents/`
2. **Is this an orchestration change** (graph shape, conditional logic, state)? → `tradingagents/graph/`
3. **Is this a data change** (new tool, new vendor)? → `tradingagents/dataflows/` + `tradingagents/agents/utils/*_tools.py`
4. **Is this a provider change** (new LLM, new auth)? → `tradingagents/llm_clients/`
5. **Is this a UX change** (how the user starts a run)? → `cli/`

If your change spans more than one of these, that's a flag — not a blocker, but think about whether the abstraction boundary is being violated.

## 9.16 What's next

You can find anything now. Time to actually run it: install, configure, kick off a real propagate, run the tests, run the smoke script.

Turn to [10_running_and_testing.md](10_running_and_testing.md).

## Learn more

- **Python Packaging User Guide** — explains `pyproject.toml`, the editable install, entry points.
- **Typer docs** — the framework behind `cli/main.py`.
- **Rich docs** — the rendering library behind the live CLI panel.
- **`pytest` fixtures**, especially `autouse=True` — what `conftest.py` is doing.
