# TradingAgents — File Index

**Start here.** One-line description of every source file in the repo, plus pointers to per-layer detail.

> If you know the layer, jump straight to the detailed inventory:
> [agents.md](docs/index/agents.md) · [graph.md](docs/index/graph.md) · [llm_clients.md](docs/index/llm_clients.md) · [dataflows.md](docs/index/dataflows.md) · [cli.md](docs/index/cli.md)

> **SKIP (generated/artifacts — do not read or modify):**
> `build/`, `tradingagents.egg-info/`, `reports/`, `docs/onboarding/`, `__pycache__/`

---

## Root

- [README.md](README.md) — Main project documentation: overview, installation, CLI usage, and Python API examples.
- [main.py](main.py) — Minimal example script showing how to run `TradingAgentsGraph.propagate()` with custom config.
- [pyproject.toml](pyproject.toml) — Project metadata, dependencies, entry points, and pytest settings.
- [Dockerfile](Dockerfile) — Multi-stage Docker build producing a minimal Python 3.12 image with the application.
- [docker-compose.yml](docker-compose.yml) — Compose config for running TradingAgents with an optional Ollama sidecar for local models.
- [requirements.txt](requirements.txt) — Empty placeholder; actual dependencies live in `pyproject.toml`.
- [CHANGELOG.md](CHANGELOG.md) — Release notes documenting features, bug fixes, and breaking changes across all versions.
- [CLAUDE.md](CLAUDE.md) — Guidance for Claude Code: commands, architecture overview, and coding conventions.
- [.env.example](.env.example) — Template listing all supported LLM provider API-key environment variables.
- [.env.enterprise.example](.env.enterprise.example) — Template for enterprise providers (Azure OpenAI, AWS Bedrock).

---

## cli/

- [cli/__init__.py](cli/__init__.py) — Package init (empty).
- [cli/main.py](cli/main.py) — Typer CLI app with the `analyze` command: handles ticker input, model selection, analysis execution, and Rich-formatted results.
- [cli/config.py](cli/config.py) — CLI constants: announcements endpoint URL and HTTP timeout.
- [cli/models.py](cli/models.py) — Pydantic enum of analyst types (`market`, `social`, `news`, `fundamentals`).
- [cli/utils.py](cli/utils.py) — Helpers for ticker validation, analyst selection UI, and model-option retrieval from the catalog.
- [cli/announcements.py](cli/announcements.py) — Fetches and displays release announcements from a remote API in the CLI startup banner.
- [cli/static/welcome.txt](cli/static/welcome.txt) — ASCII art banner shown at CLI startup.

→ Detailed inventory: [docs/index/cli.md](docs/index/cli.md)

---

## tradingagents/

- [tradingagents/__init__.py](tradingagents/__init__.py) — Empty package init.
- [tradingagents/default_config.py](tradingagents/default_config.py) — Default configuration dict (`DEFAULT_CONFIG`): provider, model names, debate rounds, data vendors, directories, output language, checkpoint flag, reasoning-effort knobs.

### tradingagents/agents/

- [tradingagents/agents/__init__.py](tradingagents/agents/__init__.py) — Exports all agent-creation functions and state types.

#### tradingagents/agents/analysts/

- [tradingagents/agents/analysts/market_analyst.py](tradingagents/agents/analysts/market_analyst.py) — Market analyst agent: fetches and interprets MACD, RSI, Bollinger Bands, and moving averages over the analysis window.
- [tradingagents/agents/analysts/news_analyst.py](tradingagents/agents/analysts/news_analyst.py) — News analyst agent: researches recent company news and macroeconomic trends using news-data tools.
- [tradingagents/agents/analysts/social_media_analyst.py](tradingagents/agents/analysts/social_media_analyst.py) — Social-media sentiment analyst: gauges public opinion from news and social discussion about the company.
- [tradingagents/agents/analysts/fundamentals_analyst.py](tradingagents/agents/analysts/fundamentals_analyst.py) — Fundamentals analyst agent: evaluates financial statements, balance sheets, cash flow, and company profiles.

#### tradingagents/agents/managers/

- [tradingagents/agents/managers/research_manager.py](tradingagents/agents/managers/research_manager.py) — Research Manager: synthesizes the bull/bear debate into a structured 5-tier investment-rating plan for the Trader.
- [tradingagents/agents/managers/portfolio_manager.py](tradingagents/agents/managers/portfolio_manager.py) — Portfolio Manager: renders the final structured trading decision with risk analysis, position sizing, and recommendation.

#### tradingagents/agents/researchers/

- [tradingagents/agents/researchers/bull_researcher.py](tradingagents/agents/researchers/bull_researcher.py) — Bull researcher: advocates for the stock, highlighting growth potential, competitive advantages, and positive signals.
- [tradingagents/agents/researchers/bear_researcher.py](tradingagents/agents/researchers/bear_researcher.py) — Bear researcher: makes the case against investing by emphasising risks, weaknesses, and negative indicators.

#### tradingagents/agents/risk_mgmt/

- [tradingagents/agents/risk_mgmt/aggressive_debator.py](tradingagents/agents/risk_mgmt/aggressive_debator.py) — Aggressive risk debator: champions high-reward strategies and challenges conservative views.
- [tradingagents/agents/risk_mgmt/conservative_debator.py](tradingagents/agents/risk_mgmt/conservative_debator.py) — Conservative risk debator: prioritises asset protection, stability, and downside mitigation.
- [tradingagents/agents/risk_mgmt/neutral_debator.py](tradingagents/agents/risk_mgmt/neutral_debator.py) — Neutral risk debator: provides a balanced perspective between aggressive and conservative positions.

#### tradingagents/agents/trader/

- [tradingagents/agents/trader/trader.py](tradingagents/agents/trader/trader.py) — Trader agent: converts the Research Manager's plan into a concrete Buy/Hold/Sell proposal with structured output.

#### tradingagents/agents/ — schemas & utils

- [tradingagents/agents/schemas.py](tradingagents/agents/schemas.py) — Pydantic schemas for structured output (`PortfolioDecision`, `TraderProposal`, `ResearchPlan`); includes `render()` helpers that convert typed outputs back to markdown.
- [tradingagents/agents/utils/agent_utils.py](tradingagents/agents/utils/agent_utils.py) — Shared helpers: `build_instrument_context`, `get_language_instruction`, and tool-import utilities.
- [tradingagents/agents/utils/agent_states.py](tradingagents/agents/utils/agent_states.py) — `TypedDict` state definitions: `AgentState`, `InvestDebateState`, `RiskDebateState`.
- [tradingagents/agents/utils/core_stock_tools.py](tradingagents/agents/utils/core_stock_tools.py) — LangChain tool wrapper for fetching OHLCV stock-price data.
- [tradingagents/agents/utils/technical_indicators_tools.py](tradingagents/agents/utils/technical_indicators_tools.py) — LangChain tool wrappers for MACD, RSI, Bollinger Bands, and moving averages.
- [tradingagents/agents/utils/fundamental_data_tools.py](tradingagents/agents/utils/fundamental_data_tools.py) — LangChain tool wrappers for company fundamentals, balance sheets, cash flow, and income statements.
- [tradingagents/agents/utils/news_data_tools.py](tradingagents/agents/utils/news_data_tools.py) — LangChain tool wrappers for company-specific and global macroeconomic news.
- [tradingagents/agents/utils/memory.py](tradingagents/agents/utils/memory.py) — `TradingMemoryLog`: append-only markdown decision log with reflection generation and prior-decision retrieval.
- [tradingagents/agents/utils/rating.py](tradingagents/agents/utils/rating.py) — Parser that extracts a 5-tier rating (Buy / Overweight / Hold / Underweight / Sell) from prose text.
- [tradingagents/agents/utils/structured.py](tradingagents/agents/utils/structured.py) — Helpers for binding an LLM to a Pydantic schema via `with_structured_output`, with graceful fallback to free-text.

→ Detailed inventory: [docs/index/agents.md](docs/index/agents.md)

---

### tradingagents/dataflows/

- [tradingagents/dataflows/__init__.py](tradingagents/dataflows/__init__.py) — Package init (empty).
- [tradingagents/dataflows/config.py](tradingagents/dataflows/config.py) — Global runtime-config accessor used by dataflow modules.
- [tradingagents/dataflows/interface.py](tradingagents/dataflows/interface.py) — Vendor-abstraction layer: routes tool calls to the correct provider (yfinance, Alpha Vantage, …) based on `config["data_vendors"]`.
- [tradingagents/dataflows/utils.py](tradingagents/dataflows/utils.py) — Utilities including `safe_ticker_component` which sanitises user-supplied tickers before they are used as path components.
- [tradingagents/dataflows/y_finance.py](tradingagents/dataflows/y_finance.py) — Yahoo Finance implementation: stock prices, technical indicators, fundamentals, and news via `yfinance`.
- [tradingagents/dataflows/yfinance_news.py](tradingagents/dataflows/yfinance_news.py) — Yahoo Finance news retrieval for company-specific and global news.
- [tradingagents/dataflows/alpha_vantage.py](tradingagents/dataflows/alpha_vantage.py) — Alpha Vantage top-level module: aggregates stock, indicator, fundamentals, and news sub-modules.
- [tradingagents/dataflows/alpha_vantage_common.py](tradingagents/dataflows/alpha_vantage_common.py) — Shared Alpha Vantage utilities: API client, rate limiting, and common data processing.
- [tradingagents/dataflows/alpha_vantage_fundamentals.py](tradingagents/dataflows/alpha_vantage_fundamentals.py) — Alpha Vantage fundamentals (income statement, balance sheet, cash flow, earnings).
- [tradingagents/dataflows/alpha_vantage_indicator.py](tradingagents/dataflows/alpha_vantage_indicator.py) — Alpha Vantage technical indicators (MACD, RSI, SMA, EMA, …).
- [tradingagents/dataflows/alpha_vantage_news.py](tradingagents/dataflows/alpha_vantage_news.py) — Alpha Vantage news and sentiment data fetching.
- [tradingagents/dataflows/alpha_vantage_stock.py](tradingagents/dataflows/alpha_vantage_stock.py) — Alpha Vantage OHLCV stock-price data fetching.
- [tradingagents/dataflows/stockstats_utils.py](tradingagents/dataflows/stockstats_utils.py) — Technical-analysis helpers using the `stockstats` library to compute indicators from a price DataFrame.

→ Detailed inventory: [docs/index/dataflows.md](docs/index/dataflows.md)

---

### tradingagents/graph/

- [tradingagents/graph/__init__.py](tradingagents/graph/__init__.py) — Package init (empty).
- [tradingagents/graph/trading_graph.py](tradingagents/graph/trading_graph.py) — `TradingAgentsGraph` orchestrator: wires agents, manages memory/checkpointing, streams the LangGraph workflow, and writes result files. **Entry point: `propagate(ticker, date)`.**
- [tradingagents/graph/setup.py](tradingagents/graph/setup.py) — `GraphSetup`: constructs the LangGraph `StateGraph` with all nodes, edges, and conditional routing.
- [tradingagents/graph/conditional_logic.py](tradingagents/graph/conditional_logic.py) — `ConditionalLogic`: routing functions deciding whether each analyst loops for another tool call or advances.
- [tradingagents/graph/propagation.py](tradingagents/graph/propagation.py) — `Propagator`: initialises the graph state and streams execution, collecting streamed outputs.
- [tradingagents/graph/reflection.py](tradingagents/graph/reflection.py) — `Reflector`: calls the LLM to generate a retrospective reflection on a past trading decision for the memory log.
- [tradingagents/graph/signal_processing.py](tradingagents/graph/signal_processing.py) — `SignalProcessor`: extracts the final 5-tier rating from the Portfolio Manager's prose decision.
- [tradingagents/graph/checkpointer.py](tradingagents/graph/checkpointer.py) — LangGraph checkpoint/resume support: per-ticker SQLite databases so a crashed run can resume from the last completed node.
- [tradingagents/graph/stats.py](tradingagents/graph/stats.py) — `StatsCallbackHandler`: LangChain callback that tracks LLM calls, tool invocations, per-model tokens, and estimated cost. Also provides `format_run_stats_markdown()` for rendering the stats as a markdown section.

→ Detailed inventory: [docs/index/graph.md](docs/index/graph.md)

---

### tradingagents/llm_clients/

- [tradingagents/llm_clients/__init__.py](tradingagents/llm_clients/__init__.py) — Exports the `create_llm_client` factory function.
- [tradingagents/llm_clients/factory.py](tradingagents/llm_clients/factory.py) — Factory that dispatches on `provider` string and instantiates the appropriate LLM client class.
- [tradingagents/llm_clients/base_client.py](tradingagents/llm_clients/base_client.py) — Abstract `BaseLLMClient` defining the interface all provider implementations must satisfy.
- [tradingagents/llm_clients/anthropic_client.py](tradingagents/llm_clients/anthropic_client.py) — Anthropic Claude client using the official LangChain-Anthropic integration, with structured-output support.
- [tradingagents/llm_clients/openai_client.py](tradingagents/llm_clients/openai_client.py) — OpenAI (and OpenAI-compatible) client; includes a `DeepSeekChatOpenAI` subclass that handles reasoning-mode quirks.
- [tradingagents/llm_clients/google_client.py](tradingagents/llm_clients/google_client.py) — Google Gemini client via `langchain-google-genai`.
- [tradingagents/llm_clients/azure_client.py](tradingagents/llm_clients/azure_client.py) — Azure OpenAI client for enterprise deployments.
- [tradingagents/llm_clients/gateway_client.py](tradingagents/llm_clients/gateway_client.py) — Internal LLM Gateway client. See [docs/providers/gateway.md](docs/providers/gateway.md) for gateway details.
- [tradingagents/llm_clients/model_catalog.py](tradingagents/llm_clients/model_catalog.py) — Centralised model catalog: available models per provider, split into quick-thinking and deep-thinking tiers.
- [tradingagents/llm_clients/validators.py](tradingagents/llm_clients/validators.py) — Validation helpers that check whether a model ID is known for a given provider.
- [tradingagents/llm_clients/TODO.md](tradingagents/llm_clients/TODO.md) — Internal notes on planned LLM-client enhancements (not shipped code).

→ Detailed inventory: [docs/index/llm_clients.md](docs/index/llm_clients.md)

---

## portfolio/  *(sub-project — planned, not yet implemented)*

- [portfolio/README.md](portfolio/README.md) — Stub describing the planned screener + rebalancer that will sit on top of `TradingAgentsGraph`.

---

## tests/

- [tests/conftest.py](tests/conftest.py) — Pytest fixtures: autouse mock for all provider API keys, `mock_llm_client` patch so tests never hit real endpoints.
- [tests/test_model_validation.py](tests/test_model_validation.py) — Catalog sync + unknown-model warnings per provider.
- [tests/test_memory_log.py](tests/test_memory_log.py) — `TradingMemoryLog`: deferred reflection, PM `past_context` injection.
- [tests/test_checkpoint_resume.py](tests/test_checkpoint_resume.py) — SQLite checkpointer crash/resume and thread isolation.
- [tests/test_structured_agents.py](tests/test_structured_agents.py) — Trader, Research Manager, Portfolio Manager structured output + fallback.
- [tests/test_deepseek_reasoning.py](tests/test_deepseek_reasoning.py) — DeepSeek `reasoning_content` propagation and `deepseek-reasoner` guard.
- [tests/test_signal_processing.py](tests/test_signal_processing.py) — `parse_rating` heuristic and `SignalProcessor` wrapper.
- [tests/test_safe_ticker_component.py](tests/test_safe_ticker_component.py) — Path-traversal prevention in ticker sanitisation.
- [tests/test_google_api_key.py](tests/test_google_api_key.py) — Google client `api_key` / `google_api_key` precedence.
- [tests/test_ticker_symbol_handling.py](tests/test_ticker_symbol_handling.py) — Exchange-suffix normalisation and `build_instrument_context`.

---

## scripts/

- [scripts/smoke_structured_output.py](scripts/smoke_structured_output.py) — Smoke-test for structured-output bindings against a real provider. Run as `python scripts/smoke_structured_output.py <provider>`.
- [scripts/benchmark_yfinance.py](scripts/benchmark_yfinance.py) — Quick yfinance stock-indicator retrieval / performance check.

---

## docs/

- [docs/index/](docs/index/) — Per-layer detailed inventories (agents, graph, llm_clients, dataflows, cli).
- [docs/providers/gateway.md](docs/providers/gateway.md) — Internal LLM Gateway notes (auth, TLS, Anthropic-proxy quirks).
- `docs/onboarding/` — Long-form human tutorial (excluded from agent context via `.claudeignore`).
