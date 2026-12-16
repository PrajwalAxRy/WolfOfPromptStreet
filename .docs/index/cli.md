# TradingAgents — CLI Layer Index

Detailed class/function inventory for `cli/`.

---

## `cli/main.py` — Interactive Dashboard

Main entry point for the `tradingagents analyze` CLI command. Builds a live multi-pane Rich dashboard during analysis.

**Classes:**
- `MessageBuffer` — rolling in-memory buffer of messages, tool calls, agent statuses, and report sections; computes "completed reports" from agent state; assembles final report markdown

**Layout / display functions:**
- `create_layout()` — builds 3-row Rich `Layout` (header / progress+messages / analysis / footer)
- `update_display(layout, spinner_text, stats_handler, start_time)` — repaints all panels
- `format_tokens(n)` — compact "1.2k"-style formatter

**Pipeline functions:**
- `get_user_selections()` — walks user through 7–8 `questionary` boxes (ticker, date, language, analysts, depth, provider, models, provider thinking)
- `get_ticker()` / `get_analysis_date()` — Typer prompts with validation
- `run_analysis(checkpoint=False)` — full pipeline: selections → graph build → live stream → save/display
- `analyze(checkpoint, clear_checkpoints)` — Typer command; flags: `--checkpoint` / `--clear-checkpoints`

**Report functions:**
- `save_report_to_disk(final_state, ticker, save_path, stats=None)` — writes per-section markdown into numbered subfolders + `complete_report.md`; when `stats` is provided, also writes `run_stats.md` (rendered via `format_run_stats_markdown`) and `run_stats.json`
- `display_complete_report(final_state)` — prints all five report sections sequentially (avoids Live truncation)

**Message classification helpers:**
- `extract_content_string(content)` — robustly extracts text from str / dict / list LangChain message content
- `classify_message_type(message)` → `(User|Agent|Data|Control|System, content)`
- `format_tool_args(args, max_length=80)` — truncated stringification for tool-call display
- `update_analyst_statuses(message_buffer, chunk)` — drives analyst lifecycle (pending → in_progress → completed)
- `update_research_team_status(status)` — bulk-updates Bull/Bear/Manager status

**Module-level constants:** `ANALYST_ORDER`, `ANALYST_AGENT_NAMES`, `ANALYST_REPORT_MAP`

**Notes:** Loads both `.env` and `.env.enterprise`. Monkey-patches `MessageBuffer` to tee messages/tools/sections into `message_tool.log` and per-section markdown files.

---

## `cli/utils.py` — Interactive Prompts

All `questionary`-based selection prompts for the CLI wizard.

**Provider/model selection:**
- `select_llm_provider()` → `(provider_key, base_url|None)`
- `select_shallow_thinking_agent(provider)` / `select_deep_thinking_agent(provider)` → model string
- `_select_model(provider, mode)` — provider-aware picker (OpenRouter/Azure/catalog), with custom override
- `_fetch_openrouter_models()` — fetches top models from `openrouter.ai/api/v1/models`
- `select_openrouter_model()` — pick from top-5 or enter custom ID
- `ask_openai_reasoning_effort()` / `ask_anthropic_effort()` / `ask_gemini_thinking_config()` — provider-specific effort pickers

**Ticker/date/config prompts:**
- `get_ticker()` / `normalize_ticker_symbol(ticker)` — prompt + uppercase-trim preserving exchange suffix (e.g. `CNC.TO`)
- `get_analysis_date()` — regex + `strptime` validation
- `select_analysts()` — multi-select checkbox over `ANALYST_ORDER`
- `select_research_depth()` → 1/3/5 debate rounds (Shallow/Medium/Deep)
- `ask_output_language()` — pick or enter report language

**Module-level `PROVIDERS` table:** display name, provider key, default base URL for all 11 supported providers (OpenAI, Google, Anthropic, Gateway Anthropic, xAI, DeepSeek, Qwen, GLM, OpenRouter, Azure, Ollama)

---

## `cli/models.py`

- `AnalystType(str, Enum)` — `MARKET`, `SOCIAL`, `NEWS`, `FUNDAMENTALS`

---

## `cli/announcements.py`

- `fetch_announcements(url=None, timeout=None)` — GETs remote announcements JSON; silent fallback on any exception
- `display_announcements(console, data)` — renders Rich `Panel`; blocks on `getpass` if `require_attention` is set

---

## `cli/config.py`

`CLI_CONFIG` dict: `announcements_url`, `announcements_timeout`, `announcements_fallback` (Rich markup)
