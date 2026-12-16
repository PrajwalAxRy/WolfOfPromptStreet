# Chapter 10 — Running and Testing

> **Where we are:** you've read the design (chapters 1–8) and you can navigate the tree (chapter 9). Time to actually run something.
>
> **Where we're going by the end of this chapter:** you'll have the project installed, a real `propagate(...)` run completed, the test suite green, and the smoke script working against at least one provider. You'll also know which knobs to turn during development to keep cost and latency low.

## 10.1 Install

Python 3.10+ required (set in `pyproject.toml`).

```bash
git clone https://github.com/<your-fork>/TradingAgents.git
cd TradingAgents
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e .                     # editable install
```

The editable install means every code change is picked up immediately — no reinstall after editing.

After install, `pip` registers two entry points (see `pyproject.toml`):
- `tradingagents` — the CLI script.
- The `tradingagents` Python package, importable from any script.

## 10.2 Configure

Copy the env template and fill in just the providers you'll use:

```bash
cp .env.example .env
# edit .env: set OPENAI_API_KEY (or whichever provider), ALPHA_VANTAGE_API_KEY (optional)
```

You only need **one** LLM provider key to run. yfinance needs no key, so `ALPHA_VANTAGE_API_KEY` is optional.

The CLI loads `.env` automatically via `python-dotenv` so you don't need to `source` it.

## 10.3 First run, scripted

The smallest possible run, with no CLI involvement:

```bash
python main.py
```

`main.py` is a 10-line script that builds a default config, instantiates `TradingAgentsGraph`, and calls `propagate("NVDA", "<today>")`. Read it once; it's the simplest entry point.

Expected behaviour:
- Reads `OPENAI_API_KEY` (default provider).
- Spins up the graph.
- Streams nothing visible (debug=False) — runs silently for 5–10 minutes.
- Writes `~/.tradingagents/logs/NVDA/TradingAgentsStrategy_logs/full_states_log_<DATE>.json`.
- Appends a pending entry to `~/.tradingagents/memory/trading_memory.md`.
- Prints the final signal to stdout.

If it errors on `OPENAI_API_KEY`, the env didn't load. Confirm with `echo $OPENAI_API_KEY` before re-running.

## 10.4 First run, interactive

```bash
tradingagents analyze
```

Or equivalently:

```bash
python -m cli.main analyze
```

The CLI walks you through:
1. **Ticker** — e.g. `NVDA`, or `RY.TO` for exchange-qualified.
2. **Date** — defaults to today.
3. **Provider** — pick from the menu (OpenAI, Anthropic, Google, …).
4. **Quick model** — the cheap one (analysts, debators).
5. **Deep model** — the expensive one (Research Manager, Portfolio Manager).
6. **Reasoning effort** — only if the provider supports it.
7. **Analyst subset** — optionally skip e.g. social or fundamentals.

While it runs, the Rich panel shows:
- Which agent is active.
- Tool calls in flight.
- Tokens burned so far.
- Section reports as they complete.

After completion, per-section reports are written under `reports/<TICKER>_<TIMESTAMP>/`:

```
reports/NVDA_20260508_141532/
├── 1_analysts/
│   ├── market_report.md
│   ├── sentiment_report.md
│   ├── news_report.md
│   └── fundamentals_report.md
├── 2_research/
│   └── investment_plan.md
├── 3_trading/
│   └── trader_proposal.md
├── 4_risk/
│   └── risk_debate.md
└── 5_portfolio/
    └── final_decision.md
```

These are what you share with a stakeholder.

## 10.5 The cost-control flags

Two flags worth knowing on `analyze`:

```bash
tradingagents analyze --checkpoint                # opt into SqliteSaver (chapter 5)
tradingagents analyze --clear-checkpoints         # wipe before run
```

`--checkpoint` is for production-like runs where a crash mid-debate is expensive. Leave it off for prompt iteration.

For dev cost control:
- Pick the cheapest model in the picker (`gpt-5.4-nano`, `gemini-2.5-flash-lite`, `claude-haiku-4-5`).
- Leave `max_debate_rounds=1` and `max_risk_discuss_rounds=1` (the defaults). Each round adds ~3 LLM calls.
- Skip analysts you don't care about: in the picker, deselect e.g. social.
- Use `Ollama` as provider for local dev — $0 marginal cost, slower, weaker quality. Good for graph-shape changes, bad for prompt tuning.

A typical dev run on `gpt-5.4-mini`/`gpt-5.4-mini` with default rounds is ~5–15 cents per `propagate(...)`. A run on `gpt-5.4`/`gpt-5.4-pro` is ~50 cents to a few dollars.

## 10.6 The test suite

Run everything:

```bash
pytest
```

Run a single file:

```bash
pytest tests/test_signal_processing.py
```

Run a single test:

```bash
pytest tests/test_memory_log.py::test_pending_then_resolution
```

By marker:

```bash
pytest -m unit          # only unit-marked tests
pytest -m integration   # tests that hit real providers
pytest -m smoke         # smoke-marked tests
```

The `unit`/`integration`/`smoke` markers are registered in `tests/conftest.py` ([conftest.py:9](../../tests/conftest.py#L9)). The default `pytest` invocation runs all tests but doesn't actually hit external services in any of them — `mock_llm_client` and the dummy-keys autouse fixture make sure of that.

### What's in `conftest.py`

Two fixtures matter:

- **`_dummy_api_keys`** (autouse) — sets a placeholder value for every provider env var if it's not already set. Without this, importing the factory in CI fails when `OPENAI_API_KEY` isn't set. Idempotent: respects values you've already set.
- **`mock_llm_client`** (opt-in) — patches `create_llm_client` to return a `MagicMock`. Use this in any test that constructs `TradingAgentsGraph` or an agent and doesn't want a real LLM call.

### What the existing tests cover

| Test file | What it pins |
|---|---|
| `test_signal_processing.py` | `parse_rating` regex against representative PM markdown |
| `test_memory_log.py` | Atomic write, pending → resolved lifecycle, idempotency, rotation |
| `test_safe_ticker_component.py` | The path-traversal guard rejects bad inputs and accepts good ones |
| `test_ticker_symbol_handling.py` | Exchange-qualified tickers (`.TO`, `.L`) round-trip through the pipeline |
| `test_checkpoint_resume.py` | A SqliteSaver run can be resumed from a mid-graph state |
| `test_structured_agents.py` | The three structured agents bind, invoke, and render against mocks |
| `test_model_validation.py` | Model-name allow-list warning behaviour |
| `test_deepseek_reasoning.py` | DeepSeek `reasoning_content` round-trip survives multi-turn |
| `test_google_api_key.py` | Google client raises a clear error when the key is missing |

### What's NOT tested (deliberately)

- **Agent prompts.** They're qualitative. You verify them by reading the output, not asserting on it. The smoke script (next section) is the closest thing to a prompt regression test.
- **Vendor implementations against real APIs.** That would be flaky and slow. We test the routing logic with mocks.
- **The CLI's interactive prompts.** They're a Typer/Rich UI; integration-testing a TUI is more pain than gain.

If you find yourself adding a test for "the LLM returns the right answer", you've drifted into prompt-evaluation territory — better as a separate offline harness than a unit test.

## 10.7 The structured-output smoke script

`scripts/smoke_structured_output.py` ([smoke_structured_output.py](../../scripts/smoke_structured_output.py)) hits a real provider with the three structured agents only:

```bash
OPENAI_API_KEY=... python scripts/smoke_structured_output.py openai
GOOGLE_API_KEY=... python scripts/smoke_structured_output.py google
ANTHROPIC_API_KEY=... python scripts/smoke_structured_output.py anthropic
DEEPSEEK_API_KEY=... python scripts/smoke_structured_output.py deepseek
```

What it does:

1. Builds a deep and quick LLM via `create_llm_client(...)`.
2. Runs Research Manager → Trader → Portfolio Manager directly with a hard-coded fake debate state.
3. Prints each rendered section.
4. Runs `SignalProcessor` to extract the rating.
5. Asserts each rendered section contains the expected markdown headers.

Why this exists:
- A full `propagate(...)` is ~10 minutes and ~50 cents to validate that a new provider's `with_structured_output` path works. The smoke script does the same validation in 30 seconds and ~2 cents.
- It's the **first thing** to run when you add a provider or upgrade a LangChain version.

Override models with `--deep-model` / `--quick-model`.

## 10.8 Iterating on a single agent

The fastest dev loop for prompt tuning:

1. Open the agent's file (say [tradingagents/agents/managers/portfolio_manager.py](../../tradingagents/agents/managers/portfolio_manager.py)).
2. Edit the prompt.
3. Re-run the smoke script (`scripts/smoke_structured_output.py openai` for PM-related changes).
4. Read the output.
5. Iterate.

Avoid full `propagate(...)` runs for prompt iteration — they're 100x more expensive. Save them for end-to-end validation after the prompt is roughly right.

For analyst prompt iteration: there's no built-in smoke script. The cheapest option is to write a one-off in `scripts/` that:
- Builds the analyst with the smoke pattern (`create_market_analyst(quick_llm)`).
- Calls it with a hand-built `AgentState` that has the ticker and date filled in.
- Prints the resulting `market_report`.

This is a one-evening project that you should do early — chapter 11 walks through adding a similar one-off harness as part of a worked example.

## 10.9 Reading the JSON state log

After a real run:

```bash
cat ~/.tradingagents/logs/NVDA/TradingAgentsStrategy_logs/full_states_log_2026-05-08.json | jq .
```

Schema is documented in chapter 5 (§5.10). Use this to debug "why did the system say X?" — the trace is complete.

The fields you'll grep most:
- `final_trade_decision` — the PM's full markdown.
- `investment_debate_state.judge_decision` — the Research Manager's call.
- `risk_debate_state.judge_decision` — the PM's risk synthesis.
- `<analyst>_report` — what each analyst saw.

## 10.10 Reading the memory log

```bash
cat ~/.tradingagents/memory/trading_memory.md
```

Or by ticker:

```bash
grep -A 30 '| NVDA |' ~/.tradingagents/memory/trading_memory.md
```

Pending entries have `pending` in the tag; resolved entries have return figures. Reflections appear after the `REFLECTION:` heading.

## 10.11 Running tests in CI

The autouse dummy-keys fixture means CI doesn't need any real keys configured. A typical CI job:

```yaml
- run: pip install -e .
- run: pytest -q
```

Add `pytest -m unit` if you want to exclude any future integration-marked tests. The `integration` marker is reserved for tests that hit real providers — none ship today, but the marker exists.

## 10.12 Common first-run problems

| Symptom | Cause | Fix |
|---|---|---|
| `RuntimeError: LLM Gateway requires the LLM_GATEWAY_KEY environment variable` | You picked `gateway_anthropic` without setting the key | Pick a different provider, or set `LLM_GATEWAY_KEY` |
| `ssl.SSLCertVerificationError` against LLM gateway | Corporate cert chain not trusted | `GATEWAY_TLS_VERIFY=false` (opt-in only — see chapter 8) |
| `KeyError` deep in `yfinance` | Yahoo broke their JSON | Pin yfinance, or switch to Alpha Vantage in `data_vendors` |
| `BadRequestError: invalid date` from a vendor | LLM emitted a non-`yyyy-mm-dd` date | Re-run; if persistent, add an example to the analyst prompt |
| Pipeline hangs at "Market Analyst" | LLM is recursing on tool calls | Check `recursion_limit` (100 by default); inspect partial state |
| `ValueError: ALPHA_VANTAGE_API_KEY environment variable is not set` | You set `data_vendors.X = "alpha_vantage"` without the key | Set the key, or revert to `"yfinance"` |

## 10.13 What's next

You can run the system. You've made small prompt changes. Now: how do you ship a real PR? Chapter 11 is a worked example — adding a brand-new tool end to end, with tests.

Turn to [11_first_pr_walkthrough.md](11_first_pr_walkthrough.md).

## Learn more

- **`pytest`** docs — markers, fixtures, parametrize.
- **Typer** docs — the CLI framework.
- **`python-dotenv`** docs — how `.env` loading works.
- **`pip install -e`** — what the editable install actually does.
