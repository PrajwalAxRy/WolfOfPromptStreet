# Chapter 12 — Debugging Playbook

> **Where we are:** you can build, run, test, and ship (chapters 9–11). Now: when it breaks, what do you do?
>
> **Where we're going by the end of this chapter:** a triage tree for every common failure mode, the canonical first place to look for each, and the cost-blow-up symptom checklist that's separate from "broken" but just as important.

This chapter is a reference, not a narrative. Skim once; come back when something's on fire.

## 12.1 The first three commands

When *anything* misbehaves, run these three first. They diagnose 60% of issues:

```bash
# 1. The full state of the failed run
ls -lt ~/.tradingagents/logs/<TICKER>/TradingAgentsStrategy_logs/
cat   ~/.tradingagents/logs/<TICKER>/TradingAgentsStrategy_logs/full_states_log_<DATE>.json | jq .

# 2. What the memory log saw
grep -A 30 '| <TICKER> |' ~/.tradingagents/memory/trading_memory.md

# 3. Any orphan checkpoints
ls -la ~/.tradingagents/cache/checkpoints/
```

If the JSON state log doesn't exist, the run died before completion — go to §12.3 (graph errors). If it exists but a section is empty, go to §12.4 (agent errors). If everything looks normal but the decision is wrong, go to §12.7 (decision quality).

## 12.2 The triage tree

```
Run failed?
├── Yes → §12.3 (graph), §12.5 (provider), §12.6 (vendor)
├── No, ran but output is wrong
│   ├── Empty/missing report section → §12.4 (agent / structured-output)
│   ├── Wrong rating extracted → §12.8 (signal regex)
│   ├── Decision contradicts the data → §12.7 (decision quality)
│   └── Memory/past_context missing → §12.9 (memory log)
└── Ran but cost was much higher than expected → §12.10 (cost)
```

## 12.3 Graph errors

### Symptom: `RecursionError` or `GraphRecursionError`

Either the LLM is in an infinite tool-call loop or a conditional edge is misrouting.

**Where to look:**

1. The state log's `messages` array. Look for repeated `tool_call` → `tool_message` → `tool_call` pairs with the same args.
2. [conditional_logic.py](../../tradingagents/graph/conditional_logic.py) — verify the analyst's `should_continue_<analyst>` returns the clear node when there are no tool calls.

**Fix:** if the LLM keeps re-calling the same tool with the same args, the issue is the prompt — the model isn't recognising it has the data it needs. Add an explicit "after you have the data, write the report" instruction.

If you're really seeing infinite recursion, the `recursion_limit` (100, set in `Propagator.get_graph_args`) catches it. Look at where in the graph it stopped — the last node logged is your culprit.

### Symptom: Run hangs forever, no progress

The LLM call is blocking. Two common causes:

1. **No timeout set.** Most provider clients default to no timeout. Set `timeout=120` in the `**kwargs` for `create_llm_client`.
2. **Network proxy / TLS issue.** Especially with `gateway_anthropic` — see §12.5.

### Symptom: `KeyError: 'X'` accessing `state["X"]`

The state field wasn't initialised. `Propagator.create_initial_state` ([propagation.py:18](../../tradingagents/graph/propagation.py#L18)) zeros every field — but if you added a new field to `AgentState` and forgot to initialise it there, the first agent that tries to read it will `KeyError`.

**Fix:** add the field to `create_initial_state`. The crash is loud and immediate, which is the point of typed state.

### Symptom: Resume from checkpoint produces wrong final state

Either the checkpoint is stale (different config than the originating run) or `clear_checkpoint` didn't fire on a previous successful run.

```bash
tradingagents analyze --clear-checkpoints      # nuclear option
```

Or surgically:

```bash
rm ~/.tradingagents/cache/checkpoints/<TICKER>.db
```

Checkpoints are per-ticker, not per-config — if you change `max_debate_rounds` between runs and resume mid-debate, you'll get nonsense. Resuming is for crash recovery on identical config, not for replaying with new config.

## 12.4 Agent errors

### Symptom: An analyst's report field is empty in the state log

The analyst's node ran but didn't write to its expected field. Three causes:

1. **The LLM emitted only tool calls and never wrote text.** Check the messages — if the last message before Msg Clear is a `ToolMessage`, the LLM consumed the data but produced no analysis. Usually a prompt issue — model is using all its budget on tool calls.
2. **Field name mismatch.** The analyst returned `{"market": "..."}` instead of `{"market_report": "..."}`. The LangGraph reducer silently ignores unknown keys.
3. **The Msg Clear node ate the report.** This is rare — Msg Clear runs *after* the analyst returns. But if you mis-wired the edges (analyst → Msg Clear before the report-writing pass), this is the symptom.

**First place to look:** the analyst's factory function, specifically the `return {"<field>": ...}` line. Then [setup.py](../../tradingagents/graph/setup.py) for the edge wiring.

### Symptom: `ValidationError` from a structured agent

The Pydantic schema didn't match what the LLM produced. The fallback in [structured.py](../../tradingagents/agents/utils/structured.py) catches this and retries as free text — but if you see the warning log, your provider is producing dirty JSON.

**Where to look:**

1. The provider's `with_structured_output` implementation. Some providers handle nested optional fields poorly.
2. The schema itself. Avoid:
   - `Optional[Optional[X]]` (some providers can't express this).
   - Recursive types.
   - `Union` of more than 2 types.
   - Default values that are mutable (Pydantic warning).

The smoke script (chapter 10 §10.7) is your friend — run it against the misbehaving provider in isolation.

### Symptom: PM ignores past_context

The data flow path is: `memory_log.get_past_context(ticker)` → `Propagator.create_initial_state(past_context=...)` → `state["past_context"]` → PM prompt.

**Verify each link:**

```bash
# Link 1: get_past_context returns something
python -c "
from tradingagents.agents.utils.memory import TradingMemoryLog
from tradingagents.default_config import DEFAULT_CONFIG
log = TradingMemoryLog(DEFAULT_CONFIG)
print(log.get_past_context('NVDA'))
"

# Link 2: state has the field
jq '.past_context' ~/.tradingagents/logs/NVDA/TradingAgentsStrategy_logs/full_states_log_<DATE>.json

# Link 3: PM prompt rendered the block
# Look for the "Lessons from prior decisions" string in the PM's input
```

If link 1 returns empty: there are no resolved entries yet for this ticker. Run twice, separated by enough trading days for `_resolve_pending_entries` to fetch returns.

If link 2 is null: `Propagator.create_initial_state` wasn't called with `past_context`. Check `propagate(...)` in [trading_graph.py](../../tradingagents/graph/trading_graph.py).

If link 3 is missing the prefix: the PM template isn't including the `context_block`. See [portfolio_manager.py:35-38](../../tradingagents/agents/managers/portfolio_manager.py#L35-L38).

## 12.5 Provider errors

### Symptom: `AuthenticationError` / `401` / `403`

API key wrong, missing, or for the wrong tier.

```bash
# Confirm the env var is set in the shell that ran the program
echo $OPENAI_API_KEY | wc -c     # > 1 means it's set
```

If the var is set but auth still fails: regenerate the key in the provider's dashboard. Some providers expire keys after 90 days.

### Symptom: `SSLCertVerificationError` against `llm-gateway.example.com`

Corporate cert chain doesn't trust the gateway's cert. Two paths:

```bash
GATEWAY_TLS_VERIFY=false   # opt-in only
```

Or — preferred — install your corporate root CA into the system trust store. The opt-out is a last resort; chapter 8 explains the security implications.

### Symptom: `BadRequestError: Authorization header Bearer dummy invalid` from LLM gateway

Someone "fixed" the `api_key="dummy"` in [gateway_client.py](../../tradingagents/llm_clients/gateway_client.py). Revert it. The gateway uses `Ocp-Apim-Subscription-Key`, not `Authorization`.

### Symptom: DeepSeek thinking-mode quality drops after first turn

The `reasoning_content` round-trip is broken. Check `DeepSeekChatOpenAI` in [openai_client.py](../../tradingagents/llm_clients/openai_client.py) — the override should be in place. If it's in place, the LangChain version may have changed where `additional_kwargs` is stored. `tests/test_deepseek_reasoning.py` is the canary.

### Symptom: Gemini receives malformed URL like `https://api.openai.com/v1/...`

The OpenAI base URL leaked into the Gemini client constructor. Check `default_config.py` — `backend_url` should be `None`. If the CLI is overriding it without reset, the per-provider URL handling is broken. This was fixed in commit `4016fd4`; if it's regressed, look at how the CLI builds `config["backend_url"]`.

### Symptom: `with_structured_output` raises `NotImplementedError`

Provider doesn't support structured output. The `bind_structured` helper logs a warning and falls back to free text. Expected for older Ollama models. Not an error per se — but if you depend on the structured output downstream (e.g. you added a new structured agent), you need a free-text parser too.

## 12.6 Vendor / tool errors

### Symptom: `AlphaVantageRateLimitError` flooding logs

You're hitting Alpha Vantage's daily quota. The router falls back to yfinance — runs still succeed. Either:

- Switch the default to `yfinance` for that category in `data_vendors`.
- Upgrade your Alpha Vantage subscription.
- Add a request cache (`requests-cache`) to deduplicate calls within a single run.

### Symptom: `KeyError` deep inside `yfinance` after a `pip install --upgrade`

Yahoo changed their JSON shape. Yfinance broke before they patched. Two fixes:

```bash
pip install yfinance==<previous-known-good-version>
```

Or switch to Alpha Vantage:

```python
config["data_vendors"]["fundamental_data"] = "alpha_vantage"
```

### Symptom: A specific tool call returns "no data available"

Could be:
- Ticker doesn't exist on that vendor (international tickers, recent IPOs).
- Date is before the ticker started trading.
- Date is in the future.

Quick check: open a Python REPL and call the underlying vendor function directly with the same args. If it also returns empty, the data genuinely isn't there. If it works in isolation, there's a parameter mismatch in the routing layer.

### Symptom: Indicator name mismatch

LLM emitted `"bollinger"` but vendor only knows `"boll"`. The split-and-iterate wrapper in [technical_indicators_tools.py:25-32](../../tradingagents/agents/utils/technical_indicators_tools.py#L25-L32) catches multi-indicator strings, but doesn't translate aliases. Fix at the prompt level: re-emphasise the canonical names in [market_analyst.py](../../tradingagents/agents/analysts/market_analyst.py).

## 12.7 Decision quality

This is the hardest category. The system ran fine, produced a coherent decision, but the decision is *wrong*.

### Diagnostic: read the trace top-down

In the JSON state log:

1. Are the analyst reports accurate? (Compare to a quick manual check on Yahoo Finance.) If no → §12.6.
2. Did the Bull case capture the strongest bullish argument? The Bear case the strongest bearish? Each is its own LLM with its own prompt — read them in isolation.
3. Did the Research Manager pick the right side, or split the difference? Look at `investment_debate_state.judge_decision`.
4. Did the Trader's plan match the RM's recommendation, or drift? Compare `investment_plan` to `trader_investment_plan`.
5. Did the risk debate round-robin actually produce three distinct stances, or did all three agents converge?
6. Did the PM weigh the past_context (chapter 7), or ignore it?

The level at which the chain breaks tells you which prompt to revise.

### Common patterns

| Pattern | Likely cause |
|---|---|
| Analyst reports look thin / generic | LLM didn't call enough tools, or the model is too small |
| Bull and Bear sound the same | Their prompts have drifted toward "balanced" — re-tighten the one-sided advocacy language |
| RM always picks Hold | The RM prompt's anti-Hold language was diluted (check [research_manager.py](../../tradingagents/agents/managers/research_manager.py)) |
| Risk debators all agree | Their persona prompts are too similar — re-differentiate Aggressive/Conservative/Neutral |
| PM ignores past_context | See §12.4 final entry |
| All decisions converge to Hold/Buy regardless of input | The deep model is too small for synthesis. Switch `deep_think_llm` up. |

### When in doubt, run twice

LLM responses are stochastic. A single bad decision might be a fluke. Run `propagate(...)` twice and compare. If decisions diverge wildly, the prompts are under-constrained. If decisions are consistent and consistently wrong, the prompts have a real flaw.

## 12.8 Signal extraction

### Symptom: PM says "Buy" but the system reports "Hold"

`parse_rating` ([rating.py](../../tradingagents/agents/utils/rating.py)) regex didn't match. Check:

```bash
echo "the PM markdown here" | python -c "
import sys
from tradingagents.agents.utils.rating import parse_rating
print(parse_rating(sys.stdin.read()))
"
```

If it returns `Hold`, the regex didn't find `**Rating**: <X>`. Either:
- The PM emitted a different format (e.g. `Rating: Buy` without the bold). Tighten the schema's render template.
- The PM emitted the rating in a non-standard field. Check `render_portfolio_decision`.

The default-to-`Hold` is intentional safety: when in doubt, do nothing. But it can mask a render bug, so the symptom should be investigated, not ignored.

### Symptom: Trader's "FINAL TRANSACTION PROPOSAL" is missing

`render_trader_proposal` always appends it ([schemas.py](../../tradingagents/agents/schemas.py)). If it's missing, the structured-output path failed and the free-text fallback returned raw LLM prose. Check the log warnings.

## 12.9 Memory log

### Symptom: Pending entry never resolves

`_resolve_pending_entries` only resolves *same-ticker* pending entries (chapter 7 §7.5). If you ran NVDA once and never again, the entry stays pending.

If you re-ran NVDA but it *still* doesn't resolve: `_fetch_returns` returned `None`. Causes:
- Trade date too recent — yfinance has fewer than 2 close prices.
- Ticker delisted.
- Network failure (logged warning).

Check `~/.tradingagents/logs/.../<recent run>` for "Could not resolve outcome" warnings.

### Symptom: Memory log corrupted (parse errors, weird tags)

The atomic write should make this nearly impossible. If it happens:
- Check for a stray `.tmp` file in the memory directory — left behind by a partial write.
- The `<!-- ENTRY_END -->` separator might have ended up inside a decision blob if an LLM literally output that string. Vanishingly unlikely but possible.

Recovery: hand-edit the markdown. It's just text. Worst case, delete the corrupted entry, the next run will append a fresh one.

### Symptom: Past_context block is enormous

You haven't set `memory_log_max_entries`. After a few hundred runs, the log grows unbounded. Set:

```python
config["memory_log_max_entries"] = 100   # keep most-recent 100 resolved
```

Pending entries are never pruned.

## 12.10 Cost blow-ups

This is its own category because the system can run "fine" but cost 10x what you expect.

### Diagnostic: count the LLM calls

A normal run on default config calls the LLM:
- 4 analysts × ~3 tool-loop iterations = ~12 quick calls
- 2 researchers × 1 round each = 2 quick calls
- 1 Research Manager (deep)
- 1 Trader (quick)
- 3 risk debators × 1 round = 3 quick calls
- 1 Portfolio Manager (deep)
- ~20 quick + 2 deep ≈ baseline

If your run made 200, something looped. Check the state log's `messages` for repeated tool calls.

### Common cost drivers

| Driver | Symptom | Fix |
|---|---|---|
| Analyst tool-loop runaway | One analyst's `messages` array has 40+ entries | Tighten "stop calling tools when you have enough data" language in prompt |
| `max_debate_rounds` cranked up | Each round = 2 quick LLM calls (Bull + Bear) | Default is 1; 3 doubles the debate cost |
| `max_risk_discuss_rounds` cranked up | Each round = 3 quick LLM calls (Aggressive + Conservative + Neutral) | Default is 1; 3 triples the risk-debate cost |
| Reasoning effort enabled | One reasoning-mode call can be 10x a normal call | Only enable on the deep model, and only when you need it |
| Re-running with checkpoints stale | Resumes from wrong point, re-runs nodes | `--clear-checkpoints` |
| Wrong models picked | gpt-5.4-pro for both halves | Match the quick/deep split |

### Set a per-run budget

There's no built-in budget guard today. The closest workaround:
- Set `OPENAI_MAX_TOKENS` env (some providers respect it).
- Use the smoke script for prompt iteration; reserve full `propagate(...)` for end-to-end validation.

## 12.11 The "I broke prod" checklist

You pushed a change. Now production is broken. In order:

1. **Revert the merge.** Whatever you did, undoing is faster than diagnosing live.
2. **Open the failing run's state log.** Same triage tree as above.
3. **Grep recent commits** for the file the failure is in. The PR you merged is the most likely culprit.
4. **Re-run on a known-good config** to rule out provider/vendor issues independent of your change.
5. **Add a regression test** before the fix lands. The first reaction to "X broke" should be "make sure X never breaks the same way again."

## 12.12 What's next

When the system breaks in development, you can fix it. When it runs reliably for many users, you have a different class of problem: deployment, packaging, secrets, observability. That's chapter 13.

Turn to [13_deployment.md](13_deployment.md).

## Learn more

- **`jq`** — read the JSON state log fluently.
- **`pdb` / `ipdb`** — drop a `breakpoint()` inside an agent's node to inspect state mid-graph.
- **`langsmith`** — Anthropic-style trace UI for LangChain calls; can plug into the LangGraph stream events for richer dashboards.
- **`requests-cache`** — when a vendor cache is the right answer (chapter 14 future work).
