# Chapter 8 — LLM Providers and Routing

> **Where we are:** the agents fetch data (chapter 6), debate, decide, remember (chapter 7). Every "ask the model" call has been hand-waved as `llm.invoke(...)`. There are at least nine providers behind that line.
>
> **Where we're going by the end of this chapter:** you'll know how the provider abstraction is structured, why we pick LangChain wrappers over raw SDKs, how a new provider gets added, and why two providers (DeepSeek and The gateway) need their own subclasses. You'll also know the structured-output story end to end.

## 8.1 The factory

Everything funnels through `create_llm_client(provider, model, base_url, **kwargs)` ([factory.py:11](../../tradingagents/llm_clients/factory.py#L11)). It returns a `BaseLLMClient` whose `.get_llm()` method gives you the LangChain chat model.

```python
def create_llm_client(provider, model, base_url=None, **kwargs):
    p = provider.lower()
    if p in _OPENAI_COMPATIBLE:
        from .openai_client import OpenAIClient
        return OpenAIClient(model, base_url, provider=p, **kwargs)
    if p == "anthropic":      ...
    if p == "gateway_anthropic":  ...
    if p == "google":         ...
    if p == "azure":          ...
    raise ValueError(f"Unsupported LLM provider: {provider}")
```

Five branches — but seven OpenAI-compatible providers collapse into the first one:

```python
_OPENAI_COMPATIBLE = (
    "openai", "xai", "deepseek", "qwen", "glm", "ollama", "openrouter",
)
```

Why these collapse and the others don't: every provider in the tuple speaks the **OpenAI Chat Completions API shape** (POST `/chat/completions` with the same JSON schema). That's a de facto industry standard. Differences are confined to:

- The base URL.
- The auth header value.
- The list of supported models.
- Quirks (DeepSeek's "thinking" round-trip — see §8.5).

Anthropic, Google (Gemini), Azure OpenAI, and the gateway-Anthropic gateway use enough of their own protocol that they get their own LangChain integrations and their own client wrappers.

## 8.2 What a client wrapper actually does

`BaseLLMClient` is small. Its main job is `.get_llm()`, which:

1. Validates the model name against `MODEL_OPTIONS` ([model_catalog.py:11](../../tradingagents/llm_clients/model_catalog.py#L11)) and warns (not raises) if it's unknown — so users can pass new model IDs without a code change.
2. Reads the API key from the right env var (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`, `XAI_API_KEY`, …).
3. Builds the LangChain chat model (`ChatOpenAI`, `ChatAnthropic`, `ChatGoogleGenerativeAI`, …) with the right kwargs.
4. Returns it.

Why a custom wrapper instead of constructing `ChatOpenAI` directly at the call site? Three reasons:

- **No leaks.** Every previous attempt to "just construct it inline" let provider-specific defaults leak. The clearest example: commit `4016fd4` fixes a regression where OpenAI's `https://api.openai.com/v1` `base_url` was being forwarded into the Gemini client, producing malformed request URLs. The wrapper layer is where we enforce isolation.
- **Lazy imports.** Import-side-effect hell. `langchain_anthropic` brings in `anthropic` which probes for credentials; `langchain_google_genai` brings in proto stubs. The factory's lazy import ensures simply running `pytest` doesn't pull in every SDK or fail when an unrelated provider's key is missing.
- **One place to add reasoning kwargs.** `effort`, `reasoning_effort`, `thinking_level` — each provider names them differently. The wrapper translates a uniform external API into the right kwarg.

## 8.3 The model catalog

`MODEL_OPTIONS` ([model_catalog.py:11](../../tradingagents/llm_clients/model_catalog.py#L11)) is a `dict[provider, dict["quick"|"deep", list[(label, model_id)]]]`. The CLI uses it to render the model picker; `get_known_models()` builds the validator's allow-list.

Snippet for OpenAI:

```python
"openai": {
    "quick": [
        ("GPT-5.4 Mini - Fast, strong coding and tool use", "gpt-5.4-mini"),
        ("GPT-5.4 Nano - Cheapest, high-volume tasks",       "gpt-5.4-nano"),
        ("GPT-5.4 - Latest frontier, 1M context",            "gpt-5.4"),
        ("GPT-4.1 - Smartest non-reasoning model",           "gpt-4.1"),
    ],
    "deep": [
        ("GPT-5.4 - Latest frontier, 1M context",            "gpt-5.4"),
        ("GPT-5.2 - Strong reasoning, cost-effective",       "gpt-5.2"),
        ...
    ],
},
```

The split into `"quick"` and `"deep"` mirrors the agent design (chapter 5): analysts and debators get the quick model; Research Manager and Portfolio Manager get the deep one. The catalog labels are descriptive prose so the CLI can show the user what they're picking, not just a model ID.

`Custom model ID` is an explicit option for providers (DeepSeek, Qwen, GLM) where new models ship between releases of TradingAgents.

## 8.4 Provider-specific reasoning controls

Three providers expose a "think harder" knob. They name it differently. We surface them through three top-level config keys, gated in `_get_provider_kwargs` ([trading_graph.py:133](../../tradingagents/graph/trading_graph.py#L133)):

| Provider | Config key | Forwarded as |
|---|---|---|
| Google | `google_thinking_level` | `thinking_level="high"` |
| OpenAI | `openai_reasoning_effort` | `reasoning_effort="medium"` |
| Anthropic | `anthropic_effort` | `effort="high"` |

All default to `None` (off). When set, only the matching provider's kwarg is forwarded; the others are ignored. **You must not let one provider's reasoning kwarg leak into another's constructor** — the wrappers explicitly enumerate the kwargs they accept ([gateway_client.py:41-44](../../tradingagents/llm_clients/gateway_client.py#L41-L44)).

When to turn these on: the deep LLM is the synthesiser (Research Manager, Portfolio Manager). Higher reasoning effort there directly improves decision quality. Setting it on the quick LLM (analysts) usually isn't worth the cost — the analysts are mostly summarising tool output, not solving problems.

## 8.5 The DeepSeek quirk

DeepSeek's "reasoner" model returns a separate `reasoning_content` field alongside the regular `content`. If you don't preserve it correctly across multi-turn conversations, the model loses its chain of thought between turns and quality degrades.

We isolate the fix in `DeepSeekChatOpenAI` ([openai_client.py](../../tradingagents/llm_clients/openai_client.py)) — a subclass of `ChatOpenAI` that:

1. On the response, surfaces `reasoning_content` from the additional metadata.
2. On the next request, includes it in the right place so DeepSeek can continue its prior reasoning.

The generic `OpenAIClient` constructs `DeepSeekChatOpenAI` only when `provider == "deepseek"`. For every other OpenAI-compatible provider, plain `NormalizedChatOpenAI` is used. This is the model for handling provider quirks: **isolate them in a subclass; never pollute the generic client.**

Commit `7e9e7b8` introduced this; before it, DeepSeek thinking-mode chats degraded after the first turn.

## 8.6 The internal LLM gateway

Full context in [docs/providers/gateway.md](../providers/gateway.md). Summary:

- **Endpoint.** `https://llm-gateway.example.com/Anthropic`. Anthropic-API-shape compatible.
- **Auth.** Custom header `Ocp-Apim-Subscription-Key: <key>`, **not** the standard `x-api-key`. Reads `LLM_GATEWAY_KEY` from env. The `api_key` arg passed to `ChatAnthropic` is the literal string `"dummy"` (the SDK requires *something* there). **Do not "fix" this** — the gateway ignores the `Authorization: Bearer` header entirely, and the dummy keeps the SDK happy.
- **Identity header.** A `user: <username>` header is included for cost attribution; `_current_user()` ([gateway_client.py:47](../../tradingagents/llm_clients/gateway_client.py#L47)) tries `os.getlogin()` first and falls back to `getpass.getuser()` for headless contexts.
- **Anthropic version pin.** `anthropic-version: vertex-2023-10-16` — the gateway is Vertex-backed and locked to that protocol version.

### TLS verification opt-out

The gateway's TLS chain isn't always trusted by corporate machines. the gateway's sample script disables verification globally; we do not. Instead:

```bash
GATEWAY_TLS_VERIFY=false   # opt-in only, never the default
```

When set, the factory swaps in `_InsecureChatAnthropic` ([gateway_client.py:64](../../tradingagents/llm_clients/gateway_client.py#L64)) — a subclass that overrides LangChain's cached `_client` / `_async_client` properties to construct `httpx.Client(verify=False)`. Why override there?

- LangChain's `ChatAnthropic` builds the httpx client *internally* inside the `cached_property`-decorated `_client` and `_async_client` getters.
- Passing `http_client=httpx.Client(verify=False)` as a constructor arg gets ignored — the cached properties are still re-created on first use.
- The only correct injection point is the property override.

If LangChain's internals change in a future version, this might break — and the test for it (`tests/test_gateway_client.py`) is the canary.

**Never default to insecure TLS.** A dev who hits an SSL error and wants to make it go away can opt in; users who haven't asked for it shouldn't get a quietly weakened connection.

## 8.7 Structured output across providers

`Research Manager`, `Trader`, and `Portfolio Manager` all bind a Pydantic schema via `with_structured_output(...)` and fall back to free-text on failure. That contract lives in [structured.py](../../tradingagents/agents/utils/structured.py):

```python
def bind_structured(llm, schema, agent_name):
    try:
        return llm.with_structured_output(schema)
    except (NotImplementedError, AttributeError):
        # Provider doesn't support it — log and use free-text generation
        return None

def invoke_structured_or_freetext(structured_llm, plain_llm, prompt, render, agent_name):
    if structured_llm is not None:
        try:
            result = structured_llm.invoke(prompt)
            return render(result)
        except Exception:
            # Transient or malformed-JSON failure — single retry as free text
            ...
    response = plain_llm.invoke(prompt)
    return response.content
```

Two distinct fallback regimes:

- **Bind-time fallback** (`NotImplementedError`/`AttributeError`): the provider doesn't support structured output at all (mostly older Ollama models). The agent uses free-text every call. One warning is logged at agent-creation time.
- **Invoke-time fallback** (`Exception`): the structured call failed once — usually a transient provider issue or a weak model returning malformed JSON. Single retry as free text. Warning is logged per failure.

Under the hood, each provider implements `with_structured_output` differently:

| Provider | Mechanism |
|---|---|
| OpenAI | `response_format={"type": "json_schema", ...}` (strict mode) |
| Anthropic | Forced tool-use with the schema as a tool |
| Google | `response_schema` on the generation config |
| Ollama | Format-string mode (best-effort, weak) |

LangChain hides those differences behind a single API. We rely on that abstraction and don't write per-provider structured-output code.

The render functions ([agents/schemas.py](../../tradingagents/agents/schemas.py)) turn the typed object back into the markdown the rest of the system expects. This is where, e.g., `render_trader_proposal` appends the `FINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL**` footer that the downstream agents expect.

The pipeline never blocks on a weak provider. Even if both structured paths fail, the agent emits free-text and the regex-based parser picks up the rating.

## 8.8 The Azure exception

Azure OpenAI is its own client ([azure_client.py](../../tradingagents/llm_clients/azure_client.py)) because:

- Auth uses an Azure-specific header (`api-key`) and an `api_version` query param.
- The "model" is actually a *deployment name* you pick when provisioning the resource — there's no enumerable list, so the catalog leaves Azure out.
- The endpoint is your tenant-specific URL.

If you have an Azure-hosted GPT-X deployment, this is the integration path. The behaviour after `.get_llm()` is identical to plain OpenAI.

## 8.9 OpenRouter as the catch-all

OpenRouter exposes hundreds of models (many providers, one API). It's in `_OPENAI_COMPATIBLE` because the wire format matches.

Use it when:

- You want a model TradingAgents doesn't natively support.
- You want to A/B test multiple models without setting up multiple provider accounts.

The catalog leaves OpenRouter "fetched dynamically" — the CLI lists models by hitting OpenRouter's `/models` endpoint at picker time.

## 8.10 Adding a new provider

Walk-through for adding "Mistral" (hypothetical):

1. **Decide if it's OpenAI-compatible.** Check Mistral's docs. If yes (it is), add `"mistral"` to `_OPENAI_COMPATIBLE` in [factory.py:6](../../tradingagents/llm_clients/factory.py#L6). One line. **Done with the wrapper.** If not, write `mistral_client.py` mirroring `anthropic_client.py` and add a branch to `create_llm_client`.
2. **Add to the catalog.** New entry in `MODEL_OPTIONS` ([model_catalog.py:11](../../tradingagents/llm_clients/model_catalog.py#L11)) with quick + deep options.
3. **Add provider-specific kwargs** in `_get_provider_kwargs` ([trading_graph.py:133](../../tradingagents/graph/trading_graph.py#L133)) if Mistral has a reasoning knob.
4. **Document the env var** in `.env.example`.
5. **Smoke test** with `python scripts/smoke_structured_output.py mistral` — exercises the three structured agents only, fast and cheap.
6. **Add a CLI prompt** for it in [cli/main.py](../../cli/main.py) — the provider picker is a prompted list.

Steps 1, 2, 3, 4 are mechanical. Step 5 is the only one with real failure modes — a new provider's `with_structured_output` might silently produce bad JSON. The smoke script flags that before you discover it during a 12-minute `propagate(...)` run.

Chapter 11 walks through adding a new vendor (similar shape, fewer steps).

## 8.11 The cost knob

Reminder from chapter 5: switching `deep_think_llm` to a smaller model is **the** cost lever. From a cost perspective:

| Switch | Approx. cost change |
|---|---|
| Default (gpt-5.4 + gpt-5.4-mini) → gpt-5.4-mini for both | -60% |
| Default → claude-haiku-4-5 for quick, claude-sonnet-4-6 for deep | similar to default |
| Default → ollama (local) for both | $0 marginal cost, much slower, weaker quality |
| Default → claude-opus-4-6 for deep | +200% on the synthesis half |

If you're iterating on prompts, the cheap end of this table; if you're producing actual decisions you'll act on, the expensive end.

## 8.12 What's next

We've covered the conceptual stack (chapters 1–3), the design and orchestration (4–5), the data layer (6), the memory layer (7), and the provider layer (8). The actual files are scattered across the tree. The next chapter is the annotated map: every directory, every hot file, where to look for what.

Turn to [09_codebase_tour.md](09_codebase_tour.md).

## Learn more

- **OpenAI Structured Outputs** docs — the `json_schema` strict-mode contract is the gold standard.
- **Anthropic Tool Use** docs — the protocol that LangChain's `with_structured_output` calls into for Claude.
- **Google Gemini `response_schema`** docs — how Pydantic schemas become the constraint.
- **The `langchain_*` per-provider integration READMEs** — short and surprisingly important; these tell you which kwargs each provider actually consumes.
- **OpenRouter** — when you want optionality without writing a new provider client.
