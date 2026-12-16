# TradingAgents — LLM Clients Layer Index

Detailed class/function inventory for `tradingagents/llm_clients/`.

---

## `__init__.py`

Exports: `BaseLLMClient`, `create_llm_client`.

---

## `factory.py` — `create_llm_client`

**Single entry point for all LLM instantiation.**

```python
create_llm_client(provider, model, base_url=None, **kwargs) -> BaseLLMClient
```

Dispatches on `provider` string to the correct client class. Raises `ValueError` for unknown providers.

**OpenAI-compatible providers** (all routed through `OpenAIClient`):
`openai`, `xai`, `deepseek`, `qwen`, `glm`, `ollama`, `openrouter`

**Other providers:** `anthropic` → `AnthropicClient`, `gateway_anthropic` → `GatewayAnthropicClient`, `google` → `GoogleClient`, `azure` → `AzureOpenAIClient`

**When adding a new provider:** add a branch here, create the client file, add to `model_catalog.py`.

---

## `base_client.py` — `BaseLLMClient`

Abstract base class all provider clients must implement.

**Abstract methods:** `get_llm()` → LangChain chat model, `validate_model()` → bool

**Concrete methods:**
- `get_provider_name()` — returns provider string
- `warn_if_unknown_model()` — logs warning if model not in catalog (skipped for `ollama`/`openrouter`)

**Helper:**
- `normalize_content(response)` — flattens list-of-typed-blocks (Responses API / Gemini 3 thinking blocks) to a plain joined string; used by `Normalized*` subclasses

---

## Provider Clients

### `openai_client.py` — `OpenAIClient`

Used for: `openai`, `xai`, `deepseek`, `qwen`, `glm`, `ollama`, `openrouter`

**Classes:**
- `NormalizedChatOpenAI(ChatOpenAI)` — normalises Responses-API typed blocks; defaults `with_structured_output` to `function_calling`
- `DeepSeekChatOpenAI(NormalizedChatOpenAI)` — round-trips `reasoning_content` between turns; raises `NotImplementedError` from `with_structured_output` for `deepseek-reasoner` (no tool_choice support)
- `OpenAIClient(BaseLLMClient)` — picks correct subclass per provider; sets `use_responses_api=True` for native OpenAI

**Helper:** `_input_to_messages(input_)` — normalises list / `ChatPromptValue` / string to message list (needed for DeepSeek thinking-mode propagation)

**Provider config** (`_PROVIDER_CONFIG`): `xai` → `api.x.ai` / `XAI_API_KEY`, `deepseek` → `api.deepseek.com` / `DEEPSEEK_API_KEY`, `qwen` → dashscope / `DASHSCOPE_API_KEY`, `glm` → `api.z.ai` / `ZHIPU_API_KEY`, `openrouter` → `OPENROUTER_API_KEY`, `ollama` → `localhost:11434` / no key

---

### `anthropic_client.py` — `AnthropicClient`

**Classes:**
- `NormalizedChatAnthropic(ChatAnthropic)` — flattens extended-thinking/tool-use typed blocks to plain string
- `AnthropicClient(BaseLLMClient)` — configures `NormalizedChatAnthropic` with timeout, max_retries, api_key, max_tokens, callbacks, http_client, effort

---

### `gateway_client.py` — `GatewayAnthropicClient`

Routes Claude traffic through an internal LLM Gateway (Anthropic-compatible endpoint with custom auth).

**Classes:**
- `_InsecureChatAnthropic(NormalizedChatAnthropic)` — disables TLS cert verification when `GATEWAY_TLS_VERIFY=false`
- `GatewayAnthropicClient(BaseLLMClient)` — adds `Ocp-Apim-Subscription-Key` header, dummy `api_key`, pinned `anthropic-version`

**Constants:** `_GATEWAY_BASE_URL = "https://llm-gateway.example.com/Anthropic"`, key env var: `LLM_GATEWAY_KEY`

---

### `google_client.py` — `GoogleClient`

**Classes:**
- `NormalizedChatGoogleGenerativeAI(ChatGoogleGenerativeAI)` — flattens Gemini 3 typed blocks
- `GoogleClient(BaseLLMClient)` — maps `thinking_level` to Gemini 3 `thinking_level` or Gemini 2.5 `thinking_budget`; workaround: Pro models don't support `minimal`; accepts `api_key` or legacy `google_api_key`

---

### `azure_client.py` — `AzureOpenAIClient`

**Classes:**
- `NormalizedAzureChatOpenAI(AzureChatOpenAI)` — normalises typed-block content
- `AzureOpenAIClient(BaseLLMClient)` — reads `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT_NAME`, `OPENAI_API_VERSION`; `validate_model()` always returns True (arbitrary deployment names)

---

## `model_catalog.py`

Single source of truth for CLI model menus and known-model validation.

**Functions:**
- `get_model_options(provider, mode)` → `[(label, model_id), ...]` for `mode` = `"quick"` or `"deep"`
- `get_known_models()` → `{provider: [model_ids]}` (flattened from `MODEL_OPTIONS`)

**Registered providers in `MODEL_OPTIONS`:**

| Provider | Quick models | Deep models |
|---|---|---|
| `openai` | gpt-5.4 family, gpt-4.1 | gpt-5.4 o-series |
| `anthropic` / `gateway_anthropic` | Claude 4.5/4.6 Haiku/Sonnet | Claude 4.5/4.6 Opus |
| `google` | Gemini 2.5/3 Flash | Gemini 2.5/3/3.1 Pro |
| `xai` | Grok 4 Mini | Grok 4 |
| `deepseek` | deepseek-v3.2 / v4-flash | deepseek-v4 / reasoner |
| `qwen`, `glm`, `ollama` | provider-specific | provider-specific |

OpenRouter and Azure are absent — they accept arbitrary model names.

---

## `validators.py`

- `validate_model(provider, model)` → bool — checks against `get_known_models()`; always True for `ollama`, `openrouter`, or unknown providers
- `VALID_MODELS` — built from `get_known_models()` excluding `ollama` and `openrouter`
