# Internal LLM Gateway — Usage Notes

This project routes both **Claude** and **OpenAI GPT** calls through **an internal LLM Gateway** instead of `api.anthropic.com` / `api.openai.com`. Use
this file as LLM context when asking for help with auth, provider wiring, or
new code that talks to either backend in this repo.

## TL;DR (Anthropic / Claude backend)

- **Provider key in CLI / config:** `gateway_anthropic`
- **Endpoint:** `https://llm-gateway.example.com/Anthropic`
- **Auth:** custom header `Ocp-Apim-Subscription-Key` (NOT `x-api-key`)
- **Env var the code reads:** `LLM_GATEWAY_KEY`
- **Anthropic SDK `api_key` arg:** the literal string `"dummy"` (gateway ignores it)
- **`anthropic-version` header:** `vertex-2023-10-16` (Vertex-backed)
- **TLS:** corporate cert chain may not validate — set `GATEWAY_TLS_VERIFY=false` if you hit `SSLCertVerificationError`

## TL;DR (OpenAI / GPT backend)

- **Provider key in CLI / config:** `gateway_openai`
- **Endpoint:** `https://llm-gateway.example.com/OpenAI` (the SDK posts to `<base>/chat/completions`)
- **Auth:** same `Ocp-Apim-Subscription-Key` header + `LLM_GATEWAY_KEY` (NOT a Bearer key)
- **OpenAI SDK `api_key` arg:** the literal string `"dummy"`
- **API style:** standard **Chat Completions**, NOT the Responses API
- **`reasoning_effort`:** GPT-5.5 supports `none` / `low` / `medium` (default) / `high` / `xhigh`; `xhigh` is the deepest level. `minimal` / `max` are rejected (`400`).
- **TLS:** same `GATEWAY_TLS_VERIFY=false` escape hatch applies
- **Override:** set `GATEWAY_OPENAI_BASE_URL` to point at a different gateway path
- **Models:** list via `GET /openai/v1/models`. `gpt-5.5` is the newest GPT
  (there is **no** `gpt-5.5-pro`; the only `-pro` is `o3-pro`). Common IDs:
  `gpt-5.5`, `gpt-5.4`, `gpt-5.4-mini`, `gpt-5.4-nano`, `gpt-5-mini`, `o3`, `o4-mini`.

> Note: a plain-Bearer request to `https://llm-gateway.example.com/openai/v1/chat/completions`
> returns `404 Resource not found`. The gateway only serves the chat route
> behind the `Ocp-Apim-Subscription-Key` header at `/openai/chat/completions`,
> which is what `base_url=https://llm-gateway.example.com/OpenAI` resolves to.

## Why this exists

The gateway is API-shape-compatible with Anthropic but has a non-standard
auth scheme. The standard Anthropic client (`provider="anthropic"`) sends
`x-api-key` to `api.anthropic.com`, which rejects a gateway subscription key
with `401 invalid x-api-key`. The gateway needs:

- a different base URL,
- a different auth header,
- a `user` header for cost attribution,
- a pinned `anthropic-version`.

All of these quirks are isolated in `tradingagents/llm_clients/gateway_client.py`
(class `GatewayAnthropicClient`) so the generic `AnthropicClient` stays clean.

## Reference: raw SDK call

The canonical gateway-provided pattern (use this as the ground truth when in doubt):

```python
from anthropic import Anthropic
import httpx, os

url = "https://llm-gateway.example.com/Anthropic"
model_name = "claude-sonnet-4"
headers = {
    "Ocp-Apim-Subscription-Key": os.getenv("LLM_GATEWAY_KEY"),
    "user": os.getlogin(),
    "anthropic-version": "vertex-2023-10-16",
}

client = Anthropic(
    base_url=url,
    api_key="dummy",                       # gateway ignores this
    http_client=httpx.Client(verify=False),  # only if corp CA isn't trusted
    default_headers=headers,
)

response = client.messages.create(
    model=model_name,
    max_tokens=1024,
    temperature=0.7,
    system="You are a helpful assistant.",
    messages=[{"role": "user", "content": "hello"}],
)
```

## How this repo wires it up

1. **`.env`** holds the secret:

   ```
   LLM_GATEWAY_KEY=<subscription key>
   GATEWAY_TLS_VERIFY=false        # optional, only if SSL verify fails
   ```

   `LLM_GATEWAY_KEY` is the only name the code recognizes. If your office
   gives you the key under another name (e.g. `LLM_API_KEY`), alias it.

2. **CLI selection:** at the `python -m cli.main analyze` prompt, pick
   **"Gateway Anthropic (Internal Gateway)"**. This sets
   `config["llm_provider"] = "gateway_anthropic"`.

3. **Factory dispatch:** `tradingagents/llm_clients/factory.py` routes
   `provider="gateway_anthropic"` to `GatewayAnthropicClient`, which:
   - forces `api_key="dummy"`,
   - injects the three required headers,
   - resolves the username via `os.getlogin()` (with a `getpass.getuser()` fallback for service contexts),
   - if `GATEWAY_TLS_VERIFY=false`, swaps in `_InsecureChatAnthropic` — a `ChatAnthropic` subclass that overrides the cached `_client` / `_async_client` properties to inject `httpx.Client(verify=False)`. (LangChain builds its own httpx client internally, so this override is the only injection point.)

4. **Models:** use any Claude model the gateway exposes, e.g.
   `claude-sonnet-4`, `claude-opus-4`, `claude-haiku-4-5`. Names match
   Anthropic's; the gateway proxies them through Vertex.

## Design patterns to follow when extending

- **Don't pollute `AnthropicClient`** with gateway-specific kwargs. Keep gateway
  quirks in `gateway_client.py`. (Same isolation pattern as `DeepSeekChatOpenAI`
  for DeepSeek's thinking-mode quirks — see commit `7e9e7b8`.)
- **Never hardcode the subscription key.** Always read `LLM_GATEWAY_KEY`
  from env. Fail loudly with a clear message if it's missing.
- **Never set `verify=False` by default.** It must be opt-in via
  `GATEWAY_TLS_VERIFY=false`. Defaulting to insecure TLS is a security regression.
- **Don't leak `base_url` across providers.** A bug fixed in commit
  `4016fd4` was exactly this — OpenAI's `base_url` was leaking into other
  provider clients. Each provider client owns its own `base_url`.
- **`api_key="dummy"` is intentional.** Don't "fix" it by reading another
  env var; the gateway authenticates via the subscription header, and the
  Anthropic SDK requires *some* non-empty value in `api_key`.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `401 invalid x-api-key` | Provider is `anthropic`, not `gateway_anthropic` | Pick "Gateway Anthropic (Internal Gateway)" at the prompt |
| `RuntimeError: ... LLM_GATEWAY_KEY ...` | Env var not set / not loaded | Add to `.env`, restart the shell |
| `SSLCertVerificationError` | Corporate CA not in Python's trust store | Set `GATEWAY_TLS_VERIFY=false` in `.env` |
| `OSError` in `os.getlogin()` (service contexts) | No controlling terminal | Already handled — falls back to `getpass.getuser()` |
| 403 / quota errors | Subscription key valid but no access to that model | Ask LLM Gateway Ops to grant model access |

## Security

- `.env` must stay in `.gitignore`. The subscription key is a credential.
- If the key is ever pasted into a chat / log / PR, rotate it through the gateway's key portal
  LLM Gateway Ops.
- Prefer leaving `GATEWAY_TLS_VERIFY` unset (i.e. verify on). Only flip it off
  when you've confirmed the cert chain issue is on your machine, not the
  gateway.
