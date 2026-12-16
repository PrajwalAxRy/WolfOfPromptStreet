"""Internal LLM Gateway clients (Anthropic- and OpenAI-compatible endpoints).

A single gateway subscription key (``LLM_GATEWAY_KEY``) fans out to multiple
backends behind The gateway (an Azure API Management front door):

  - Claude (Opus / Sonnet / Haiku) at https://llm-gateway.example.com/Anthropic
  - OpenAI GPT models           at https://llm-gateway.example.com/OpenAI

Both backends are API-shape-compatible with their upstream providers but
share the same non-standard auth scheme:

  - Authorization: Bearer dummy           (real auth lives in custom header)
  - Ocp-Apim-Subscription-Key: <key>      (the actual subscription key)
  - user: <username>                      (caller identity for cost attribution)
  - anthropic-version: vertex-2023-10-16  (Anthropic backend only; Vertex-backed)

All gateway-specific quirks (custom headers, base URL, dummy api_key) live here
so the generic AnthropicClient / OpenAIClient stay clean. Same isolation
pattern as DeepSeekChatOpenAI for DeepSeek's thinking-mode quirks.

TLS note: the gateway's sample script disables cert verification (httpx.Client(
verify=False)) defensively for machines whose corporate trust store doesn't
include the gateway's cert chain. We don't disable verification by default —
if you hit an SSLCertVerificationError, set GATEWAY_TLS_VERIFY=false in your env.
"""

from __future__ import annotations

import getpass
import os
from typing import Any, Optional

from .anthropic_client import NormalizedChatAnthropic
from .base_client import BaseLLMClient
from .openai_client import NormalizedChatOpenAI
from .validators import validate_model

_GATEWAY_BASE_URL = "https://llm-gateway.example.com/Anthropic"
# OpenAI-compatible backend on the same gateway. Overridable via env in case
# the gateway exposes the OpenAI route under a different path/version.
_GATEWAY_OPENAI_BASE_URL = "https://llm-gateway.example.com/OpenAI"
_OPENAI_BASE_URL_ENV_VAR = "GATEWAY_OPENAI_BASE_URL"
_ANTHROPIC_VERSION = "vertex-2023-10-16"
_KEY_ENV_VAR = "LLM_GATEWAY_KEY"
_TLS_VERIFY_ENV_VAR = "GATEWAY_TLS_VERIFY"

# Forwarded from user config to ChatAnthropic. Mirrors AnthropicClient's
# passthrough list, but excludes api_key (we always force it to "dummy")
# and http_client (we route TLS config through default_headers + the
# GATEWAY_TLS_VERIFY escape hatch instead).
_PASSTHROUGH_KWARGS = (
    "timeout", "max_retries", "max_tokens",
    "callbacks", "effort", "streaming",
)

# Forwarded from user config to ChatOpenAI for the gateway's OpenAI backend.
# Excludes api_key (forced to "dummy") and http_client (managed via the
# GATEWAY_TLS_VERIFY escape hatch).
_OPENAI_PASSTHROUGH_KWARGS = (
    "timeout", "max_retries", "reasoning_effort", "callbacks", "streaming",
)


def _current_user() -> str:
    """Best-effort caller identity for the `user` header.

    os.getlogin() is the recommended call but raises in some service
    contexts (no controlling terminal). getpass falls back to USERNAME / USER.
    """
    try:
        return os.getlogin()
    except OSError:
        return getpass.getuser()


def _tls_verify_disabled() -> bool:
    """True when the user has set GATEWAY_TLS_VERIFY to a falsey string."""
    return os.environ.get(_TLS_VERIFY_ENV_VAR, "").lower() in ("0", "false", "no")


class _InsecureChatAnthropic(NormalizedChatAnthropic):
    """ChatAnthropic variant that disables TLS cert verification.

    Only used when GATEWAY_TLS_VERIFY=false. langchain_anthropic builds its own
    httpx.Client internally inside _client / _async_client, so the only way
    to inject verify=False is to override those cached_property hooks.
    """

    @property
    def _client(self):
        import anthropic
        import httpx
        params = dict(self._client_params)
        params["http_client"] = httpx.Client(verify=False)
        return anthropic.Client(**params)

    @property
    def _async_client(self):
        import anthropic
        import httpx
        params = dict(self._client_params)
        params["http_client"] = httpx.AsyncClient(verify=False)
        return anthropic.AsyncClient(**params)


class GatewayAnthropicClient(BaseLLMClient):
    """Client for Claude models served via an internal LLM Gateway."""

    def __init__(self, model: str, base_url: Optional[str] = None, **kwargs):
        super().__init__(model, base_url, **kwargs)
        self.provider = "gateway_anthropic"

    def get_llm(self) -> Any:
        self.warn_if_unknown_model()

        api_key = os.environ.get(_KEY_ENV_VAR)
        if not api_key:
            raise RuntimeError(
                f"LLM Gateway requires the {_KEY_ENV_VAR} environment "
                f"variable. Add it to your .env (issued by your LLM "
                f"Gateway Ops team)."
            )

        llm_kwargs: dict[str, Any] = {
            "model": self.model,
            "base_url": self.base_url or _GATEWAY_BASE_URL,
            "api_key": "dummy",
            "default_headers": {
                "Ocp-Apim-Subscription-Key": api_key,
                "user": _current_user(),
                "anthropic-version": _ANTHROPIC_VERSION,
            },
        }

        for key in _PASSTHROUGH_KWARGS:
            if key in self.kwargs:
                llm_kwargs[key] = self.kwargs[key]

        chat_cls = _InsecureChatAnthropic if _tls_verify_disabled() else NormalizedChatAnthropic
        return chat_cls(**llm_kwargs)

    def validate_model(self) -> bool:
        return validate_model("gateway_anthropic", self.model)


class GatewayOpenAIClient(BaseLLMClient):
    """Client for OpenAI GPT models served via an internal LLM Gateway.

    Mirrors GatewayAnthropicClient's auth (subscription-key header + ``api_key=
    "dummy"``) but targets the gateway's OpenAI backend.

    Endpoint selection depends on whether a reasoning effort is requested:

    - **No ``reasoning_effort``:** standard Chat Completions at
      ``<base>/chat/completions``.
    - **``reasoning_effort`` set:** the Responses API at ``<base>/responses``.
      The gateway's Azure GPT-5.x deployments reject the combination of
      *function tools + ``reasoning_effort``* on chat completions with a
      ``400`` ("Function tools with reasoning_effort are not supported ...
      Please use /v1/responses instead"). The analyst agents always bind
      tools, so any reasoning run must go through the Responses API. The
      gateway serves it at ``<base>/responses`` (confirmed ``200``); note
      ``<base>/v1/responses`` is NOT deployed, so we rely on langchain_openai
      posting to ``<base_url>/responses`` with ``use_responses_api=True``.
    """

    def __init__(self, model: str, base_url: Optional[str] = None, **kwargs):
        super().__init__(model, base_url, **kwargs)
        self.provider = "gateway_openai"

    def get_llm(self) -> Any:
        self.warn_if_unknown_model()

        api_key = os.environ.get(_KEY_ENV_VAR)
        if not api_key:
            raise RuntimeError(
                f"LLM Gateway requires the {_KEY_ENV_VAR} environment "
                f"variable. Add it to your .env (issued by your LLM "
                f"Gateway Ops team)."
            )

        base_url = (
            self.base_url
            or os.environ.get(_OPENAI_BASE_URL_ENV_VAR)
            or _GATEWAY_OPENAI_BASE_URL
        )

        llm_kwargs: dict[str, Any] = {
            "model": self.model,
            "base_url": base_url,
            "api_key": "dummy",
            "default_headers": {
                "Ocp-Apim-Subscription-Key": api_key,
                "user": _current_user(),
            },
        }

        for key in _OPENAI_PASSTHROUGH_KWARGS:
            if key in self.kwargs:
                llm_kwargs[key] = self.kwargs[key]

        # When a reasoning effort is requested, switch to the Responses API.
        # The gateway's GPT-5.x deployments 400 on chat completions when
        # function tools and reasoning_effort are combined (which every
        # tool-bound analyst run does); the Responses API at <base>/responses
        # accepts the combination. langchain_openai posts to
        # ``<base_url>/responses`` when ``use_responses_api`` is set.
        if llm_kwargs.get("reasoning_effort"):
            llm_kwargs["use_responses_api"] = True

        # langchain_openai accepts pre-built httpx clients directly, so the
        # GATEWAY_TLS_VERIFY escape hatch is a simple injection here (no subclass
        # needed, unlike the Anthropic path).
        if _tls_verify_disabled():
            import httpx
            llm_kwargs["http_client"] = httpx.Client(verify=False)
            llm_kwargs["http_async_client"] = httpx.AsyncClient(verify=False)

        return NormalizedChatOpenAI(**llm_kwargs)

    def validate_model(self) -> bool:
        return validate_model("gateway_openai", self.model)
