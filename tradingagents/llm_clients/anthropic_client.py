from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from typing import Any, Optional

import anthropic
from langchain_anthropic import ChatAnthropic

from .base_client import BaseLLMClient, normalize_content
from .validators import validate_model

logger = logging.getLogger(__name__)

_PASSTHROUGH_KWARGS = (
    "timeout", "max_retries", "api_key", "max_tokens",
    "callbacks", "http_client", "http_async_client", "effort",
    "streaming",
)

# Wait-and-retry layer for transient transport failures. The Anthropic SDK
# does its own retries, but its backoff is capped at a few seconds, so a
# longer gateway/VPN hiccup still surfaces as APIConnectionError and crashes
# the whole graph run. We add a coarse outer retry that waits ~1 minute
# between attempts so a brief outage self-heals instead of aborting the run.
#
# Both knobs are read from the environment at call time (mirrors the
# GATEWAY_TLS_VERIFY env pattern in gateway_client.py) so they can be tuned without
# code changes.
_RETRY_ATTEMPTS_ENV_VAR = "ANTHROPIC_CONNECTION_RETRY_ATTEMPTS"
_RETRY_WAIT_ENV_VAR = "ANTHROPIC_CONNECTION_RETRY_WAIT_S"
_DEFAULT_RETRY_ATTEMPTS = 10
_DEFAULT_RETRY_WAIT_S = 60.0

# Transport-level failures worth waiting out. We deliberately do NOT retry
# auth/bad-request/rate-limit errors here: those are not fixed by waiting and
# should surface immediately.
_RETRYABLE = (anthropic.APIConnectionError, anthropic.APITimeoutError)


def _retry_attempts() -> int:
    """Total number of attempts (>=1) before giving up; env-overridable."""
    try:
        value = int(os.environ.get(_RETRY_ATTEMPTS_ENV_VAR, _DEFAULT_RETRY_ATTEMPTS))
    except (TypeError, ValueError):
        return _DEFAULT_RETRY_ATTEMPTS
    return max(1, value)


def _retry_wait() -> float:
    """Seconds to wait between attempts; env-overridable."""
    try:
        value = float(os.environ.get(_RETRY_WAIT_ENV_VAR, _DEFAULT_RETRY_WAIT_S))
    except (TypeError, ValueError):
        return _DEFAULT_RETRY_WAIT_S
    return max(0.0, value)


def _notify_retry(exc: BaseException, wait: float, next_attempt: int, attempts: int) -> None:
    """Surface a connection-error retry to the user and the logs.

    During a multi-stock / batch run a silent 60s pause looks like a hang, so
    we print a clear, distinctive line to stderr (visible whether or not the
    Rich CLI ``Live`` display is active, and in plain script runs) in addition
    to the structured log warning. stderr keeps this out of the CLI's stdout
    ``Live`` region while staying decoupled from the CLI layer.
    """
    minutes = wait / 60.0
    when = f"{minutes:.0f} min" if wait >= 60 and minutes == int(minutes) else f"{wait:.0f}s"
    message = (
        f"[Anthropic/Gateway] Connection error: {exc}. "
        f"Will wait {when} and retry (attempt {next_attempt}/{attempts})."
    )
    print(message, file=sys.stderr, flush=True)
    logger.warning(
        "Anthropic connection error (%s); waiting %.0fs then retrying "
        "(attempt %d/%d)",
        exc, wait, next_attempt, attempts,
    )


class NormalizedChatAnthropic(ChatAnthropic):
    """ChatAnthropic with normalized content output and connection retry.

    Claude models with extended thinking or tool use return content as a
    list of typed blocks. This normalizes to string for consistent
    downstream handling.

    Additionally, ``_generate``/``_agenerate`` (the single chokepoint every
    invocation path funnels through) are wrapped so a transient
    ``APIConnectionError``/``APITimeoutError`` waits and retries instead of
    crashing the run.
    """

    def invoke(self, input, config=None, **kwargs):
        return normalize_content(super().invoke(input, config, **kwargs))

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        attempts = _retry_attempts()
        wait = _retry_wait()
        for i in range(attempts):
            try:
                return super()._generate(
                    messages, stop=stop, run_manager=run_manager, **kwargs
                )
            except _RETRYABLE as exc:
                if i == attempts - 1:
                    raise
                _notify_retry(exc, wait, i + 2, attempts)
                time.sleep(wait)

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        attempts = _retry_attempts()
        wait = _retry_wait()
        for i in range(attempts):
            try:
                return await super()._agenerate(
                    messages, stop=stop, run_manager=run_manager, **kwargs
                )
            except _RETRYABLE as exc:
                if i == attempts - 1:
                    raise
                _notify_retry(exc, wait, i + 2, attempts)
                await asyncio.sleep(wait)


class AnthropicClient(BaseLLMClient):
    """Client for Anthropic Claude models."""

    def __init__(self, model: str, base_url: Optional[str] = None, **kwargs):
        super().__init__(model, base_url, **kwargs)

    def get_llm(self) -> Any:
        """Return configured ChatAnthropic instance."""
        self.warn_if_unknown_model()
        llm_kwargs = {"model": self.model}

        if self.base_url:
            llm_kwargs["base_url"] = self.base_url

        for key in _PASSTHROUGH_KWARGS:
            if key in self.kwargs:
                llm_kwargs[key] = self.kwargs[key]

        return NormalizedChatAnthropic(**llm_kwargs)

    def validate_model(self) -> bool:
        """Validate model for Anthropic."""
        return validate_model("anthropic", self.model)
