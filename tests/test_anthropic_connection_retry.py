"""Tests for NormalizedChatAnthropic connection-error wait-and-retry.

A transient APIConnectionError / APITimeoutError from the Anthropic SDK (or
the LLM gateway, which subclasses NormalizedChatAnthropic) should be waited
out and retried rather than crashing the whole graph run. These tests patch
``time.sleep`` so they run instantly and monkeypatch the parent
``ChatAnthropic._generate`` to simulate transport failures.
"""

import anthropic
import httpx
import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from tradingagents.llm_clients import anthropic_client
from tradingagents.llm_clients.anthropic_client import NormalizedChatAnthropic


def _conn_error() -> anthropic.APIConnectionError:
    request = httpx.Request("POST", "https://llm-gateway.example.com/Anthropic/v1/messages")
    return anthropic.APIConnectionError(request=request)


def _ok_result() -> ChatResult:
    return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])


def _client() -> NormalizedChatAnthropic:
    return NormalizedChatAnthropic(model="claude-sonnet-4-6", api_key="placeholder")


@pytest.mark.unit
class TestAnthropicConnectionRetry:
    def test_default_attempts_is_ten(self, monkeypatch):
        """With no env override the default is 10 attempts."""
        monkeypatch.delenv("ANTHROPIC_CONNECTION_RETRY_ATTEMPTS", raising=False)
        assert anthropic_client._retry_attempts() == 10

    def test_retries_then_succeeds(self, monkeypatch):
        """One transient failure is waited out and the retry succeeds."""
        monkeypatch.setenv("ANTHROPIC_CONNECTION_RETRY_ATTEMPTS", "3")
        sleeps: list[float] = []
        monkeypatch.setattr(anthropic_client.time, "sleep", lambda s: sleeps.append(s))

        calls = {"n": 0}

        def fake_generate(self, messages, stop=None, run_manager=None, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise _conn_error()
            return _ok_result()

        monkeypatch.setattr(ChatAnthropic, "_generate", fake_generate)

        result = _client()._generate([HumanMessage(content="hi")])

        assert calls["n"] == 2            # failed once, retried once
        assert len(sleeps) == 1           # slept exactly once before the retry
        assert result.generations[0].message.content == "ok"

    def test_emits_user_visible_retry_notice(self, monkeypatch, capsys):
        """A clear 'will retry' message is printed to stderr on a transient failure."""
        monkeypatch.setenv("ANTHROPIC_CONNECTION_RETRY_ATTEMPTS", "3")
        monkeypatch.setenv("ANTHROPIC_CONNECTION_RETRY_WAIT_S", "60")
        monkeypatch.setattr(anthropic_client.time, "sleep", lambda s: None)

        calls = {"n": 0}

        def fail_once(self, messages, stop=None, run_manager=None, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise _conn_error()
            return _ok_result()

        monkeypatch.setattr(ChatAnthropic, "_generate", fail_once)

        _client()._generate([HumanMessage(content="hi")])

        err = capsys.readouterr().err
        assert "Connection error" in err
        assert "retry" in err.lower()
        assert "1 min" in err            # 60s rendered as "1 min"
        assert "attempt 2/3" in err

    def test_reraises_after_exhausting_attempts(self, monkeypatch):
        """When every attempt fails, the original error is re-raised."""
        monkeypatch.setenv("ANTHROPIC_CONNECTION_RETRY_ATTEMPTS", "3")
        sleeps: list[float] = []
        monkeypatch.setattr(anthropic_client.time, "sleep", lambda s: sleeps.append(s))

        calls = {"n": 0}

        def always_fail(self, messages, stop=None, run_manager=None, **kwargs):
            calls["n"] += 1
            raise _conn_error()

        monkeypatch.setattr(ChatAnthropic, "_generate", always_fail)

        with pytest.raises(anthropic.APIConnectionError):
            _client()._generate([HumanMessage(content="hi")])

        assert calls["n"] == 3            # all 3 attempts used
        assert len(sleeps) == 2           # slept between attempts, not after the last

    def test_non_retryable_error_propagates_immediately(self, monkeypatch):
        """A non-transport error is not retried or waited on."""
        monkeypatch.setenv("ANTHROPIC_CONNECTION_RETRY_ATTEMPTS", "3")
        sleeps: list[float] = []
        monkeypatch.setattr(anthropic_client.time, "sleep", lambda s: sleeps.append(s))

        calls = {"n": 0}

        def raise_value_error(self, messages, stop=None, run_manager=None, **kwargs):
            calls["n"] += 1
            raise ValueError("boom")

        monkeypatch.setattr(ChatAnthropic, "_generate", raise_value_error)

        with pytest.raises(ValueError):
            _client()._generate([HumanMessage(content="hi")])

        assert calls["n"] == 1            # tried once, no retry
        assert sleeps == []               # never waited
