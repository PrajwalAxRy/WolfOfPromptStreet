"""Tests for the out-of-band heartbeat handler.

The heartbeat writes a live ``status.json`` snapshot and an append-only
``activity.log`` so a hung run can be told apart from a slow one by tailing
those files from a second terminal. These tests drive the LangChain callbacks
manually (no real LLM) and assert the files reflect the run's state.
"""

import json
import time
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from tradingagents.graph.heartbeat import HeartbeatCallbackHandler


def _read_status(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _make_llm_result(input_tokens=10, output_tokens=5):
    message = AIMessage(
        content="done",
        usage_metadata={
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    )
    return LLMResult(generations=[[ChatGeneration(message=message)]])


@pytest.fixture()
def handler(tmp_path):
    """A handler writing into tmp_path; always closed after the test."""
    h = HeartbeatCallbackHandler(
        tmp_path, throttle_ms=0, heartbeat_interval_s=0.2
    )
    try:
        yield h
    finally:
        h.close()


@pytest.mark.unit
class TestLLMLifecycle:
    def test_llm_start_then_end_transitions_to_idle(self, handler, tmp_path):
        status_path = tmp_path / "status.json"
        run_id = uuid4()

        handler.on_chat_model_start(
            serialized={},
            messages=[[]],
            run_id=run_id,
            invocation_params={"model": "test-model"},
        )

        status = _read_status(status_path)
        assert status["current_op"]["type"] == "llm"
        assert status["current_op"]["name"] == "test-model"
        assert status["totals"]["llm_calls"] == 1

        handler.on_llm_end(_make_llm_result(input_tokens=12, output_tokens=7), run_id=run_id)

        status = _read_status(status_path)
        assert status["current_op"]["type"] == "idle"
        assert status["totals"]["llm_calls"] == 1
        assert status["totals"]["tokens_in"] == 12
        assert status["totals"]["tokens_out"] == 7

    def test_new_token_increments_streamed_counter(self, handler, tmp_path):
        status_path = tmp_path / "status.json"
        run_id = uuid4()

        handler.on_chat_model_start(
            serialized={},
            messages=[[]],
            run_id=run_id,
            invocation_params={"model": "test-model"},
        )
        for _ in range(3):
            handler.on_llm_new_token("x", run_id=run_id)

        status = _read_status(status_path)
        assert status["current_op"]["tokens_streamed"] == 3


@pytest.mark.unit
class TestBackgroundTicker:
    def test_heartbeat_advances_while_op_in_flight(self, handler, tmp_path):
        status_path = tmp_path / "status.json"
        run_id = uuid4()

        # A tool start with no matching end: the op stays in flight.
        handler.on_tool_start(
            serialized={"name": "get_stock_data"},
            input_str="{'ticker': 'CRDO'}",
            run_id=run_id,
        )

        first = _read_status(status_path)
        assert first["current_op"]["type"] == "tool"
        assert first["current_op"]["name"] == "get_stock_data"
        first_elapsed = first["current_op"]["elapsed_seconds"]
        first_mtime = status_path.stat().st_mtime

        # Wait for the background ticker to rewrite the snapshot a few times.
        time.sleep(0.7)

        second = _read_status(status_path)
        assert second["current_op"]["elapsed_seconds"] > first_elapsed
        assert status_path.stat().st_mtime > first_mtime

    def test_tool_end_clears_in_flight_op(self, handler, tmp_path):
        status_path = tmp_path / "status.json"
        run_id = uuid4()

        handler.on_tool_start(
            serialized={"name": "get_news"},
            input_str="{}",
            run_id=run_id,
        )
        handler.on_tool_end("ok", run_id=run_id)

        status = _read_status(status_path)
        assert status["current_op"]["type"] == "idle"
        assert status["totals"]["tool_calls"] == 1


@pytest.mark.unit
class TestAgentStatus:
    def test_set_agent_status_updates_snapshot_and_log(self, handler, tmp_path):
        status_path = tmp_path / "status.json"
        activity_path = tmp_path / "activity.log"

        handler.set_agent_status("Market Analyst", "in_progress")

        status = _read_status(status_path)
        assert status["current_agent"] == "Market Analyst"
        names = {a["name"]: a for a in status["agents"]}
        assert names["Market Analyst"]["status"] == "in_progress"
        assert names["Market Analyst"]["elapsed_seconds"] is not None

        with open(activity_path, "r", encoding="utf-8") as f:
            log = f.read()
        assert "[agent_status] Market Analyst -> in_progress" in log

    def test_repeated_status_is_noop_in_log(self, handler, tmp_path):
        activity_path = tmp_path / "activity.log"

        handler.set_agent_status("Trader", "in_progress")
        handler.set_agent_status("Trader", "in_progress")

        with open(activity_path, "r", encoding="utf-8") as f:
            occurrences = f.read().count("[agent_status] Trader -> in_progress")
        assert occurrences == 1


@pytest.mark.unit
class TestClose:
    def test_close_stops_background_thread(self, tmp_path):
        h = HeartbeatCallbackHandler(tmp_path, heartbeat_interval_s=0.2)
        assert h._ticker.is_alive()

        h.close()

        # join(timeout=2.0) inside close() should have stopped the thread.
        assert not h._ticker.is_alive()
