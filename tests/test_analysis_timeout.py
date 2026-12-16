"""Tests for the per-ticker wall-clock timeout (``analysis_timeout_s``).

These tests stub the LangGraph and the LLM clients so the timeout enforcement
in :meth:`TradingAgentsGraph._run_graph` can be exercised without any network
I/O. The same code path also backs the CLI's ``stream_graph_into_buffer`` loop,
so verifying it here is enough for both the library and the CLI entry points
(the CLI's worker only adds the ``except AnalysisTimeoutError`` branch, which
is exercised in :mod:`test_batch_summary_timeout` below at the formatter level).
"""

from __future__ import annotations

import time
from unittest.mock import MagicMock, patch

import pytest

from tradingagents.graph.trading_graph import (
    AnalysisTimeoutError,
    TradingAgentsGraph,
)
from tradingagents.reporting import batch_summary as bs


# ---------------------------------------------------------------------------
# Helpers — build a minimal TradingAgentsGraph without touching real LLMs.
# ---------------------------------------------------------------------------


def _make_graph(monkeypatch, timeout_s):
    """Construct a ``TradingAgentsGraph`` whose compile() / LLM init is stubbed.

    Only the bits ``_run_graph`` touches need to be functional: a
    ``graph`` object with ``.stream`` / ``.invoke``, a ``propagator``, a
    ``memory_log`` that returns nothing, and a config carrying the
    ``analysis_timeout_s`` under test.
    """
    # Avoid LLM construction (no API keys, no httpx).
    monkeypatch.setattr(
        "tradingagents.graph.trading_graph.create_llm_client",
        lambda **_: MagicMock(get_llm=lambda: MagicMock()),
    )
    # Avoid building the real LangGraph (and its node closures over the
    # mocked LLMs that don't quack like ChatXxx).
    fake_workflow = MagicMock()
    fake_workflow.compile.return_value = MagicMock()
    monkeypatch.setattr(
        "tradingagents.graph.trading_graph.GraphSetup",
        lambda *a, **k: MagicMock(setup_graph=lambda _: fake_workflow),
    )
    # Memory log: silent + empty.
    monkeypatch.setattr(
        "tradingagents.graph.trading_graph.TradingMemoryLog",
        lambda _cfg: MagicMock(
            get_past_context=lambda *_: "",
            get_pending_entries=lambda: [],
            store_decision=lambda **_: None,
            batch_update_with_outcomes=lambda _u: None,
        ),
    )
    # Snapshot builder: instant, empty.
    monkeypatch.setattr(
        "tradingagents.graph.trading_graph._build_initial_quant_context",
        lambda *_a, **_k: {},
    )

    config = {
        # Minimum keys _run_graph + __init__ touch.
        "results_dir": "/tmp/ta-test-results",
        "data_cache_dir": "/tmp/ta-test-cache",
        "memory_log_path": "/tmp/ta-test-memory.md",
        "llm_provider": "openai",
        "deep_think_llm": "x",
        "quick_think_llm": "y",
        "backend_url": None,
        "max_debate_rounds": 1,
        "max_risk_discuss_rounds": 1,
        "checkpoint_enabled": False,
        "heartbeat_enabled": False,
        "heartbeat_dir": None,
        "enable_streaming": False,
        "analysis_timeout_s": timeout_s,
    }
    return TradingAgentsGraph(config=config, debug=False)


def _slow_stream(chunks, per_chunk_sleep):
    """Yield each chunk after sleeping ``per_chunk_sleep`` seconds."""
    def _gen(_init, **_kwargs):
        for chunk in chunks:
            time.sleep(per_chunk_sleep)
            yield chunk
    return _gen


# ---------------------------------------------------------------------------
# Library entry point: TradingAgentsGraph._run_graph
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestAnalysisTimeoutLibrary:
    def test_timeout_aborts_long_running_stream(self, monkeypatch):
        """A stream exceeding the deadline must raise AnalysisTimeoutError."""
        graph = _make_graph(monkeypatch, timeout_s=0.2)

        # Three slow chunks: total ~0.9s, well past the 0.2s budget. The
        # deadline is checked between chunks so the second iteration trips.
        chunks = [{"step": i} for i in range(3)]
        graph.graph.stream = _slow_stream(chunks, per_chunk_sleep=0.3)
        # invoke() must NOT be called in the deadline path; tripwire it.
        graph.graph.invoke = MagicMock(
            side_effect=AssertionError("invoke() should be bypassed when a deadline is set")
        )

        with pytest.raises(AnalysisTimeoutError) as excinfo:
            graph._run_graph("FOO", "2026-01-15")

        err = excinfo.value
        assert err.ticker == "FOO"
        assert err.trade_date == "2026-01-15"
        assert err.timeout_s == pytest.approx(0.2)
        # Elapsed at the moment we tripped must be >= the timeout (since the
        # check happens after the first chunk sleep of ~0.3s).
        assert err.elapsed_s >= 0.2
        assert "FOO" in str(err)
        assert "2026-01-15" in str(err)

    def test_fast_stream_returns_last_chunk(self, monkeypatch):
        """Below the deadline, the streamed path mimics invoke()'s return value."""
        graph = _make_graph(monkeypatch, timeout_s=5.0)
        # Stub out _log_state — it writes to disk and isn't what we're testing.
        graph._log_state = MagicMock()

        final = {
            "final_trade_decision": "Rating: Hold\nDetails.",
            "decision_meta": {"rating": "Hold", "decision_status": "ok"},
            "messages": [],
        }
        graph.graph.stream = _slow_stream([{"step": 0}, final], per_chunk_sleep=0.01)
        graph.graph.invoke = MagicMock(
            side_effect=AssertionError("invoke() should be bypassed when a deadline is set")
        )

        with patch.object(graph.signal_processor, "process_signal", return_value="Hold"):
            state, decision = graph._run_graph("BAR", "2026-01-16")

        assert state is final
        assert decision == "Hold"
        graph._log_state.assert_called_once()

    def test_no_timeout_uses_invoke_for_back_compat(self, monkeypatch):
        """When ``analysis_timeout_s`` is None we keep the legacy invoke() path."""
        graph = _make_graph(monkeypatch, timeout_s=None)
        graph._log_state = MagicMock()

        final = {
            "final_trade_decision": "Rating: Buy\nDetails.",
            "decision_meta": {"rating": "Buy", "decision_status": "ok"},
            "messages": [],
        }
        graph.graph.invoke = MagicMock(return_value=final)
        # If the deadline-free path falls through to stream(), the test fails
        # because the MagicMock's default stream() doesn't yield anything we'd
        # accept as a final state.
        graph.graph.stream = MagicMock(
            side_effect=AssertionError("stream() should not run when timeout is disabled")
        )

        with patch.object(graph.signal_processor, "process_signal", return_value="Buy"):
            state, decision = graph._run_graph("BAZ", "2026-01-17")

        assert state is final
        assert decision == "Buy"
        graph.graph.invoke.assert_called_once()


# ---------------------------------------------------------------------------
# Batch summary: STATUS_TIMEOUT renders alongside completed / error.
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestBatchSummaryTimeoutRendering:
    def test_timeout_row_renders_in_table_and_dedicated_section(self):
        rows = [
            {
                "ticker": "OK",
                "status": bs.STATUS_COMPLETED,
                "rating": "Buy",
                "decision_status": bs.DECISION_OK,
                "price": 100.0,
                "target": 110.0,
                "horizon": "3-6m",
                "elapsed_str": "12:34",
                "tokens": 1000,
                "cost": 0.10,
            },
            {
                "ticker": "SLOW",
                "status": bs.STATUS_TIMEOUT,
                "rating": None,
                "elapsed_str": "180:01",
                "tokens": 5000,
                "cost": 0.42,
                "error": (
                    "Analysis for SLOW on 2026-01-15 exceeded 10800s wall-clock "
                    "limit (elapsed=10801s)"
                ),
            },
            {
                "ticker": "BROKE",
                "status": bs.STATUS_ERROR,
                "rating": None,
                "elapsed_str": "00:05",
                "tokens": 0,
                "cost": 0.0,
                "error": "boom",
            },
        ]

        md = bs.format_batch_summary(rows, analysis_date="2026-01-15")

        # The timeout row shows up in the main table with a "TIMEOUT" cell.
        assert "| SLOW | TIMEOUT |" in md
        # Sanity: the other two row types still render.
        assert "| OK | Buy |" in md
        assert "| BROKE | FAILED |" in md

        # Dedicated Timeouts section appears between Failures and Aggregates.
        assert "## Timeouts" in md
        timeouts_idx = md.index("## Timeouts")
        agg_idx = md.index("## Aggregates")
        assert timeouts_idx < agg_idx
        assert "**SLOW**" in md[timeouts_idx:agg_idx]
        assert "exceeded 10800s" in md[timeouts_idx:agg_idx]

        # Aggregates count timeouts separately from errors.
        assert "timeouts 1" in md
        assert "errors 1" in md

    def test_aggregate_footer_counts_timeouts(self):
        agg = bs._aggregate_footer([
            {"status": bs.STATUS_TIMEOUT},
            {"status": bs.STATUS_TIMEOUT},
            {"status": bs.STATUS_ERROR},
            {"status": bs.STATUS_COMPLETED, "rating": "Hold"},
        ])
        assert agg["timeouts"] == 2
        assert agg["errors"] == 1
        assert agg["completed"] == 1
        assert agg["total"] == 4
