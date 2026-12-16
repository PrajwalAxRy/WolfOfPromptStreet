"""Tests for Phase 2 of the grounded-numbers plan.

Covers:

- Fix 4 schema/render — flat target fields on ``PortfolioDecision``, plus
  the additive ``**Target Range**`` / ``**Target Assumptions**`` /
  ``**Implied Return**`` lines on top of the unchanged
  ``**Price Target**`` line.
- Fix 5 validation — direction check across all five ratings, the strict
  re-ask, the null-on-persistent-violation branch, the Hold ``base ==
  current_price`` rule, and the cannot-validate paths (no verified price,
  no parsed object, no structured binding).
- Fix 6 decision_status — three paths (ok / fallback_freetext / unresolved)
  and the ``DECISION_UNRESOLVED`` derive helper.
- Fix 7 capture — both the ``run_stats.json`` decision block shape and
  the memory-log ``DECISION_META:`` line round-trip.
- Fix 8 formatter — sorting, consistency flag, status column, footer
  aggregates, and the cannot-validate / missing-data rendering.
- Fix 7 score — offline scoring helpers (horizon parsing, progress
  proxy, reached-target direction inference).
"""

from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from tradingagents.agents.managers.portfolio_manager import (
    STATUS_UNRESOLVED,
    _direction_violation,
    create_portfolio_manager,
)
from tradingagents.agents.schemas import (
    PortfolioDecision,
    PortfolioRating,
    TargetMethod,
    render_pm_decision,
)
from tradingagents.agents.utils.memory import (
    DECISION_META_PREFIX,
    TradingMemoryLog,
    _extract_decision_meta,
)
from tradingagents.agents.utils.rating import parse_rating
from tradingagents.agents.utils.structured import (
    STATUS_FALLBACK_FREETEXT,
    STATUS_OK,
)
from tradingagents.graph.trading_graph import (
    DECISION_UNRESOLVED,
    _compute_target_signals,
    derive_decision_label,
)
from tradingagents.reporting import batch_summary as batch_summary_mod


# ---------------------------------------------------------------------------
# Fix 4: schema + render
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestRenderPmDecisionTargets:
    def test_price_target_line_preserves_backcompat_shape(self):
        decision = PortfolioDecision(
            rating=PortfolioRating.BUY,
            executive_summary="Enter at $190 over 2 weeks.",
            investment_thesis="Capex cycle intact.",
            target_base=210.0,
        )
        md = render_pm_decision(decision)
        # The line shape that _read_rating and external parsers grep for.
        assert "**Price Target**: 210.0" in md

    def test_target_range_emits_when_any_leg_present(self):
        decision = PortfolioDecision(
            rating=PortfolioRating.OVERWEIGHT,
            executive_summary="…", investment_thesis="…",
            target_base=210.0, target_bear=180.0, target_bull=240.0,
            target_method=TargetMethod.MULTIPLE,
        )
        md = render_pm_decision(decision)
        assert "**Target Range**: 180.0 / 210.0 / 240.0 (Multiple)" in md

    def test_target_range_renders_n_a_for_missing_legs(self):
        decision = PortfolioDecision(
            rating=PortfolioRating.HOLD,
            executive_summary="…", investment_thesis="…",
            target_bear=180.0, target_bull=240.0,  # base intentionally None
        )
        md = render_pm_decision(decision)
        assert "**Target Range**: 180.0 / n/a / 240.0" in md
        # Hold with null base must NOT emit a Price Target line.
        assert "**Price Target**" not in md

    def test_target_assumptions_optional(self):
        decision = PortfolioDecision(
            rating=PortfolioRating.SELL,
            executive_summary="…", investment_thesis="…",
            target_base=150.0,
            target_assumptions="20x forward EPS of $7.50.",
        )
        md = render_pm_decision(decision)
        assert "**Target Assumptions**: 20x forward EPS of $7.50." in md

    def test_implied_return_renders_with_sign_and_one_decimal(self):
        decision = PortfolioDecision(
            rating=PortfolioRating.BUY,
            executive_summary="…", investment_thesis="…",
            target_base=220.0,
        )
        md = render_pm_decision(decision, implied_return=0.10)
        assert "**Implied Return**: +10.0%" in md


# ---------------------------------------------------------------------------
# Fix 5: direction validation (helper-level, no LLM)
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestDirectionViolation:
    def test_buy_with_target_above_price_is_ok(self):
        assert _direction_violation(PortfolioRating.BUY, 110.0, 100.0) is None

    def test_buy_with_target_below_price_violates(self):
        msg = _direction_violation(PortfolioRating.BUY, 90.0, 100.0)
        assert msg is not None and "Buy" in msg and "target_base" in msg

    def test_overweight_with_equal_target_violates(self):
        msg = _direction_violation(PortfolioRating.OVERWEIGHT, 100.0, 100.0)
        assert msg is not None  # `<=` covers equality

    def test_sell_with_target_below_price_is_ok(self):
        assert _direction_violation(PortfolioRating.SELL, 90.0, 100.0) is None

    def test_underweight_with_target_above_price_violates(self):
        msg = _direction_violation(PortfolioRating.UNDERWEIGHT, 110.0, 100.0)
        assert msg is not None and "Underweight" in msg

    def test_hold_with_target_far_from_price_is_ok(self):
        assert _direction_violation(PortfolioRating.HOLD, 110.0, 100.0) is None
        assert _direction_violation(PortfolioRating.HOLD, 90.0, 100.0) is None

    def test_hold_with_target_equal_to_price_violates(self):
        # Inside the ±0.5% tolerance band.
        msg = _direction_violation(PortfolioRating.HOLD, 100.4, 100.0)
        assert msg is not None and "no view" in msg

    def test_hold_with_target_just_outside_tolerance_passes(self):
        # 0.6% away from price — meaningful target.
        assert _direction_violation(PortfolioRating.HOLD, 100.6, 100.0) is None


# ---------------------------------------------------------------------------
# Fix 5 + Fix 6: full PM node behaviour over a fake LLM
# ---------------------------------------------------------------------------


def _pm_state_with_snapshot(current_price: float | None) -> dict:
    """Build a minimal PM input state that carries a quant_context snapshot."""
    quant_context = {}
    if current_price is not None:
        quant_context = {
            "snapshot": {
                "as_of_date": "2026-05-31",
                "current_price": current_price,
            },
        }
    return {
        "company_of_interest": "NVDA",
        "past_context": "",
        "quant_context": quant_context,
        "risk_debate_state": {
            "history": "Risk debate history.",
            "aggressive_history": "",
            "conservative_history": "",
            "neutral_history": "",
            "judge_decision": "",
            "current_aggressive_response": "",
            "current_conservative_response": "",
            "current_neutral_response": "",
            "count": 1,
        },
        "market_report": "Market report.",
        "sentiment_report": "Sentiment report.",
        "news_report": "News report.",
        "fundamentals_report": "Fundamentals report.",
        "investment_plan": "Research plan.",
        "trader_investment_plan": "Trader plan.",
    }


def _pm_structured_llm(decisions: list[PortfolioDecision]):
    """Build a fake LLM whose structured invocations yield ``decisions`` in order."""
    iterator = iter(decisions)
    structured = MagicMock()
    structured.invoke.side_effect = lambda prompt: next(iterator)
    llm = MagicMock()
    llm.with_structured_output.return_value = structured
    return llm, structured


@pytest.mark.unit
class TestPmValidationAndStatus:
    def _ok_decision(self, **overrides) -> PortfolioDecision:
        base = dict(
            rating=PortfolioRating.BUY,
            executive_summary="Build over two weeks.",
            investment_thesis="AI tailwind intact.",
            target_base=120.0,
            target_bear=100.0,
            target_bull=140.0,
            target_method=TargetMethod.MULTIPLE,
            time_horizon="3-6 months",
        )
        base.update(overrides)
        return PortfolioDecision(**base)

    def test_valid_buy_passes_without_reask(self):
        llm, structured = _pm_structured_llm([self._ok_decision()])
        pm = create_portfolio_manager(llm)
        result = pm(_pm_state_with_snapshot(current_price=100.0))
        assert structured.invoke.call_count == 1  # no re-ask
        meta = result["decision_meta"]
        assert meta["decision_status"] == STATUS_OK
        assert meta["target_base"] == 120.0
        assert meta["implied_return"] == pytest.approx(0.20)
        # quant_context ledger received the PM target.
        assert result["quant_context"]["pm_price_target_base"] == 120.0
        # Implied return is rendered into the markdown.
        assert "**Implied Return**: +20.0%" in result["final_trade_decision"]

    def test_invalid_buy_triggers_reask_and_adopts_corrected(self):
        bad = self._ok_decision(target_base=90.0)  # Buy with target < price
        good = self._ok_decision(target_base=115.0)
        llm, structured = _pm_structured_llm([bad, good])
        pm = create_portfolio_manager(llm)
        result = pm(_pm_state_with_snapshot(current_price=100.0))
        assert structured.invoke.call_count == 2  # re-ask happened exactly once
        assert result["decision_meta"]["target_base"] == 115.0
        assert result["decision_meta"]["decision_status"] == STATUS_OK

    def test_invalid_buy_with_persistent_violation_nulls_target(self):
        bad1 = self._ok_decision(target_base=90.0)
        bad2 = self._ok_decision(target_base=85.0)  # still wrong direction
        llm, structured = _pm_structured_llm([bad1, bad2])
        pm = create_portfolio_manager(llm)
        result = pm(_pm_state_with_snapshot(current_price=100.0))
        assert structured.invoke.call_count == 2
        assert result["decision_meta"]["target_base"] is None
        # ledger should NOT carry a nulled target
        assert "pm_price_target_base" not in result["quant_context"]
        # status is still ok (only the target was nulled; the rest of the
        # decision is fine).
        assert result["decision_meta"]["decision_status"] == STATUS_OK

    def test_hold_with_target_equal_to_price_nulled_after_reask_failure(self):
        bad = self._ok_decision(
            rating=PortfolioRating.HOLD, target_base=100.0,
        )
        bad_again = self._ok_decision(
            rating=PortfolioRating.HOLD, target_base=100.2,  # still inside tolerance
        )
        llm, structured = _pm_structured_llm([bad, bad_again])
        pm = create_portfolio_manager(llm)
        result = pm(_pm_state_with_snapshot(current_price=100.0))
        assert structured.invoke.call_count == 2
        assert result["decision_meta"]["target_base"] is None

    def test_sell_with_target_above_price_violates(self):
        bad = self._ok_decision(rating=PortfolioRating.SELL, target_base=110.0)
        good = self._ok_decision(rating=PortfolioRating.SELL, target_base=80.0)
        llm, _ = _pm_structured_llm([bad, good])
        pm = create_portfolio_manager(llm)
        result = pm(_pm_state_with_snapshot(current_price=100.0))
        assert result["decision_meta"]["target_base"] == 80.0

    def test_reask_invocation_failure_nulls_target(self):
        bad = self._ok_decision(target_base=90.0)
        structured = MagicMock()
        # First call returns the bad decision; re-ask raises.
        structured.invoke.side_effect = [bad, RuntimeError("provider error")]
        llm = MagicMock()
        llm.with_structured_output.return_value = structured
        pm = create_portfolio_manager(llm)
        result = pm(_pm_state_with_snapshot(current_price=100.0))
        assert result["decision_meta"]["target_base"] is None
        assert result["decision_meta"]["decision_status"] == STATUS_OK

    def test_no_verified_price_skips_validation_silently(self):
        bad = self._ok_decision(target_base=90.0)  # would violate if checked
        llm, structured = _pm_structured_llm([bad])
        pm = create_portfolio_manager(llm)
        result = pm(_pm_state_with_snapshot(current_price=None))
        # No verified price → no re-ask, target left intact.
        assert structured.invoke.call_count == 1
        assert result["decision_meta"]["target_base"] == 90.0
        # Implied return is undefined without a price.
        assert result["decision_meta"]["implied_return"] is None

    def test_freetext_fallback_with_parseable_rating(self):
        # Provider lacks structured output AND raises if asked; agent falls
        # back to plain prose containing a parseable rating.
        plain = "**Rating**: Sell\n\nGuidance cut hits margins."
        llm = MagicMock()
        llm.with_structured_output.side_effect = NotImplementedError("no structured")
        llm.invoke.return_value = MagicMock(content=plain)
        pm = create_portfolio_manager(llm)
        result = pm(_pm_state_with_snapshot(current_price=100.0))
        meta = result["decision_meta"]
        assert meta["decision_status"] == STATUS_FALLBACK_FREETEXT
        assert meta["rating"] == "Sell"
        assert meta["target_base"] is None  # no structured target to capture

    def test_freetext_fallback_with_no_rating_is_unresolved(self):
        plain = "Complex setup; will revisit after earnings."
        llm = MagicMock()
        llm.with_structured_output.side_effect = NotImplementedError("no structured")
        llm.invoke.return_value = MagicMock(content=plain)
        pm = create_portfolio_manager(llm)
        result = pm(_pm_state_with_snapshot(current_price=100.0))
        meta = result["decision_meta"]
        assert meta["decision_status"] == STATUS_UNRESOLVED
        assert meta["rating"] is None


# ---------------------------------------------------------------------------
# Fix 6: derive_decision_label + parse_rating(default=None)
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestDeriveDecisionLabel:
    def test_prefers_structured_meta_rating(self):
        meta = {"decision_status": "ok", "rating": "Underweight"}
        signal_processor = MagicMock()
        signal_processor.process_signal.return_value = "Hold"  # would be wrong
        assert derive_decision_label(
            {"decision_meta": meta, "final_trade_decision": "irrelevant"},
            signal_processor,
        ) == "Underweight"
        signal_processor.process_signal.assert_not_called()

    def test_unresolved_status_returns_explicit_sentinel(self):
        meta = {"decision_status": "unresolved", "rating": None}
        assert derive_decision_label(
            {"decision_meta": meta, "final_trade_decision": "noise"},
            MagicMock(),
        ) == DECISION_UNRESOLVED

    def test_no_meta_falls_back_to_signal_processor(self):
        signal_processor = MagicMock()
        signal_processor.process_signal.return_value = "Buy"
        assert derive_decision_label(
            {"final_trade_decision": "**Rating**: Buy"},
            signal_processor,
        ) == "Buy"


@pytest.mark.unit
class TestParseRatingNoneDefault:
    def test_default_none_returns_none_for_missing_rating(self):
        assert parse_rating("No rating here.", default=None) is None

    def test_default_hold_unchanged(self):
        assert parse_rating("No rating here.") == "Hold"


# ---------------------------------------------------------------------------
# Fix 7 capture: memory log DECISION_META: round trip
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestDecisionMetaRoundTrip:
    def test_store_decision_embeds_meta_inside_body(self, tmp_path):
        log = TradingMemoryLog({"memory_log_path": str(tmp_path / "mem.md")})
        meta = {
            "rating": "Underweight",
            "price_at_decision": 516.10,
            "price_target_base": None,
            "decision_status": "ok",
        }
        log.store_decision(
            ticker="AMD", trade_date="2026-05-31",
            final_trade_decision="**Rating**: Underweight\n\n…",
            decision_meta=meta,
        )
        raw = (tmp_path / "mem.md").read_text(encoding="utf-8")
        # Meta line lives INSIDE the body, never on the positional tag line.
        assert DECISION_META_PREFIX in raw
        tag_line = raw.splitlines()[0]
        assert "DECISION_META" not in tag_line
        # Tag line still has the legacy 4-field layout.
        assert tag_line == "[2026-05-31 | AMD | Underweight | pending]"

    def test_load_entry_extracts_meta(self, tmp_path):
        log = TradingMemoryLog({"memory_log_path": str(tmp_path / "mem.md")})
        meta = {"price_at_decision": 516.10, "price_target_base": 460.0, "rating": "Underweight"}
        log.store_decision(
            ticker="AMD", trade_date="2026-05-31",
            final_trade_decision="**Rating**: Underweight",
            decision_meta=meta,
        )
        entries = log.load_entries()
        assert entries[0]["decision_meta"] == meta

    def test_missing_meta_line_returns_none(self):
        body = "**Rating**: Buy\n\nNo meta line in this older entry."
        assert _extract_decision_meta(body) is None

    def test_malformed_meta_line_returns_none(self):
        body = f"{DECISION_META_PREFIX}not-json-at-all\n\n**Rating**: Buy"
        assert _extract_decision_meta(body) is None


# ---------------------------------------------------------------------------
# Fix 7: library-loop signal computation
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestComputeTargetSignals:
    def test_returns_none_when_meta_missing(self):
        assert _compute_target_signals(None, raw_return=0.05, holding_days=5) is None

    def test_buy_progress_proxy_and_reached(self):
        meta = {
            "price_at_decision": 100.0,
            "price_target_base": 120.0,
            "rating": "Buy",
        }
        signals = _compute_target_signals(meta, raw_return=0.10, holding_days=5)
        # +10% over 5d on a $20 target band → halfway there.
        assert signals["progress_proxy"] == pytest.approx(0.5)
        assert signals["reached_base"] is False

    def test_sell_reached_when_price_falls_below_target(self):
        meta = {
            "price_at_decision": 100.0,
            "price_target_base": 80.0,
            "rating": "Sell",
        }
        signals = _compute_target_signals(meta, raw_return=-0.25, holding_days=5)
        # Down 25%: price_now=75 ≤ target 80.
        assert signals["reached_base"] is True

    def test_hold_returns_no_reached_value(self):
        meta = {
            "price_at_decision": 100.0,
            "price_target_base": 100.0,
            "rating": "Hold",
        }
        signals = _compute_target_signals(meta, raw_return=0.0, holding_days=5)
        assert signals["reached_base"] is None


# ---------------------------------------------------------------------------
# Fix 8: shared batch summary formatter
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestBatchSummaryFormatter:
    def _row(self, **overrides) -> dict:
        base = {
            "ticker": "AMD",
            "rating": "Buy",
            "decision_status": "ok",
            "price": 100.0,
            "target": 120.0,
            "horizon": "3-6 months",
            "status": batch_summary_mod.STATUS_COMPLETED,
            "elapsed_str": "01:30",
            "tokens": 200_000,
            "cost": 1.0,
            "cost_partial": False,
            "error": None,
        }
        base.update(overrides)
        return base

    def test_upside_pct_signed(self):
        assert batch_summary_mod.compute_upside(100, 120) == pytest.approx(0.20)
        assert batch_summary_mod.compute_upside(100, 80) == pytest.approx(-0.20)
        assert batch_summary_mod.compute_upside(None, 120) is None
        assert batch_summary_mod.compute_upside(100, None) is None
        assert batch_summary_mod.compute_upside(0, 120) is None  # avoid div0

    def test_consistency_flag_only_on_directional_mismatch(self):
        # Bullish rating + positive upside → no flag.
        assert batch_summary_mod.consistency_flag("Buy", 0.20) == ""
        # Bullish rating + negative upside → flag.
        assert batch_summary_mod.consistency_flag("Buy", -0.10) == "!"
        # Bearish rating + positive upside → flag.
        assert batch_summary_mod.consistency_flag("Underweight", 0.05) == "!"
        # Hold is always exempt.
        assert batch_summary_mod.consistency_flag("Hold", 0.20) == ""
        # No upside → exempt.
        assert batch_summary_mod.consistency_flag("Buy", None) == ""

    def test_rows_sorted_by_rating_then_upside_desc(self):
        rows = [
            self._row(ticker="A", rating="Sell", price=100, target=80),
            self._row(ticker="B", rating="Buy", price=100, target=110),
            self._row(ticker="C", rating="Buy", price=100, target=130),  # bigger upside than B
            self._row(ticker="D", rating="Hold", price=100, target=100.5),
        ]
        md = batch_summary_mod.format_batch_summary(
            rows, analysis_date="2026-05-31",
            generated_at=_dt.datetime(2026, 5, 31, 12, 0, 0),
        )
        table = [ln for ln in md.splitlines() if ln.startswith("| ") and "Ticker" not in ln and not ln.startswith("|---")]
        order = [ln.split(" | ")[0].lstrip("| ").strip() for ln in table]
        assert order == ["C", "B", "D", "A"]

    def test_flag_renders_in_decision_cell(self):
        rows = [self._row(rating="Buy", price=100, target=80)]  # contradictory
        md = batch_summary_mod.format_batch_summary(
            rows, analysis_date="2026-05-31",
            generated_at=_dt.datetime(2026, 5, 31, 12, 0, 0),
        )
        # Cell shows "Buy !" (flag space-separated from rating).
        assert "| Buy ! |" in md

    def test_footer_aggregates_present(self):
        rows = [
            self._row(ticker="A", rating="Buy", tokens=100_000, cost=0.5),
            self._row(ticker="B", rating="Sell", price=100, target=80, tokens=200_000, cost=1.5),
            self._row(ticker="C", rating="Hold", target=None, price=None, tokens=50_000, cost=0.25),
        ]
        md = batch_summary_mod.format_batch_summary(
            rows, analysis_date="2026-05-31",
            generated_at=_dt.datetime(2026, 5, 31, 12, 0, 0),
        )
        assert "Tickers: 3 (completed 3" in md
        assert "Total tokens: 350,000" in md
        assert "Total est. cost: $2.2500" in md
        assert "avg $0.7500/ticker" in md
        assert "Rating distribution: Buy: 1, Hold: 1, Sell: 1" in md

    def test_error_row_renders_failures_section(self):
        rows = [
            self._row(ticker="GOOD"),
            self._row(
                ticker="BAD", status=batch_summary_mod.STATUS_ERROR,
                rating=None, price=None, target=None,
                error="Provider 503 on retry",
            ),
        ]
        md = batch_summary_mod.format_batch_summary(
            rows, analysis_date="2026-05-31",
            generated_at=_dt.datetime(2026, 5, 31, 12, 0, 0),
        )
        assert "## Failures" in md
        assert "- **BAD**: Provider 503 on retry" in md
        # Error rows render FAILED in the Decision cell.
        assert "| BAD | FAILED |" in md

    def test_missing_price_renders_as_n_a_not_zero(self):
        rows = [self._row(price=None, target=None)]
        md = batch_summary_mod.format_batch_summary(
            rows, analysis_date="2026-05-31",
            generated_at=_dt.datetime(2026, 5, 31, 12, 0, 0),
        )
        # The Price / Target / Upside% cells stay honest.
        assert "| n/a | n/a | n/a |" in md


# ---------------------------------------------------------------------------
# Fix 7 offline scoring helpers
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestOfflineScoringHelpers:
    def _load_score_module(self):
        """Import the offline scoring script by filesystem path.

        ``scripts/`` isn't a package, so a normal ``from scripts.X import``
        fails when pytest runs from the repo root. Load it as a file-based
        module so the helpers stay testable without forcing ``scripts/``
        into an installed package.
        """
        import importlib.util
        from pathlib import Path

        script_path = (
            Path(__file__).resolve().parent.parent
            / "scripts" / "score_target_accuracy.py"
        )
        spec = importlib.util.spec_from_file_location(
            "score_target_accuracy", script_path,
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_horizon_to_days_parses_range(self):
        score = self._load_score_module()
        assert score._horizon_to_days("3-6 months") == int(round(4.5 * 30))
        assert score._horizon_to_days("12 months") == 360
        assert score._horizon_to_days("1 year") == 365
        assert score._horizon_to_days("2 years") == 730
        assert score._horizon_to_days(None) is None
        assert score._horizon_to_days("immediately") is None

    def test_progress_proxy_and_reached(self):
        score = self._load_score_module()
        assert score._progress_proxy(110, 100, 120) == pytest.approx(0.5)
        assert score._progress_proxy(100, 100, 100) is None  # avoid div0
        # For a Buy call with target $120, the rising close window 100→121
        # crosses upward → target reached. For a Sell call with target $80,
        # the same window never crosses downward to 80 → not reached.
        rising = pd.Series([100.0, 105.0, 121.0])
        assert score._reached_target(rising, "Buy", 120.0) is True
        assert score._reached_target(rising, "Sell", 80.0) is False
        # Hold has no directional target, so reached_base is undefined.
        assert score._reached_target(rising, "Hold", 120.0) is None
        # Symmetric: a falling window with a Sell target should reach down.
        falling = pd.Series([100.0, 95.0, 79.0])
        assert score._reached_target(falling, "Sell", 80.0) is True
