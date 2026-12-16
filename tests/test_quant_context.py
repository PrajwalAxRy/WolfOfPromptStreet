"""Tests for the verified-figures foundation: structured helper contract,
market snapshot builder, and the render block every agent sees.

These cover Fix 0 (foundation) and Fix 9 Tier 1a (regime fields) from the
grounded-numbers plan.  The snapshot builder is tested over a mocked
``load_ohlcv`` DataFrame so no network calls happen; the regime
classifier is tested directly against its threshold rules.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from tradingagents.agents.schemas import (
    MarketSnapshot,
    QuantContext,
    TraderAction,
    TraderProposal,
    render_quant_context,
    render_trader_proposal,
)
from tradingagents.agents.utils.structured import (
    STATUS_FALLBACK_FREETEXT,
    STATUS_OK,
    invoke_structured_or_freetext,
)
from tradingagents.dataflows import snapshot as snapshot_mod
from tradingagents.dataflows.snapshot import (
    _classify_regime,
    _resolve_sector_etf,
    build_market_snapshot,
)


# ---------------------------------------------------------------------------
# Structured helper contract (decision 12)
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestStructuredHelperContract:
    def _proposal(self) -> TraderProposal:
        return TraderProposal(
            action=TraderAction.BUY,
            reasoning="Strong setup.",
            entry_price=100.0,
        )

    def test_structured_success_returns_parsed_and_status_ok(self):
        structured = MagicMock()
        proposal = self._proposal()
        structured.invoke.return_value = proposal
        plain = MagicMock()
        result = invoke_structured_or_freetext(
            structured, plain, "prompt", render_trader_proposal, "Trader"
        )
        assert result.status == STATUS_OK
        assert result.parsed is proposal
        assert "**Action**: Buy" in result.text
        assert structured.invoke.call_count == 1
        plain.invoke.assert_not_called()

    def test_structured_retries_once_then_succeeds(self):
        structured = MagicMock()
        proposal = self._proposal()
        # First call raises, second returns the parsed object.
        structured.invoke.side_effect = [RuntimeError("boom"), proposal]
        plain = MagicMock()
        result = invoke_structured_or_freetext(
            structured, plain, "prompt", render_trader_proposal, "Trader"
        )
        assert result.status == STATUS_OK
        assert result.parsed is proposal
        assert structured.invoke.call_count == 2
        plain.invoke.assert_not_called()

    def test_structured_double_failure_falls_back_to_freetext(self):
        structured = MagicMock()
        structured.invoke.side_effect = [RuntimeError("boom1"), RuntimeError("boom2")]
        plain = MagicMock()
        plain.invoke.return_value = MagicMock(content="**Action**: Sell\n\nFree-text prose.")
        result = invoke_structured_or_freetext(
            structured, plain, "prompt", render_trader_proposal, "Trader"
        )
        assert result.status == STATUS_FALLBACK_FREETEXT
        assert result.parsed is None
        assert result.text == "**Action**: Sell\n\nFree-text prose."
        assert structured.invoke.call_count == 2
        plain.invoke.assert_called_once()

    def test_no_structured_binding_uses_freetext_directly(self):
        plain = MagicMock()
        plain.invoke.return_value = MagicMock(content="freetext output")
        result = invoke_structured_or_freetext(
            None, plain, "prompt", render_trader_proposal, "Trader"
        )
        assert result.status == STATUS_FALLBACK_FREETEXT
        assert result.parsed is None
        assert result.text == "freetext output"


# ---------------------------------------------------------------------------
# render_quant_context
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestRenderQuantContext:
    def test_full_snapshot_renders_verified_and_proposal_halves(self):
        snap = MarketSnapshot(
            as_of_date="2026-05-30",
            current_price=172.40,
            currency="USD",
            week52_high=195.62,
            week52_low=98.10,
            sma_50=160.20,
            sma_200=130.05,
            atr_14=6.10,
            market_cap=4.2e12,
            pe_ttm=64.1,
            forward_pe=38.2,
            eps_ttm=2.69,
            ebitda=88e9,
            free_cash_flow=60e9,
            sector="Technology",
            industry="Semiconductors",
            sector_etf="SMH",
            sector_etf_ret_6m=0.34,
            sector_etf_above_200dma=True,
            rs_vs_sector_6m=0.12,
            rs_vs_spy_6m=0.28,
            regime_tag="Momentum/re-rating",
        )
        qc = QuantContext(
            snapshot=snap,
            trader_entry_price=168.0,
            trader_stop_loss=150.0,
        )
        block = render_quant_context(qc.model_dump())
        assert "Verified Key Figures (as of 2026-05-30)" in block
        assert "Current price: $172.40 (USD)" in block
        assert "52w: $98.10-$195.62" in block
        assert "Market cap: $4.2T" in block
        assert "regime: Momentum/re-rating" in block
        # The split is visible so the model never mistakes proposals for facts.
        assert "Model proposals (NOT verified)" in block
        assert "entry $168.00" in block
        assert "stop $150.00" in block

    def test_missing_fields_render_as_na(self):
        snap = MarketSnapshot(as_of_date="2026-05-30")  # everything None
        block = render_quant_context(QuantContext(snapshot=snap).model_dump())
        assert "Verified Key Figures (as of 2026-05-30)" in block
        assert "Current price: n/a" in block
        assert "n/a" in block  # at least one n/a marker

    def test_empty_dict_renders_empty_string(self):
        assert render_quant_context({}) == ""

    def test_no_snapshot_but_proposals_present_still_renders(self):
        qc = QuantContext(trader_entry_price=42.0)
        block = render_quant_context(qc.model_dump())
        assert "Verified Key Figures" in block  # "unavailable for this run"
        assert "entry $42.00" in block


# ---------------------------------------------------------------------------
# Sector ETF mapping + regime classifier
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestSectorEtfMapping:
    def test_industry_override_wins_over_sector(self):
        # Semiconductors maps to SMH even though Technology -> XLK.
        assert _resolve_sector_etf("Technology", "Semiconductors") == "SMH"
        assert _resolve_sector_etf("Healthcare", "Biotechnology") == "XBI"

    def test_gics_sector_maps_to_spdr_etf(self):
        assert _resolve_sector_etf("Technology", "Software") == "XLK"
        assert _resolve_sector_etf("Financial Services", "Banks") == "XLF"
        assert _resolve_sector_etf("Energy", "Oil & Gas") == "XLE"
        assert _resolve_sector_etf("Healthcare", "Medical Devices") == "XLV"

    def test_unknown_sector_falls_back_to_spy(self):
        assert _resolve_sector_etf(None, None) == "SPY"
        assert _resolve_sector_etf("Unknown Sector", "Unknown Industry") == "SPY"


@pytest.mark.unit
class TestRegimeClassifier:
    def test_momentum_re_rating(self):
        # Sector 6m strongly positive, above 200DMA, stock keeping pace.
        assert _classify_regime(0.34, True, 0.12) == "Momentum/re-rating"

    def test_momentum_blocked_by_negative_relative_strength(self):
        # Even with sector momentum, lagging stocks downgrade to Neutral.
        assert _classify_regime(0.34, True, -0.05) == "Neutral/mixed"

    def test_risk_off_de_rating(self):
        assert _classify_regime(-0.18, False, -0.05) == "Risk-off/de-rating"

    def test_in_between_is_neutral(self):
        assert _classify_regime(0.05, True, 0.0) == "Neutral/mixed"
        assert _classify_regime(-0.05, False, 0.0) == "Neutral/mixed"

    def test_missing_inputs_returns_none(self):
        assert _classify_regime(None, None, None) is None


# ---------------------------------------------------------------------------
# build_market_snapshot — mocked over load_ohlcv + .info
# ---------------------------------------------------------------------------


def _ohlcv_df(start: str, end: str, base_price: float = 100.0, drift: float = 0.001):
    """Build a synthetic daily OHLCV DataFrame from ``start`` to ``end``.

    Prices walk up at a steady ``drift`` per row so 3m/6m returns and
    SMA50/200 are deterministic and easy to reason about in assertions.
    """
    dates = pd.date_range(start=start, end=end, freq="B")  # business days
    closes = [base_price * (1 + drift) ** i for i in range(len(dates))]
    return pd.DataFrame({
        "Date": dates,
        "Open": closes,
        "High": [c * 1.01 for c in closes],
        "Low": [c * 0.99 for c in closes],
        "Close": closes,
        "Volume": [1_000_000] * len(dates),
    })


@pytest.mark.unit
class TestBuildMarketSnapshot:
    def test_happy_path_populates_technicals_and_valuation(self):
        stock_df = _ohlcv_df("2024-05-30", "2026-05-30", base_price=100.0, drift=0.001)
        etf_df = _ohlcv_df("2024-05-30", "2026-05-30", base_price=200.0, drift=0.0005)
        spy_df = _ohlcv_df("2024-05-30", "2026-05-30", base_price=400.0, drift=0.0003)

        def fake_load(symbol, _date):
            if symbol == "AMD":
                return stock_df
            if symbol == "SMH":
                return etf_df
            if symbol == "SPY":
                return spy_df
            raise AssertionError(f"unexpected symbol {symbol}")

        info = {
            "currency": "USD",
            "marketCap": 250_000_000_000,
            "trailingPE": 45.0,
            "forwardPE": 30.0,
            "trailingEps": 3.10,
            "ebitda": 8_000_000_000,
            "freeCashflow": 5_000_000_000,
            "sector": "Technology",
            "industry": "Semiconductors",
        }
        with patch.object(snapshot_mod, "load_ohlcv", side_effect=fake_load), \
             patch.object(snapshot_mod, "get_info_dict", return_value=info):
            snap = build_market_snapshot("AMD", "2026-05-30")

        # Technicals
        assert snap.as_of_date == "2026-05-30"
        assert snap.current_price is not None and snap.current_price > 100.0
        assert snap.week52_high is not None and snap.week52_low is not None
        assert snap.week52_high >= snap.week52_low
        assert snap.sma_50 is not None
        assert snap.sma_200 is not None
        assert snap.atr_14 is not None

        # Valuation
        assert snap.currency == "USD"
        assert snap.market_cap == 250_000_000_000
        assert snap.pe_ttm == 45.0
        assert snap.forward_pe == 30.0
        assert snap.eps_ttm == 3.10
        assert snap.ebitda == 8_000_000_000
        assert snap.free_cash_flow == 5_000_000_000

        # Regime — Semiconductors override -> SMH
        assert snap.sector == "Technology"
        assert snap.industry == "Semiconductors"
        assert snap.sector_etf == "SMH"
        # ETF return is positive (drift > 0), stock leads (higher drift).
        assert snap.sector_etf_ret_6m is not None
        assert snap.rs_vs_sector_6m is not None and snap.rs_vs_sector_6m > 0
        assert snap.rs_vs_spy_6m is not None and snap.rs_vs_spy_6m > 0
        assert snap.regime_tag in {"Momentum/re-rating", "Neutral/mixed"}

    def test_load_ohlcv_failure_yields_n_a_everywhere_but_keeps_running(self):
        def boom(*_args, **_kwargs):
            raise RuntimeError("vendor down")

        with patch.object(snapshot_mod, "load_ohlcv", side_effect=boom), \
             patch.object(snapshot_mod, "get_info_dict", return_value={}):
            snap = build_market_snapshot("AMD", "2026-05-30")

        # Run still produced a snapshot (decision 2) — just an empty one.
        assert snap.as_of_date == "2026-05-30"
        assert snap.current_price is None
        assert snap.regime_tag is None

        block = render_quant_context(QuantContext(snapshot=snap).model_dump())
        assert "n/a" in block

    def test_sector_etf_is_spy_when_sector_unmapped(self):
        stock_df = _ohlcv_df("2024-05-30", "2026-05-30")

        def fake_load(symbol, _date):
            # Only the stock and SPY should be requested when there is no
            # mapped sector ETF; the SPY frame doubles as the sector frame.
            assert symbol in {"FOO", "SPY"}
            return stock_df

        info = {"sector": "Mystery", "industry": "Unknown"}
        with patch.object(snapshot_mod, "load_ohlcv", side_effect=fake_load), \
             patch.object(snapshot_mod, "get_info_dict", return_value=info):
            snap = build_market_snapshot("FOO", "2026-05-30")

        assert snap.sector_etf == "SPY"
        # When sector ETF == SPY we reuse the same frame, so RS-vs-sector
        # and RS-vs-SPY are computed on the same series (~0 difference).
        assert snap.rs_vs_sector_6m is not None
        assert snap.rs_vs_spy_6m is not None


# ---------------------------------------------------------------------------
# Fix 9 Tier 2 — news analyst mandate text
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestNewsAnalystMandate:
    def test_system_message_now_covers_sector_and_peers(self):
        # The mandate text lives in the module-level closure, so we
        # inspect the source string instead of running an LLM.
        import inspect
        from tradingagents.agents.analysts import news_analyst as na_mod

        src = inspect.getsource(na_mod.create_news_analyst)
        for needle in ("sector", "industry", "peer"):
            assert needle in src.lower(), f"news mandate missing '{needle}' coverage"
