"""Deterministic market snapshot for the verified-figures block.

The whole point of the snapshot is to give every downstream agent the
*same* numbers, computed once by code, before any LLM call: current
price, 52w range, SMA50/200, ATR14, valuation, and a Tier 1 sector
regime signal. Previously each agent inferred (or hallucinated) these
numbers from analyst prose, which is the root cause this plan targets.

Design notes (mapped to the locked decisions in the plan):

- Decision 13 — technicals (price, 52w, SMA, ATR) come from the cached
  OHLCV window via ``load_ohlcv``, which uses the *same* auto-adjusted
  series the Market Analyst's indicators consume.  Mixing this with the
  rounded CSV string from ``get_stock_data`` would silently degrade
  precision; using the same DataFrame guarantees the snapshot agrees
  with the analyst report.
- Decision 13 — valuation fields come from yfinance ``.info`` via the
  shared ``get_info_dict`` helper in :mod:`y_finance`, so the
  Fundamentals Analyst's text report and the snapshot draw from one
  source of truth for the field map.
- Decision 9/10 — sector mapping is a static GICS-to-SPDR-ETF dict with
  a small industry override table and an SPY fallback; the regime tag
  is a clearly-labeled heuristic ("inform, don't force").
- Decision 2 — every field is wrapped per-fetch; failures yield ``None``
  and the run continues. A fully empty snapshot still renders, just
  with ``n/a`` everywhere.
"""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd
from stockstats import wrap

from tradingagents.agents.schemas import MarketSnapshot
from tradingagents.dataflows.stockstats_utils import load_ohlcv
from tradingagents.dataflows.y_finance import get_info_dict

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Sector / ETF mapping (decision 9)
# ---------------------------------------------------------------------------

# GICS sector -> SPDR sector ETF. yfinance ``.info["sector"]`` returns
# the GICS sector strings on the left.
_SECTOR_TO_ETF: dict[str, str] = {
    "Technology": "XLK",
    "Information Technology": "XLK",
    "Communication Services": "XLC",
    "Consumer Cyclical": "XLY",
    "Consumer Discretionary": "XLY",
    "Consumer Defensive": "XLP",
    "Consumer Staples": "XLP",
    "Energy": "XLE",
    "Financial Services": "XLF",
    "Financials": "XLF",
    "Healthcare": "XLV",
    "Health Care": "XLV",
    "Industrials": "XLI",
    "Basic Materials": "XLB",
    "Materials": "XLB",
    "Real Estate": "XLRE",
    "Utilities": "XLU",
}

# Industry-level overrides for high-dispersion sub-sectors where the
# broad SPDR ETF would wash out the signal. yfinance ``.info["industry"]``
# strings on the left.  Kept intentionally small — these are the cases
# where the cycle for the stock and the cycle for its GICS sector
# routinely diverge.
_INDUSTRY_OVERRIDES: dict[str, str] = {
    "Semiconductors": "SMH",
    "Semiconductor Equipment & Materials": "SMH",
    "Biotechnology": "XBI",
}

_SPY_FALLBACK = "SPY"


def _resolve_sector_etf(sector: Optional[str], industry: Optional[str]) -> str:
    """Return the SPDR ETF that best represents the stock's sector.

    Industry overrides win over the GICS sector mapping; if neither
    resolves, fall back to SPY so the relative-strength leg still has a
    benchmark to compute against.
    """
    if industry and industry in _INDUSTRY_OVERRIDES:
        return _INDUSTRY_OVERRIDES[industry]
    if sector and sector in _SECTOR_TO_ETF:
        return _SECTOR_TO_ETF[sector]
    return _SPY_FALLBACK


# ---------------------------------------------------------------------------
# Indicator helpers (read off the cached OHLCV window)
# ---------------------------------------------------------------------------


def _last_indicator(df: pd.DataFrame, indicator: str) -> Optional[float]:
    """Return the most recent value of a stockstats indicator, or ``None``.

    ``df`` is the cleaned OHLCV DataFrame from :func:`load_ohlcv`. We wrap
    it with ``stockstats.wrap`` so the indicator is computed on the same
    auto-adjusted series the Market Analyst consumes; the last row is the
    "as-of trade_date" value because ``load_ohlcv`` already filtered out
    future rows.
    """
    try:
        wrapped = wrap(df.copy())
        wrapped[indicator]  # triggers stockstats computation
        series = wrapped[indicator].dropna()
        if series.empty:
            return None
        return float(series.iloc[-1])
    except Exception as exc:
        logger.debug("snapshot: indicator %s failed (%s)", indicator, exc)
        return None


def _period_return(df: pd.DataFrame, months: int) -> Optional[float]:
    """Return the simple price return over the last ``months`` calendar months.

    Reads ``Close`` off the OHLCV frame: the value as of the most recent
    row, divided by the value as of (most-recent-row - months) and minus
    one. Returns ``None`` when either anchor row is missing, so a fresh
    ticker without enough history degrades gracefully to ``n/a`` in the
    rendered block.
    """
    if df is None or df.empty or "Close" not in df.columns or "Date" not in df.columns:
        return None
    try:
        last_date = pd.to_datetime(df["Date"].iloc[-1])
        anchor_date = last_date - pd.DateOffset(months=months)
        prior = df[df["Date"] <= anchor_date]
        if prior.empty:
            return None
        last_close = float(df["Close"].iloc[-1])
        anchor_close = float(prior["Close"].iloc[-1])
        if anchor_close == 0:
            return None
        return last_close / anchor_close - 1.0
    except Exception as exc:
        logger.debug("snapshot: %dm return failed (%s)", months, exc)
        return None


def _week52_high_low(df: pd.DataFrame) -> tuple[Optional[float], Optional[float]]:
    """Return ``(high, low)`` for the trailing ~252 trading days.

    Computed off the OHLCV window itself rather than ``.info["fiftyTwoWeekHigh"]``
    so the value is consistent with the as-of-date the rest of the
    snapshot is anchored to (yfinance ``.info`` is always live).
    """
    if df is None or df.empty or "High" not in df.columns:
        return None, None
    try:
        window = df.tail(252)
        return float(window["High"].max()), float(window["Low"].min())
    except Exception as exc:
        logger.debug("snapshot: 52w window failed (%s)", exc)
        return None, None


def _safe_float(value: object) -> Optional[float]:
    """Coerce a yfinance ``.info`` value to ``float`` (or ``None``).

    ``.info`` values come back as ``int``, ``float``, ``None``, or
    occasionally an unexpected string; we want a single ``Optional[float]``
    for the schema and a render-friendly ``None`` for anything that won't
    parse cleanly.
    """
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------


def build_market_snapshot(ticker: str, trade_date: str) -> MarketSnapshot:
    """Compute a :class:`MarketSnapshot` for ``ticker`` as of ``trade_date``.

    Every leg is wrapped so a single vendor hiccup never blocks the run
    (decision 2). The snapshot is the only place we mix OHLCV technicals
    with ``.info`` valuation, so each agent gets one coherent view of
    "what the market looked like the moment we started thinking".

    The sector ETF and SPY OHLCV windows are loaded through ``load_ohlcv``
    too — that means once per (ticker, ETF, SPY) per batch, the cached
    CSVs are reused, so the regime leg is effectively free after the
    first run.
    """
    snap = MarketSnapshot(as_of_date=str(trade_date))

    # ---- OHLCV-based technicals ------------------------------------------------
    df: Optional[pd.DataFrame] = None
    try:
        df = load_ohlcv(ticker, trade_date)
    except Exception as exc:
        logger.warning("snapshot: load_ohlcv failed for %s (%s)", ticker, exc)

    if df is not None and not df.empty and "Close" in df.columns:
        try:
            snap.current_price = float(df["Close"].iloc[-1])
        except Exception:
            snap.current_price = None
        snap.week52_high, snap.week52_low = _week52_high_low(df)
        snap.sma_50 = _last_indicator(df, "close_50_sma")
        snap.sma_200 = _last_indicator(df, "close_200_sma")
        snap.atr_14 = _last_indicator(df, "atr")

    # ---- .info-based valuation -------------------------------------------------
    info = get_info_dict(ticker)
    snap.currency = info.get("currency") or info.get("financialCurrency")
    snap.market_cap = _safe_float(info.get("marketCap"))
    snap.pe_ttm = _safe_float(info.get("trailingPE"))
    snap.forward_pe = _safe_float(info.get("forwardPE"))
    snap.eps_ttm = _safe_float(info.get("trailingEps"))
    snap.ebitda = _safe_float(info.get("ebitda"))
    snap.free_cash_flow = _safe_float(info.get("freeCashflow"))
    snap.sector = info.get("sector") or None
    snap.industry = info.get("industry") or None

    # ---- Sector / regime (Tier 1) ---------------------------------------------
    _populate_regime(snap, df)

    return snap


def _populate_regime(snap: MarketSnapshot, stock_df: Optional[pd.DataFrame]) -> None:
    """Compute the sector-regime leg of the snapshot, in-place.

    We pull the *same* OHLCV primitive for the resolved sector ETF and
    SPY, derive 3m/6m returns and the ETF's position vs its own 200DMA,
    then compute the stock's relative strength on the same window. The
    ``regime_tag`` is a deliberately simple heuristic; see decision 10.
    """
    sector_etf = _resolve_sector_etf(snap.sector, snap.industry)
    snap.sector_etf = sector_etf

    etf_df: Optional[pd.DataFrame] = None
    try:
        etf_df = load_ohlcv(sector_etf, snap.as_of_date)
    except Exception as exc:
        logger.warning(
            "snapshot: load_ohlcv failed for sector ETF %s (%s)", sector_etf, exc
        )

    if etf_df is not None and not etf_df.empty:
        snap.sector_etf_ret_3m = _period_return(etf_df, 3)
        snap.sector_etf_ret_6m = _period_return(etf_df, 6)
        sma200 = _last_indicator(etf_df, "close_200_sma")
        try:
            last_close = float(etf_df["Close"].iloc[-1])
            if sma200 is not None:
                snap.sector_etf_above_200dma = last_close >= sma200
        except Exception:
            pass

    spy_df: Optional[pd.DataFrame] = None
    if sector_etf == _SPY_FALLBACK:
        # When we already fell back to SPY for the sector ETF, reuse that
        # frame as the SPY series too — no point paying twice for one ETF.
        spy_df = etf_df
    else:
        try:
            spy_df = load_ohlcv(_SPY_FALLBACK, snap.as_of_date)
        except Exception as exc:
            logger.warning("snapshot: load_ohlcv failed for SPY (%s)", exc)

    stock_ret_6m = _period_return(stock_df, 6) if stock_df is not None else None
    etf_ret_6m = snap.sector_etf_ret_6m
    spy_ret_6m = _period_return(spy_df, 6) if spy_df is not None else None

    if stock_ret_6m is not None and etf_ret_6m is not None:
        snap.rs_vs_sector_6m = stock_ret_6m - etf_ret_6m
    if stock_ret_6m is not None and spy_ret_6m is not None:
        snap.rs_vs_spy_6m = stock_ret_6m - spy_ret_6m

    snap.regime_tag = _classify_regime(
        snap.sector_etf_ret_6m,
        snap.sector_etf_above_200dma,
        snap.rs_vs_sector_6m,
    )


def _classify_regime(
    sector_ret_6m: Optional[float],
    sector_above_200dma: Optional[bool],
    rs_vs_sector_6m: Optional[float],
) -> Optional[str]:
    """Return a coarse regime label for the verified-figures block.

    Decision 10: this is a *soft, clearly-labeled heuristic* that informs
    the agents rather than dictating the target number. Thresholds:

    - "Momentum/re-rating" — sector 6m > +10% AND sector above 200DMA
      AND the stock is at least keeping pace (RS >= 0).
    - "Risk-off/de-rating" — sector 6m < -10% AND sector below 200DMA.
    - "Neutral/mixed" — everything in between, including any case where
      we have *some* sector data but not enough to commit to a side.
    - ``None`` when we lack the inputs entirely.
    """
    if sector_ret_6m is None and sector_above_200dma is None:
        return None

    if (
        sector_ret_6m is not None
        and sector_ret_6m > 0.10
        and sector_above_200dma is True
        and (rs_vs_sector_6m is None or rs_vs_sector_6m >= 0.0)
    ):
        return "Momentum/re-rating"

    if (
        sector_ret_6m is not None
        and sector_ret_6m < -0.10
        and sector_above_200dma is False
    ):
        return "Risk-off/de-rating"

    return "Neutral/mixed"
