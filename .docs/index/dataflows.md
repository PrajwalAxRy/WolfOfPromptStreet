# TradingAgents — Dataflows Layer Index

Detailed class/function inventory for `tradingagents/dataflows/`.

---

## `interface.py` — Vendor Routing

**The single point of contact between agents and data.** All agent tool wrappers call `route_to_vendor` here — never vendor implementations directly.

**Functions:**
- `route_to_vendor(method, *args, **kwargs)` — resolves vendor from config, calls implementation, falls back through other vendors on `AlphaVantageRateLimitError`
- `get_vendor(category, method=None)` — resolves configured vendor (tool-level override takes priority over category default)
- `get_category_for_method(method)` — returns the data category that owns the named tool

**Routing matrix:** `TOOLS_CATEGORIES` (method → category), `VENDOR_LIST` (available vendors), `VENDOR_METHODS` (vendor → implementations)

**Categories:** `core_stock_apis`, `technical_indicators`, `fundamental_data`, `news_data`

---

## `config.py` — Runtime Config Singleton

- `initialize_config()` — populates global `_config` from `DEFAULT_CONFIG` if unset
- `set_config(config)` — merges custom dict into global config
- `get_config()` — returns copy of current config (initialises if needed)

---

## `utils.py` — Generic Helpers

- `safe_ticker_component(value, *, max_len=32)` — validates ticker is safe for filesystem paths; rejects `..`, separators, null bytes, whitespace, empty, non-string, overlong, dot-only inputs. **Always use this before interpolating a ticker into a path.**
- `save_output(data, tag, save_path=None)` — optional CSV writer with logging
- `get_current_date()` → `YYYY-MM-DD`
- `decorate_all_methods(decorator)` — class decorator applying a decorator to every callable
- `get_next_weekday(date)` — bumps weekend dates to the following Monday

---

## yfinance Implementations

### `y_finance.py`

Primary yfinance data source for all data categories.

**Functions:**
- `get_YFin_data_online(symbol, start_date, end_date)` — fetches `yf.Ticker.history`, returns CSV string
- `get_stock_stats_indicators_window(symbol, indicator, curr_date, look_back_days)` — computes indicator window via `_get_stock_stats_bulk`; appends human-readable description
- `_get_stock_stats_bulk(symbol, indicator, curr_date)` — single-pass bulk calculation via `stockstats.wrap`, returns date→value dict
- `get_fundamentals(ticker, curr_date=None)` — curated subset of `yf.Ticker.info` fields
- `get_balance_sheet(ticker, freq="quarterly", curr_date=None)` — trims columns past `curr_date`
- `get_cashflow(ticker, freq, curr_date)` — same pattern
- `get_income_statement(ticker, freq, curr_date)` — same pattern
- `get_insider_transactions(ticker)` — insider-transaction CSV via yfinance

### `yfinance_news.py`

- `get_news_yfinance(ticker, start_date, end_date)` — up to 20 ticker articles via `yf.Ticker.get_news`, filtered by date
- `get_global_news_yfinance(curr_date, look_back_days=7, limit=10)` — macro news via multiple `yf.Search` queries, deduplicated by title, look-ahead guarded
- `_extract_article_data(article)` — normalises yfinance nested `content` structure to flat dict

### `stockstats_utils.py`

yfinance OHLCV loader with caching and stockstats-based indicator computation.

- `StockstatsUtils.get_stock_stats(symbol, indicator, curr_date)` — single indicator value via `stockstats` library
- `yf_retry(func, max_retries=3, base_delay=2.0)` — exponential-backoff for `YFRateLimitError`
- `_clean_dataframe(data)` — coerces dates/numerics, drops NaN closes, forward/back-fills
- `load_ohlcv(symbol, curr_date)` — downloads or reads ~5 years of OHLCV from cache, trims to `curr_date` (prevents look-ahead)
- `filter_financials_by_date(data, curr_date)` — drops financial columns whose period end is after `curr_date`

Cache path: `config["data_cache_dir"]/{ticker}-YFin-data-{start}-{end}.csv`

---

## Alpha Vantage Implementations

### `alpha_vantage.py`

Re-exports all AV functions from submodules: `get_stock`, `get_indicator`, `get_fundamentals`, `get_balance_sheet`, `get_cashflow`, `get_income_statement`, `get_news`, `get_global_news`, `get_insider_transactions`.

### `alpha_vantage_common.py` — Shared Utilities

- `AlphaVantageRateLimitError` — raised on rate-limit/key info responses; triggers vendor fallback in `interface.py`
- `get_api_key()` — reads `ALPHA_VANTAGE_API_KEY` from env or raises
- `format_datetime_for_api(date_input)` — converts to `YYYYMMDDTHHMM` format
- `_make_api_request(function_name, params)` — HTTP GET with API key injection, rate-limit detection
- `_filter_csv_by_date_range(csv_data, start_date, end_date)` — trims CSV rows outside the range

Base URL: `https://www.alphavantage.co/query`

### `alpha_vantage_stock.py`

- `get_stock(symbol, start_date, end_date)` — `TIME_SERIES_DAILY_ADJUSTED`; uses compact vs full output based on recency; trims to requested range

### `alpha_vantage_indicator.py`

- `get_indicator(symbol, indicator, curr_date, look_back_days, interval="daily", time_period=14, series_type="close")` — dispatches to SMA/EMA/MACD/RSI/BBANDS/ATR/VWMA endpoints

Supported indicators: `close_50_sma`, `close_200_sma`, `close_10_ema`, `macd`, `macds`, `macdh`, `rsi`, `boll`, `boll_ub`, `boll_lb`, `atr`, `vwma` (note: VWMA unsupported by AV API — returns informative message)

### `alpha_vantage_fundamentals.py`

- `get_fundamentals(ticker, curr_date=None)` — `OVERVIEW` endpoint
- `get_balance_sheet(ticker, freq="quarterly", curr_date=None)` — `BALANCE_SHEET`, filtered
- `get_cashflow(ticker, freq="quarterly", curr_date=None)` — `CASH_FLOW`, filtered
- `get_income_statement(ticker, freq="quarterly", curr_date=None)` — `INCOME_STATEMENT`, filtered
- `_filter_reports_by_date(result, curr_date)` — drops `annualReports`/`quarterlyReports` entries after `curr_date`

### `alpha_vantage_news.py`

- `get_news(ticker, start_date, end_date)` — `NEWS_SENTIMENT` filtered by ticker and date range
- `get_global_news(curr_date, look_back_days=7, limit=50)` — `NEWS_SENTIMENT` with macro topic filter (`financial_markets,economy_macro,economy_monetary`)
- `get_insider_transactions(symbol)` — `INSIDER_TRANSACTIONS` endpoint
