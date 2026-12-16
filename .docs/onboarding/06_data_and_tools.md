# Chapter 6 — Data and Tools

> **Where we are:** the agents are wired into a graph (chapter 5). When an analyst's LLM emits a `tool_call`, LangGraph routes it to a `ToolNode`, which dispatches to a Python function.
>
> **Where we're going by the end of this chapter:** you'll know every tool that exists, every parameter it takes, every vendor that backs it, the rate-limit behaviour, the failure modes, and the **permission matrix** — which agent can call which tool. After this chapter you can confidently add a new tool or a new vendor.

## 6.1 The two layers

There are two layers between the agent and the data:

```
agent (LLM)
    │ emits tool_call(name, args)
    ▼
@tool function    ← thin LangChain wrapper, defines the LLM-visible schema
    │ calls route_to_vendor(name, *args)
    ▼
route_to_vendor   ← picks the configured vendor, handles fallback
    │
    ▼
vendor implementation (yfinance / alpha_vantage / ...)
    │
    ▼
HTTP / library call
```

Both layers are deliberate:

- **The `@tool` layer** ([core_stock_tools.py](../../tradingagents/agents/utils/core_stock_tools.py), [technical_indicators_tools.py](../../tradingagents/agents/utils/technical_indicators_tools.py), [fundamental_data_tools.py](../../tradingagents/agents/utils/fundamental_data_tools.py), [news_data_tools.py](../../tradingagents/agents/utils/news_data_tools.py)) is what the LLM sees. It defines the JSON schema, the docstring (which the LLM reads), and the parameter types.
- **The `route_to_vendor` layer** ([interface.py:134](../../tradingagents/dataflows/interface.py#L134)) picks the actual implementation based on `config["data_vendors"]` and handles graceful fallback.

Adding a new vendor doesn't touch the `@tool` layer at all — only the routing dictionary.

## 6.2 The full tool catalogue

Nine tools, four categories.

| Category | Tool | Args | Purpose |
|---|---|---|---|
| `core_stock_apis` | `get_stock_data` | `symbol, start_date, end_date` | OHLCV bars over a date range |
| `technical_indicators` | `get_indicators` | `symbol, indicator, curr_date, look_back_days=30` | Single technical indicator series |
| `fundamental_data` | `get_fundamentals` | `ticker, curr_date` | Comprehensive fundamentals snapshot |
| `fundamental_data` | `get_balance_sheet` | `ticker, freq="quarterly", curr_date=None` | Balance sheet (quarterly/annual) |
| `fundamental_data` | `get_cashflow` | `ticker, freq="quarterly", curr_date=None` | Cash flow statement |
| `fundamental_data` | `get_income_statement` | `ticker, freq="quarterly", curr_date=None` | Income statement |
| `news_data` | `get_news` | `ticker, start_date, end_date` | Per-ticker news articles |
| `news_data` | `get_global_news` | `curr_date, look_back_days=7, limit=5` | Macro / market-wide news |
| `news_data` | `get_insider_transactions` | `ticker` | Form-4 insider buys/sells |

The `Annotated[type, "description"]` wrapping in each `@tool` definition is what becomes the LLM-visible argument description. For example, [news_data_tools.py:6-21](../../tradingagents/agents/utils/news_data_tools.py#L6-L21):

```python
@tool
def get_news(
    ticker: Annotated[str, "Ticker symbol"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
) -> str:
    """Retrieve news data for a given ticker symbol. Uses the configured news_data vendor."""
    return route_to_vendor("get_news", ticker, start_date, end_date)
```

Three things to notice:

1. The docstring is the LLM's primary signal for **when to call this tool**. Keep it short, action-oriented, and accurate.
2. The argument descriptions tell the LLM **what to put in each slot**. The `yyyy-mm-dd format` hint matters — without it, the LLM occasionally emits ISO timestamps or US-style dates and the vendor breaks.
3. The return type is always `str` — the vendor implementations format their dataframes/JSON into a token-efficient text representation before returning. Why string? Because LangGraph wraps the return value in a `ToolMessage` whose content the LLM then reads as plain text. Returning a dataframe would be JSON-stringified anyway.

## 6.3 The permission matrix

This is the critical security/correctness boundary. **Each analyst gets only the tools relevant to its job.** From `TradingAgentsGraph._create_tool_nodes` ([trading_graph.py:155](../../tradingagents/graph/trading_graph.py#L155)):

| Analyst | Tools available |
|---|---|
| **Market Analyst** | `get_stock_data`, `get_indicators` |
| **Social Analyst** | `get_news` |
| **News Analyst** | `get_news`, `get_global_news`, `get_insider_transactions` |
| **Fundamentals Analyst** | `get_fundamentals`, `get_balance_sheet`, `get_cashflow`, `get_income_statement` |

**Bull, Bear, Research Manager, Trader, all three risk debators, and the Portfolio Manager have NO tools.** They synthesise; they don't fetch. This is a deliberate choice with three motivations:

1. **Scope discipline.** A debator with a `get_news` tool would re-litigate the news rather than synthesise the analyst's report. Keeping the tools out forces every downstream agent to take the analyst output as ground truth.
2. **Cost.** Tool calls are expensive (extra LLM round-trips). The deep-LLM-using agents (Research Manager, Portfolio Manager) would burn the most.
3. **Provenance.** When the final decision is wrong, you can ask "did the analyst get the data right?" and "did the synthesis go wrong?" as two independent questions.

The non-overlap matters. Notice the Social Analyst gets only `get_news` (not `get_global_news` or `get_insider_transactions`) and the News Analyst gets `get_news`, `get_global_news`, and `get_insider_transactions`. **They can both call `get_news`** — but the Social Analyst's prompt steers it toward sentiment-bearing news while the News Analyst's prompt steers it toward macro and corporate-action news. Tool overlap is fine when the agents' prompts diverge enough.

## 6.4 The vendor abstraction

Every tool delegates to `route_to_vendor` ([interface.py:134](../../tradingagents/dataflows/interface.py#L134)):

```python
def route_to_vendor(method, *args, **kwargs):
    category = get_category_for_method(method)
    vendor_config = get_vendor(category, method)
    primary_vendors = [v.strip() for v in vendor_config.split(',')]

    # Build fallback chain: primary first, then any other available vendors
    all_available = list(VENDOR_METHODS[method].keys())
    fallback_vendors = primary_vendors.copy()
    for vendor in all_available:
        if vendor not in fallback_vendors:
            fallback_vendors.append(vendor)

    for vendor in fallback_vendors:
        impl_func = VENDOR_METHODS[method][vendor]
        try:
            return impl_func(*args, **kwargs)
        except AlphaVantageRateLimitError:
            continue   # ONLY rate-limit errors trigger fallback

    raise RuntimeError(f"No available vendor for '{method}'")
```

Three things to notice:

### Configuration precedence

`get_vendor(category, method)` checks `config["tool_vendors"][method]` first (per-tool override), falling back to `config["data_vendors"][category]` (category default). The default config ([default_config.py:40-49](../../tradingagents/default_config.py#L40-L49)) has:

```python
"data_vendors": {
    "core_stock_apis":      "yfinance",
    "technical_indicators": "yfinance",
    "fundamental_data":     "yfinance",
    "news_data":            "yfinance",
},
"tool_vendors": {},  # empty by default
```

So out of the box, every tool uses yfinance. To switch all fundamentals to Alpha Vantage but keep prices on yfinance:

```python
config["data_vendors"]["fundamental_data"] = "alpha_vantage"
```

To switch only `get_news` to Alpha Vantage while keeping the rest of `news_data` on yfinance:

```python
config["tool_vendors"]["get_news"] = "alpha_vantage"
```

### Comma-separated vendor lists

`vendor_config.split(',')` lets you say `"alpha_vantage,yfinance"` to declare an explicit fallback order. The router will try Alpha Vantage first, then yfinance on rate-limit. (The implicit fallback chain — appending any remaining vendors to the end — means you usually don't need this.)

### The fallback rule: rate limits only

This is intentional. **Only `AlphaVantageRateLimitError` triggers fallback** to the next vendor. Why?

- **Network errors** (timeouts, 5xx) might be transient. Failing loudly lets the agent retry on its own next loop iteration.
- **Bad arguments** (unknown ticker, invalid date) should propagate so the LLM sees the error message in the `ToolMessage` and can correct itself. Silently switching vendors here would mask LLM mistakes.
- **Rate limits** are vendor-specific quota issues, not data issues. Switching to a different vendor with the same arguments is the right move.

Alpha Vantage's free tier is **25 requests per day**, and the `AlphaVantageRateLimitError` is raised by [alpha_vantage_common.py:73-78](../../tradingagents/dataflows/alpha_vantage_common.py#L73-L78) when the API returns a JSON body containing the words "rate limit" or "api key" in the `Information` field. Yes — Alpha Vantage signals exhaustion by returning HTTP 200 with a JSON message rather than a 429. The parser handles that quirk so the rest of the codebase can treat it as a normal exception.

## 6.5 The two vendors today

| Vendor | Auth | Quality | Cost | Failure modes |
|---|---|---|---|---|
| **yfinance** | None | Good for US equities, weaker globally; OHLCV is reliable; news is best-effort scrape | Free | Yahoo's HTML/JSON layout changes occasionally → library breaks until upgraded |
| **alpha_vantage** | `ALPHA_VANTAGE_API_KEY` env var | Cleaner fundamentals, structured news with sentiment scores, technicals computed server-side | Free tier: 25 req/day. Premium: $$$/month | Rate limit, regional restrictions, occasional indicator-name mismatches |

### Why yfinance is the default

- **No API key.** A new user clones the repo and `propagate("NVDA", ...)` works without touching `.env`. This matters massively for adoption.
- **Sufficient for the demo.** The default flow does ~10 tool calls per run; yfinance handles them comfortably.
- **Zero cost.** Important when you're iterating on prompts and re-running 100 times.

### Why Alpha Vantage exists at all

Three real reasons production users want it:

1. **Sentiment scores on news.** Alpha Vantage's `NEWS_SENTIMENT` returns a numerical sentiment alongside each article. yfinance just returns the article. The Social Analyst can use either, but the Alpha Vantage variant is more structured.
2. **International coverage.** Less holey than yfinance for non-US tickers.
3. **Stable schema.** Alpha Vantage publishes a stable JSON contract; yfinance breaks roughly every six months when Yahoo changes its undocumented endpoints.

If you're running this in production and Yahoo's CSS class names change tomorrow, you want the Alpha Vantage fallback already configured.

## 6.6 The `VENDOR_METHODS` registry

Every tool/vendor pair is one entry in this dict ([interface.py:69](../../tradingagents/dataflows/interface.py#L69)):

```python
VENDOR_METHODS = {
    "get_stock_data": {
        "alpha_vantage": get_alpha_vantage_stock,
        "yfinance":      get_YFin_data_online,
    },
    "get_indicators": {
        "alpha_vantage": get_alpha_vantage_indicator,
        "yfinance":      get_stock_stats_indicators_window,
    },
    # ... seven more
}
```

This is **the entire vendor registration surface**. Adding Polygon support for stock data is one line:

```python
"get_stock_data": {
    "alpha_vantage": get_alpha_vantage_stock,
    "yfinance":      get_YFin_data_online,
    "polygon":       get_polygon_stock,    # ← new
},
```

…plus the implementation function `get_polygon_stock(symbol, start_date, end_date) -> str` somewhere under `dataflows/`. The `@tool` definition, the routing logic, the agent prompts — none of them change.

This is one of the parts of the codebase that a new contributor can extend most safely. Chapter 11 walks through doing exactly this as a first PR.

## 6.7 The technical-indicator tool: a special case

`get_indicators` is the one tool where the LLM is most likely to misbehave. Notice the wrapper at [technical_indicators_tools.py:25-32](../../tradingagents/agents/utils/technical_indicators_tools.py#L25-L32):

```python
indicators = [i.strip().lower() for i in indicator.split(",") if i.strip()]
results = []
for ind in indicators:
    try:
        results.append(route_to_vendor("get_indicators", symbol, ind, curr_date, look_back_days))
    except ValueError as e:
        results.append(str(e))
return "\n\n".join(results)
```

The schema says "single indicator" but **LLMs sometimes pass `"rsi,macd,boll"` anyway**. Rather than letting the vendor crash, the wrapper splits the string and runs the tool once per indicator. This is a "be liberal in what you accept" patch — it's the only place we tolerate the LLM violating the schema, because the cost of doing so (one extra `for` loop) is much lower than the cost of the agent retrying, getting the same error, and burning tokens.

The Market Analyst prompt also instructs the model to **call this tool once per indicator and pick at most 8** — see chapter 4. That keeps the indicator-fetching loop bounded.

## 6.8 The yfinance side: fundamentals are computed locally

For yfinance, `get_fundamentals` doesn't fetch a single "fundamentals report" endpoint — there isn't one. It composes the report from yfinance's `Ticker.info` and the three financial statements, computes the ratios in Python, and formats them as text ([y_finance.py](../../tradingagents/dataflows/y_finance.py)). The same is true for technical indicators: the `stockstats` library ([stockstats_utils.py](../../tradingagents/dataflows/stockstats_utils.py)) computes RSI / MACD / Bollinger / ATR / VWMA from raw OHLCV.

For Alpha Vantage, those are server-side computations. Both paths return the same string shape so the LLM can't tell which vendor served the request.

## 6.9 Date handling

Two formats live in the code:

- **`yyyy-mm-dd`** — what every tool's argument schema says. LLMs reliably emit this.
- **`YYYYMMDDTHHMM`** — what Alpha Vantage's `time_from` / `time_to` parameters require ([alpha_vantage_common.py:17](../../tradingagents/dataflows/alpha_vantage_common.py#L17)).

`format_datetime_for_api` in `alpha_vantage_common.py` does the conversion at the vendor boundary. The `@tool` layer never sees the second format. This is the discipline: **vendor quirks live in the vendor files, not in the tool definitions.**

## 6.10 Caching

There's no shared HTTP cache layer today. Each vendor does its own thing:

- **yfinance** has internal session caching that helps within one process but doesn't persist across runs.
- **Alpha Vantage** doesn't cache; every call is a network round-trip.

The bigger persistence we *do* have is `data_cache_dir` (`~/.tradingagents/cache/`), but that's reserved for things like checkpoints and any vendor-specific persistent caches. Adding a global on-disk HTTP cache (e.g. `requests-cache`) is on the future-work list — see [chapter 14](14_future_plans.md). It would dramatically cut Alpha Vantage quota burn during prompt-iteration loops.

## 6.11 Failure modes you'll actually hit

| Symptom | Likely cause | Fix |
|---|---|---|
| `AlphaVantageRateLimitError` raised → caller re-runs and works | Hit the 25/day free quota; fallback to yfinance succeeded silently | Expected. Watch the logs to confirm yfinance served the request. |
| `RuntimeError: No available vendor for 'get_X'` | Both vendors failed (rare; usually means yfinance is down too) | Check network. |
| `KeyError` in `Ticker.info` after yfinance upgrade | Yahoo changed their JSON schema | Pin yfinance version, or add a guard in the vendor file |
| LLM keeps calling `get_stock_data` with wrong date format | The LLM ignored the schema hint | Add a more explicit example in the analyst's prompt |
| `get_news` returns empty for an obscure ticker | Vendor has no coverage | Switch the per-tool vendor for that run, or accept the gap |
| Indicator name mismatch (`"bbands"` vs `"boll"`) | LLM used a synonym not in our menu | The Market Analyst prompt enumerates the canonical names; if you see this, the prompt drifted |

## 6.12 What's next

The agents have data. They produce analyst reports. The Bull and Bear consume those reports, debate, and the Research Manager synthesises. The Portfolio Manager additionally reads `past_context` — past decisions for this same ticker, with reflections on whether they panned out.

Where does that `past_context` come from, and how do we keep it relevant without overwhelming the prompt? That's RAG and memory.

Turn to [07_rag_and_memory.md](07_rag_and_memory.md).

## Learn more

- **LangChain `@tool` reference** — covers the `Annotated` type-hint convention and how the JSON schema is generated.
- **LangGraph `ToolNode` source** — short and worth reading once; demystifies how `tool_calls` are dispatched.
- **yfinance README** ([github.com/ranaroussi/yfinance](https://github.com/ranaroussi/yfinance)) — what each method actually scrapes and where Yahoo's undocumented endpoints live.
- **Alpha Vantage docs** ([alphavantage.co/documentation](https://www.alphavantage.co/documentation/)) — the function reference, especially `NEWS_SENTIMENT` and the technical indicator parameter naming.
- **`requests-cache`** docs — for when you implement on-disk caching (chapter 14 lists this as future work).
