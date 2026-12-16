# Chapter 2 — Finance for Devs

> **Where we are:** we know we're building a multi-agent LLM system that turns a `(ticker, date)` into a structured Buy/Hold/Sell decision. Before we design the agents, we need enough finance vocabulary to know what each agent should be looking at.
>
> **Where we're going by the end of this chapter:** you'll have just enough finance to follow the rest of the guide. We are deliberately not trying to make you a quant — we're trying to make you fluent enough to read an agent's prompt and recognise what it's asking for.

If you already work in finance, skim or skip. Everyone else: read it once. Bookmark it. Come back when a chapter mentions a term you forgot.

## 2.1 The market, briefly

A **stock** is a fractional ownership claim on a company. **Tickers** identify them: `AAPL` for Apple, `MSFT` for Microsoft. Tickers are exchange-qualified for non-US listings: `SHOP.TO` (Shopify on the Toronto Stock Exchange), `BARC.L` (Barclays on London), `0700.HK` (Tencent on Hong Kong), `7203.T` (Toyota on Tokyo).

> 📌 **Why this matters in our codebase:** every agent's prompt includes `build_instrument_context(ticker)` (see [agent_utils.py:37](../../tradingagents/agents/utils/agent_utils.py#L37)) which tells the LLM "use this exact ticker, preserving any exchange suffix". We learned the hard way that LLMs strip suffixes when they think the user "just meant Toyota".

**Exchanges** are venues where shares trade. NYSE and Nasdaq are the big US ones. Shares trade during **market hours** (NYSE/Nasdaq: 9:30 AM – 4:00 PM US Eastern). Pre-market and after-hours sessions exist but are thinly traded.

**Bid / Ask.** At any instant there is a highest price someone is willing to **buy** at (the **bid**) and a lowest price someone is willing to **sell** at (the **ask**). The gap is the **spread**. For a liquid mega-cap (AAPL), the spread is one cent. For an illiquid micro-cap, it can be 5%+. Spread is a hidden trading cost.

**Order types** (the relevant ones for us):
- **Market order**: "buy/sell now at whatever price". Crosses the spread.
- **Limit order**: "buy at $X or better; otherwise wait". You may not fill.
- **Stop-loss**: "if the price drops to $X, sell." Used to cap downside.

We don't *execute* orders in this project — we only *recommend* them. But our `Trader` agent does propose `entry_price` and `stop_loss` levels (see the `TraderProposal` schema in [schemas.py:109](../../tradingagents/agents/schemas.py#L109)).

## 2.2 Price data: OHLCV

When you ask for a stock's price history, you get bars. Each bar covers a time period (typically one day) and has five fields:

| Field | Meaning |
|---|---|
| **O**pen | First trade price of the period |
| **H**igh | Highest price during the period |
| **L**ow | Lowest price during the period |
| **C**lose | Last trade price of the period |
| **V**olume | Total shares traded during the period |

This is the OHLCV format. In our codebase it's what the `get_stock_data` tool returns ([core_stock_tools.py:7](../../tradingagents/agents/utils/core_stock_tools.py#L7)). It's a CSV-shaped string the LLM reads directly.

**Adjusted vs. raw prices.** Companies do **stock splits** (a 2-for-1 split halves the price and doubles the share count) and pay **dividends** (cash out to shareholders, which mechanically reduces the price). The raw historical price gets a discontinuity at each event. **Adjusted prices** smooth those out so a 5-year chart is comparable end-to-end. Yahoo Finance returns adjusted close by default, which is what we use. If you ever compute returns yourself, use adjusted prices or you'll mistake a $0.20 dividend for a $0.20 loss.

**Returns.** A simple return over $n$ days is

$$r_n = \frac{P_t - P_{t-n}}{P_{t-n}}$$

where $P_t$ is the close on day $t$. Our memory-log resolution loop uses this exactly: see [trading_graph.py:200](../../tradingagents/graph/trading_graph.py#L200) — `(stock["Close"].iloc[actual_days] - stock["Close"].iloc[0]) / stock["Close"].iloc[0]`.

**Alpha** is the return *over and above a benchmark*. If you returned +3% in a week and SPY (the S&P 500 ETF benchmark) returned +1% in the same week, your alpha is +2%:

$$\alpha = r_{\text{stock}} - r_{\text{benchmark}}$$

We use SPY as the benchmark in `_fetch_returns` ([trading_graph.py:191](../../tradingagents/graph/trading_graph.py#L191)). A correct directional call that beats SPY is an "alpha-positive" decision.

## 2.3 Fundamental analysis

The bet behind fundamental analysis: **price eventually tracks intrinsic value, and intrinsic value is computable from the company's financial statements.**

There are three statements. They are filed quarterly (10-Q in the US) and annually (10-K). Our `Fundamentals Analyst` reads them through the `get_balance_sheet`, `get_cashflow`, and `get_income_statement` tools ([fundamental_data_tools.py](../../tradingagents/agents/utils/fundamental_data_tools.py)).

### Income statement

Tells you what the company earned in a period.

```
Revenue                             $100
- Cost of goods sold                 $40
= Gross profit                       $60
- Operating expenses (SG&A, R&D)     $30
= Operating income                   $30
- Interest expense                    $5
- Taxes                               $6
= Net income                         $19
```

**Earnings per share (EPS)** is `Net income / Shares outstanding`. Wall Street fixates on EPS because it's a per-share number (i.e. the part you actually own).

### Balance sheet

A snapshot. **Assets = Liabilities + Equity** by definition.

| Side | What it is |
|---|---|
| Assets | Cash, accounts receivable, inventory, property, intangibles |
| Liabilities | Debt (short and long term), accounts payable, deferred revenue |
| Equity | What's left for shareholders if you sold everything and paid the debt |

### Cash flow statement

**Net income lies; cash doesn't.** A company can show profit but bleed cash (recognising revenue before customers pay). The cash flow statement breaks total cash movement into three buckets:

- **Operating** — cash from the actual business
- **Investing** — capex, M&A
- **Financing** — debt issuance, buybacks, dividends

The most important number on the page is **Free Cash Flow (FCF)**:

$$\text{FCF} = \text{Cash from operations} - \text{Capex}$$

Free cash is what the company can return to shareholders without borrowing.

### Key ratios

These are what every fundamentals research note (and our `Fundamentals Analyst` prompt) refers to.

| Ratio | Formula | What it tells you |
|---|---|---|
| **P/E** (price to earnings) | $\dfrac{\text{Price}}{\text{EPS}}$ | How many years of current earnings the market is willing to pay for the stock. High = expensive (or expected to grow fast). |
| **P/B** (price to book) | $\dfrac{\text{Price}}{\text{Book value per share}}$ | How much the market values the company over its accounting equity. |
| **ROE** (return on equity) | $\dfrac{\text{Net income}}{\text{Equity}}$ | How efficiently the company turns shareholder capital into profit. |
| **ROA** (return on assets) | $\dfrac{\text{Net income}}{\text{Assets}}$ | Same idea, but per dollar of assets. |
| **Debt/Equity** | $\dfrac{\text{Total debt}}{\text{Equity}}$ | Leverage. High = risky in downturns. |
| **Gross margin** | $\dfrac{\text{Gross profit}}{\text{Revenue}}$ | Pricing power. Tech ~70%, retail ~25%. |
| **Operating margin** | $\dfrac{\text{Operating income}}{\text{Revenue}}$ | Profitability after running the business. |

> 📌 **In our codebase:** the fundamentals analyst prompt asks the LLM to "write a comprehensive report of the company's fundamental information" ([fundamentals_analyst.py:27](../../tradingagents/agents/analysts/fundamentals_analyst.py#L27)) and gives it the four statement tools. We don't hand-pick which ratios to compute — we let the LLM decide based on what's salient for that ticker.

## 2.4 Technical analysis

The bet behind technical analysis: **price and volume contain enough information about market psychology to predict short-term moves, regardless of fundamentals.**

Your reaction may be skepticism. That's fine. The reality is: enough market participants believe and trade off these signals that the signals become self-fulfilling on short horizons. We treat technicals as one input among many, not gospel.

The `Market Analyst` ([market_analyst.py](../../tradingagents/agents/analysts/market_analyst.py)) is allowed to pick **up to 8** indicators from a fixed menu. Below is the menu, grouped by what each measures.

### Moving averages (trend)

A moving average smooths price noise. Two flavours:

- **SMA** (Simple Moving Average): plain average of the last $N$ closes.
  $$\text{SMA}_t^{(N)} = \frac{1}{N} \sum_{i=0}^{N-1} P_{t-i}$$
- **EMA** (Exponential Moving Average): recent prices weighted more. Reacts faster.
  $$\text{EMA}_t = \alpha P_t + (1 - \alpha) \text{EMA}_{t-1}, \quad \alpha = \frac{2}{N+1}$$

Reads:
- Price > 50-SMA = short-term uptrend.
- Price > 200-SMA = long-term uptrend.
- 50-SMA crossing above 200-SMA = "golden cross" (bullish). Below = "death cross" (bearish).

### MACD (momentum)

**Moving Average Convergence Divergence**. Three lines:

$$\text{MACD} = \text{EMA}_{12} - \text{EMA}_{26}$$
$$\text{Signal} = \text{EMA}_9(\text{MACD})$$
$$\text{Histogram} = \text{MACD} - \text{Signal}$$

When the MACD crosses above the signal line, momentum is turning up; below, down. The histogram visualises the strength.

### RSI (oscillator)

**Relative Strength Index**. Bounded 0–100. > 70 = overbought; < 30 = oversold.

$$\text{RSI} = 100 - \frac{100}{1 + RS}, \quad RS = \frac{\text{avg gain over } N}{\text{avg loss over } N}$$

Caveat the prompt explicitly mentions: in strong trends, RSI can stay > 70 for weeks without reversing. Don't trade it standalone.

### Bollinger Bands (volatility)

Middle band = 20-period SMA. Upper / lower bands = middle ± 2 standard deviations. The bands widen in volatility, narrow in calm.

- Price touches upper band: potential overbought (or breakout if momentum is up).
- Price touches lower band: potential oversold.
- Bands narrowing ("squeeze"): big move incoming, direction unknown.

### ATR (volatility)

**Average True Range**. Average daily price range over $N$ days. Used to size stop-losses: a typical stop is `entry_price - 2 * ATR`. Doesn't predict direction; sizes risk.

### VWMA (volume-weighted)

A moving average where each day is weighted by its volume. Confirms trends — a price move with high volume is "real"; on low volume it might be a fluke.

> 📌 **In our codebase:** the market analyst's prompt enumerates all of these and tells the LLM to pick **up to 8** that give complementary information. The full menu is in the system prompt at [market_analyst.py:23](../../tradingagents/agents/analysts/market_analyst.py#L23). The actual indicator math is delegated to the `stockstats` library via [technical_indicators_tools.py](../../tradingagents/agents/utils/technical_indicators_tools.py).

## 2.5 Sentiment and news

LLMs are good at this part. We point them at news streams and let them summarise.

In our codebase:
- **`get_news(ticker, start_date, end_date)`** — company-specific news. Used by both the Social Media Analyst and the News Analyst.
- **`get_global_news(curr_date, look_back_days, limit)`** — broader macro / world news.

There is a deliberate split: the **Social Media Analyst** focuses on the company-specific narrative (what people are saying about *this* stock), while the **News Analyst** zooms out to macro context (rates, geopolitics, sector flows). Both feed into the bull/bear debate.

We do not currently quantify sentiment with a numerical score — the LLM produces prose. (See [chapter 14](14_future_plans.md) for thoughts on adding that.)

## 2.6 Portfolio concepts

Even though we analyse one ticker at a time, the **Portfolio Manager** agent has to think about position sizing — i.e. how big a bet to take. Three concepts you'll see in its prompt:

**Position sizing.** The fraction of total capital you put into one position. Standard rules of thumb: never more than 5% in a single name, never more than 25% in a single sector. Our PM uses qualitative sizing: "consistent with an Overweight rating", "5% of portfolio".

**Diversification.** Owning many uncorrelated bets reduces variance without reducing expected return. Mathematically:

$$\sigma_{\text{portfolio}}^2 = \sum_i w_i^2 \sigma_i^2 + \sum_{i \ne j} w_i w_j \sigma_i \sigma_j \rho_{ij}$$

With $\rho_{ij} < 1$, the cross terms shrink — variance falls. This is why an index fund of 500 stocks is less volatile than any one of them.

**Risk-adjusted return.** Raw return without context is meaningless. Two ratios for it:

$$\text{Sharpe Ratio} = \frac{E[R_p - R_f]}{\sigma_p}$$

(excess return per unit of total volatility — what you'd quote to a generalist).

$$\text{Sortino Ratio} = \frac{E[R_p - R_f]}{\sigma_{\text{downside}}}$$

(excess return per unit of *downside* volatility — what you'd quote to someone who doesn't mind upside surprises).

## 2.7 Backtesting (and why backtests lie)

A backtest replays a strategy on historical data and reports what it would have done. Three classes of bug make almost every backtest optimistic:

1. **Look-ahead bias.** Your backtest accidentally uses information that wasn't yet available on the decision date. Example: training on the 2020 S&P 500 constituents — but Tesla wasn't *added* until December 2020, so you've leaked future-knowledge of what survived.
2. **Survivorship bias.** Your historical universe contains only companies that exist today. The companies that went bankrupt are gone, so your backtest looks great. (The 1990 S&P 500 had ~half its companies eventually delisted.)
3. **Transaction costs.** Real fills include bid-ask spread, commission, slippage, and market impact. Naive backtests skip these and a 1% / year edge evaporates.

We do **not** ship a backtesting harness yet. It's listed as a financial improvement in [chapter 14](14_future_plans.md) — and when we do ship it, it will need to handle all three biases.

What we **do** ship is a much weaker outcome loop: each decision is timestamped, and on the next same-ticker run the framework fetches the realised 5-day return vs SPY and asks the LLM to reflect on whether the call was right (see [chapter 7](07_rag_and_memory.md) on the memory log). This is *not* a backtest — it's a self-supervised feedback signal.

## 2.8 Macro context (the minimum you need)

Macro shows up in our **News Analyst** and is the elephant in the room for any trade. The Federal Reserve setting interest rates, the CPI print, the FOMC dot plot — all of these move every stock simultaneously by changing the discount rate or the risk premium.

You do not need to model macro to follow this guide. You only need to know:

- **Rates up** = future earnings worth less today (higher discount) = growth stocks fall hardest.
- **Rates down** = future earnings worth more = growth stocks rip.
- **CPI hot** (inflation up) = Fed likely to raise/hold rates = bearish for risk assets.
- **CPI cool** = Fed can cut = bullish.
- **FX** matters for multinationals: a strong dollar hurts US exporters' overseas earnings when translated back.

The News Analyst's prompt asks for "the current state of the world that is relevant for trading and macroeconomics" — it's the agent that pulls these threads in.

## 2.9 Putting it together: how each agent uses what

Now reread the agent roster with the finance vocabulary loaded.

| Agent | Inputs (financial) | Outputs |
|---|---|---|
| Market Analyst | OHLCV + technical indicators | Trend / momentum / volatility report |
| Social Media Analyst | Company news + sentiment prose | Sentiment narrative |
| News Analyst | Global news, macro events | World-state report |
| Fundamentals Analyst | Income, balance sheet, cashflow, ratios | Quality / valuation report |
| Bull Researcher | All four reports | Buy thesis |
| Bear Researcher | All four reports | Avoid thesis |
| Research Manager | Bull/bear debate | Investment plan with rating |
| Trader | Investment plan + reports | Buy/Sell/Hold + entry / stop |
| Aggressive / Conservative / Neutral Risk | Trader plan + reports | Risk arguments |
| Portfolio Manager | Risk debate + plan + memory | Final rating + sizing |

You should be able to glance at this table and say "yes, that's a reasonable division of labour — that's what a real trading desk does, more or less." That's the validation we want before designing them in detail in [chapter 4](04_designing_the_agents.md).

## 2.10 What's next

Now that you can read finance, you need to be able to read agents. Chapter 3 is the LLM and multi-agent primer: we go from "what is an LLM" through tool-use → single agent → multi-agent → why we picked LangGraph as the orchestrator.

After chapter 3, you'll have the entire conceptual stack loaded and we can start designing the agents in chapter 4.

## Learn more

If you want a real finance education:

- **A Random Walk Down Wall Street** (Burton Malkiel) — the classic intro to markets. Read once.
- **Investing: The Last Liberal Art** (Robert Hagstrom) — multidisciplinary view of investing.
- **Quantitative Equity Portfolio Management** (Ludwig Chincarini & Daehwan Kim) — the rigorous text on factor models.
- **Options, Futures, and Other Derivatives** (John Hull) — the canonical derivatives reference. Skim chapters 1–4 even if you never touch options.
- **Active Portfolio Management** (Grinold & Kahn) — the rigorous text on alpha generation. Hard going. Skim.
- **Securities Analysis** (Graham & Dodd) — the founding text on fundamentals. Worth reading the first 50 pages.
- **The Intelligent Investor** (Graham) — Graham's accessible book. Read once.
- **Inside the Black Box** (Rishi Narang) — what quant funds actually do. Worth a weekend.
- **Earnings call transcripts on seekingalpha.com** — read three for one company over a year. You'll learn more about how analysts think than from any book.
- **Federal Reserve Economic Data (FRED)** — free macro data dashboard.
- **Investopedia** — the dictionary. Bookmark it.
