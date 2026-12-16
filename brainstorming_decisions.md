# Brainstorming Decisions

## Phase 2: Universe And Screening

### Decision Context

Phase 2 defines how Alpha Cadence Simulator decides which stocks are eligible for analysis before spending LLM/API budget.

### Confirmed Decisions

- Strategy quality is the primary optimization goal for v1 screening decisions, even though cost containment remains an important constraint.
- Strategy styles should have their own default screener behavior instead of using a fully strategy-agnostic screener.
- The main product risk to guard against is missing good candidates, not merely overspending or exposing too much complexity.
- V1 screening should use hard gates only to remove clearly non-investable names, such as invalid data, insufficient liquidity, excluded tickers, or otherwise unsuitable securities.
- After hard gates, each strategy style should apply its own scoring model to rank eligible candidates.
- Current holdings should always be evaluated in each cycle unless they are invalid, delisted, or otherwise impossible to price/analyze.
- The shortlist should include a small exploration lane to reduce the risk of missing promising non-obvious candidates.
- V2 may add a user review/tweak step where users can inspect and adjust the selected 40-50 stock shortlist before it goes to full AI analysis.
- From this point forward, screening, sector tolerance, concentration tolerance, and candidate selection behavior should be defined individually per strategy style rather than through a blanket diversification policy.
- Strategy-specific concentration behavior can differ materially; for example, a Momentum strategy may allow far higher single-position concentration than a Balanced strategy, subject to later allocation/risk-engine decisions.
- V1 should implement only two selectable/usable strategy styles: Momentum Leaders and Balanced Alpha.
- Other strategy styles can appear in the UI as visible future options, but should be disabled or marked as coming soon.
- V1 Phase 2 screening should be yfinance-only and deterministic before the 40-50 stock shortlist goes to full AI analysis.
- V1 should not use LLM triage during screening; LLM-based deep analysis begins only after the deterministic shortlist is selected.
- yfinance data should support price history, volume/liquidity, market cap, sector/industry metadata, available fundamentals, valuation fields, beta/risk fields, and ticker news where available.
- News from `ticker.news` may be analyzed with lightweight Python sentiment tooling such as VADER or TextBlob, but this should act as a scoring signal rather than a hard gate or full investment judgment.
- V1 should not require one centralized shared yfinance feature schema that every strategy must use.
- Each strategy style should define the yfinance fields and derived signals it needs independently.
- Strategy scorers should use a shared database/cache lazily: if a required ticker field or derived signal is already present and fresh enough, reuse it; otherwise fetch or compute it, then save it back for future strategies/cycles.
- The shared database/cache should preserve enough metadata for reproducibility, including source, ticker, field/signal name, value, as-of date or period, fetched timestamp, and freshness status.
- Price, volume, momentum, volatility, and other market-derived screening signals should refresh every Alpha Run cycle.
- Fundamental data should refresh whenever new fundamental data is available, rather than being refetched blindly on every cycle.
- For broad universes such as the S&P 500, v1 should use layered yfinance fetching: evaluate the full universe with cheap market data first, then fetch slower/noisier enrichments only when needed.
- All universe candidates should receive price, volume, liquidity, return, relative-strength, volatility, and drawdown screening every cycle.
- Fundamentals, valuation fields, sector/industry metadata, and beta should be cached and refreshed lazily based on freshness or detected changes.
- News from `ticker.news` should not be fetched for every universe candidate by default; it should be fetched for narrowed preliminary candidates, current holdings, or candidates whose strategy profile needs news/sentiment confirmation.
- A practical v1 flow is full-universe market screening, preliminary ranking to roughly 100-150 candidates plus current holdings, targeted news/enrichment refresh, final strategy scoring, then 40-50 stock shortlist assembly.
- Technical indicators not directly provided by yfinance should be computed internally from yfinance OHLCV history when needed.
- Examples of internally computed indicators include moving averages such as MA50/MA200, moving-average crossovers, relative strength, drawdown, volatility, volume expansion, trend consistency, and distance from highs/lows.
- Derived technical indicators should be stored in the shared database/cache with their calculation version and input data period so they remain reproducible.
- V1 hard gates should use a two-level system: common investability gates shared across strategies, plus optional strategy/lane-specific hard gates used sparingly when a strategy truly requires them.
- Common hard gates should focus on whether a ticker can be responsibly screened and analyzed, not whether it is attractive.
- Common hard gates should include valid ticker resolution, recent usable price, enough price history for required calculations, minimum liquidity, minimum market cap, not user-excluded, common-equity-like instrument suitability, not delisted/unpriceable, and basic data integrity.
- Strategy-specific hard gates should be rare; most strategy differentiation should happen through scoring and shortlist assembly rather than rejection.
- Current holdings should be allowed to bypass normal liquidity, market-cap, and strategy-fit hard gates so they continue to receive hold/sell/trim analysis.
- Current holdings should only fail hard gates when they are invalid, unpriceable, delisted, or lack enough usable data to produce even a minimal decision context.
- The default v1 deep-analysis shortlist size should be 50 stocks.
- The preliminary candidate pool before targeted news/enrichment should be roughly 150 candidates plus current holdings.
- V1 hard-gate threshold defaults should be configurable but initialized conservatively: latest usable close available, preferably 252 trading days of price history with at least 200 for full scoring, relaxed 90-120 day history for fresh breakouts, last close above roughly $5, 20-day average dollar volume above roughly $10M-$20M, market cap above roughly $1B for broad universes, clean enough OHLCV integrity, common-stock suitability, and user exclusions always respected.
- V1 should save a reproducible shortlist artifact containing selected stocks, rejected reasons, scores, lanes, fields/signals used, freshness metadata, and warnings.
- V1 can show the final selected shortlist after screening, while v2 may allow users to inspect and tweak the 40-50 stock shortlist before full AI analysis begins.
- Users should not be able to override strategy-style screener logic in v1; screener behavior is part of the selected strategy style's definition.

### Balanced Alpha Screening Profile

- Balanced Alpha is the default broad-market strategy for serious self-directed investors: alpha-seeking without becoming hyper-concentrated or theme-only.
- Its screener should use hard investability gates only for issues such as bad/stale price data, insufficient liquidity, severe missing data, excluded tickers, unpriceable securities, delisted names, or securities unsuitable for the selected universe.
- Current holdings should bypass most Balanced Alpha gates except validity and pricing gates, because hold/sell decisions require fresh evidence.
- Balanced Alpha should rank eligible candidates with a blended scoring model across quality, momentum, growth, risk control, valuation sanity, and news/revision signals.
- Valuation, volatility, and recent underperformance should influence rank rather than act as hard exclusion criteria.
- Candidate weights should start roughly around quality 25%, momentum 25%, growth 20%, risk control 15%, valuation sanity 10%, and news/revision signal 5%, with exact weights treated as tunable implementation details.
- The Balanced Alpha shortlist should include current holdings first, then a core strategy-fit lane, a small sector coverage lane, and a small exploration lane.
- Balanced Alpha should keep an exploration lane for promising but not yet top-ranked candidates such as improving fundamentals plus early momentum, quality businesses recovering from temporary drawdowns, strengthening sector leaders, or strong revision/news names before full price confirmation.
- Balanced Alpha should use soft sector guardrails rather than hard allocation-style limits during screening.
- Under broad-market universes, Balanced Alpha should generally avoid letting one broad sector dominate the shortlist, while still allowing stronger sector representation when cross-factor evidence is unusually strong.
- Balanced Alpha should not force weak sectors into the shortlist merely for symmetry.
- Every selected Balanced Alpha candidate should have at least one strong positive reason to exist in the shortlist, such as quality leadership, momentum leadership, growth leadership, valuation recovery, or portfolio diversification with improving evidence.

### Momentum Leaders Screening Profile

- Momentum Leaders should intentionally mix established market leaders that keep winning with fresh breakout or acceleration candidates.
- Momentum Leaders should not simply select the highest trailing-return stocks; it should reward continuation quality, relative strength, trend persistence, volume confirmation, and fresh acceleration.
- The shortlist should include both an established-leader lane and a fresh-breakout/exploration lane so the strategy can capture durable winners while still noticing newer leadership before it becomes obvious.
- For a 50-stock Momentum Leaders shortlist, the initial target split should be roughly 30 established leaders, 15 fresh breakout/acceleration candidates, and 5 current holdings.
- If the shortlist budget is 40 instead of 50, the same proportions should shrink while preserving a meaningful fresh-breakout lane.
- Momentum Leaders should allow high sector/theme concentration when genuine market leadership is clustered in a sector or theme.
- Sector/theme concentration in Momentum Leaders should be treated as an intentional feature of the strategy, with later allocation/risk controls responsible for final capital concentration.
- The Momentum Leaders fresh-breakout lane may allow smaller and more volatile candidates than the established-leader lane, as long as they still pass basic investability and liquidity gates.
- Established leaders should generally be held to stronger liquidity, trend durability, and evidence standards than fresh breakout candidates.
- Momentum Leaders should use two scoring sub-models: an established-leader score and a fresh-breakout score.
- Established-leader scoring should start roughly around relative strength 35%, trend structure 25%, volume confirmation 15%, risk/fracture penalty 10%, sector/theme leadership 10%, and news/attention 5%.
- Fresh-breakout scoring should start roughly around recent acceleration 30%, breakout structure 25%, volume surge 20%, improving relative strength 15%, news/attention 5%, and liquidity/data confidence 5%.
- These Momentum Leaders weights are starting points and may be tuned after implementation evidence, but they define the v1 strategy intent.

### Phase 2 Closure

- Phase 2 planning is closed enough to proceed to implementation planning or the next dependent phase.
