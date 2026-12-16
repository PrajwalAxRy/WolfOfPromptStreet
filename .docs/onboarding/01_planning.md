# Chapter 1 — Planning: Why this project exists

> **Where we are:** the very beginning. No code yet. Just a problem.
>
> **Where we're going by the end of this chapter:** you'll know who the user is, what success looks like, what alternatives we considered, and **why we ended up building a multi-agent LLM system instead of any of the obvious other things**. With that decision pinned, the next chapter can teach you the finance you'll need before we start designing agents.

## 1.1 The problem

A retail trader, a quant researcher, or a portfolio manager who wants a second opinion on a single stock has roughly three workflows available today:

1. **Open six browser tabs.** Yahoo Finance for price history, Google News for sentiment, the company's 10-Q for fundamentals, an indicator screener like TradingView for technical signals, the Fed's calendar for macro context, and a notebook to write everything down. Read for an hour. Synthesize.
2. **Pay for a sell-side report.** A Goldman, JPM, or Morgan Stanley equity analyst has done the work. You get a PDF, a price target, and a rating. Cost: $$$ to $$$$.
3. **Ask a single LLM** ("ChatGPT, should I buy NVDA?"). Get a confident-sounding paragraph that may or may not have hallucinated the EPS number.

Each workflow has a different failure mode:

| Workflow | Failure mode |
|---|---|
| Six browser tabs | Time-expensive. Easy to miss a piece. Inconsistent across tickers. |
| Sell-side report | Slow, biased, expensive, may not cover your ticker. |
| Single LLM | Confidently wrong on numbers. No tool access. No reasoning trace. No risk perspective. |

The goal of TradingAgents is to be a **structured, reproducible, debuggable equivalent of the first workflow**, executed in minutes by a team of cooperating LLM agents that each have their own specialty, their own tools, and their own prompt.

The output for one run is one ticker, one date, one decision: **Buy / Overweight / Hold / Underweight / Sell**, plus the full reasoning trace.

## 1.2 Who is the user?

Three personas, in priority order:

1. **The quant researcher / engineer who wants a baseline.** They are not going to trust the system blindly — they want a system whose outputs they can compare to their own model, whose reasoning they can read, and whose components they can swap out (different LLM, different data vendor, additional tool).
2. **The retail trader who wants a structured second opinion** on a stock they are already considering. They do not want a black box; they want to see why the system says what it says.
3. **The educator / student** using the system as a teaching artifact for "how would you build a multi-agent LLM system in 2026?" — TradingAgents is widely read in that role, and we keep it teachable on purpose.

What this guide is **not** for: an HFT firm, an options market-maker, anyone who needs sub-second latency or a "buy/sell button" wired to a broker. We are not in the execution business; we are in the **structured-recommendation** business.

## 1.3 What does success look like?

Concrete, measurable success criteria for the project:

- **Reproducibility.** The same `(ticker, date, config)` triple, run twice, produces semantically equivalent decisions. Any divergence is the LLM's stochasticity, not our orchestration.
- **Reasoning trace.** Every decision comes with the full state of the run — every analyst's report, every debate exchange, the trader's plan, the risk debate, the final synthesis. Saved to disk as JSON.
- **Provider-agnostic.** No agent should be tied to a single LLM vendor. Swapping OpenAI for Anthropic for Gemini should be a config change, not a code change. (See [chapter 8](08_llm_providers_and_routing.md).)
- **Vendor-agnostic data.** Same goes for data: yfinance is the no-key default; Alpha Vantage is a paid alternative with the same shape. Adding a third vendor (Polygon, IEX) is a registration in `VENDOR_METHODS`, not a refactor.
- **Cheap to run.** A full single-ticker analysis on default settings should cost cents, not dollars, on mid-tier models. Cost is a first-class design constraint — see the deep/quick model split in [chapter 5](05_orchestration_with_langgraph.md).
- **Memorable.** Past decisions for the same ticker, and reflections on whether they panned out, are injected into future runs. (See [chapter 7](07_rag_and_memory.md).)

What is **out of scope** (deliberately):

- Live broker integration.
- Portfolio-level optimisation (we analyse one ticker at a time).
- Backtesting harness across historical dates with point-in-time data. (Listed as future work in [chapter 14](14_future_plans.md).)
- Tick / order-book / options data. We work at the daily-bar level on equities.

## 1.4 Survey of the alternatives

Before we land on "multi-agent LLM system", here is the landscape we considered and why each alternative was rejected.

### Alternative 1: A single-LLM stock picker

> **Idea:** one big prompt to GPT-4 / Claude. "Given ticker X on date Y, fetch what you need with these tools, then recommend buy/sell/hold."

**Pros:** trivially simple. One file. One prompt. One vendor.

**Cons:**
- **No specialisation.** A single agent has to be simultaneously a fundamentals analyst, a technical analyst, a sentiment analyst, and a risk manager. Prompts that try to be all four end up doing none well.
- **No structured disagreement.** A single agent has no incentive to argue against itself. We want a bull case **and** a bear case, then a manager to weigh them. A single LLM glosses over the tension.
- **Long context, weak attention.** Stuffing every news article + every fundamentals filing + every technical reading into one prompt is what the literature calls "lost-in-the-middle" — recall on facts in the middle of a 100k-token context degrades sharply.
- **Hard to debug.** When the answer is wrong, you cannot say "the bear case was undercooked" — there's no bear case to inspect.

This is exactly the workflow OpenAI demoed at launch ("ChatGPT analyses a stock") and exactly the one the literature shows is brittle. We rejected it.

### Alternative 2: A traditional quant pipeline

> **Idea:** no LLMs. Pull OHLCV. Compute factors (momentum, value, quality). Score the stock against a multi-factor model. Output a tilt.

**Pros:** numerical, reproducible, well understood (decades of literature).

**Cons:**
- **No qualitative inputs.** Earnings calls, news flow, management commentary, sentiment — a factor model cannot read prose. Half the alpha for a discretionary equity desk lives in that prose.
- **No reasoning.** A factor model gives you a score; it does not give you a thesis. The user persona above wants the thesis.
- **Different problem.** A factor model is a tool a quant uses; we want a tool that *replaces a research team meeting*. Different artefact.

We rejected this on scope grounds.

### Alternative 3: A robo-advisor

> **Idea:** classic Betterment / Wealthfront pattern. Risk-tolerance questionnaire → ETF allocation → rebalance.

**Pros:** mature pattern, proven business model.

**Cons:**
- **Wrong scope.** Robo-advisors operate at the portfolio level on a small ETF universe. We operate at the single-ticker level on the full equity universe. Different artefact entirely.
- **Not the persona.** Robo users want one decision they never have to revisit. Our users want a per-ticker, per-date opinion.

Rejected.

### Alternative 4: A hierarchical multi-agent LLM system

> **Idea:** specialise. One agent per concern. Make them debate. Have a manager synthesise.

**Pros:**
- **Specialisation.** A bull researcher prompt and a bear researcher prompt can each be tuned independently. Each ends up better than a "balanced" combined prompt.
- **Structured disagreement.** Bull vs Bear forces the system to surface both sides. Aggressive vs Conservative vs Neutral risk debators do the same at the risk layer.
- **Manageable context.** Each agent sees only the slice it needs. The Trader sees the Research Manager's plan, not the bull's full eight-paragraph argument.
- **Tool routing.** Each analyst gets only the tools relevant to its job. The Fundamentals Analyst doesn't get a news API; the News Analyst doesn't get a balance-sheet fetcher. Reduces tool-misuse failures.
- **Debuggable.** When the final decision is wrong, you can scroll up the trace, see which analyst's report was thin, which side of the debate carried the argument, which risk debator the PM agreed with — and fix the right thing.
- **Provider-agnostic.** No agent owns a model. Each is a function `f(state, llm) → state`. You can run analysts on a cheap model and the manager on an expensive one. (Exactly what the `quick_thinking_llm` / `deep_thinking_llm` split lets us do — see [chapter 5](05_orchestration_with_langgraph.md).)

**Cons:**
- **More expensive per run.** N agents = N LLM calls (plus tool calls). Mitigated by routing only the two manager agents to expensive models.
- **More code.** N agents = N prompts + N node functions. Mitigated by the agent-factory pattern (see [chapter 4](04_designing_the_agents.md)).
- **Need an orchestrator.** Naive Python `for` loops do not handle conditional edges, looping debates, retries, or checkpointing well. So we need a framework. (Next chapter.)

This is what we built. The rest of the guide explains how.

## 1.5 The decision tree, in one paragraph

> "We need a system that produces a structured, reproducible, debuggable trading recommendation for one ticker on one date, that integrates qualitative inputs (news, sentiment, fundamentals prose) and quantitative inputs (price, indicators), and whose reasoning a human can read and critique. A single LLM is too weak. A factor model can't read prose. A robo-advisor is the wrong scope. So: a multi-agent LLM system, with specialised agents, structured debate, and a manager that synthesises."

That's the project in one sentence. Memorise it. Every decision in the rest of the guide flows from it.

## 1.6 What's next

The next thing the original author had to do was learn enough finance to know **which agents to build**. You can't design a Fundamentals Analyst if you don't know what a balance sheet is. You can't design a Trader if you don't know what a stop-loss does.

Turn to [02_finance_for_devs.md](02_finance_for_devs.md). The primer is just-in-time: only what you need to follow the rest of this guide. If you already know finance, skim it and move on.

## Learn more

If you want to go deeper on the planning / framing layer:

- **Building Agents** (Anthropic engineering blog, 2024) — the canonical "when to use agents" piece. Read it once.
- **The Bitter Lesson** (Rich Sutton, 2019) — the philosophical justification for letting LLMs do the heavy lifting rather than hand-coding rules.
- **Reflexion: Language Agents with Verbal Reinforcement Learning** (Shinn et al., 2023) — the paper behind our memory-log + reflection loop ([chapter 7](07_rag_and_memory.md)).
- **TradingAgents: Multi-Agents LLM Financial Trading Framework** (Xiao et al., 2024) — the paper this codebase is based on. Useful for cross-checking our design vs. the original proposal.
- **Designing Data-Intensive Applications**, ch. 1 (Kleppmann) — for the more general "what does success look like" framing the section above is borrowing.
