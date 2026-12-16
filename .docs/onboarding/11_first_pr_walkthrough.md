# Chapter 11 — Your First PR: Adding a New Tool End to End

> **Where we are:** you've shipped nothing yet but you can run the system, navigate the tree, and reason about every layer.
>
> **Where we're going by the end of this chapter:** a fully worked example of adding a new tool — `get_earnings_calendar` — with a new vendor, agent integration, schema preservation, tests, and a PR-ready commit. By the end you'll know the muscle memory for any "extend the data layer" change.

This chapter is *prescriptive*. If you read it once and then do it once, you'll be able to design changes of your own. The example is small enough that you could finish it in an afternoon as your first PR.

## 11.1 The motivating bug

Here's the scenario, the way you'd hit it in real life:

> You ran `propagate("NVDA", "2026-04-25")`, two days before NVDA's earnings call. The Fundamentals Analyst's report doesn't mention earnings being imminent. The Bull case talks about "long-term data centre demand"; the Bear case talks about "concentration risk" — neither flags the binary event. The system shipped a confident Buy on the eve of an earnings beat-or-miss. That's not necessarily wrong, but a human analyst would have noticed.

The agents don't know about the earnings calendar because no tool fetches it. We're going to add one.

## 11.2 Scoping the change

Three questions before writing code:

### Q1. Who calls this tool?

Earnings calendar is a corporate event. Two candidates:
- The **Fundamentals Analyst** — fundamentals + corporate calendar are conceptually adjacent.
- The **News Analyst** — earnings is news / a market-moving event.

Pick *one*. Giving the same tool to two analysts means two LLM calls fetching the same data — wasteful.

We'll pick **Fundamentals**, because the value proposition is "before you write the fundamentals report, check whether earnings is imminent and weight that into the picture". The News Analyst's job is reactive (already-published news), not anticipatory.

### Q2. Which vendor?

- yfinance has `Ticker.calendar` which returns the next earnings date. Free.
- Alpha Vantage has `EARNINGS_CALENDAR` which returns next-earnings for any ticker. Premium-tier, but works.

We need both for symmetry with the rest of the codebase. yfinance is the no-key default; Alpha Vantage is the fallback.

### Q3. What does the tool return?

Stay consistent with the other tools — return a string, formatted like:

```
NVDA earnings calendar:
  Next earnings date: 2026-04-27
  Estimated EPS:      4.32
  Reporting period:   Q1 2026
  Historical surprise (last 4q): +6.2%, +3.8%, +1.1%, +9.4%
```

The LLM reads this verbatim. Format for human readability — that doubles as LLM readability.

## 11.3 Step-by-step

### Step 1: Add the yfinance vendor implementation

Create or extend [tradingagents/dataflows/y_finance.py](../../tradingagents/dataflows/y_finance.py):

```python
def get_earnings_calendar(ticker: str, curr_date: str) -> str:
    """Return next-earnings info from yfinance.

    Returns a formatted string with the next earnings date, estimated EPS,
    and the historical surprise for the last four quarters. Returns a
    one-line "no upcoming earnings found" string when yfinance has no data.
    """
    import yfinance as yf
    t = yf.Ticker(ticker)
    cal = t.calendar
    if cal is None or cal.empty:
        return f"{ticker}: no upcoming earnings information available."

    # cal is a DataFrame with columns like "Earnings Date", "EPS Estimate"
    next_date = cal.loc["Earnings Date"].iloc[0]
    est_eps   = cal.loc["EPS Estimate"].iloc[0] if "EPS Estimate" in cal.index else None

    history = t.earnings_history
    surprises = []
    if history is not None and not history.empty:
        # last 4 rows, surprise percent
        surprises = [f"{x:+.1%}" for x in history["Surprise(%)"].tail(4).tolist()]

    parts = [f"{ticker} earnings calendar:"]
    parts.append(f"  Next earnings date: {next_date}")
    if est_eps is not None:
        parts.append(f"  Estimated EPS:      {est_eps:.2f}")
    if surprises:
        parts.append(f"  Historical surprise (last 4q): {', '.join(surprises)}")
    return "\n".join(parts)
```

Note: I'm using yfinance's exact field names. Real-life: read the yfinance source for `Ticker.calendar` and `Ticker.earnings_history` to confirm — Yahoo schemas drift.

### Step 2: Add the Alpha Vantage vendor implementation

Create [tradingagents/dataflows/alpha_vantage_calendar.py](../../tradingagents/dataflows/alpha_vantage_calendar.py):

```python
"""Alpha Vantage earnings calendar implementation."""
import csv
from io import StringIO
from datetime import datetime
from .alpha_vantage_common import _make_api_request

def get_earnings_calendar(ticker: str, curr_date: str) -> str:
    """Return next-earnings info from Alpha Vantage's EARNINGS_CALENDAR endpoint."""
    response = _make_api_request("EARNINGS_CALENDAR", {
        "symbol": ticker,
        "horizon": "3month",
    })
    # API returns CSV. Parse defensively — empty CSV is a valid "no upcoming" signal.
    rows = list(csv.DictReader(StringIO(response)))
    if not rows:
        return f"{ticker}: no upcoming earnings information available."
    next_row = rows[0]   # first row is the next event
    return (
        f"{ticker} earnings calendar:\n"
        f"  Next earnings date: {next_row.get('reportDate', 'unknown')}\n"
        f"  Estimated EPS:      {next_row.get('estimate', 'unknown')}\n"
        f"  Reporting period:   {next_row.get('fiscalDateEnding', 'unknown')}"
    )
```

Note: this implementation does **not** swallow the `AlphaVantageRateLimitError` — that's deliberate (chapter 6 §6.4). Let it propagate so `route_to_vendor` can fall back.

### Step 3: Wire into `VENDOR_METHODS`

Open [tradingagents/dataflows/interface.py](../../tradingagents/dataflows/interface.py).

Add the imports near the top:

```python
from .y_finance import (
    ...,
    get_earnings_calendar as get_yfinance_earnings_calendar,
)
from .alpha_vantage_calendar import get_earnings_calendar as get_av_earnings_calendar
```

Add a category entry (or extend `fundamental_data` since this is corporate data):

```python
TOOLS_CATEGORIES = {
    ...,
    "fundamental_data": {
        "description": "Company fundamentals",
        "tools": [
            "get_fundamentals",
            "get_balance_sheet",
            "get_cashflow",
            "get_income_statement",
            "get_earnings_calendar",      # ← new
        ]
    },
    ...
}
```

Add to `VENDOR_METHODS`:

```python
VENDOR_METHODS = {
    ...,
    "get_earnings_calendar": {
        "alpha_vantage": get_av_earnings_calendar,
        "yfinance":      get_yfinance_earnings_calendar,
    },
}
```

That's the routing layer done. `route_to_vendor("get_earnings_calendar", "NVDA", "2026-04-25")` will now try yfinance (default), fall back to Alpha Vantage on rate-limit.

### Step 4: Define the `@tool`

Edit [tradingagents/agents/utils/fundamental_data_tools.py](../../tradingagents/agents/utils/fundamental_data_tools.py):

```python
@tool
def get_earnings_calendar(
    ticker: Annotated[str, "ticker symbol"],
    curr_date: Annotated[str, "current date you are trading at, yyyy-mm-dd"],
) -> str:
    """
    Retrieve the upcoming earnings calendar for a given ticker.
    Returns the next earnings date, estimated EPS, and historical EPS surprise.
    Use this to detect whether earnings is imminent (within ~14 days) so
    your fundamentals analysis can flag the binary event risk.
    """
    return route_to_vendor("get_earnings_calendar", ticker, curr_date)
```

The docstring is the LLM's signal for *when* to call this. The `Use this to detect...` clause is doing real work — without it, the LLM will fetch the data but not know what to do with it.

### Step 5: Bind into the Fundamentals Analyst's ToolNode

Edit [tradingagents/graph/trading_graph.py](../../tradingagents/graph/trading_graph.py), `_create_tool_nodes`:

```python
"fundamentals": ToolNode(
    [
        get_fundamentals,
        get_balance_sheet,
        get_cashflow,
        get_income_statement,
        get_earnings_calendar,    # ← new
    ]
),
```

And add to the imports at the top:

```python
from tradingagents.agents.utils.fundamental_data_tools import (
    get_fundamentals, get_balance_sheet, get_cashflow,
    get_income_statement, get_earnings_calendar,
)
```

### Step 6: Update the Fundamentals Analyst prompt

Edit [tradingagents/agents/analysts/fundamentals_analyst.py](../../tradingagents/agents/analysts/fundamentals_analyst.py). The system prompt enumerates the available tools — extend it:

```python
"You have these tools available:\n"
"- get_fundamentals(ticker, curr_date) — comprehensive ratios and snapshot\n"
"- get_balance_sheet(ticker, freq, curr_date) — quarterly/annual balance sheet\n"
"- get_cashflow(ticker, freq, curr_date) — cash flow statement\n"
"- get_income_statement(ticker, freq, curr_date) — income statement\n"
"- get_earnings_calendar(ticker, curr_date) — NEW. Call this FIRST. If the\n"
"  next earnings date is within 14 days of curr_date, your report MUST open\n"
"  with a clearly-labelled 'Imminent Earnings Risk' section that flags the\n"
"  binary event and notes the historical surprise pattern.\n"
```

Two things to notice:
- **"Call this FIRST"** — explicit ordering. LLMs follow numbered/ordered instructions reliably.
- **"MUST open with..."** — prescribed structure. The downstream Bull/Bear and PM will see this section header and pick up the signal.

### Step 7: Tests

Two test files to add or extend.

**Unit test for the routing layer** — verify the new tool is registered. Add to a new file `tests/test_earnings_calendar_routing.py`:

```python
import pytest
from unittest.mock import patch
from tradingagents.dataflows.interface import (
    route_to_vendor, VENDOR_METHODS, get_category_for_method,
)


def test_earnings_calendar_registered():
    assert "get_earnings_calendar" in VENDOR_METHODS
    assert "yfinance" in VENDOR_METHODS["get_earnings_calendar"]
    assert "alpha_vantage" in VENDOR_METHODS["get_earnings_calendar"]


def test_earnings_calendar_routes_to_yfinance_by_default():
    with patch.dict(VENDOR_METHODS["get_earnings_calendar"], {
        "yfinance": lambda *a, **k: "yfinance result",
        "alpha_vantage": lambda *a, **k: "alpha result",
    }):
        result = route_to_vendor("get_earnings_calendar", "NVDA", "2026-04-25")
        assert result == "yfinance result"


def test_earnings_calendar_falls_back_on_rate_limit():
    from tradingagents.dataflows.alpha_vantage_common import AlphaVantageRateLimitError

    def raise_rate_limit(*a, **k):
        raise AlphaVantageRateLimitError("quota exhausted")

    with patch.dict(VENDOR_METHODS["get_earnings_calendar"], {
        "alpha_vantage": raise_rate_limit,
        "yfinance":      lambda *a, **k: "yfinance result",
    }):
        # Force AV first by overriding config — left as exercise; mock get_vendor.
        with patch(
            "tradingagents.dataflows.interface.get_vendor",
            return_value="alpha_vantage",
        ):
            result = route_to_vendor("get_earnings_calendar", "NVDA", "2026-04-25")
            assert result == "yfinance result"
```

**Schema test** — verify the tool exposes the right schema to the LLM. Add to `tests/test_structured_agents.py` or a new file:

```python
from tradingagents.agents.utils.fundamental_data_tools import get_earnings_calendar


def test_get_earnings_calendar_schema():
    schema = get_earnings_calendar.args_schema.model_json_schema()
    assert "ticker" in schema["properties"]
    assert "curr_date" in schema["properties"]
    assert schema["properties"]["ticker"]["description"] == "ticker symbol"
```

What we're *not* testing:
- The actual yfinance/Alpha Vantage HTTP calls — flaky and not our code.
- The exact prose the analyst produces — qualitative, validated by reading the smoke output.

### Step 8: Smoke test

Run:

```bash
pytest tests/test_earnings_calendar_routing.py -v
pytest                                       # full suite, must stay green
```

Then a real run on a ticker close to earnings:

```bash
tradingagents analyze
# Pick NVDA, today's date, OpenAI/gpt-5.4-mini, default everything
```

Read `reports/<run-dir>/1_analysts/fundamentals_report.md`. The new "Imminent Earnings Risk" section should be present (assuming the ticker is within 14 days of earnings). If it's not — re-read the prompt, check whether the LLM called the tool, and check whether the tool returned data.

### Step 9: Commit and PR

```bash
git checkout -b feat/earnings-calendar-tool
git add tradingagents/dataflows/y_finance.py \
        tradingagents/dataflows/alpha_vantage_calendar.py \
        tradingagents/dataflows/interface.py \
        tradingagents/agents/utils/fundamental_data_tools.py \
        tradingagents/graph/trading_graph.py \
        tradingagents/agents/analysts/fundamentals_analyst.py \
        tests/test_earnings_calendar_routing.py
git commit -m "feat: add earnings calendar tool to fundamentals analyst"
git push -u origin feat/earnings-calendar-tool
gh pr create --title "Add earnings calendar tool to fundamentals analyst" --body "$(cat <<'EOF'
## Summary
- New tool `get_earnings_calendar(ticker, curr_date)` available to the Fundamentals Analyst.
- yfinance default + Alpha Vantage fallback via the standard `VENDOR_METHODS` routing.
- Fundamentals Analyst prompt updated to call this first and flag imminent earnings as a binary event risk.

## Test plan
- [x] `pytest tests/test_earnings_calendar_routing.py` — schema + routing
- [x] `pytest` — full suite green
- [x] Manual `propagate("NVDA", "<date 7d before earnings>")` — Imminent Earnings Risk section appears
- [x] Manual `propagate("AAPL", "<date 60d before earnings>")` — section absent (no false positive)
EOF
)"
```

## 11.4 What you just did, in one paragraph

You added a new vendor-routed tool, wired it into a single agent's permission set, taught the agent (via prompt) when and how to use it, and wrote tests at the boundary that's most likely to break (routing) without testing the parts that aren't ours (vendor APIs) or aren't worth unit-testing (qualitative LLM output). The total LoC delta is ~120, spread across 7 files. **That shape — small change, lots of files, each file changed minimally — is the canonical PR shape for this codebase.**

## 11.5 The pattern, generalised

| Type of change | Files touched |
|---|---|
| New tool, existing analyst | vendor file(s) + `interface.py` + `*_tools.py` + `trading_graph.py` (ToolNode) + analyst prompt + tests |
| New analyst | new analyst file + new ToolNode in `trading_graph.py` + new node + edges in `setup.py` + new state field maybe + tests |
| New vendor for existing tools | new vendor file + `VENDOR_METHODS` entries (no `@tool`, no agent changes) + tests |
| New LLM provider | new `*_client.py` + branch in `factory.py` + entry in `MODEL_OPTIONS` + smoke script run |
| New schema for an existing structured agent | `schemas.py` + `render_*` helper + agent file + maybe the downstream parser |
| New debate persona | new agent file + new state field in `RiskDebateState` + new node + edges + new conditional logic |

For each, the test-coverage rule is the same: **test the boundary you control, mock the boundary you don't.**

## 11.6 What to ask in code review

When reviewing a PR like this (or your own, before pushing):

1. **Does the new tool's docstring tell the LLM when to use it?** "Retrieve the X" is not enough; "Call this first when Y" is.
2. **Is it in exactly one analyst's ToolNode?** Two analysts means duplicate calls.
3. **Does the prompt change explain what the tool's output should *do* to the report?** Otherwise the LLM will fetch the data and ignore it.
4. **Vendor fallback chain intact?** Both vendors registered; failures propagate (except rate-limit).
5. **No leak across providers?** New tool doesn't introduce a hard dependency on a specific provider.
6. **Tests cover routing, not vendor internals?** Mocked HTTP calls are fine; real ones in CI are not.
7. **Manual smoke run done?** This is the one that catches "I added the tool but the LLM doesn't actually call it."

## 11.7 What's next

Tools and prompts in hand. Now: when something goes wrong in production, where do you look? Chapter 12 is the debugging playbook.

Turn to [12_debugging_playbook.md](12_debugging_playbook.md).

## Learn more

- **`gh pr create`** — the GitHub CLI for one-shot PR creation.
- **Conventional Commits** — the `feat:` / `fix:` prefix convention this repo's history uses.
- **`pytest`-mock** and **`unittest.mock.patch`** — the patterns used for the routing tests.
- **yfinance source** — read the relevant `Ticker` methods before writing the wrapper. Schema details aren't documented; the source is.
