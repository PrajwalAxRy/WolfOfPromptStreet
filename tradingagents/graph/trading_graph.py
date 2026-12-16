# TradingAgents/graph/trading_graph.py

import logging
import os
import time
from pathlib import Path
import json
from datetime import datetime, timedelta
from typing import Dict, Any, Tuple, List, Optional

import yfinance as yf

logger = logging.getLogger(__name__)

from langgraph.prebuilt import ToolNode

from tradingagents.llm_clients import create_llm_client

from tradingagents.agents import *
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.agents.utils.memory import TradingMemoryLog
from tradingagents.dataflows.utils import safe_ticker_component
from tradingagents.agents.utils.agent_states import (
    AgentState,
    InvestDebateState,
    RiskDebateState,
)
from tradingagents.dataflows.config import set_config

# Import the new abstract tool methods from agent_utils
from tradingagents.agents.utils.agent_utils import (
    get_stock_data,
    get_indicators,
    get_fundamentals,
    get_balance_sheet,
    get_cashflow,
    get_income_statement,
    get_news,
    get_insider_transactions,
    get_global_news
)

from .checkpointer import checkpoint_step, clear_checkpoint, get_checkpointer, thread_id
from .conditional_logic import ConditionalLogic
from .heartbeat import HeartbeatCallbackHandler
from .setup import GraphSetup
from .propagation import Propagator
from .reflection import Reflector
from .signal_processing import SignalProcessor
from .stats import StatsCallbackHandler, format_run_stats_markdown


def _build_initial_quant_context(company_name: str, trade_date: str) -> Dict[str, Any]:
    """Build the serialized ``QuantContext`` dict seeded into the initial state.

    Wrapped in a top-level try so a vendor outage at run start never
    blocks the graph: a fully-failed snapshot still proceeds, with the
    rendered block showing ``n/a`` everywhere (decision 2).  The dict
    shape matches the serialization the trader/PM nodes will read and
    write later.
    """
    try:
        from tradingagents.agents.schemas import QuantContext
        from tradingagents.dataflows.snapshot import build_market_snapshot

        snapshot = build_market_snapshot(company_name, str(trade_date))
        return QuantContext(snapshot=snapshot).model_dump()
    except Exception as exc:
        logger.warning(
            "quant_context: failed to build market snapshot for %s on %s (%s); "
            "continuing with empty ledger",
            company_name, trade_date, exc,
        )
        return {}


# Sentinel returned in place of a rating when the final-decision path could
# not recover one (Fix 6 / E2). Shown verbatim in the CLI dashboard and the
# batch summary so a fallback failure is never silently coerced to Hold.
DECISION_UNRESOLVED = "UNRESOLVED"


class AnalysisTimeoutError(TimeoutError):
    """Raised when a single ticker's analysis exceeds ``analysis_timeout_s``.

    Subclasses :class:`TimeoutError` so callers that only catch ``TimeoutError``
    keep working, while batch runners that want to distinguish a run-level
    timeout from a per-HTTP-request timeout can match this class specifically.
    """

    def __init__(
        self,
        ticker: str,
        trade_date: str,
        elapsed_s: float,
        timeout_s: float,
    ) -> None:
        self.ticker = ticker
        self.trade_date = trade_date
        self.elapsed_s = float(elapsed_s)
        self.timeout_s = float(timeout_s)
        super().__init__(
            f"Analysis for {ticker} on {trade_date} exceeded "
            f"{self.timeout_s:.0f}s wall-clock limit "
            f"(elapsed={self.elapsed_s:.0f}s)"
        )


def _compute_target_signals(
    meta: Optional[Dict[str, Any]],
    raw_return: float,
    holding_days: Optional[int],
) -> Optional[Dict[str, Any]]:
    """Derive ``target_base`` / ``progress_proxy`` / ``reached_base`` signals.

    Fix 7 D4, library-loop half.  ``_resolve_pending_entries`` already
    fetched a short price window (the existing ~5-day holding window) to
    score the directional call; this helper turns that same window's raw
    return into target-accuracy signals when the entry was written with
    decision metadata.  Returns ``None`` when there is nothing to score
    (entry predates Fix 7 capture, or the metadata lacks a target).
    """
    if not isinstance(meta, dict):
        return None
    price_at_decision = meta.get("price_at_decision")
    target_base = meta.get("price_target_base")
    rating = meta.get("rating")
    if price_at_decision is None or target_base is None:
        return None
    try:
        price_at_decision = float(price_at_decision)
        target_base = float(target_base)
    except (TypeError, ValueError):
        return None

    # The 5-day window is a coarse early read; multi-month targets won't
    # mature here, but the progress proxy still tells future analysts
    # which way the position moved off the decision price.
    price_now = price_at_decision * (1.0 + raw_return)
    denom = target_base - price_at_decision
    progress = (price_now - price_at_decision) / denom if denom != 0 else None

    reached: Optional[bool]
    if rating in {"Buy", "Overweight"}:
        reached = price_now >= target_base
    elif rating in {"Sell", "Underweight"}:
        reached = price_now <= target_base
    else:
        reached = None

    return {
        "price_at_decision": price_at_decision,
        "target_base": target_base,
        "progress_proxy": progress,
        "reached_base": reached,
        "holding_days": holding_days,
    }


def derive_decision_label(
    final_state: Dict[str, Any], signal_processor: Any,
) -> str:
    """Return the user-visible decision string for ``final_state``.

    Prefers ``decision_meta["rating"]`` (the structured rating the PM node
    captured before rendering) over re-parsing the markdown — this is the
    single chokepoint that prevents the legacy ``parse_rating`` default
    from silently turning an unresolved run into a Hold. When the meta
    isn't there at all (older code path, malformed state), falls through
    to the previous ``SignalProcessor`` behaviour for backward compat.
    """
    meta = final_state.get("decision_meta") if isinstance(final_state, dict) else None
    if isinstance(meta, dict):
        status = meta.get("decision_status")
        rating = meta.get("rating")
        if status == "unresolved" or rating is None:
            return DECISION_UNRESOLVED
        return rating
    return signal_processor.process_signal(final_state["final_trade_decision"])


class TradingAgentsGraph:
    """Main class that orchestrates the trading agents framework."""

    def __init__(
        self,
        selected_analysts=["market", "social", "news", "fundamentals"],
        debug=False,
        config: Dict[str, Any] = None,
        callbacks: Optional[List] = None,
    ):
        """Initialize the trading agents graph and components.

        Args:
            selected_analysts: List of analyst types to include
            debug: Whether to run in debug mode
            config: Configuration dictionary. If None, uses default config
            callbacks: Optional list of callback handlers (e.g., for tracking LLM/tool stats)
        """
        self.debug = debug
        self.config = config or DEFAULT_CONFIG
        self.callbacks = list(callbacks) if callbacks else []

        # Reuse any caller-supplied stats handler to avoid double-counting, else
        # create one and add it to the callback list so run stats are always
        # tracked and persisted alongside the state log.
        self.stats_handler = next(
            (cb for cb in self.callbacks if isinstance(cb, StatsCallbackHandler)),
            None,
        )
        if self.stats_handler is None:
            self.stats_handler = StatsCallbackHandler()
            self.callbacks.append(self.stats_handler)

        # Optional out-of-band heartbeat: when ``heartbeat_dir`` is set in
        # config, write a live status snapshot + activity log so a hung run can
        # be distinguished from a slow one by tailing files from another shell.
        self.heartbeat_handler = None
        heartbeat_dir = self.config.get("heartbeat_dir")
        if heartbeat_dir and self.config.get("heartbeat_enabled", True):
            self.heartbeat_handler = next(
                (cb for cb in self.callbacks if isinstance(cb, HeartbeatCallbackHandler)),
                None,
            )
            if self.heartbeat_handler is None:
                self.heartbeat_handler = HeartbeatCallbackHandler(
                    Path(heartbeat_dir),
                    throttle_ms=self.config.get("heartbeat_throttle_ms", 500),
                    heartbeat_interval_s=self.config.get("heartbeat_interval_s", 1.0),
                )
                self.callbacks.append(self.heartbeat_handler)

        # Update the interface's config
        set_config(self.config)

        # Create necessary directories
        os.makedirs(self.config["data_cache_dir"], exist_ok=True)
        os.makedirs(self.config["results_dir"], exist_ok=True)

        # Resolve provider/endpoint/effort independently per thinking role so
        # quick and deep can use different providers (e.g. quick = Anthropic
        # Sonnet, deep = gateway GPT-5.5). Falls back to the legacy single-provider
        # keys when the per-role keys are absent (non-CLI entry points).
        deep_provider, deep_url, deep_effort = self._resolve_role("deep")
        quick_provider, quick_url, quick_effort = self._resolve_role("quick")

        deep_kwargs = self._get_role_kwargs(deep_provider, deep_effort)
        quick_kwargs = self._get_role_kwargs(quick_provider, quick_effort)

        # Add callbacks to kwargs if provided (passed to LLM constructor)
        if self.callbacks:
            deep_kwargs["callbacks"] = self.callbacks
            quick_kwargs["callbacks"] = self.callbacks

        deep_client = create_llm_client(
            provider=deep_provider,
            model=self.config["deep_think_llm"],
            base_url=deep_url,
            **deep_kwargs,
        )
        quick_client = create_llm_client(
            provider=quick_provider,
            model=self.config["quick_think_llm"],
            base_url=quick_url,
            **quick_kwargs,
        )

        self.deep_thinking_llm = deep_client.get_llm()
        self.quick_thinking_llm = quick_client.get_llm()
        
        self.memory_log = TradingMemoryLog(self.config)

        # Create tool nodes
        self.tool_nodes = self._create_tool_nodes()

        # Initialize components
        self.conditional_logic = ConditionalLogic(
            max_debate_rounds=self.config["max_debate_rounds"],
            max_risk_discuss_rounds=self.config["max_risk_discuss_rounds"],
        )
        self.graph_setup = GraphSetup(
            self.quick_thinking_llm,
            self.deep_thinking_llm,
            self.tool_nodes,
            self.conditional_logic,
        )

        self.propagator = Propagator()
        self.reflector = Reflector(self.quick_thinking_llm)
        self.signal_processor = SignalProcessor(self.quick_thinking_llm)

        # State tracking
        self.curr_state = None
        self.ticker = None
        self.log_states_dict = {}  # date to full state dict

        # Set up the graph: keep the workflow for recompilation with a checkpointer.
        self.workflow = self.graph_setup.setup_graph(selected_analysts)
        self.graph = self.workflow.compile()
        self._checkpointer_ctx = None

    def _resolve_role(self, role: str) -> Tuple[str, Optional[str], Any]:
        """Resolve ``(provider, base_url, effort)`` for a thinking role.

        Prefers the per-role config keys written by the interactive CLI
        (e.g. ``deep_think_provider`` / ``deep_think_backend_url`` /
        ``deep_think_effort``). When the per-role provider is absent, falls
        back to the legacy single-provider keys (``llm_provider`` /
        ``backend_url`` + the provider-specific effort keys) so non-CLI entry
        points keep working unchanged.
        """
        role_provider = self.config.get(f"{role}_think_provider")
        if role_provider:
            provider = role_provider.lower()
            base_url = self.config.get(f"{role}_think_backend_url")
            effort = self.config.get(f"{role}_think_effort")
            return provider, base_url, effort

        provider = (self.config.get("llm_provider") or "").lower()
        base_url = self.config.get("backend_url")
        return provider, base_url, self._legacy_effort(provider)

    def _legacy_effort(self, provider: str) -> Any:
        """Effort for the legacy single-provider keys, by provider family."""
        if provider == "google":
            return self.config.get("google_thinking_level")
        if provider in ("openai", "gateway_openai"):
            return self.config.get("openai_reasoning_effort")
        if provider in ("anthropic", "gateway_anthropic"):
            return self.config.get("anthropic_effort")
        return None

    def _get_role_kwargs(self, provider: str, effort: Any) -> Dict[str, Any]:
        """Build LLM constructor kwargs for one role's provider + effort."""
        kwargs: Dict[str, Any] = {}

        # Enable token streaming so the heartbeat's token counter ticks. Each
        # client forwards ``streaming`` through to its underlying ChatXxx
        # constructor (all of which accept it).
        if self.config.get("enable_streaming"):
            kwargs["streaming"] = True

        # Per-request timeout + retries so a stalled provider call fails fast
        # instead of wedging the whole batch. Every client forwards both keys
        # through to its underlying ChatXxx constructor.
        timeout = self.config.get("llm_request_timeout")
        if timeout is not None:
            kwargs["timeout"] = timeout
        max_retries = self.config.get("llm_max_retries")
        if max_retries is not None:
            kwargs["max_retries"] = max_retries

        provider = (provider or "").lower()
        if not effort:
            return kwargs

        if provider == "google":
            kwargs["thinking_level"] = effort
        elif provider in ("openai", "gateway_openai"):
            kwargs["reasoning_effort"] = effort
        elif provider in ("anthropic", "gateway_anthropic"):
            kwargs["effort"] = effort

        return kwargs

    def _create_tool_nodes(self) -> Dict[str, ToolNode]:
        """Create tool nodes for different data sources using abstract methods."""
        return {
            "market": ToolNode(
                [
                    # Core stock data tools
                    get_stock_data,
                    # Technical indicators
                    get_indicators,
                ]
            ),
            "social": ToolNode(
                [
                    # News tools for social media analysis
                    get_news,
                ]
            ),
            "news": ToolNode(
                [
                    # News and insider information
                    get_news,
                    get_global_news,
                    get_insider_transactions,
                ]
            ),
            "fundamentals": ToolNode(
                [
                    # Fundamental analysis tools
                    get_fundamentals,
                    get_balance_sheet,
                    get_cashflow,
                    get_income_statement,
                ]
            ),
        }

    def _fetch_returns(
        self, ticker: str, trade_date: str, holding_days: int = 5
    ) -> Tuple[Optional[float], Optional[float], Optional[int]]:
        """Fetch raw and alpha return for ticker over holding_days from trade_date.

        Returns (raw_return, alpha_return, actual_holding_days) or
        (None, None, None) if price data is unavailable (too recent, delisted,
        or network error).
        """
        try:
            start = datetime.strptime(trade_date, "%Y-%m-%d")
            end = start + timedelta(days=holding_days + 7)  # buffer for weekends/holidays
            end_str = end.strftime("%Y-%m-%d")

            stock = yf.Ticker(ticker).history(start=trade_date, end=end_str)
            spy = yf.Ticker("SPY").history(start=trade_date, end=end_str)

            if len(stock) < 2 or len(spy) < 2:
                return None, None, None

            actual_days = min(holding_days, len(stock) - 1, len(spy) - 1)
            raw = float(
                (stock["Close"].iloc[actual_days] - stock["Close"].iloc[0])
                / stock["Close"].iloc[0]
            )
            spy_ret = float(
                (spy["Close"].iloc[actual_days] - spy["Close"].iloc[0])
                / spy["Close"].iloc[0]
            )
            alpha = raw - spy_ret
            return raw, alpha, actual_days
        except Exception as e:
            logger.warning(
                "Could not resolve outcome for %s on %s (will retry next run): %s",
                ticker, trade_date, e,
            )
            return None, None, None

    def _resolve_pending_entries(self, ticker: str) -> None:
        """Resolve pending log entries for ticker at the start of a new run.

        Fetches returns for each same-ticker pending entry, generates reflections,
        then writes all updates in a single atomic batch write to avoid redundant I/O.
        Skips entries whose price data is not yet available (too recent or delisted).

        Trade-off: only same-ticker entries are resolved per run.  Entries for
        other tickers accumulate until that ticker is run again.
        """
        pending = [e for e in self.memory_log.get_pending_entries() if e["ticker"] == ticker]
        if not pending:
            return

        updates = []
        for entry in pending:
            raw, alpha, days = self._fetch_returns(ticker, entry["date"])
            if raw is None:
                continue  # price not available yet — try again next run
            target_signals = _compute_target_signals(
                meta=entry.get("decision_meta"),
                raw_return=raw,
                holding_days=days,
            )
            reflection = self.reflector.reflect_on_final_decision(
                final_decision=entry.get("decision", ""),
                raw_return=raw,
                alpha_return=alpha,
                target_signals=target_signals,
            )
            updates.append({
                "ticker": ticker,
                "trade_date": entry["date"],
                "raw_return": raw,
                "alpha_return": alpha,
                "holding_days": days,
                "reflection": reflection,
            })

        if updates:
            self.memory_log.batch_update_with_outcomes(updates)

    def propagate(self, company_name, trade_date):
        """Run the trading agents graph for a company on a specific date.

        When ``checkpoint_enabled`` is set in config, the graph is recompiled
        with a per-ticker SqliteSaver so a crashed run can resume from the last
        successful node on a subsequent invocation with the same ticker+date.
        """
        self.ticker = company_name

        # Resolve any pending memory-log entries for this ticker before the pipeline runs.
        self._resolve_pending_entries(company_name)

        # Recompile with a checkpointer if the user opted in.
        if self.config.get("checkpoint_enabled"):
            self._checkpointer_ctx = get_checkpointer(
                self.config["data_cache_dir"], company_name
            )
            saver = self._checkpointer_ctx.__enter__()
            self.graph = self.workflow.compile(checkpointer=saver)

            step = checkpoint_step(
                self.config["data_cache_dir"], company_name, str(trade_date)
            )
            if step is not None:
                logger.info(
                    "Resuming from step %d for %s on %s", step, company_name, trade_date
                )
            else:
                logger.info("Starting fresh for %s on %s", company_name, trade_date)

        try:
            return self._run_graph(company_name, trade_date)
        finally:
            if self._checkpointer_ctx is not None:
                self._checkpointer_ctx.__exit__(None, None, None)
                self._checkpointer_ctx = None
                self.graph = self.workflow.compile()
            if self.heartbeat_handler is not None:
                self.heartbeat_handler.close()

    def _run_graph(self, company_name, trade_date):
        """Execute the graph and write the resulting state to disk and memory log."""
        # Initialize state — inject memory log context for PM and the
        # deterministic verified-figures ledger every downstream agent
        # will read. Snapshot construction lives at the driver level so
        # ``Propagator.create_initial_state`` stays pure (test-friendly).
        past_context = self.memory_log.get_past_context(company_name)
        quant_context = _build_initial_quant_context(company_name, trade_date)
        init_agent_state = self.propagator.create_initial_state(
            company_name,
            trade_date,
            past_context=past_context,
            quant_context=quant_context,
        )
        args = self.propagator.get_graph_args(callbacks=self.callbacks)

        # Inject thread_id so same ticker+date resumes, different date starts fresh.
        if self.config.get("checkpoint_enabled"):
            tid = thread_id(company_name, str(trade_date))
            args.setdefault("config", {}).setdefault("configurable", {})["thread_id"] = tid

        timeout_s = self.config.get("analysis_timeout_s")
        deadline = time.monotonic() + timeout_s if timeout_s else None

        def _raise_if_past_deadline(started_at: float) -> None:
            if deadline is not None and time.monotonic() > deadline:
                raise AnalysisTimeoutError(
                    ticker=company_name,
                    trade_date=str(trade_date),
                    elapsed_s=time.monotonic() - started_at,
                    timeout_s=timeout_s,
                )

        started_at = time.monotonic()
        if self.debug:
            trace = []
            for chunk in self.graph.stream(init_agent_state, **args):
                _raise_if_past_deadline(started_at)
                if len(chunk["messages"]) == 0:
                    pass
                else:
                    chunk["messages"][-1].pretty_print()
                    trace.append(chunk)
            final_state = trace[-1]
        elif deadline is not None:
            # With a deadline configured we drive the graph via .stream()
            # instead of .invoke() so the wall-clock check can run between
            # nodes. ``stream_mode="values"`` (set in Propagator.get_graph_args)
            # yields the full state at each step, so the last chunk IS the
            # final state — identical to what .invoke() would return.
            final_state = None
            for chunk in self.graph.stream(init_agent_state, **args):
                _raise_if_past_deadline(started_at)
                final_state = chunk
            if final_state is None:
                raise RuntimeError(
                    f"Graph produced no chunks for {company_name} on {trade_date}"
                )
        else:
            final_state = self.graph.invoke(init_agent_state, **args)

        # Store current state for reflection.
        self.curr_state = final_state

        # Log state to disk.
        self._log_state(trade_date, final_state)

        # Store decision for deferred reflection on the next same-ticker run.
        # Pass through ``decision_meta`` (Fix 7) so the memory-log entry
        # carries the verified price + structured target alongside the
        # rendered prose, without widening the positional tag line.
        self.memory_log.store_decision(
            ticker=company_name,
            trade_date=trade_date,
            final_trade_decision=final_state["final_trade_decision"],
            decision_meta=final_state.get("decision_meta"),
        )

        # Clear checkpoint on successful completion to avoid stale state.
        if self.config.get("checkpoint_enabled"):
            clear_checkpoint(
                self.config["data_cache_dir"], company_name, str(trade_date)
            )

        return final_state, derive_decision_label(final_state, self.signal_processor)

    def _log_state(self, trade_date, final_state):
        """Log the final state to a JSON file."""
        self.log_states_dict[str(trade_date)] = {
            "company_of_interest": final_state["company_of_interest"],
            "trade_date": final_state["trade_date"],
            "market_report": final_state["market_report"],
            "sentiment_report": final_state["sentiment_report"],
            "news_report": final_state["news_report"],
            "fundamentals_report": final_state["fundamentals_report"],
            "investment_debate_state": {
                "bull_history": final_state["investment_debate_state"]["bull_history"],
                "bear_history": final_state["investment_debate_state"]["bear_history"],
                "history": final_state["investment_debate_state"]["history"],
                "current_response": final_state["investment_debate_state"][
                    "current_response"
                ],
                "judge_decision": final_state["investment_debate_state"][
                    "judge_decision"
                ],
            },
            "trader_investment_decision": final_state["trader_investment_plan"],
            "risk_debate_state": {
                "aggressive_history": final_state["risk_debate_state"]["aggressive_history"],
                "conservative_history": final_state["risk_debate_state"]["conservative_history"],
                "neutral_history": final_state["risk_debate_state"]["neutral_history"],
                "history": final_state["risk_debate_state"]["history"],
                "judge_decision": final_state["risk_debate_state"]["judge_decision"],
            },
            "investment_plan": final_state["investment_plan"],
            "final_trade_decision": final_state["final_trade_decision"],
        }

        # Save to file. Reject ticker values that would escape the
        # results directory when joined as a path component.
        safe_ticker = safe_ticker_component(self.ticker)
        directory = Path(self.config["results_dir"]) / safe_ticker / "TradingAgentsStrategy_logs"
        directory.mkdir(parents=True, exist_ok=True)

        log_path = directory / f"full_states_log_{trade_date}.json"
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(self.log_states_dict[str(trade_date)], f, indent=4)

        # Persist run-stats (tokens + cost) alongside the state log so the
        # Python API surfaces the same information the CLI writes next to its
        # reports.
        stats = self.stats_handler.get_stats()
        (directory / f"run_stats_{trade_date}.md").write_text(
            format_run_stats_markdown(stats), encoding="utf-8"
        )
        (directory / f"run_stats_{trade_date}.json").write_text(
            json.dumps(stats, indent=2, default=str), encoding="utf-8"
        )

    def process_signal(self, full_signal):
        """Process a signal to extract the core decision."""
        return self.signal_processor.process_signal(full_signal)
