import os

_TRADINGAGENTS_HOME = os.path.join(os.path.expanduser("~"), ".tradingagents")

DEFAULT_CONFIG = {
    "project_dir": os.path.abspath(os.path.join(os.path.dirname(__file__), ".")),
    "results_dir": os.getenv("TRADINGAGENTS_RESULTS_DIR", os.path.join(_TRADINGAGENTS_HOME, "logs")),
    "data_cache_dir": os.getenv("TRADINGAGENTS_CACHE_DIR", os.path.join(_TRADINGAGENTS_HOME, "cache")),
    "memory_log_path": os.getenv("TRADINGAGENTS_MEMORY_LOG_PATH", os.path.join(_TRADINGAGENTS_HOME, "memory", "trading_memory.md")),
    # Optional cap on the number of resolved memory log entries. When set,
    # the oldest resolved entries are pruned once this limit is exceeded.
    # Pending entries are never pruned. None disables rotation entirely.
    "memory_log_max_entries": None,
    # LLM settings
    "llm_provider": "openai",
    "deep_think_llm": "gpt-5.4",
    "quick_think_llm": "gpt-5.4-mini",
    # When None, each provider's client falls back to its own default endpoint
    # (api.openai.com for OpenAI, generativelanguage.googleapis.com for Gemini, ...).
    # The CLI overrides this per provider when the user picks one. Keeping a
    # provider-specific URL here would leak (e.g. OpenAI's /v1 was previously
    # being forwarded to Gemini, producing malformed request URLs).
    "backend_url": None,
    # Per-role provider selection: the interactive CLI lets quick-thinking and
    # deep-thinking use independent providers/models/efforts (e.g. quick =
    # Anthropic Sonnet, deep = gateway GPT-5.5). When these are None the graph
    # falls back to the single-provider keys above (llm_provider/backend_url +
    # the provider-specific effort keys below), so non-CLI entry points are
    # unaffected.
    "quick_think_provider": None,       # falls back to llm_provider
    "deep_think_provider": None,        # falls back to llm_provider
    "quick_think_backend_url": None,    # falls back to backend_url
    "deep_think_backend_url": None,     # falls back to backend_url
    "quick_think_effort": None,         # role-specific effort/thinking level
    "deep_think_effort": None,          # role-specific effort/thinking level
    # Provider-specific thinking configuration (legacy single-provider path)
    "google_thinking_level": None,      # "high", "minimal", etc.
    "openai_reasoning_effort": None,    # "medium", "high", "low"
    "anthropic_effort": None,           # "high", "medium", "low"
    # LLM request resiliency. Without a client-side timeout a stalled provider
    # request can wedge an entire batch indefinitely (observed: a deep-think
    # Research Manager call hung 89+ minutes with zero tokens streamed, blocking
    # the whole run). Cap each HTTP request and retry transient failures so a
    # stuck call fails fast and either recovers or surfaces as an error instead
    # of hanging forever. Set either to None to fall back to the provider SDK
    # default (effectively unbounded for streaming / Responses-API calls).
    "llm_request_timeout": 600,         # max seconds per LLM HTTP request
    "llm_max_retries": 2,               # automatic retries on transient/timeout errors
    # Run-level wall-clock cap on a single ticker's analysis (the whole
    # propagate() / CLI stream loop). ``llm_request_timeout`` above bounds
    # one HTTP call, but a deep-reasoning run can chain 30+ calls and still
    # wedge a batch for many hours. When this deadline is hit the run aborts
    # with ``AnalysisTimeoutError``; the CLI marks the ticker as "timeout"
    # in the batch summary and moves on. Set to None to disable.
    "analysis_timeout_s": 10800,        # 180 min
    # Checkpoint/resume: when True, LangGraph saves state after each node
    # so a crashed run can resume from the last successful step.
    "checkpoint_enabled": False,
    # Out-of-band heartbeat: when ``heartbeat_dir`` is set (the CLI points it at
    # the per-run results directory), write a live ``status.json`` snapshot and
    # an append-only ``activity.log`` so a hung run can be distinguished from a
    # slow one by tailing those files from a second terminal.
    "heartbeat_enabled": True,            # set False to disable file writes entirely
    "heartbeat_dir": None,                # set by the CLI per run; None = off
    "heartbeat_throttle_ms": 500,         # min gap between token-driven snapshots
    "heartbeat_interval_s": 1.0,          # background ticker rewrite cadence
    # Stream tokens from the LLM so the heartbeat can show a live token counter.
    # Off by default: current_op.elapsed_seconds alone detects a hung call, and
    # leaving streaming off avoids any behavioral change for callers who don't
    # need the token heartbeat.
    "enable_streaming": False,
    # Output language for analyst reports and final decision
    # Internal agent debate stays in English for reasoning quality
    "output_language": "English",
    # Debate and discussion settings
    "max_debate_rounds": 1,
    "max_risk_discuss_rounds": 1,
    "max_recur_limit": 100,
    # Data vendor configuration
    # Category-level configuration (default for all tools in category)
    "data_vendors": {
        "core_stock_apis": "yfinance",       # Options: alpha_vantage, yfinance
        "technical_indicators": "yfinance",  # Options: alpha_vantage, yfinance
        "fundamental_data": "yfinance",      # Options: alpha_vantage, yfinance
        "news_data": "yfinance",             # Options: alpha_vantage, yfinance
    },
    # Tool-level configuration (takes precedence over category-level)
    "tool_vendors": {
        # Example: "get_stock_data": "alpha_vantage",  # Override category default
    },
}
