"""Cross-cutting reporting helpers (batch summary, future per-run rollups).

The package exists so write-side concerns can move out of ``cli.main`` (which
already hosts the entire interactive dashboard) without becoming yet another
``tradingagents.dataflows`` peer. Keep these modules pure-Python and free of
LLM imports: they should be safe to call from offline scripts.
"""
