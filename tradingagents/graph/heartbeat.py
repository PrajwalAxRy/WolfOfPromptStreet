"""Out-of-band heartbeat handler for stuck-detection during a run.

A :class:`HeartbeatCallbackHandler` writes two files into a per-run directory:

- ``status.json`` — a single, atomically-rewritten snapshot of what the run is
  doing *right now* (current op, current agent, token-streaming counter,
  aggregate totals). A background ticker thread rewrites it every
  ``heartbeat_interval_s`` so its mtime keeps advancing even while a single
  long LLM/tool call is in flight.
- ``activity.log`` — an append-only, ISO-timestamped event stream (one line per
  LLM/tool start/end, agent status change, and periodic token burst).

From a second terminal a user can tell, while a run is happening:

- ``status.json`` mtime within the last ~2s  => the Python process is alive.
- ``current_op.elapsed_seconds`` ticking forever on the same call => the
  LLM/tool itself is hung (the process is fine).
- mtime no longer advancing => the Python process itself is wedged.

This sits alongside :class:`~tradingagents.graph.stats.StatsCallbackHandler`
and is wired the same way (constructed in ``TradingAgentsGraph`` and passed to
both the LLM constructors and the graph invocation).
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage
from langchain_core.outputs import LLMResult

from tradingagents.graph.stats import _extract_model_name


# At most one ``[tokens]`` line per this many seconds per in-flight LLM call,
# so a chatty stream does not flood activity.log.
_TOKEN_LOG_INTERVAL_S = 5.0


def _now_iso() -> str:
    """Local-time ISO timestamp with offset (matches plan's sample output)."""
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _now_iso_compact() -> str:
    """ISO timestamp without timezone for the activity.log line prefix."""
    return datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%dT%H:%M:%S")


def _truncate(text: str, max_length: int = 80) -> str:
    text = str(text)
    if len(text) > max_length:
        return text[: max_length - 3] + "..."
    return text


class HeartbeatCallbackHandler(BaseCallbackHandler):
    """Writes a live status snapshot + activity log for out-of-band monitoring.

    Args:
        heartbeat_dir: Directory to write ``status.json`` and ``activity.log``
            into. Created if it does not exist.
        throttle_ms: Minimum gap between snapshot writes triggered by
            ``on_llm_new_token`` (token streams can be very chatty).
        heartbeat_interval_s: How often the background ticker thread rewrites
            ``status.json`` so its mtime / elapsed timers keep advancing even
            when no LangChain event fires.
    """

    def __init__(
        self,
        heartbeat_dir: Path,
        throttle_ms: int = 500,
        heartbeat_interval_s: float = 1.0,
    ) -> None:
        super().__init__()
        self._dir = Path(heartbeat_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._status_path = self._dir / "status.json"
        self._status_tmp_path = self._dir / "status.json.tmp"
        self._activity_path = self._dir / "activity.log"

        self._throttle_s = max(0.0, throttle_ms / 1000.0)
        self._interval_s = max(0.1, heartbeat_interval_s)

        self._lock = threading.RLock()
        self._monotonic_start = time.monotonic()
        self._run_started_iso = _now_iso()
        self._last_event_iso = self._run_started_iso
        self._last_token_snapshot_monotonic = 0.0

        # Aggregate totals (mirrors StatsCallbackHandler's surface).
        self.llm_calls = 0
        self.tool_calls = 0
        self.tokens_in = 0
        self.tokens_out = 0

        # In-flight ops keyed by LangChain run_id.
        # value: {"type", "name", "started_monotonic", "started_iso", "tokens",
        #         "last_token_log_monotonic"}
        self._inflight: Dict[UUID, Dict[str, Any]] = {}

        # Agent table, in insertion order. name -> {"status", "started_monotonic"}.
        self._agents: Dict[str, Dict[str, Any]] = {}
        self._current_agent: Optional[str] = None

        # Background ticker keeps the snapshot fresh between events.
        self._stop_event = threading.Event()
        self._ticker = threading.Thread(
            target=self._tick_loop, name="heartbeat-ticker", daemon=True
        )
        self._ticker.start()

        # Write an initial snapshot so the files exist immediately.
        self._write_snapshot()

    # ----- background ticker --------------------------------------------

    def _tick_loop(self) -> None:
        while not self._stop_event.wait(self._interval_s):
            try:
                self._write_snapshot()
            except Exception:
                # A monitoring side-channel must never crash the run.
                pass

    def close(self) -> None:
        """Stop the background ticker and flush a final snapshot."""
        self._stop_event.set()
        self._ticker.join(timeout=2.0)
        try:
            self._write_snapshot()
        except Exception:
            pass

    # ----- LLM lifecycle -------------------------------------------------

    def _record_llm_start(
        self, serialized: Optional[Dict[str, Any]], kwargs: Dict[str, Any]
    ) -> None:
        run_id = kwargs.get("run_id")
        model = _extract_model_name(serialized, kwargs)
        now_mono = time.monotonic()
        with self._lock:
            self.llm_calls += 1
            self._last_event_iso = _now_iso()
            if isinstance(run_id, UUID):
                self._inflight[run_id] = {
                    "type": "llm",
                    "name": model,
                    "started_monotonic": now_mono,
                    "started_iso": self._last_event_iso,
                    "tokens": 0,
                    "last_token_log_monotonic": now_mono,
                }
            self._append_activity(
                "llm_start", f"model={model} agent={self._current_agent or '-'}"
            )
        self._write_snapshot()

    def on_llm_start(
        self, serialized: Dict[str, Any], prompts: List[str], **kwargs: Any
    ) -> None:
        self._record_llm_start(serialized, kwargs)

    def on_chat_model_start(
        self, serialized: Dict[str, Any], messages: List[List[Any]], **kwargs: Any
    ) -> None:
        self._record_llm_start(serialized, kwargs)

    def on_llm_new_token(self, token: str, **kwargs: Any) -> None:
        run_id = kwargs.get("run_id")
        now_mono = time.monotonic()
        should_log_tokens = False
        log_payload = ""
        with self._lock:
            entry = self._inflight.get(run_id) if isinstance(run_id, UUID) else None
            if entry is not None:
                entry["tokens"] += 1
                if now_mono - entry["last_token_log_monotonic"] >= _TOKEN_LOG_INTERVAL_S:
                    entry["last_token_log_monotonic"] = now_mono
                    should_log_tokens = True
                    log_payload = f"model={entry['name']} streamed={entry['tokens']}"
            if should_log_tokens:
                self._append_activity("tokens", log_payload)

        # Snapshot writes are throttled — token streams are very chatty.
        if now_mono - self._last_token_snapshot_monotonic >= self._throttle_s:
            self._last_token_snapshot_monotonic = now_mono
            self._write_snapshot()

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        run_id = kwargs.get("run_id")
        tokens_in = 0
        tokens_out = 0
        try:
            generation = response.generations[0][0]
            message = getattr(generation, "message", None)
            if isinstance(message, AIMessage):
                usage = getattr(message, "usage_metadata", None) or {}
                tokens_in = int(usage.get("input_tokens", 0) or 0)
                tokens_out = int(usage.get("output_tokens", 0) or 0)
        except (IndexError, TypeError):
            pass

        with self._lock:
            self.tokens_in += tokens_in
            self.tokens_out += tokens_out
            self._last_event_iso = _now_iso()
            entry = self._inflight.pop(run_id, None) if isinstance(run_id, UUID) else None
            name = entry["name"] if entry else "unknown"
            duration = (
                time.monotonic() - entry["started_monotonic"] if entry else 0.0
            )
            self._append_activity(
                "llm_end",
                f"model={name} duration={duration:.1f}s "
                f"tokens_in={tokens_in} tokens_out={tokens_out}",
            )
        self._write_snapshot()

    # ----- Tool lifecycle ------------------------------------------------

    def on_tool_start(
        self, serialized: Dict[str, Any], input_str: str, **kwargs: Any
    ) -> None:
        run_id = kwargs.get("run_id")
        name = (serialized or {}).get("name", "tool")
        now_mono = time.monotonic()
        with self._lock:
            self.tool_calls += 1
            self._last_event_iso = _now_iso()
            if isinstance(run_id, UUID):
                self._inflight[run_id] = {
                    "type": "tool",
                    "name": name,
                    "started_monotonic": now_mono,
                    "started_iso": self._last_event_iso,
                    "tokens": 0,
                    "last_token_log_monotonic": now_mono,
                }
            self._append_activity(
                "tool_start", f"name={name} args={_truncate(input_str)}"
            )
        self._write_snapshot()

    def _record_tool_finish(
        self, run_id: Any, event: str, extra: str = ""
    ) -> None:
        with self._lock:
            self._last_event_iso = _now_iso()
            entry = self._inflight.pop(run_id, None) if isinstance(run_id, UUID) else None
            name = entry["name"] if entry else "unknown"
            duration = (
                time.monotonic() - entry["started_monotonic"] if entry else 0.0
            )
            payload = f"name={name} duration={duration:.1f}s"
            if extra:
                payload = f"{payload} {extra}"
            self._append_activity(event, payload)
        self._write_snapshot()

    def on_tool_end(self, output: Any, **kwargs: Any) -> None:
        self._record_tool_finish(kwargs.get("run_id"), "tool_end")

    def on_tool_error(self, error: BaseException, **kwargs: Any) -> None:
        self._record_tool_finish(
            kwargs.get("run_id"), "tool_error", f"error={_truncate(str(error))}"
        )

    # ----- Agent status (driven from the CLI, not LangChain) -------------

    def set_agent_status(self, name: str, status: str) -> None:
        """Record an agent status transition.

        Agent transitions are computed by the CLI outside of LangChain's
        callback flow, so the CLI calls this hook directly.
        """
        with self._lock:
            entry = self._agents.get(name)
            if entry is None:
                entry = {"status": None, "started_monotonic": None}
                self._agents[name] = entry
            if entry["status"] == status:
                return  # no-op: avoid spamming activity.log on repeats
            entry["status"] = status
            if status == "in_progress":
                entry["started_monotonic"] = time.monotonic()
                self._current_agent = name
            self._last_event_iso = _now_iso()
            self._append_activity("agent_status", f"{name} -> {status}")
        self._write_snapshot()

    # ----- Snapshot + activity writers ----------------------------------

    def _append_activity(self, event: str, payload: str) -> None:
        """Append one event line. Caller must hold the lock."""
        line = f"{_now_iso_compact()} [{event}] {payload}\n"
        try:
            with open(self._activity_path, "a", encoding="utf-8") as f:
                f.write(line)
        except Exception:
            pass

    def _build_status(self) -> Dict[str, Any]:
        """Assemble the status snapshot. Caller must hold the lock."""
        now_mono = time.monotonic()

        # Pick the most-recently-started in-flight op as the "current" one.
        current_op: Dict[str, Any] = {
            "type": "idle",
            "name": None,
            "started_at": None,
            "elapsed_seconds": None,
            "tokens_streamed": 0,
        }
        if self._inflight:
            entry = max(
                self._inflight.values(), key=lambda e: e["started_monotonic"]
            )
            current_op = {
                "type": entry["type"],
                "name": entry["name"],
                "started_at": entry["started_iso"],
                "elapsed_seconds": round(now_mono - entry["started_monotonic"], 1),
                "tokens_streamed": entry["tokens"],
            }

        agents: List[Dict[str, Any]] = []
        for name, entry in self._agents.items():
            if entry["status"] == "in_progress" and entry["started_monotonic"] is not None:
                elapsed: Optional[float] = round(
                    now_mono - entry["started_monotonic"], 1
                )
            else:
                elapsed = None
            agents.append(
                {"name": name, "status": entry["status"], "elapsed_seconds": elapsed}
            )

        current_agent_elapsed: Optional[float] = None
        if self._current_agent is not None:
            cur = self._agents.get(self._current_agent)
            if (
                cur is not None
                and cur["status"] == "in_progress"
                and cur["started_monotonic"] is not None
            ):
                current_agent_elapsed = round(now_mono - cur["started_monotonic"], 1)

        return {
            "pid": os.getpid(),
            "run_started_at": self._run_started_iso,
            "run_elapsed_seconds": round(now_mono - self._monotonic_start, 1),
            "last_event_at": self._last_event_iso,
            "heartbeat_at": _now_iso(),
            "current_agent": self._current_agent,
            "current_agent_elapsed_seconds": current_agent_elapsed,
            "current_op": current_op,
            "agents": agents,
            "totals": {
                "llm_calls": self.llm_calls,
                "tool_calls": self.tool_calls,
                "tokens_in": self.tokens_in,
                "tokens_out": self.tokens_out,
            },
        }

    def _write_snapshot(self) -> None:
        with self._lock:
            status = self._build_status()
        try:
            with open(self._status_tmp_path, "w", encoding="utf-8") as f:
                json.dump(status, f, indent=2, default=str)
            os.replace(self._status_tmp_path, self._status_path)
        except Exception:
            # Never let a monitoring side-channel crash the run.
            pass
