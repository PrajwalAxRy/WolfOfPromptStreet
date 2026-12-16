"""Shared helpers for invoking an agent with structured output and a graceful fallback.

The Portfolio Manager, Trader, and Research Manager all follow the same
canonical pattern:

1. At agent creation, wrap the LLM with ``with_structured_output(Schema)``
   so the model returns a typed Pydantic instance. If the provider does
   not support structured output (rare; mostly older Ollama models), the
   wrap is skipped and the agent uses free-text generation instead.
2. At invocation, run the structured call, retry it once on failure, and
   only then fall back to a plain ``llm.invoke``.  Centralising the retry
   here means a transient provider hiccup doesn't immediately throw us
   into the free-text path, where downstream nodes lose access to the
   typed fields they need (price target, entry/stop, ...).

The helper returns ``StructuredInvokeResult(text, parsed, status)`` so
callers can access both the rendered markdown (for the existing display /
memory-log path) and the parsed Pydantic instance (for downstream
validation, ledger writes, and re-asks).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Generic, Optional, TypeVar

from pydantic import BaseModel

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


# Status values for StructuredInvokeResult.status. Kept as plain strings
# so callers can branch with ``status == "ok"`` without an enum import.
STATUS_OK = "ok"
STATUS_FALLBACK_FREETEXT = "fallback_freetext"


@dataclass
class StructuredInvokeResult(Generic[T]):
    """Result returned by :func:`invoke_structured_or_freetext`.

    ``text`` is the markdown string that downstream consumers (memory log,
    saved reports, CLI display, prompt context for later agents) read.
    On the structured-success path it is produced by ``render(parsed)``;
    on the free-text path it is whatever prose the LLM emitted.

    ``parsed`` is the typed Pydantic instance when structured output
    succeeded, and ``None`` when the helper fell back to free text.

    ``status`` is one of:
    - ``"ok"``: structured call succeeded (possibly after one retry).
    - ``"fallback_freetext"``: structured was unavailable or failed twice;
      the markdown came from a plain free-text invoke.
    """

    text: str
    parsed: Optional[T]
    status: str


def bind_structured(llm: Any, schema: type[T], agent_name: str) -> Optional[Any]:
    """Return ``llm.with_structured_output(schema)`` or ``None`` if unsupported.

    Logs a warning when the binding fails so the user understands the agent
    will use free-text generation for every call instead of one-shot fallback.
    """
    try:
        return llm.with_structured_output(schema)
    except (NotImplementedError, AttributeError) as exc:
        logger.warning(
            "%s: provider does not support with_structured_output (%s); "
            "falling back to free-text generation",
            agent_name, exc,
        )
        return None


def invoke_structured_or_freetext(
    structured_llm: Optional[Any],
    plain_llm: Any,
    prompt: Any,
    render: Callable[[T], str],
    agent_name: str,
) -> StructuredInvokeResult[T]:
    """Run the structured call (with one retry), then fall back to free-text.

    ``prompt`` is whatever the underlying LLM accepts (a string for chat
    invocations, a list of message dicts for chat models that take that
    shape). The same value is forwarded to the free-text path so the
    fallback sees the same input the structured call did.

    Returns a :class:`StructuredInvokeResult` so callers can use both the
    rendered markdown and the parsed Pydantic object.
    """
    if structured_llm is not None:
        for attempt in (1, 2):
            try:
                parsed = structured_llm.invoke(prompt)
                return StructuredInvokeResult(
                    text=render(parsed), parsed=parsed, status=STATUS_OK,
                )
            except Exception as exc:
                if attempt == 1:
                    logger.warning(
                        "%s: structured-output invocation failed (%s); retrying once",
                        agent_name, exc,
                    )
                else:
                    logger.warning(
                        "%s: structured-output retry also failed (%s); "
                        "falling back to free text",
                        agent_name, exc,
                    )

    response = plain_llm.invoke(prompt)
    return StructuredInvokeResult(
        text=response.content, parsed=None, status=STATUS_FALLBACK_FREETEXT,
    )
