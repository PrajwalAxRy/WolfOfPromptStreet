"""Shared 5-tier rating vocabulary and a deterministic heuristic parser.

The same five-tier scale (Buy, Overweight, Hold, Underweight, Sell) is used by:
- The Research Manager (investment plan recommendation)
- The Portfolio Manager (final position decision)
- The signal processor (rating extracted for downstream consumers)
- The memory log (rating tag stored alongside each decision entry)

Centralising it here avoids drift between those call sites.
"""

from __future__ import annotations

import re
from typing import Optional, Tuple, overload


# Canonical, ordered 5-tier scale (most bullish to most bearish).
RATINGS_5_TIER: Tuple[str, ...] = (
    "Buy", "Overweight", "Hold", "Underweight", "Sell",
)

_RATING_SET = {r.lower() for r in RATINGS_5_TIER}

# Matches "Rating: X" / "rating - X" / "Rating: **X**" — tolerates markdown
# bold wrappers and either a colon or hyphen separator.
_RATING_LABEL_RE = re.compile(r"rating.*?[:\-][\s*]*(\w+)", re.IGNORECASE)


# Overloads so callers passing ``default=None`` (the Portfolio Manager / Fix 6
# unresolved path) see the return type widen to ``Optional[str]``, while the
# legacy ``default="Hold"`` callers (memory log, SignalProcessor) keep the
# narrow ``str`` return type.
@overload
def parse_rating(text: str) -> str: ...
@overload
def parse_rating(text: str, default: str) -> str: ...
@overload
def parse_rating(text: str, default: None) -> Optional[str]: ...


def parse_rating(text: str, default: Optional[str] = "Hold") -> Optional[str]:
    """Heuristically extract a 5-tier rating from prose text.

    Two-pass strategy:
    1. Look for an explicit "Rating: X" label (tolerant of markdown bold).
    2. Fall back to the first 5-tier rating word found anywhere in the text.

    Returns a Title-cased rating string, or ``default`` if no rating word
    appears. Pass ``default=None`` (Fix 6 / E2) when the caller needs to
    distinguish "no rating found" from a real Hold — the previous behaviour
    of silently coercing missing ratings to Hold was the exact failure mode
    Fix 6 set out to eliminate on the final-decision path.
    """
    for line in text.splitlines():
        m = _RATING_LABEL_RE.search(line)
        if m and m.group(1).lower() in _RATING_SET:
            return m.group(1).capitalize()

    for line in text.splitlines():
        for word in line.lower().split():
            clean = word.strip("*:.,")
            if clean in _RATING_SET:
                return clean.capitalize()

    return default
