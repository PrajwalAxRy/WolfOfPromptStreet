"""LLM pricing table for estimating run cost.

Prices are public list prices in USD per 1,000,000 tokens, expressed as
``(input, output)`` tuples. Values are estimates: vendor prices change and
discounts (batch, cached input, enterprise) are not modelled. Treat the
output as a rough budgeting aid, not a billing source of truth.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

# Updated: 2026-05-30. Public list prices in USD per 1M tokens.
PRICING_LAST_UPDATED = "2026-05-30"

MODEL_PRICING: Dict[str, Tuple[float, float]] = {
    # --- OpenAI ---
    "gpt-5.5": (5.00, 30.00),
    "gpt-5.5-pro": (30.00, 180.00),
    "gpt-5.4": (5.00, 15.00),
    "gpt-5.4-mini": (0.40, 1.60),
    "gpt-5.4-nano": (0.10, 0.40),
    "gpt-5.4-pro": (30.00, 180.00),
    "gpt-5.2": (1.25, 10.00),
    "gpt-4.1": (3.00, 12.00),
    # --- Anthropic ---
    # Opus 4.5 onward dropped from $15/$75 to $5/$25; only 4.1 and earlier
    # remain on the legacy flagship tier. Anthropic kept 4.7 / 4.8 at the
    # same price as 4.5 / 4.6 (see https://www.anthropic.com/news/claude-opus-4-7
    # and the May 28, 2026 Opus 4.8 launch).
    "claude-opus-4-8": (5.00, 25.00),
    "claude-opus-4-6": (5.00, 25.00),
    "claude-opus-4-5": (5.00, 25.00),
    "claude-opus-4-1": (15.00, 75.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-sonnet-4-5": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
    # --- Google ---
    "gemini-3.1-pro-preview": (2.50, 15.00),
    "gemini-3-flash-preview": (0.30, 2.50),
    "gemini-3.1-flash-lite-preview": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    # --- xAI ---
    "grok-4-0709": (3.00, 15.00),
    "grok-4-1-fast-reasoning": (0.20, 0.50),
    "grok-4-1-fast-non-reasoning": (0.20, 0.50),
    "grok-4-fast-reasoning": (0.20, 0.50),
    "grok-4-fast-non-reasoning": (0.20, 0.50),
    # --- DeepSeek ---
    "deepseek-v4-pro": (0.55, 2.20),
    "deepseek-v4-flash": (0.14, 0.28),
    "deepseek-reasoner": (0.55, 2.19),
    "deepseek-chat": (0.27, 1.10),
    # --- Qwen (Alibaba DashScope) ---
    "qwen3.6-plus": (0.80, 2.40),
    "qwen3.5-plus": (0.80, 2.40),
    "qwen3-max": (1.60, 6.40),
    "qwen3.5-flash": (0.05, 0.40),
    "qwen-plus": (0.40, 1.20),
    # --- GLM (Zhipu) ---
    "glm-5.1": (0.60, 2.20),
    "glm-5": (0.60, 2.20),
    "glm-4.7": (0.10, 0.30),
    # --- Local / Ollama: free at the API layer ---
    "qwen3:latest": (0.0, 0.0),
    "gpt-oss:latest": (0.0, 0.0),
    "glm-4.7-flash:latest": (0.0, 0.0),
}


def _normalise(model: Optional[str]) -> str:
    if not model:
        return ""
    # Strip vendor prefixes that some providers prepend (e.g. "openai/gpt-5.4").
    key = model.strip().lower()
    if "/" in key:
        key = key.split("/", 1)[1]
    return key


def get_price(model: Optional[str]) -> Optional[Tuple[float, float]]:
    """Return ``(input, output)`` $/1M for ``model`` or None if unknown."""
    return MODEL_PRICING.get(_normalise(model))


def compute_cost(
    model: Optional[str], tokens_in: int, tokens_out: int
) -> Optional[float]:
    """Estimate USD cost for a model call. Returns None when model is unknown."""
    price = get_price(model)
    if price is None:
        return None
    in_rate, out_rate = price
    return (tokens_in / 1_000_000.0) * in_rate + (tokens_out / 1_000_000.0) * out_rate
