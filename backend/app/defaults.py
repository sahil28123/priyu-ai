"""Default models, prices and thresholds. Mirrors packages/shared/src/defaults.ts for the web app."""

DEFAULT_LLM_MODEL = "gemini-3.5-flash-lite"
DEFAULT_MEMORY_MODEL = "gemini-3.5-flash-lite"
DEFAULT_SENTIMENT_MODEL = "Horizon-Labs/multilingual-sentiment-small"

# Tried in order when the main model is overloaded (503), rate limited or unavailable.
DEFAULT_FALLBACK_MODELS = [
    "gemini-3.1-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-3-flash-preview",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
]

# Gemini API paid-tier prices, USD per 1M tokens, from aistudio.google.com/docs/pricing on 2026-12-01.
# 3.8/3.6 Flash rise to $1.50 / $7.50 on 2027-01-01. Editable in the dashboard.
DEFAULT_MODEL_PRICING: dict[str, dict[str, float]] = {
    "gemini-4-carbon": {"input": 4.0, "output": 20.0, "cached": 0.2},
    "gemini-4-argon": {"input": 4.0, "output": 20.0, "cached": 0.2},
    "gemini-4-neon": {"input": 3.0, "output": 15.0, "cached": 0.15},
    "gemini-4-hydrogen": {"input": 1.5, "output": 7.5, "cached": 0.075},
    "gemini-3.8-flash": {"input": 0.75, "output": 3.75, "cached": 0.075},
    "gemini-3.6-flash": {"input": 0.75, "output": 3.75, "cached": 0.075},
    "gemini-3.5-flash-lite": {"input": 0.3, "output": 2.5, "cached": 0.03},
    "gemini-3.1-flash-lite": {"input": 0.25, "output": 1.5, "cached": 0.025},
    "gemini-3.1-pro-preview": {"input": 2.0, "output": 12.0, "cached": 0.2},
    "gemini-3-flash-preview": {"input": 0.5, "output": 3.0, "cached": 0.05},
    "gemini-2.5-flash-lite": {"input": 0.1, "output": 0.4, "cached": 0.01},
}

DEFAULT_THRESHOLDS = {
    "concerned": 30,
    "frustrated": 50,
    "angry": 70,
    "takeover": 90,
    # Points below a mode's entry threshold the score must fall before the mode is left.
    "hysteresis": 10,
    # Minimum user messages to stay in a mode before stepping down.
    "min_messages_in_mode": 2,
}

DEFAULT_TOOL_CONFIGURATION = {
    "firecrawl": {"enabled": True, "timeout_ms": 45_000},
    "hyperbrowser": {"enabled": True, "timeout_ms": 180_000},
    "max_tool_steps": 6,
}


def default_settings() -> dict:
    return {
        "llm_provider": "gemini",
        "llm_model": DEFAULT_LLM_MODEL,
        "memory_model": DEFAULT_MEMORY_MODEL,
        "thinking_level": "low",
        "sentiment_model": DEFAULT_SENTIMENT_MODEL,
        "behaviour_thresholds": dict(DEFAULT_THRESHOLDS),
        "tool_configuration": {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULT_TOOL_CONFIGURATION.items()},
        "model_pricing": {k: dict(v) for k, v in DEFAULT_MODEL_PRICING.items()},
    }


def empty_usage() -> dict:
    return {"input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "cached_tokens": 0}


def add_usage(a: dict, b: dict) -> dict:
    return {k: a[k] + b[k] for k in a}


def estimate_cost(pricing: dict, model: str, usage: dict) -> float | None:
    """USD estimate; None when no price is configured for the model. Gemini bills thinking as output."""
    price = pricing.get(model)
    if not price:
        return None
    uncached = max(0, usage["input_tokens"] - usage["cached_tokens"])
    cost = (
        uncached * price["input"]
        + usage["cached_tokens"] * price.get("cached", price["input"])
        + (usage["output_tokens"] + usage["thinking_tokens"]) * price["output"]
    ) / 1_000_000
    return round(cost, 6)
