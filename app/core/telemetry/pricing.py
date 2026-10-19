"""
Pricing tables and financial cost calculation engines for telemetry spans.
Supports multi-provider models (Gemini, OpenAI, Groq, OpenRouter, Voyage).
"""

# Pricing per 1,000,000 tokens (USD)
MODEL_PRICING_PER_1M: dict[str, dict[str, float]] = {
    # OpenAI Embedding Models
    "openai/text-embedding-3-small": {"input": 0.02, "output": 0.0},
    "text-embedding-3-small": {"input": 0.02, "output": 0.0},
    "openai/text-embedding-3-large": {"input": 0.13, "output": 0.0},
    "text-embedding-3-large": {"input": 0.13, "output": 0.0},

    # Google Gemini Models
    "gemini-2.5-flash": {"input": 0.075, "output": 0.30},
    "google/gemini-2.5-flash": {"input": 0.075, "output": 0.30},
    "gemini-1.5-flash": {"input": 0.075, "output": 0.30},
    "google/gemini-1.5-flash": {"input": 0.075, "output": 0.30},
    "gemini-2.0-flash": {"input": 0.10, "output": 0.40},

    # OpenAI Models
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "openai/gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "openai/gpt-4o": {"input": 2.50, "output": 10.00},

    # Groq / OpenRouter Open Models
    "openai/gpt-oss-120b": {"input": 0.15, "output": 0.60},
    "deepseek-ai/deepseek-v4-flash-0731": {"input": 0.14, "output": 0.28},
    "deepseek/deepseek-v4.1-flash": {"input": 0.14, "output": 0.28},
    "deepseek/deepseek-v4-pro-0813": {"input": 0.27, "output": 1.10},
    "meta-llama/llama-3.3-70b-instruct": {"input": 0.12, "output": 0.30},
    "openrouter/free": {"input": 0.0, "output": 0.0},

    # NVIDIA NIM Free Developer Tier
    "nvidia/nemotron-3.5-lightning-30b-a3b": {"input": 0.0, "output": 0.0},
    "nemotron-3.5-lightning-30b-a3b": {"input": 0.0, "output": 0.0},

    # Default fallback rate
    "default": {"input": 0.10, "output": 0.40},
}

# Reranker Pricing per 1,000 Search Requests (USD)
RERANK_PRICING_PER_1K_REQUESTS: dict[str, float] = {
    "voyageai/rerank-2.5-lite": 0.05,
    "voyage/rerank-2.5-lite": 0.05,
    "cohere/rerank-v3.5": 1.00,
    "default": 0.05,
}


def get_model_pricing(model: str | None) -> dict[str, float]:
    """Returns the input/output pricing rate per 1M tokens for a given model string."""
    if not model:
        return MODEL_PRICING_PER_1M["default"]
    return MODEL_PRICING_PER_1M.get(model.lower().strip(), MODEL_PRICING_PER_1M["default"])


def calculate_llm_cost(model: str | None, prompt_tokens: int, completion_tokens: int) -> float:
    """Calculates estimated LLM generation cost in USD based on token counts."""
    if not model or (prompt_tokens == 0 and completion_tokens == 0):
        return 0.0

    rates = get_model_pricing(model)
    input_cost = (prompt_tokens / 1_000_000.0) * rates["input"]
    output_cost = (completion_tokens / 1_000_000.0) * rates["output"]
    return round(input_cost + output_cost, 6)


def calculate_embedding_cost(model: str | None, token_count: int) -> float:
    """Calculates estimated embedding vector generation cost in USD."""
    if token_count <= 0:
        return 0.0

    rates = get_model_pricing(model or "openai/text-embedding-3-small")
    cost = (token_count / 1_000_000.0) * rates["input"]
    return round(cost, 6)


def calculate_rerank_cost(model: str | None, search_requests: int = 1) -> float:
    """Calculates estimated reranker request cost in USD."""
    if search_requests <= 0:
        return 0.0

    model_key = (model or "default").lower().strip()
    rate_per_1k = RERANK_PRICING_PER_1K_REQUESTS.get(model_key, RERANK_PRICING_PER_1K_REQUESTS["default"])
    cost = (search_requests / 1_000.0) * rate_per_1k
    return round(cost, 6)
