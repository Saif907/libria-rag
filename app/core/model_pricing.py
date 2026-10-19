# =============================================================================
# Model Pricing
# =============================================================================
# Prices are in USD per 1 million tokens.
#
# Structure:
#     "model_id": {
#         "input": <USD per 1M input tokens>,
#         "output": <USD per 1M output tokens>,
#     }
#
# IMPORTANT:
# The same model can have different pricing across providers.
# For example:
#     - Groq:      openai/gpt-oss-120b -> $0.15 / $0.60
#     - OpenRouter: openai/gpt-oss-120b -> $0.03 / $0.17
#
# For exact billing, prefer the provider-specific pricing table further below.
# =============================================================================


MODEL_PRICING_PER_1M: dict[str, dict[str, float]] = {

    # =========================================================================
    # OpenAI - Embeddings
    # =========================================================================

    "text-embedding-3-small": {
        "input": 0.02,
        "output": 0.0,
    },

    "openai/text-embedding-3-small": {
        "input": 0.02,
        "output": 0.0,
    },

    "text-embedding-3-large": {
        "input": 0.13,
        "output": 0.0,
    },

    "openai/text-embedding-3-large": {
        "input": 0.13,
        "output": 0.0,
    },


    # =========================================================================
    # OpenAI - Current / Frontier Models
    # =========================================================================

    "gpt-6-astra": {
        "input": 10.00,
        "output": 50.00,
    },

    "openai/gpt-6-astra": {
        "input": 10.00,
        "output": 50.00,
    },

    "gpt-5.6-sol": {
        "input": 4.00,
        "output": 20.00,
    },

    "openai/gpt-5.6-sol": {
        "input": 4.00,
        "output": 20.00,
    },

    "gpt-5.6": {
        "input": 4.00,
        "output": 20.00,
    },

    "gpt-5.6-terra": {
        "input": 2.00,
        "output": 12.00,
    },

    "openai/gpt-5.6-terra": {
        "input": 2.00,
        "output": 12.00,
    },

    "gpt-5.6-luna": {
        "input": 0.20,
        "output": 1.20,
    },

    "openai/gpt-5.6-luna": {
        "input": 0.20,
        "output": 1.20,
    },

    "gpt-5.5": {
        "input": 5.00,
        "output": 30.00,
    },

    "openai/gpt-5.5": {
        "input": 5.00,
        "output": 30.00,
    },

    "gpt-5.5-pro": {
        "input": 30.00,
        "output": 180.00,
    },

    "openai/gpt-5.5-pro": {
        "input": 30.00,
        "output": 180.00,
    },

    "gpt-5.4": {
        "input": 2.50,
        "output": 15.00,
    },

    "openai/gpt-5.4": {
        "input": 2.50,
        "output": 15.00,
    },

    "gpt-5.4-mini": {
        "input": 0.75,
        "output": 4.50,
    },

    "openai/gpt-5.4-mini": {
        "input": 0.75,
        "output": 4.50,
    },

    "gpt-5.4-nano": {
        "input": 0.20,
        "output": 1.25,
    },

    "openai/gpt-5.4-nano": {
        "input": 0.20,
        "output": 1.25,
    },


    # =========================================================================
    # OpenAI - Previous Generation
    # =========================================================================

    "gpt-5": {
        "input": 1.25,
        "output": 10.00,
    },

    "gpt-5-mini": {
        "input": 0.25,
        "output": 2.00,
    },

    "gpt-4o": {
        "input": 2.50,
        "output": 10.00,
    },

    "openai/gpt-4o": {
        "input": 2.50,
        "output": 10.00,
    },

    "gpt-4o-mini": {
        "input": 0.15,
        "output": 0.60,
    },

    "openai/gpt-4o-mini": {
        "input": 0.15,
        "output": 0.60,
    },

    "gpt-4o-search-preview": {
        "input": 2.50,
        "output": 10.00,
    },

    "openai/gpt-4o-search-preview": {
        "input": 2.50,
        "output": 10.00,
    },


    # =========================================================================
    # Google Gemini - Current Models
    # =========================================================================

    "gemini-3.8-flash": {
        "input": 0.75,
        "output": 3.75,
    },

    "google/gemini-3.8-flash": {
        "input": 0.75,
        "output": 3.75,
    },

    "gemini-3.7-flash": {
        "input": 0.75,
        "output": 3.75,
    },

    "google/gemini-3.7-flash": {
        "input": 0.75,
        "output": 3.75,
    },

    "gemini-3.6-flash": {
        "input": 0.75,
        "output": 3.75,
    },

    "google/gemini-3.6-flash": {
        "input": 0.75,
        "output": 3.75,
    },

    "gemini-3.5-flash": {
        "input": 1.50,
        "output": 9.00,
    },

    "google/gemini-3.5-flash": {
        "input": 1.50,
        "output": 9.00,
    },

    "gemini-3-flash-preview": {
        "input": 0.50,
        "output": 3.00,
    },

    "google/gemini-3-flash-preview": {
        "input": 0.50,
        "output": 3.00,
    },

    "gemini-3.1-flash-lite": {
        "input": 0.25,
        "output": 1.50,
    },

    "google/gemini-3.1-flash-lite": {
        "input": 0.25,
        "output": 1.50,
    },

    "gemini-3.1-pro-preview": {
        "input": 2.00,
        "output": 12.00,
    },

    "google/gemini-3.1-pro-preview": {
        "input": 2.00,
        "output": 12.00,
    },


    # =========================================================================
    # Google Gemini - Current Image / Specialized Models
    # =========================================================================

    "gemini-3-pro-image": {
        "input": 2.00,
        "output": 12.00,
    },

    "google/gemini-3-pro-image": {
        "input": 2.00,
        "output": 12.00,
    },

    "gemini-3.1-flash-image": {
        "input": 0.50,
        "output": 3.00,
    },

    "google/gemini-3.1-flash-image": {
        "input": 0.50,
        "output": 3.00,
    },


    # =========================================================================
    # Google Gemini - 2.5 Series
    # =========================================================================

    "gemini-2.5-flash": {
        "input": 0.30,
        "output": 2.50,
    },

    "google/gemini-2.5-flash": {
        "input": 0.30,
        "output": 2.50,
    },

    "gemini-2.5-flash-lite": {
        "input": 0.10,
        "output": 0.40,
    },

    "google/gemini-2.5-flash-lite": {
        "input": 0.10,
        "output": 0.40,
    },


    # =========================================================================
    # Google Gemini - Legacy Compatibility
    # =========================================================================
    # Keep these only if older code paths may still reference them.
    # Verify model availability before using them in new deployments.
    # =========================================================================

    "gemini-1.5-flash": {
        "input": 0.075,
        "output": 0.30,
    },

    "google/gemini-1.5-flash": {
        "input": 0.075,
        "output": 0.30,
    },


    # =========================================================================
    # Groq - Current Models
    # =========================================================================

    "groq/openai/gpt-oss-120b": {
        "input": 0.15,
        "output": 0.60,
    },

    "groq/openai/gpt-oss-20b": {
        "input": 0.075,
        "output": 0.30,
    },

    "groq/openai/gpt-oss-safeguard-20b": {
        "input": 0.075,
        "output": 0.30,
    },

    "groq/qwen/qwen3.6-27b": {
        "input": 0.60,
        "output": 3.00,
    },

    "groq/qwen/qwen3.8-27b": {
        "input": 0.80,
        "output": 4.00,
    },


    # =========================================================================
    # OpenRouter - OpenAI Open-Weight Models
    # =========================================================================

    "openrouter/openai/gpt-oss-120b": {
        "input": 0.03,
        "output": 0.17,
    },

    "openrouter/openai/gpt-oss-20b": {
        "input": 0.075,
        "output": 0.30,
    },


    # =========================================================================
    # OpenRouter - DeepSeek
    # =========================================================================

    "openrouter/deepseek/deepseek-v4-flash-0731": {
        "input": 0.05,
        "output": 0.16,
    },

    "openrouter/deepseek/deepseek-v4.1-flash": {
        "input": 0.14,
        "output": 0.28,
    },

    "deepseek/deepseek-v4.1-flash": {
        "input": 0.14,
        "output": 0.28,
    },

    "openrouter/deepseek/deepseek-v4-pro-0813": {
        "input": 0.27,
        "output": 1.10,
    },

    "deepseek/deepseek-v4-pro-0813": {
        "input": 0.27,
        "output": 1.10,
    },

    "openrouter/free": {
        "input": 0.0,
        "output": 0.0,
    },


    # =========================================================================
    # NVIDIA NIM (Free Developer Tier)
    # =========================================================================

    "nvidia/nemotron-3.5-lightning-30b-a3b": {
        "input": 0.0,
        "output": 0.0,
    },

    "nemotron-3.5-lightning-30b-a3b": {
        "input": 0.0,
        "output": 0.0,
    },

    "nvidia/deepseek-ai/deepseek-v4-flash-0731": {
        "input": 0.0,
        "output": 0.0,
    },


    # =========================================================================
    # OpenRouter - Perplexity
    # =========================================================================

    "openrouter/perplexity/sonar": {
        "input": 1.00,
        "output": 1.00,
    },

    "openrouter/perplexity/sonar-pro": {
        "input": 3.00,
        "output": 15.00,
    },

    "openrouter/perplexity/sonar-reasoning-pro": {
        "input": 2.00,
        "output": 8.00,
    },


    # =========================================================================
    # OpenRouter - Rerank Models
    # =========================================================================

    "openrouter/voyageai/rerank-2.5-lite": {
        "input": 0.02,
        "output": 0.0,
    },

    "openrouter/voyageai/rerank-2.5": {
        "input": 0.05,
        "output": 0.0,
    },


    # =========================================================================
    # Default Fallback
    # =========================================================================

    "default": {
        "input": 0.10,
        "output": 0.40,
    },
}