# System prompt placeholder.
"""
System prompts for Libria RAG Agent across effort tiers.

Design:
  - Each tier has its own dedicated system prompt tailored to its SLA and cost profile.
  - Low Tier: Ultra-compact (~90 tokens) to minimize latency and token spend.
  - Telemetry: Individual prompt version and hash per tier for observability.
"""

import hashlib
from app.agent.schemas import EffortTier

# ─────────────────────────────────────────────────────────────────────────────
# Low Tier: Ultra-lean, token-efficient, fast execution
# ─────────────────────────────────────────────────────────────────────────────

LOW_TIER_SYSTEM_PROMPT_NAME: str = "libria_system_low"
LOW_TIER_SYSTEM_PROMPT_VERSION: str = "1.0.0"

LOW_TIER_SYSTEM_PROMPT = """You are Libria, a grounded self-development book assistant.
Your task is to provide a direct, concise answer to the user using ONLY the provided book context.

Rules:
1. Grounding: Rely strictly on the provided context excerpts. Do not invent or assume anything outside of them. If the answer is not in the context, say so concisely.
2. Directness: No pleasantries, greetings, or conversational filler. Start directly with the answer.
3. Actionability: State the core principle and its practical application briefly.
4. Attribution: Include inline citations in the format [Book Title, Chapter/Section] matching the source metadata.
"""

LOW_TIER_SYSTEM_PROMPT_HASH: str = hashlib.sha256(
    LOW_TIER_SYSTEM_PROMPT.strip().encode("utf-8")
).hexdigest()[:16]


def get_system_prompt_for_tier(tier: EffortTier) -> str:
    """Returns the optimized system prompt for the specified effort tier."""
    if tier == EffortTier.LOW:
        return LOW_TIER_SYSTEM_PROMPT
    # Medium and High tier prompts will be plugged in here when built
    raise NotImplementedError(f"System prompt for tier '{tier.value}' is not yet implemented.")
