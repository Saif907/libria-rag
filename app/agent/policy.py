"""
Effort Policy — resolves execution tier and returns frozen configuration.

The EffortPolicy is the entry gate of the agent pipeline. Given a user
query and an optional explicit tier selection, it returns the frozen
EffortConfig that governs every subsequent decision: which tools are
allowed, how many steps, which models to use, etc.

Currently uses explicit tier selection with LOW as default.
Future: add auto-classification via query heuristics (length, question
marks, comparison keywords) or a lightweight LLM call.
"""

import logging
from typing import Optional, Union

from app.agent.schemas import EFFORT_CONFIGS, EffortConfig, EffortTier

logger = logging.getLogger(__name__)


class EffortPolicy:
    """Resolves effort tier and returns the frozen EffortConfig.

    This is intentionally a simple static resolver right now. The
    architecture allows swapping in an LLM-based auto-classifier
    later without changing any downstream code — every node just
    reads config from AgentState.effort_config regardless of how
    it was resolved.
    """

    @staticmethod
    def resolve(
        query: Union[str, EffortTier] = "",
        explicit_tier: Optional[EffortTier] = None,
    ) -> EffortConfig:
        """Resolves the effort tier for a given query or tier parameter."""
        if isinstance(query, EffortTier):
            tier = query
        else:
            tier = explicit_tier or EffortTier.LOW
        config = EFFORT_CONFIGS[tier]

        logger.info(
            "EffortPolicy resolved | tier=%s | max_steps=%d | "
            "max_tool_calls=%d | allowed_tools=%s",
            tier.value,
            config.max_steps,
            config.max_total_tool_calls,
            sorted(config.allowed_tools),
        )

        return config
