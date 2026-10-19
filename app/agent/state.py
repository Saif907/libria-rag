"""
Agent state — backward-compatible re-export layer.

The canonical definitions for AgentState, Citation, and all agent-layer
schemas now live in app.agent.schemas. This module re-exports them so
existing imports from app.agent.state continue to work without changes.

Note: The legacy RequestPlan (flat, single-tool) remains in planner.py
for backward compatibility. The new RequestPlan in schemas.py is the
forward-looking multi-tool version used by the 3-tier graph.
"""

from app.agent.schemas import (  # noqa: F401
    AgentState,
    Citation,
    EffortConfig,
    EffortTier,
    ReasoningStep,
    SufficiencyCheckResult,
    ToolAccessViolation,
    ToolCallRequest,
    ToolCallResult,
)

# Re-export RequestPlan from the legacy planner for backward compatibility.
# Code building the new graph should import from app.agent.schemas directly.
from app.agent.planner import RequestPlan as LegacyRequestPlan  # noqa: F401

__all__ = [
    "AgentState",
    "Citation",
    "EffortConfig",
    "EffortTier",
    "LegacyRequestPlan",
    "ReasoningStep",
    "SufficiencyCheckResult",
    "ToolAccessViolation",
    "ToolCallRequest",
    "ToolCallResult",
]
