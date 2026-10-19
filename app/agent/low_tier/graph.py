"""
LangGraph Assembly and Runner for the Decoupled Low Effort Tier.

Pipeline Architecture:
  low_entry -> low_planner -> [route_after_low_planner]
                                  ├── 'end' (conversational bypass) ──────────────> END
                                  ├── 'low_tool_executor' -> low_synthesis ──────> END
                                  └── 'low_synthesis' (policy blocked) ──────────> END
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional
from uuid import uuid4

from langgraph.graph import END, StateGraph

from app.agent.low_tier.nodes import (
    low_entry_node,
    low_planner_node,
    low_synthesis_node,
    low_tool_executor_node,
)
from app.agent.policy import EffortPolicy
from app.agent.schemas import AgentState, EffortTier, PlannerIntent

logger = logging.getLogger(__name__)


# =============================================================================
# 1. Conditional Edge Router
# =============================================================================

def route_after_low_planner(state: AgentState) -> str:
    """
    Conditional routing evaluated immediately following low_planner_node:
      - CONVERSATIONAL: Jumps straight to 'end' (0 vector search, 0 extra tokens).
      - BOOK_RETRIEVAL with approved calls: Proceeds to 'low_tool_executor'.
      - BOOK_RETRIEVAL with blocked calls: Proceeds directly to 'low_synthesis'.
    """
    plan = state.get("plan")
    if not plan or plan.intent == PlannerIntent.CONVERSATIONAL:
        return "end"

    if plan.intent == PlannerIntent.BOOK_RETRIEVAL:
        if plan.tool_calls:
            return "low_tool_executor"
        return "low_synthesis"

    return "end"


# =============================================================================
# 2. StateGraph Assembly
# =============================================================================

def build_low_tier_graph() -> Any:
    """Compiles the LangGraph StateGraph for the decoupled low effort tier."""
    workflow = StateGraph(AgentState)

    # Register Nodes
    workflow.add_node("low_entry", low_entry_node)
    workflow.add_node("low_planner", low_planner_node)
    workflow.add_node("low_tool_executor", low_tool_executor_node)
    workflow.add_node("low_synthesis", low_synthesis_node)

    # Define Control Flow
    workflow.set_entry_point("low_entry")
    workflow.add_edge("low_entry", "low_planner")

    workflow.add_conditional_edges(
        "low_planner",
        route_after_low_planner,
        {
            "end": END,
            "low_tool_executor": "low_tool_executor",
            "low_synthesis": "low_synthesis",
        },
    )

    workflow.add_edge("low_tool_executor", "low_synthesis")
    workflow.add_edge("low_synthesis", END)

    return workflow.compile()


# Cached compiled graph singleton to avoid recompilation overhead per request
_compiled_low_graph = None


def get_compiled_low_graph() -> Any:
    """Returns cached compiled graph instance."""
    global _compiled_low_graph
    if _compiled_low_graph is None:
        _compiled_low_graph = build_low_tier_graph()
    return _compiled_low_graph


# =============================================================================
# 3. Top-Level Async Runner
# =============================================================================

async def run_low_tier_pipeline(
    query: str,
    active_book_id: Optional[str] = None,
    tagged_books: Optional[List[str]] = None,
    tagged_categories: Optional[List[str]] = None,
    images: Optional[List[str]] = None,
    execution_id: Optional[str] = None,
    history: Optional[List[Dict[str, Any]]] = None,
) -> AgentState:
    """
    Executes the compiled low-tier LangGraph pipeline asynchronously.
    Initializes standard AgentState with conversational history and returns the final state.
    """
    exec_id = execution_id or f"exec_{uuid4().hex[:8]}"

    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

    parsed_messages = []
    if history:
        for turn in history:
            role = turn.get("role", "user")
            content = turn.get("content", "")
            if role == "assistant":
                parsed_messages.append(AIMessage(content=content))
            elif role == "system":
                parsed_messages.append(SystemMessage(content=content))
            else:
                parsed_messages.append(HumanMessage(content=content))

    initial_state: AgentState = {
        "execution_id": exec_id,
        "effort_tier": EffortTier.LOW,
        "effort_config": EffortPolicy.resolve(EffortTier.LOW),
        "query": query,
        "messages": parsed_messages,
        "active_book_id": active_book_id,
        "tagged_books": tagged_books,
        "tagged_categories": tagged_categories,
        "images": images,
        "plan": None,
        "current_step": 0,
        "total_tool_calls": 0,
        "total_llm_calls": 0,
        "tool_history": [],
        "violations": [],
        "reasoning_trace": [],
        "retrieved_chunks": [],
        "sufficiency": None,
        "citations": [],
        "direct_response": None,
        "final_response": None,
        "next_node": None,
        "is_complete": False,
        "error": None,
        "total_latency_ms": 0.0,
        "started_at": time.time(),
    }

    graph = get_compiled_low_graph()
    final_state: AgentState = await graph.ainvoke(initial_state)
    return final_state
