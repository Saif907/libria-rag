"""
LangGraph Nodes for the Decoupled Low Effort Tier.

Pipeline sequence:
  low_entry_node -> low_planner_node -> [route] -> low_tool_executor_node -> low_synthesis_node -> end
                                      └── (conversational) ──────────────────────────────────────> end
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional
from uuid import uuid4

from app.agent.low_tier.planner import low_planner
from app.agent.low_tier.synthesizer import low_synthesizer
from app.agent.policy import EffortPolicy
from app.agent.schemas import (
    AgentState,
    EffortTier,
    PlannerIntent,
    RequestPlan,
    ToolAccessPolicy,
    ToolCallRequest,
    ToolCallResult,
)
from app.agent.tool_registry import AgentToolRegistry, tool_registry

logger = logging.getLogger(__name__)


# =============================================================================
# 1. Entry Node
# =============================================================================

def low_entry_node(state: AgentState) -> Dict[str, Any]:
    """
    Initializes and validates state for the Low Effort Tier pipeline.
    Sets effort config, ensures execution_id exists, and prepares telemetry timestamps.
    """
    execution_id = state.get("execution_id") or f"exec_{uuid4().hex[:8]}"
    config = EffortPolicy.resolve(EffortTier.LOW)
    started_at = state.get("started_at") or time.time()

    return {
        "execution_id": execution_id,
        "effort_tier": EffortTier.LOW,
        "effort_config": config,
        "current_step": 0,
        "total_tool_calls": 0,
        "total_llm_calls": 0,
        "tool_history": list(state.get("tool_history") or []),
        "retrieved_chunks": list(state.get("retrieved_chunks") or []),
        "citations": list(state.get("citations") or []),
        "is_complete": False,
        "next_node": "low_planner",
        "started_at": started_at,
    }


# =============================================================================
# 2. Planner Node
# =============================================================================

def _extract_history_turns(state: AgentState) -> List[Dict[str, str]]:
    """Helper to extract clean {role, content} dicts from state messages."""
    history_turns: List[Dict[str, str]] = []
    messages = state.get("messages") or []
    for msg in messages:
        if isinstance(msg, dict):
            history_turns.append({
                "role": msg.get("role", "user"),
                "content": str(msg.get("content", "")),
            })
        else:
            role = "assistant" if getattr(msg, "type", None) == "ai" or type(msg).__name__ == "AIMessage" else "user"
            content = getattr(msg, "content", "")
            history_turns.append({"role": role, "content": str(content)})
    return history_turns


async def low_planner_node(state: AgentState) -> Dict[str, Any]:
    """
    Asynchronous planning node.
    Routes conversational inquiries directly to completion or prepares a single tool dispatch.
    """
    query = state.get("query", "")
    active_book_id = state.get("active_book_id")
    tagged_books = state.get("tagged_books")
    tagged_categories = state.get("tagged_categories")
    effort_config = state.get("effort_config") or EffortPolicy.resolve(EffortTier.LOW)
    history_turns = _extract_history_turns(state)

    plan: RequestPlan = await low_planner.aplan(
        query=query,
        active_book_id=active_book_id,
        tagged_books=tagged_books,
        tagged_categories=tagged_categories,
        history=history_turns,
    )

    updates: Dict[str, Any] = {
        "plan": plan,
        "total_llm_calls": state.get("total_llm_calls", 0) + 1,
    }

    # Fast-Path: Conversational query bypasses retrieval and synthesis
    if plan.intent == PlannerIntent.CONVERSATIONAL:
        updates["direct_response"] = plan.direct_response
        updates["final_response"] = plan.direct_response
        updates["is_complete"] = True
        updates["next_node"] = "end"
        return updates

    # Validate planned tool calls against policy
    approved_calls, violations = ToolAccessPolicy.validate_tool_calls(
        requests=plan.tool_calls,
        config=effort_config,
        current_step=state.get("current_step", 0),
        total_calls_so_far=state.get("total_tool_calls", 0),
    )

    if violations:
        logger.warning("Low tier planner emitted policy violations: %s", violations)
        updates["violations"] = list(state.get("violations") or []) + violations

    plan.tool_calls = approved_calls

    if approved_calls:
        updates["next_node"] = "low_tool_executor"
        updates["is_complete"] = False
    else:
        # If no calls approved, route directly to synthesis
        updates["next_node"] = "low_synthesis"
        updates["is_complete"] = False

    return updates


def low_planner_node_sync(state: AgentState) -> Dict[str, Any]:
    """Synchronous planning node (for evaluation scripts and sync tests)."""
    query = state.get("query", "")
    active_book_id = state.get("active_book_id")
    tagged_books = state.get("tagged_books")
    tagged_categories = state.get("tagged_categories")
    effort_config = state.get("effort_config") or EffortPolicy.resolve(EffortTier.LOW)
    history_turns = _extract_history_turns(state)

    plan: RequestPlan = low_planner.plan(
        query=query,
        active_book_id=active_book_id,
        tagged_books=tagged_books,
        tagged_categories=tagged_categories,
        history=history_turns,
    )

    updates: Dict[str, Any] = {
        "plan": plan,
        "total_llm_calls": state.get("total_llm_calls", 0) + 1,
    }

    if plan.intent == PlannerIntent.CONVERSATIONAL:
        updates["direct_response"] = plan.direct_response
        updates["final_response"] = plan.direct_response
        updates["is_complete"] = True
        updates["next_node"] = "end"
        return updates

    approved_calls, violations = ToolAccessPolicy.validate_tool_calls(
        requests=plan.tool_calls,
        config=effort_config,
        current_step=state.get("current_step", 0),
        total_calls_so_far=state.get("total_tool_calls", 0),
    )

    if violations:
        updates["violations"] = list(state.get("violations") or []) + violations

    plan.tool_calls = approved_calls

    if approved_calls:
        updates["next_node"] = "low_tool_executor"
        updates["is_complete"] = False
    else:
        updates["next_node"] = "low_synthesis"
        updates["is_complete"] = False

    return updates


# =============================================================================
# 3. Tool Executor Node
# =============================================================================

def _extract_chunk_dicts(raw_results: Any, call_id: str) -> List[Dict[str, Any]]:
    """Helper to convert diverse tool search results into standardized chunk dictionaries."""
    chunks: List[Dict[str, Any]] = []
    if not isinstance(raw_results, list):
        return chunks

    for idx, item in enumerate(raw_results, start=1):
        metadata = getattr(item, "metadata", {}) or {}
        chunk_id = getattr(item, "chunk_id", None) or metadata.get("chunk_id") or f"chunk_{idx}"
        book_title = metadata.get("title") or metadata.get("book_title") or getattr(item, "title", "Unknown Book")
        author = metadata.get("author", "") or getattr(item, "author", "")
        section = metadata.get("section_path") or metadata.get("section", "") or getattr(item, "section", "")
        content = getattr(item, "page_content", None) or getattr(item, "content", "") or str(item)
        score = float(getattr(item, "score", 0.0))

        chunks.append({
            "chunk_id": str(chunk_id),
            "book_title": str(book_title),
            "author": str(author),
            "section": str(section),
            "content": str(content),
            "score": score,
            "source_call_id": call_id,
        })
    return chunks


async def low_tool_executor_node(
    state: AgentState,
    registry: Optional[AgentToolRegistry] = None,
) -> Dict[str, Any]:
    """
    Asynchronously executes the single approved tool call and accumulates retrieved chunks.
    Stamps each chunk with source_call_id for atomic citation traceability.
    """
    reg = registry or tool_registry
    plan = state.get("plan")
    if not plan or not plan.tool_calls:
        return {"next_node": "low_synthesis", "is_complete": False}

    call: ToolCallRequest = plan.tool_calls[0]
    tool = reg.get_tool(call.tool_name)

    accumulated_chunks: List[Dict[str, Any]] = list(state.get("retrieved_chunks") or [])
    tool_history: List[ToolCallResult] = list(state.get("tool_history") or [])

    try:
        # Prefer direct underlying search method to retain rich RAGSearchResult objects
        if hasattr(tool, "vector_store") and hasattr(tool.vector_store, "asearch_keyword"):
            raw_results = await tool.vector_store.asearch_keyword(**call.tool_input)
            output_text = tool._format_results(raw_results) if hasattr(tool, "_format_results") else str(raw_results)
        elif hasattr(tool, "retriever") and hasattr(tool.retriever, "aretrieve"):
            raw_results = await tool.retriever.aretrieve(**call.tool_input)
            output_text = tool.retriever.format_context(raw_results) if hasattr(tool.retriever, "format_context") else str(raw_results)
        elif hasattr(tool, "_arun"):
            output_text = await tool._arun(**call.tool_input)
            raw_results = output_text
        else:
            output_text = tool._run(**call.tool_input)
            raw_results = output_text

        new_chunks = _extract_chunk_dicts(raw_results, call.call_id)
        accumulated_chunks.extend(new_chunks)

        top_score = max((c.get("score", 0.0) for c in new_chunks), default=0.0)
        tool_history.append(
            ToolCallResult(
                call_id=call.call_id,
                tool_name=call.tool_name,
                tool_input=getattr(call, "tool_input", {}),
                output=output_text,
                step_index=state.get("current_step", 0),
                purpose=getattr(call, "purpose", ""),
                chunk_count=len(new_chunks),
                top_score=top_score,
                success=True,
            )
        )

    except Exception as exc:
        logger.error("Tool execution failed for '%s': %s", call.tool_name, exc)
        tool_history.append(
            ToolCallResult(
                call_id=call.call_id,
                tool_name=call.tool_name,
                tool_input=getattr(call, "tool_input", {}),
                output="",
                step_index=state.get("current_step", 0),
                purpose=getattr(call, "purpose", ""),
                error=str(exc),
                success=False,
            )
        )

    return {
        "retrieved_chunks": accumulated_chunks,
        "tool_history": tool_history,
        "total_tool_calls": state.get("total_tool_calls", 0) + 1,
        "current_step": state.get("current_step", 0) + 1,
        "next_node": "low_synthesis",
        "is_complete": False,
    }


def low_tool_executor_node_sync(
    state: AgentState,
    registry: Optional[AgentToolRegistry] = None,
) -> Dict[str, Any]:
    """Synchronous tool executor node."""
    reg = registry or tool_registry
    plan = state.get("plan")
    if not plan or not plan.tool_calls:
        return {"next_node": "low_synthesis", "is_complete": False}

    call: ToolCallRequest = plan.tool_calls[0]
    tool = reg.get_tool(call.tool_name)

    accumulated_chunks: List[Dict[str, Any]] = list(state.get("retrieved_chunks") or [])
    tool_history: List[ToolCallResult] = list(state.get("tool_history") or [])

    try:
        if hasattr(tool, "vector_store") and hasattr(tool.vector_store, "search_keyword"):
            raw_results = tool.vector_store.search_keyword(**call.tool_input)
            output_text = tool._format_results(raw_results) if hasattr(tool, "_format_results") else str(raw_results)
        elif hasattr(tool, "retriever") and hasattr(tool.retriever, "retrieve"):
            raw_results = tool.retriever.retrieve(**call.tool_input)
            output_text = tool.retriever.format_context(raw_results) if hasattr(tool.retriever, "format_context") else str(raw_results)
        else:
            output_text = tool._run(**call.tool_input)
            raw_results = output_text

        new_chunks = _extract_chunk_dicts(raw_results, call.call_id)
        accumulated_chunks.extend(new_chunks)

        top_score = max((c.get("score", 0.0) for c in new_chunks), default=0.0)
        tool_history.append(
            ToolCallResult(
                call_id=call.call_id,
                tool_name=call.tool_name,
                tool_input=getattr(call, "tool_input", {}),
                output=output_text,
                step_index=state.get("current_step", 0),
                purpose=getattr(call, "purpose", ""),
                chunk_count=len(new_chunks),
                top_score=top_score,
                success=True,
            )
        )

    except Exception as exc:
        logger.error("Sync tool execution failed for '%s': %s", call.tool_name, exc)
        tool_history.append(
            ToolCallResult(
                call_id=call.call_id,
                tool_name=call.tool_name,
                tool_input=getattr(call, "tool_input", {}),
                output="",
                step_index=state.get("current_step", 0),
                purpose=getattr(call, "purpose", ""),
                error=str(exc),
                success=False,
            )
        )

    return {
        "retrieved_chunks": accumulated_chunks,
        "tool_history": tool_history,
        "total_tool_calls": state.get("total_tool_calls", 0) + 1,
        "current_step": state.get("current_step", 0) + 1,
        "next_node": "low_synthesis",
        "is_complete": False,
    }


# =============================================================================
# 4. Synthesis Node
# =============================================================================

async def low_synthesis_node(state: AgentState) -> Dict[str, Any]:
    """
    Asynchronously synthesizes the final grounded answer with atomic citations.
    Marks the pipeline execution as complete.
    """
    query = state.get("query", "")
    chunks = state.get("retrieved_chunks", [])
    execution_id = state.get("execution_id", "")
    history_turns = _extract_history_turns(state)

    output = await low_synthesizer.asynthesize(
        query=query,
        chunks=chunks,
        execution_id=execution_id,
        history=history_turns,
    )

    started_at = state.get("started_at")
    latency_ms = (time.time() - started_at) * 1000.0 if started_at else 0.0

    return {
        "final_response": output.answer,
        "citations": output.citations,
        "is_complete": True,
        "next_node": "end",
        "total_llm_calls": state.get("total_llm_calls", 0) + 1,
        "total_latency_ms": latency_ms,
    }


def low_synthesis_node_sync(state: AgentState) -> Dict[str, Any]:
    """Synchronous synthesis node."""
    query = state.get("query", "")
    chunks = state.get("retrieved_chunks", [])
    execution_id = state.get("execution_id", "")
    history_turns = _extract_history_turns(state)

    output = low_synthesizer.synthesize(
        query=query,
        chunks=chunks,
        execution_id=execution_id,
        history=history_turns,
    )

    started_at = state.get("started_at")
    latency_ms = (time.time() - started_at) * 1000.0 if started_at else 0.0

    return {
        "final_response": output.answer,
        "citations": output.citations,
        "is_complete": True,
        "next_node": "end",
        "total_llm_calls": state.get("total_llm_calls", 0) + 1,
        "total_latency_ms": latency_ms,
    }
