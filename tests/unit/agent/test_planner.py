"""
Unit tests for the Libria RequestPlanner agent.

Verifies:
  1. Conversational intent detection (early exit).
  2. Tool selection (lexical BM25 vs hybrid search).
  3. Prompt version and hash recording in telemetry.
  4. Book scoping (active book and tagged books).
  5. Asynchronous aplan execution.
  6. Resilient fallback plan on gateway failure.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.agent.planner import RequestPlan, RequestPlanner
from app.agent.prompts.low_tier_planner_prompt import (
    PLANNER_PROMPT_HASH,
    PLANNER_PROMPT_NAME,
    PLANNER_PROMPT_VERSION,
)
from app.core.telemetry.schemas import SpanType
from app.core.telemetry.tracer import start_trace


# =============================================================================
# 1. Intent Detection & Conversational Routing
# =============================================================================

def test_planner_conversational_turn():
    """Verifies that small-talk queries produce a conversational plan with prompt versioning."""
    mock_gateway = MagicMock()
    mock_plan = RequestPlan(
        intent="conversational",
        direct_response="Hello! I am Libria. How can I help you today?",
        thought="User is greeting.",
        prompt_version=PLANNER_PROMPT_VERSION,
    )
    mock_gateway.chat_structured.return_value = mock_plan

    planner = RequestPlanner(model_gateway=mock_gateway)

    with start_trace("planner_test_trace") as root_trace:
        plan = planner.plan(query="Hello there!")

    assert plan.intent == "conversational"
    assert plan.direct_response is not None
    assert "Libria" in plan.direct_response
    assert plan.prompt_version == "1.0.0"

    # Verify telemetry span attributes
    assert len(root_trace.spans) == 1
    span = root_trace.spans[0]
    assert span.span_type == SpanType.AGENT
    assert span.attributes["prompt_name"] == PLANNER_PROMPT_NAME
    assert span.attributes["prompt_version"] == PLANNER_PROMPT_VERSION
    assert span.attributes["prompt_hash"] == PLANNER_PROMPT_HASH
    assert span.attributes["chosen_intent"] == "conversational"


# =============================================================================
# 2. Tool Selection (BM25 vs Hybrid)
# =============================================================================

def test_planner_selects_keyword_search_for_exact_rule():
    """Verifies that queries about named laws or rules select keyword_search_books."""
    mock_gateway = MagicMock()
    mock_plan = RequestPlan(
        intent="book_retrieval",
        tool="keyword_search_books",
        query="two minute rule",
        book_filter="atomic_habits",
        thought="Exact named principle from Atomic Habits.",
        prompt_version=PLANNER_PROMPT_VERSION,
    )
    mock_gateway.chat_structured.return_value = mock_plan

    planner = RequestPlanner(model_gateway=mock_gateway)
    plan = planner.plan(query="What is the two-minute rule?", active_book_id="atomic_habits")

    assert plan.intent == "book_retrieval"
    assert plan.tool == "keyword_search_books"
    assert plan.query == "two minute rule"
    assert plan.book_filter == "atomic_habits"
    assert plan.prompt_version == "1.0.0"


def test_planner_selects_hybrid_search_for_subjective_problem():
    """Verifies that conceptual life struggle queries select search_books."""
    mock_gateway = MagicMock()
    mock_plan = RequestPlan(
        intent="book_retrieval",
        tool="search_books",
        query="impostor syndrome in career",
        book_filter=None,
        thought="Emotional and conceptual struggle requires semantic hybrid search.",
        prompt_version=PLANNER_PROMPT_VERSION,
    )
    mock_gateway.chat_structured.return_value = mock_plan

    planner = RequestPlanner(model_gateway=mock_gateway)
    plan = planner.plan(query="I always feel like a fraud at work")

    assert plan.intent == "book_retrieval"
    assert plan.tool == "search_books"
    assert plan.book_filter is None


# =============================================================================
# 3. Asynchronous Planning
# =============================================================================

def test_planner_async_aplan():
    """Verifies non-blocking async aplan execution."""
    async def run_test():
        mock_gateway = MagicMock()
        mock_plan = RequestPlan(
            intent="book_retrieval",
            tool="search_books",
            query="deep focus techniques",
            book_filter=["deep_work"],
            thought="User wants focus strategies.",
            prompt_version=PLANNER_PROMPT_VERSION,
        )
        mock_gateway.achat_structured = AsyncMock(return_value=mock_plan)

        planner = RequestPlanner(model_gateway=mock_gateway)

        with start_trace("async_planner_trace") as trace:
            plan = await planner.aplan(
                query="How to do deep work?",
                tagged_books=["deep_work"],
            )

        assert plan.intent == "book_retrieval"
        assert plan.book_filter == ["deep_work"]
        assert len(trace.spans) == 1
        assert trace.spans[0].attributes["prompt_version"] == "1.0.0"

    asyncio.run(run_test())


# =============================================================================
# 4. Resilient Fallback on Gateway Error
# =============================================================================

def test_planner_resilient_fallback_on_error():
    """Verifies that when the LLM gateway raises an exception, a safe fallback plan is returned."""
    mock_gateway = MagicMock()
    mock_gateway.chat_structured.side_effect = Exception("LLM Provider rate limit / timeout")

    planner = RequestPlanner(model_gateway=mock_gateway)

    with start_trace("error_fallback_trace") as trace:
        plan = planner.plan(
            query="How to stop procrastination?",
            active_book_id="eat_that_frog",
        )

    # Must not crash, should return safe fallback plan
    assert plan.intent == "book_retrieval"
    assert plan.tool == "search_books"
    assert plan.query == "How to stop procrastination?"
    assert plan.book_filter == ["eat_that_frog"]
    assert "fallback" in plan.thought.lower()
    assert plan.prompt_version == "1.0.0"

    # Span must capture error without crashing trace
    assert len(trace.spans) == 1
    assert "planner_error" in trace.spans[0].attributes
