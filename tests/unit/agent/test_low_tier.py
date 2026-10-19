"""
Unit tests for the Decoupled Low Effort Tier.

Covers:
  - LowTierPlanner (conversational, tool dispatch, fallback)
  - LowTierSynthesizer (grounded synthesis, citation linking, regex fallback)
  - Low Tier Nodes (entry, planner, tool executor, synthesis)
  - Low Tier Pipeline (end-to-end runner)
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

from app.agent.low_tier.graph import route_after_low_planner, run_low_tier_pipeline
from app.agent.low_tier.nodes import (
    low_entry_node,
    low_planner_node,
    low_planner_node_sync,
    low_synthesis_node,
    low_synthesis_node_sync,
    low_tool_executor_node,
    low_tool_executor_node_sync,
)
from app.agent.low_tier.planner import LowTierPlanResponse, LowTierPlanner
from app.agent.low_tier.synthesizer import (
    LowTierCitationItem,
    LowTierSynthesisResponse,
    LowTierSynthesizer,
)
from app.agent.policy import EffortPolicy
from app.agent.schemas import AgentState, EffortTier, PlannerIntent
from app.agent.tool_registry import AgentToolRegistry


# ─────────────────────────────────────────────────────────────────────────────
# 1. Planner Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestLowTierPlanner:

    def test_planner_conversational(self):
        mock_gateway = MagicMock()
        mock_gateway.chat_structured.return_value = LowTierPlanResponse(
            intent="conversational",
            direct_response="Hello! How can I help with your books today?",
            tool="search_books",
            query="",
            thought="User sent a greeting.",
        )

        planner = LowTierPlanner(model_gateway=mock_gateway)
        plan = planner.plan(query="Hello there")

        assert plan.effort_tier == EffortTier.LOW
        assert plan.intent == PlannerIntent.CONVERSATIONAL
        assert plan.direct_response == "Hello! How can I help with your books today?"
        assert len(plan.tool_calls) == 0

    def test_planner_retrieval_async(self):
        async def _run():
            mock_gateway = MagicMock()
            mock_gateway.achat_structured = AsyncMock(
                return_value=LowTierPlanResponse(
                    intent="book_retrieval",
                    direct_response=None,
                    tool="keyword_search_books",
                    query="Two-Minute Rule",
                    book_filter="atomic_habits",
                    thought="Looking for exact rule in Atomic Habits.",
                )
            )

            planner = LowTierPlanner(model_gateway=mock_gateway)
            plan = await planner.aplan(query="What is the two minute rule in atomic habits?")

            assert plan.effort_tier == EffortTier.LOW
            assert plan.intent == PlannerIntent.BOOK_RETRIEVAL
            assert len(plan.tool_calls) == 1
            call = plan.tool_calls[0]
            assert call.tool_name == "keyword_search_books"
            assert call.tool_input["query"] == "Two-Minute Rule"
            assert call.tool_input["book_filter"] == "atomic_habits"
            assert len(call.call_id) == 12

        asyncio.run(_run())

    def test_planner_fallback_on_error(self):
        mock_gateway = MagicMock()
        mock_gateway.chat_structured.side_effect = RuntimeError("API Timeout")

        planner = LowTierPlanner(model_gateway=mock_gateway)
        plan = planner.plan(query="How to stop procrastinating?")

        assert plan.effort_tier == EffortTier.LOW
        assert plan.intent == PlannerIntent.BOOK_RETRIEVAL
        assert len(plan.tool_calls) == 1
        assert plan.tool_calls[0].tool_name == "search_books"
        assert "fallback" in plan.thought.lower()


# ─────────────────────────────────────────────────────────────────────────────
# 2. Synthesizer Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestLowTierSynthesizer:

    def test_synthesizer_citation_matching_by_id(self):
        mock_gateway = MagicMock()
        mock_gateway.chat_structured.return_value = LowTierSynthesisResponse(
            answer="The Two-Minute Rule states that when you start a new habit, it should take less than two minutes to do [Atomic Habits, Chapter 13].",
            citations=[
                LowTierCitationItem(
                    book_title="Atomic Habits",
                    section="Chapter 13",
                    quote="When you start a new habit, it should take less than two minutes.",
                    chunk_id="chunk_atomic_1",
                )
            ],
            confidence=0.95,
            books_referenced=["Atomic Habits"],
        )

        chunks = [
            {
                "chunk_id": "chunk_atomic_1",
                "book_title": "Atomic Habits",
                "author": "James Clear",
                "section": "Chapter 13: How to Stop Procrastinating",
                "content": "When you start a new habit, it should take less than two minutes to do.",
                "score": 0.92,
                "source_call_id": "call_abc123",
            }
        ]

        synthesizer = LowTierSynthesizer(model_gateway=mock_gateway)
        output = synthesizer.synthesize(query="Explain the 2 minute rule", chunks=chunks)

        assert output.effort_tier == EffortTier.LOW
        assert len(output.citations) == 1
        citation = output.citations[0]
        assert citation.chunk_id == "chunk_atomic_1"
        assert citation.source_call_id == "call_abc123"
        assert citation.author == "James Clear"
        assert citation.relevance_score == 0.92

    def test_synthesizer_regex_fallback_when_citations_empty(self):
        mock_gateway = MagicMock()
        mock_gateway.chat_structured.return_value = LowTierSynthesisResponse(
            answer="Focus on your highest priority first [Deep Work, Rule 1].",
            citations=[],
            confidence=0.88,
            books_referenced=[],
        )

        chunks = [
            {
                "chunk_id": "chunk_deep_work_1",
                "book_title": "Deep Work",
                "author": "Cal Newport",
                "section": "Rule 1",
                "content": "Work deeply on what matters most.",
                "score": 0.85,
                "source_call_id": "call_xyz789",
            }
        ]

        synthesizer = LowTierSynthesizer(model_gateway=mock_gateway)
        output = synthesizer.synthesize(query="How to do deep work?", chunks=chunks)

        assert len(output.citations) == 1
        assert output.citations[0].book_title == "Deep Work"
        assert output.citations[0].source_call_id == "call_xyz789"

    def test_synthesizer_error_graceful_handling(self):
        mock_gateway = MagicMock()
        mock_gateway.chat_structured.side_effect = RuntimeError("Rate limited")

        synthesizer = LowTierSynthesizer(model_gateway=mock_gateway)
        output = synthesizer.synthesize(query="How to sleep better?", chunks=[])

        assert output.effort_tier == EffortTier.LOW
        assert output.confidence == 0.0
        assert "error" in output.answer.lower()


# ─────────────────────────────────────────────────────────────────────────────
# 3. Nodes Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestLowTierNodes:

    def test_low_entry_node(self):
        state: AgentState = {
            "query": "What is deep work?",
            "messages": [],
            "execution_id": "test_exec_001",
            "effort_tier": EffortTier.LOW,
            "effort_config": None,  # type: ignore[typeddict-item]
            "active_book_id": None,
            "tagged_books": None,
            "plan": None,
            "current_step": 0,
            "total_tool_calls": 0,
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
            "total_llm_calls": 0,
            "started_at": None,
        }

        updates = low_entry_node(state)
        assert updates["effort_tier"] == EffortTier.LOW
        assert updates["effort_config"].tier == EffortTier.LOW
        assert updates["next_node"] == "low_planner"
        assert updates["execution_id"] == "test_exec_001"

    def test_low_planner_node_conversational(self):
        async def _run():
            state: AgentState = {
                "query": "hello",
                "effort_config": EffortPolicy.resolve(EffortTier.LOW),
            }  # type: ignore[typeddict-item]

            with patch("app.agent.low_tier.nodes.low_planner.aplan") as mock_aplan:
                mock_aplan.return_value = MagicMock(
                    intent=PlannerIntent.CONVERSATIONAL,
                    direct_response="Hi! How can I assist?",
                )
                updates = await low_planner_node(state)

            assert updates["is_complete"] is True
            assert updates["next_node"] == "end"
            assert updates["direct_response"] == "Hi! How can I assist?"

        asyncio.run(_run())

    def test_low_tool_executor_node(self):
        async def _run():
            mock_call = MagicMock(
                call_id="call_test_123",
                tool_name="keyword_search_books",
                tool_input={"query": "habits"},
                purpose="quick_retrieval",
            )
            mock_plan = MagicMock(tool_calls=[mock_call])

            state: AgentState = {
                "plan": mock_plan,
                "current_step": 0,
                "total_tool_calls": 0,
                "tool_history": [],
                "retrieved_chunks": [],
            }  # type: ignore[typeddict-item]

            mock_tool = MagicMock()
            mock_tool.vector_store = MagicMock()
            mock_result = MagicMock(
                page_content="Habit loop consists of cue, craving, response, reward.",
                score=0.95,
                metadata={
                    "chunk_id": "chunk_h1",
                    "title": "Atomic Habits",
                    "author": "James Clear",
                    "section_path": "Chapter 3",
                },
            )
            mock_tool.vector_store.asearch_keyword = AsyncMock(return_value=[mock_result])
            mock_tool._format_results.return_value = "Formatted habits"

            registry = MagicMock(spec=AgentToolRegistry)
            registry.get_tool.return_value = mock_tool

            updates = await low_tool_executor_node(state, registry=registry)

            assert updates["next_node"] == "low_synthesis"
            assert updates["total_tool_calls"] == 1
            assert len(updates["retrieved_chunks"]) == 1
            assert updates["retrieved_chunks"][0]["source_call_id"] == "call_test_123"
            assert len(updates["tool_history"]) == 1
            assert updates["tool_history"][0].call_id == "call_test_123"

        asyncio.run(_run())


# ─────────────────────────────────────────────────────────────────────────────
# 4. Pipeline Runner Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestLowTierPipeline:

    def test_routing_condition(self):
        plan_conv = MagicMock(intent=PlannerIntent.CONVERSATIONAL, tool_calls=[])
        assert route_after_low_planner({"plan": plan_conv}) == "end"  # type: ignore[typeddict-item]

        plan_retrieval = MagicMock(intent=PlannerIntent.BOOK_RETRIEVAL, tool_calls=[MagicMock()])
        assert route_after_low_planner({"plan": plan_retrieval}) == "low_tool_executor"  # type: ignore[typeddict-item]

        plan_blocked = MagicMock(intent=PlannerIntent.BOOK_RETRIEVAL, tool_calls=[])
        assert route_after_low_planner({"plan": plan_blocked}) == "low_synthesis"  # type: ignore[typeddict-item]

    def test_run_low_tier_pipeline_conversational(self):
        async def _run():
            with patch("app.agent.low_tier.nodes.low_planner.aplan") as mock_aplan:
                mock_aplan.return_value = MagicMock(
                    intent=PlannerIntent.CONVERSATIONAL,
                    direct_response="Hello! I am Libria.",
                    tool_calls=[],
                )
                final_state = await run_low_tier_pipeline(query="Hi Libria")

            assert final_state["is_complete"] is True
            assert final_state["final_response"] == "Hello! I am Libria."
            assert final_state["total_tool_calls"] == 0

        asyncio.run(_run())
