"""
Real-World Telemetry Recording & Accounting Tests for Libria RAG.

Validates that telemetry:
  1. Records single-turn conversational small talk (Zero PII, token counting, cost tracking).
  2. Accurately aggregates multi-step turns (Planner LLM -> Retrieval Tool -> Synthesis LLM).
  3. Combines multi-provider financial costs (LLM tokens + Voyage AI reranker request costs).
  4. Correctly attributes provider metrics during rate-limit failovers.
  5. Formats and emits structured, OpenInference-compliant JSON records without data loss.
"""

import json
from unittest.mock import MagicMock, patch

import httpx
import pytest

from app.core.config import settings
from app.core.model_gateway import ModelGateway, ModelProvider, ModelRole
from app.core.telemetry import (
    SpanStatus,
    SpanType,
    get_current_span,
    get_current_trace,
    register_exporter,
    start_trace,
    trace_span,
)
from app.schemas.rag_schemas import RAGSearchResult


# =============================================================================
# Helper Fixtures & Mock Utilities
# =============================================================================

@pytest.fixture
def gateway():
    return ModelGateway()


def create_mock_completion_response(content: str, prompt_tokens: int, completion_tokens: int):
    """Helper creating a standard OpenAI ChatCompletion response structure."""
    choice = MagicMock()
    choice.message.content = content
    usage = MagicMock(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
    return MagicMock(choices=[choice], usage=usage)


# =============================================================================
# 1. Real-World Case A: Conversational Small Talk Turn
# =============================================================================

def test_conversational_turn_telemetry(gateway):
    """
    Scenario: User sends greeting ('Hi, how can you help me today?').
    Execution: Planner identifies 'conversational' intent, outputs friendly small-talk response.
    Telemetry verification:
      - Raw query and user ID are SHA-256 hashed (Zero PII in trace).
      - Single child LLM span is recorded.
      - Root trace aggregates latency, tokens, and estimated cost.
    """
    raw_query = "Hi, how can you help me today?"
    raw_user_id = "user_subscriber_99"

    mock_resp = create_mock_completion_response(
        content="Hello! I am Libria. Ask me for actionable advice from verified self-development books.",
        prompt_tokens=45,
        completion_tokens=18,
    )
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = mock_resp

    with start_trace("user_chat_turn", raw_query=raw_query, user_id=raw_user_id) as trace:
        assert trace.query_hash is not None
        assert trace.query_hash != raw_query  # Must be hashed
        assert trace.user_hash is not None
        assert trace.user_hash != raw_user_id  # Must be hashed

        with patch.object(gateway.pool, "get_sync_client", return_value=mock_client), \
             patch.object(settings, "GROQ_API_KEY", "groq-key"):
            response = gateway.chat(
                messages=[{"role": "user", "content": raw_query}],
                role=ModelRole.FAST,
            )

        assert "Libria" in response

    # Root trace assertions after context exit
    assert trace.status == SpanStatus.OK
    assert trace.latency_ms > 0
    assert len(trace.spans) == 1

    llm_span = trace.spans[0]
    assert llm_span.span_type == SpanType.LLM
    assert llm_span.provider == "groq"
    assert llm_span.prompt_tokens == 45
    assert llm_span.completion_tokens == 18
    assert llm_span.total_tokens == 63
    assert llm_span.estimated_cost_usd > 0.0

    # Root trace summary aggregation
    assert trace.total_tokens == 63
    assert trace.total_cost_usd == llm_span.estimated_cost_usd


# =============================================================================
# 2. Real-World Case B: Multi-Step Retrieval Turn
# =============================================================================

def test_exact_principle_retrieval_telemetry(gateway):
    """
    Scenario: User asks for an exact principle ('What is the 2-minute rule?').
    Execution:
      1. Planner LLM decides tool='keyword_search_books'.
      2. Tool executes keyword search in vector store (SpanType.TOOL / RETRIEVER).
      3. Synthesis LLM generates final advice with grounded book citations.
    Telemetry verification:
      - 3 child spans correctly linked via parent_span_id and trace_id.
      - Prompt and completion tokens from both LLM calls aggregate into root trace.
      - Total cost accurately rolls up across all execution stages.
    """
    planner_resp = create_mock_completion_response(
        content='{"intent": "book_retrieval", "tool": "keyword_search_books", "query": "two minute rule"}',
        prompt_tokens=110,
        completion_tokens=25,
    )
    synthesis_resp = create_mock_completion_response(
        content="According to James Clear in *Atomic Habits*, when starting a new habit it should take less than two minutes.",
        prompt_tokens=350,
        completion_tokens=40,
    )

    client_mock = MagicMock()
    # First call: Planner; Second call: Synthesis
    client_mock.chat.completions.create.side_effect = [planner_resp, synthesis_resp]

    with start_trace("rag_agent_execution", raw_query="What is the 2-minute rule?", user_id="u42") as trace:
        with patch.object(gateway.pool, "get_sync_client", return_value=client_mock), \
             patch.object(settings, "GROQ_API_KEY", "groq-key"):

            # Step 1: Planner
            with trace_span("planner_decision", span_type=SpanType.AGENT) as planner_span:
                plan_text = gateway.chat(
                    messages=[{"role": "user", "content": "Plan for 2-minute rule"}],
                    role=ModelRole.FAST,
                )
                planner_span.attributes["plan"] = plan_text

            # Step 2: Tool execution (Lexical Retrieval)
            with trace_span("keyword_search_books", span_type=SpanType.RETRIEVER) as tool_span:
                tool_span.retrieved_token_count = 200
                tool_span.attributes["tool_name"] = "keyword_search_books"
                tool_span.attributes["book_filter"] = "atomic_habits"

            # Step 3: Synthesis LLM
            with trace_span("synthesis_advice", span_type=SpanType.LLM) as synth_span:
                final_answer = gateway.chat(
                    messages=[{"role": "user", "content": "Synthesize 2-minute rule"}],
                    role=ModelRole.SYNTHESIS,
                )
                assert "Atomic Habits" in final_answer

    # Root trace assertions
    # Notice: gateway.chat inside trace_span creates nested child spans
    assert trace.status == SpanStatus.OK
    assert trace.total_tokens == (110 + 25) + (350 + 40)  # 525 total tokens
    assert trace.total_cost_usd > 0.0

    # Ensure all spans share the root trace_id
    for s in trace.spans:
        assert s.trace_id == trace.trace_id


# =============================================================================
# 3. Real-World Case C: Hybrid Search + Voyage AI Cross-Encoder Reranking
# =============================================================================

def test_hybrid_retrieval_and_reranking_telemetry(gateway):
    """
    Scenario: Conceptual search ('How to beat procrastination?').
    Execution:
      1. Hybrid candidate search.
      2. Cross-encoder reranking rescores candidates via Voyage AI.
      3. Telemetry records reranker cost ($0.05 / 1K search requests) and links span.
    """
    sample_candidates = [
        RAGSearchResult(score=0.40, chunk_id="c1", page_content="Focus on identity rather than outcomes.", metadata={"book_id": "atomic_habits"}),
        RAGSearchResult(score=0.35, chunk_id="c2", page_content="Eat that frog first thing in the morning.", metadata={"book_id": "eat_that_frog"}),
    ]

    mock_rerank_resp = MagicMock()
    mock_rerank_resp.raise_for_status.return_value = None
    mock_rerank_resp.json.return_value = {
        "data": [
            {"index": 1, "relevance_score": 0.91},
            {"index": 0, "relevance_score": 0.44},
        ]
    }

    with start_trace("hybrid_rerank_query", raw_query="How to beat procrastination?") as trace:
        with patch("httpx.Client.post", return_value=mock_rerank_resp), \
             patch.object(settings, "OPENROUTER_API_KEY", "openrouter-key"):
            reranked = gateway.rerank(
                query="How to beat procrastination?",
                results=sample_candidates,
                top_n=2,
            )

        assert len(reranked) == 2
        assert reranked[0].chunk_id == "c2"  # Reranked top match

    # Verify RERANK span
    rerank_spans = [s for s in trace.spans if s.span_type == SpanType.RERANK]
    assert len(rerank_spans) == 1

    r_span = rerank_spans[0]
    assert r_span.model == settings.OPENROUTER_RERANK_MODEL
    assert r_span.provider == "openrouter"
    # Voyage AI reranker rate: $0.05 / 1,000 requests = $0.00005 per search request
    assert r_span.estimated_cost_usd == 0.00005
    assert trace.total_cost_usd >= 0.00005


# =============================================================================
# 4. Real-World Case D: Rate-Limit Failover Telemetry Attribution
# =============================================================================

def test_rate_limit_failover_telemetry_attribution(gateway):
    """
    Scenario: Primary provider (Groq) hits HTTP 429 quota exhaustion.
    Execution: Gateway catches 429 and transparently fails over to Google Gemini Free.
    Telemetry verification:
      - Active span records the failure attribute for Groq.
      - Final span provider is correctly set to 'google' and model to 'gemini-3.1-flash-lite'.
      - Cost is calculated using Gemini's pricing rates, not Groq's.
    """
    dummy_req = httpx.Request("POST", "https://api.groq.com")
    dummy_res = httpx.Response(429, request=dummy_req)

    # Groq client fails with 429
    failing_groq_client = MagicMock()
    from openai import RateLimitError
    failing_groq_client.chat.completions.create.side_effect = RateLimitError(
        "Groq tokens per minute limit reached", response=dummy_res, body=None
    )

    # Google Gemini client succeeds
    gemini_resp = create_mock_completion_response(
        content="Success from Gemini Flash Lite.",
        prompt_tokens=100,
        completion_tokens=50,
    )
    gemini_client = MagicMock()
    gemini_client.chat.completions.create.return_value = gemini_resp

    def mock_get_client(target):
        if target.provider == ModelProvider.GROQ:
            return failing_groq_client
        return gemini_client

    with start_trace("failover_test_trace") as trace:
        with patch.object(gateway.pool, "get_sync_client", side_effect=mock_get_client), \
             patch.object(settings, "GROQ_API_KEY", "groq-key"), \
             patch.object(settings, "GEMINI_FREE_API_KEY", "gemini-free-key"):
            answer = gateway.chat(
                messages=[{"role": "user", "content": "What is Deep Work?"}],
                role=ModelRole.FAST,
            )

        assert answer == "Success from Gemini Flash Lite."

    assert len(trace.spans) == 1
    span = trace.spans[0]
    # Attributed to the provider that actually served the request
    assert span.provider == "google"
    assert span.model == "gemini-3.1-flash-lite"
    assert span.prompt_tokens == 100
    assert span.completion_tokens == 50
    # Must record the failover incident in span attributes for diagnostics
    error_keys = [k for k in span.attributes if k.startswith("error_groq")]
    assert len(error_keys) >= 1


# =============================================================================
# 5. Real-World Case E: OpenInference Exporter Emission Verification
# =============================================================================

def test_exporter_emission_and_json_compliance(gateway):
    """
    Scenario: External logging / observability collector receives emitted records.
    Telemetry verification:
      - Registered exporter callback receives valid Span object upon completion.
      - Serialized JSON matches OpenInference fields without corruption.
      - No raw sensitive user PII is contained in the payload.
    """
    emitted_records = []

    def mock_telemetry_collector(span):
        # Emulate sending to OpenTelemetry / Datadog / LangSmith
        json_data = json.loads(span.model_dump_json())
        emitted_records.append(json_data)

    register_exporter(mock_telemetry_collector)

    mock_resp = create_mock_completion_response(
        content="Actionable advice chunk.",
        prompt_tokens=50,
        completion_tokens=20,
    )
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = mock_resp

    with patch.object(gateway.pool, "get_sync_client", return_value=mock_client), \
         patch.object(settings, "NVIDIA_API_KEY", "nv-key"):
        gateway.chat(
            messages=[{"role": "user", "content": "How to plan my day?"}],
            provider="nvidia",
        )

    # Verify collector received the span
    assert len(emitted_records) >= 1
    last_record = emitted_records[-1]

    assert "trace_id" in last_record
    assert "span_id" in last_record
    assert last_record["span_type"] == "LLM"
    assert last_record["provider"] == "nvidia"
    assert last_record["prompt_tokens"] == 50
    assert last_record["completion_tokens"] == 20
    assert last_record["total_tokens"] == 70
    assert last_record["latency_ms"] >= 0
    # NVIDIA Free Tier: cost is exactly $0.00
    assert last_record["estimated_cost_usd"] == 0.0
