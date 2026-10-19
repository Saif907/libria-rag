"""
Unit tests for the OpenTelemetry/LangSmith compliant telemetry package.
Verifies trace hierarchies, parent-child span linking, cost calculations, and error capture.
"""

import pytest
from app.core.telemetry import (
    SpanStatus,
    SpanType,
    calculate_embedding_cost,
    calculate_llm_cost,
    calculate_rerank_cost,
    get_current_span,
    get_current_trace,
    register_exporter,
    start_trace,
    trace_span,
)


def test_start_trace_and_spans():
    """Verifies that starting a root trace creates a valid trace context and aggregates tokens."""
    with start_trace("test_user_query", raw_query="How to stay focused?", user_id="user_123") as trace:
        assert trace.trace_id.startswith("trace_")
        assert trace.user_hash is not None
        assert get_current_trace() == trace

        with trace_span("retrieval_step", span_type=SpanType.RETRIEVER, model="text-embedding-3-small") as span:
            span.prompt_tokens = 100
            span.total_tokens = 100
            span.retrieved_token_count = 500
            assert span.trace_id == trace.trace_id
            assert span.parent_span_id is None

    # After exit, root trace should aggregate child spans
    assert trace.latency_ms > 0
    assert len(trace.spans) == 1
    assert trace.total_tokens == 100
    assert trace.total_cost_usd > 0.0


def test_span_parent_child_linking():
    """Verifies that nested spans automatically link parent_span_id via contextvars."""
    with start_trace("nested_agent_turn") as trace:
        with trace_span("parent_agent_step", span_type=SpanType.AGENT) as parent_span:
            assert parent_span.parent_span_id is None
            assert get_current_span() == parent_span

            with trace_span("child_tool_call", span_type=SpanType.TOOL) as child_span:
                assert child_span.trace_id == trace.trace_id
                assert child_span.parent_span_id == parent_span.span_id
                assert get_current_span() == child_span

            # After child exits, stack reverts back to parent
            assert get_current_span() == parent_span

    assert len(trace.spans) == 2


def test_pricing_calculations():
    """Verifies LLM, embedding, and reranking financial cost engines."""
    # LLM Cost: Gemini 2.5 Flash ($0.075 / 1M prompt, $0.30 / 1M output)
    llm_cost = calculate_llm_cost("gemini-2.5-flash", prompt_tokens=1_000_000, completion_tokens=1_000_000)
    assert llm_cost == 0.375

    # Embedding Cost: OpenAI Small ($0.02 / 1M)
    emb_cost = calculate_embedding_cost("text-embedding-3-small", token_count=1_000_000)
    assert emb_cost == 0.02

    # Reranker Cost: Voyage Lite ($0.05 / 1K requests)
    rerank_cost = calculate_rerank_cost("voyageai/rerank-2.5-lite", search_requests=1_000)
    assert rerank_cost == 0.05


def test_span_error_capture():
    """Verifies that exceptions inside a span set status=ERROR and record the error class."""
    with pytest.raises(ValueError, match="Database connection failed"):
        with trace_span("failing_vector_search", span_type=SpanType.RETRIEVER) as span:
            raise ValueError("Database connection failed")

    assert span.status == SpanStatus.ERROR
    assert span.error_class == "ValueError"
    assert span.latency_ms > 0


def test_custom_exporter_registration():
    """Verifies that registered custom exporters receive emitted spans."""
    emitted_spans = []

    def mock_exporter(span):
        emitted_spans.append(span)

    register_exporter(mock_exporter)

    with trace_span("test_custom_exporter_step", span_type=SpanType.TOOL) as span:
        span.prompt_tokens = 50

    assert len(emitted_spans) >= 1
    assert any(s.span_id == span.span_id for s in emitted_spans)
