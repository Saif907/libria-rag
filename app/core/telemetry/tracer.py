"""
Thread-safe and Async-aware Span and Trace Context Manager.
Uses contextvars to automatically manage parent-child span hierarchies.
"""

import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Generator

from app.core.telemetry.exporters import export_span, export_trace
from app.core.telemetry.pricing import (
    calculate_embedding_cost,
    calculate_llm_cost,
    calculate_rerank_cost,
)
from app.core.telemetry.schemas import CacheStatus, Span, SpanStatus, SpanType, Trace

# ContextVar storage for async/thread task isolation
_active_trace: ContextVar[Trace | None] = ContextVar("_active_trace", default=None)
_active_span_stack: ContextVar[list[Span]] = ContextVar("_active_span_stack", default=[])


def get_current_trace() -> Trace | None:
    """Returns the currently active root Trace, if any."""
    return _active_trace.get()


def get_current_span() -> Span | None:
    """Returns the currently active parent Span on top of the stack, if any."""
    stack = _active_span_stack.get()
    return stack[-1] if stack else None


@contextmanager
def start_trace(
    name: str,
    raw_query: str | None = None,
    user_id: str | None = None,
) -> Generator[Trace, None, None]:
    """
    Context manager to initiate a root Trace turn for a complete request.
    Automatically aggregates child span tokens, costs, and latencies upon exit.
    """
    from app.core.telemetry.schemas import Span as TraceSpan  # avoid circular ref
    import hashlib

    def hash_text(text: str | None) -> str | None:
        if not text:
            return None
        return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:16]

    trace_id = f"trace_{uuid.uuid4().hex[:12]}"
    now_ms = time.time() * 1000.0

    trace = Trace(
        trace_id=trace_id,
        name=name,
        query_hash=hash_text(raw_query),
        user_hash=hash_text(user_id),
        start_time_ms=now_ms,
    )

    token_trace = _active_trace.set(trace)
    token_stack = _active_span_stack.set([])

    start_perf = time.perf_counter()
    try:
        yield trace
    except Exception as exc:
        trace.status = SpanStatus.ERROR
        raise
    finally:
        trace.end_time_ms = time.time() * 1000.0
        trace.latency_ms = round((time.perf_counter() - start_perf) * 1000.0, 2)

        # Aggregate total tokens and costs across all child spans
        trace.total_tokens = sum(s.total_tokens for s in trace.spans)
        trace.total_cost_usd = round(sum(s.estimated_cost_usd for s in trace.spans), 6)

        # Emit root trace summary
        export_trace(trace)

        # Reset context variables
        _active_trace.reset(token_trace)
        _active_span_stack.reset(token_stack)


@contextmanager
def trace_span(
    name: str,
    span_type: SpanType = SpanType.TOOL,
    model: str | None = None,
    provider: str | None = None,
    book_id: str | None = None,
    book_version: str | None = None,
    attributes: dict[str, Any] | None = None,
) -> Generator[Span, None, None]:
    """
    Context manager to wrap an individual execution sub-step.
    Automatically links to the active root trace and active parent span.
    """
    current_trace = get_current_trace()
    trace_id = current_trace.trace_id if current_trace else f"trace_{uuid.uuid4().hex[:12]}"
    parent_span = get_current_span()
    parent_span_id = parent_span.span_id if parent_span else None

    span_id = f"span_{uuid.uuid4().hex[:10]}"
    now_ms = time.time() * 1000.0

    span = Span(
        trace_id=trace_id,
        span_id=span_id,
        parent_span_id=parent_span_id,
        name=name,
        span_type=span_type,
        start_time_ms=now_ms,
        model=model,
        provider=provider,
        book_id=book_id,
        book_version=book_version,
        attributes=attributes or {},
    )

    # Push to active span stack
    current_stack = list(_active_span_stack.get())
    current_stack.append(span)
    stack_token = _active_span_stack.set(current_stack)

    start_perf = time.perf_counter()
    try:
        yield span
    except Exception as exc:
        span.status = SpanStatus.ERROR
        span.error_class = exc.__class__.__name__
        raise
    finally:
        span.end_time_ms = time.time() * 1000.0
        span.latency_ms = round((time.perf_counter() - start_perf) * 1000.0, 2)
        span.total_tokens = span.prompt_tokens + span.completion_tokens

        # Compute estimated cost based on span type if not explicitly overridden
        if span.estimated_cost_usd == 0.0:
            if span.span_type == SpanType.LLM:
                span.estimated_cost_usd = calculate_llm_cost(span.model, span.prompt_tokens, span.completion_tokens)
            elif span.span_type == SpanType.RETRIEVER:
                span.estimated_cost_usd = calculate_embedding_cost(span.model, span.retrieved_token_count or span.total_tokens)
            elif span.span_type == SpanType.RERANK:
                span.estimated_cost_usd = calculate_rerank_cost(span.model)

        # Pop from stack
        new_stack = list(_active_span_stack.get())
        if new_stack:
            new_stack.pop()
        _active_span_stack.reset(stack_token)

        # Attach span to root trace if active
        if current_trace:
            current_trace.spans.append(span)

        # Emit span log
        export_span(span)
