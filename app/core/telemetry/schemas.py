"""
Data schemas for structured telemetry, tracing spans, and operational accounting.
Aligned with OpenInference and OpenTelemetry tracing standards.
"""

from enum import Enum
from typing import Any
from pydantic import BaseModel, Field


class SpanType(str, Enum):
    """Category of trace span following OpenInference standards."""

    AGENT = "AGENT"          # LangGraph state machine / agent graph execution step
    LLM = "LLM"              # Model generation or prompt completion call
    RETRIEVER = "RETRIEVER"  # Vector search, Qdrant lookup, or GCS document read
    TOOL = "TOOL"            # Discrete agent tool execution (e.g. read_chapter)
    RERANK = "RERANK"        # Candidate reranking step
    CHAIN = "CHAIN"          # Pipeline or sequence chain execution


class SpanStatus(str, Enum):
    """Status of an executed span."""

    OK = "OK"
    ERROR = "ERROR"
    UNSET = "UNSET"


class CacheStatus(str, Enum):
    """Cache outcome for retrieval or synthesis operations."""

    HIT = "HIT"
    MISS = "MISS"
    BYPASS = "BYPASS"


class Span(BaseModel):
    """
    OpenTelemetry / LangSmith compliant execution span.
    Represents an individual operation or sub-step within a parent trace.
    """

    trace_id: str = Field(description="Global trace correlation ID for the entire request turn")
    span_id: str = Field(description="Unique ID for this specific sub-operation")
    parent_span_id: str | None = Field(default=None, description="Parent span ID if nested under another step")

    name: str = Field(description="Human-readable span operation name (e.g. 'hybrid_qdrant_search')")
    span_type: SpanType = Field(default=SpanType.TOOL, description="Category of the operation")
    status: SpanStatus = Field(default=SpanStatus.OK, description="Execution outcome status")

    # Timings
    start_time_ms: float = Field(default=0.0, description="Epoch start timestamp in milliseconds")
    end_time_ms: float | None = Field(default=None, description="Epoch end timestamp in milliseconds")
    latency_ms: float = Field(default=0.0, description="Span execution duration in milliseconds")

    # Domain Identifiers (Zero PII)
    book_id: str | None = None
    book_version: str | None = None
    query_hash: str | None = None
    user_hash: str | None = None

    # Token & Model Accounting
    model: str | None = None
    provider: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    retrieved_token_count: int = 0

    # Financial Cost Tracking
    estimated_cost_usd: float = 0.0
    real_cost_usd: float | None = None

    # Operations & Errors
    cache_status: CacheStatus = CacheStatus.BYPASS
    error_class: str | None = None
    attributes: dict[str, Any] = Field(default_factory=dict, description="Arbitrary safe span attributes")


class Trace(BaseModel):
    """
    Root trace container aggregating all child spans for a complete request turn.
    """

    trace_id: str = Field(description="Global trace correlation ID")
    name: str = Field(description="Root request turn name (e.g. 'agent_rag_query')")
    query_hash: str | None = None
    user_hash: str | None = None

    start_time_ms: float = 0.0
    end_time_ms: float | None = None
    latency_ms: float = 0.0

    total_tokens: int = 0
    total_cost_usd: float = 0.0
    status: SpanStatus = SpanStatus.OK

    spans: list[Span] = Field(default_factory=list, description="All child spans recorded during this trace")
