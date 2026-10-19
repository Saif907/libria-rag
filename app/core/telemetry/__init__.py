"""
Modular OpenTelemetry and LangSmith compliant telemetry package.
Provides thread/async safe span tracing, zero-PII security, and cost tracking.
"""

from app.core.telemetry.schemas import (
    CacheStatus,
    Span,
    SpanStatus,
    SpanType,
    Trace,
)
from app.core.telemetry.tracer import (
    get_current_span,
    get_current_trace,
    start_trace,
    trace_span,
)
from app.core.telemetry.pricing import (
    calculate_embedding_cost,
    calculate_llm_cost,
    calculate_rerank_cost,
)
from app.core.telemetry.exporters import (
    export_span,
    export_trace,
    register_exporter,
)

__all__ = [
    # Schemas & Enums
    "Span",
    "Trace",
    "SpanType",
    "SpanStatus",
    "CacheStatus",
    # Context Tracing API
    "start_trace",
    "trace_span",
    "get_current_trace",
    "get_current_span",
    # Financial Cost Calculators
    "calculate_llm_cost",
    "calculate_embedding_cost",
    "calculate_rerank_cost",
    # Exporters
    "export_span",
    "export_trace",
    "register_exporter",
]
