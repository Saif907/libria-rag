"""
Span and Trace Exporters for Structured Telemetry.
Emits OpenInference-compliant JSON records via standard logging.
Extensible to OpenTelemetry (OTel), LangSmith, or Arize Phoenix collectors.
"""

import logging
from typing import Callable
from app.core.telemetry.schemas import Span, SpanStatus, Trace

logger = logging.getLogger("telemetry")

# Registered external exporter handlers (e.g. OTel, LangSmith)
_CUSTOM_EXPORTERS: list[Callable[[Span], None]] = []


def register_exporter(handler: Callable[[Span], None]) -> None:
    """Registers a custom external exporter callback (e.g. LangSmith or OTel collector)."""
    if handler not in _CUSTOM_EXPORTERS:
        _CUSTOM_EXPORTERS.append(handler)


def export_span(span: Span) -> None:
    """
    Emits an individual execution span as a structured JSON log record.
    Also dispatches to any registered external exporters.
    """
    payload_json = span.model_dump_json()

    if span.status == SpanStatus.ERROR:
        logger.error(payload_json)
    else:
        logger.info(payload_json)

    # Dispatch to custom exporters if registered
    for exporter in _CUSTOM_EXPORTERS:
        try:
            exporter(span)
        except Exception as exc:
            logger.warning(f"Custom exporter failed for span {span.span_id}: {exc}")


def export_trace(trace: Trace) -> None:
    """Emits the root Trace summary as a machine-readable JSON log record."""
    payload_json = trace.model_dump_json()

    if trace.status == SpanStatus.ERROR:
        logger.error(payload_json)
    else:
        logger.info(payload_json)
