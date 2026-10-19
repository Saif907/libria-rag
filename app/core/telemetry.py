
# =============================================================================
# Telemetry
# =============================================================================
# Lightweight request tracing, token accounting, cost estimation, and
# structured JSON logging for agent / RAG executions.
# =============================================================================

import hashlib
import json
import logging
import time
from contextlib import contextmanager
from enum import StrEnum
from typing import Any, Generator

from pydantic import BaseModel, Field

from app.core.model_pricing import MODEL_PRICING_PER_1M


logger = logging.getLogger("telemetry")


# =============================================================================
# Utility Functions
# =============================================================================

def hash_text(text: str | None) -> str | None:
    """
    Compute a truncated SHA-256 hash for correlation purposes.

    Raw text is never logged. The first 16 hexadecimal characters of the
    SHA-256 digest are returned to provide a stable correlation identifier.
    """

    if not text:
        return None

    normalized_text = text.strip()

    if not normalized_text:
        return None

    return hashlib.sha256(
        normalized_text.encode("utf-8")
    ).hexdigest()[:16]


def calculate_cost_usd(
    model: str | None,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    """
    Estimate model usage cost in USD.

    Pricing is defined as USD per 1 million input/output tokens.

    A default fallback rate is used when the model is not present in the
    pricing table.
    """

    if not model:
        return 0.0

    if prompt_tokens == 0 and completion_tokens == 0:
        return 0.0

    model_key = model.lower().strip()

    rates = MODEL_PRICING_PER_1M.get(
        model_key,
        MODEL_PRICING_PER_1M["default"],
    )

    input_cost = (
        prompt_tokens / 1_000_000.0
    ) * rates["input"]

    output_cost = (
        completion_tokens / 1_000_000.0
    ) * rates["output"]

    return round(input_cost + output_cost, 6)


# =============================================================================
# Cache Status
# =============================================================================

class CacheStatus(StrEnum):
    """Cache outcome for the current request."""

    HIT = "HIT"
    MISS = "MISS"
    BYPASS = "BYPASS"


# =============================================================================
# Request Trace
# =============================================================================

class RequestTrace(BaseModel):
    """
    Telemetry payload for a single agent / retrieval execution turn.
    """

    # -------------------------------------------------------------------------
    # Request Identity
    # -------------------------------------------------------------------------

    trace_id: str

    book_id: str | None = None
    book_version: str | None = None

    query_hash: str | None = None
    user_hash: str | None = None


    # -------------------------------------------------------------------------
    # Performance
    # -------------------------------------------------------------------------

    latency_ms: float = 0.0


    # -------------------------------------------------------------------------
    # Tool Usage
    # -------------------------------------------------------------------------

    tool_count: int = 0
    tools_used: list[str] = Field(default_factory=list)


    # -------------------------------------------------------------------------
    # Token Usage & Cost Accounting
    # -------------------------------------------------------------------------

    retrieved_token_count: int = 0

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    estimated_cost_usd: float = 0.0
    real_cost: float | None = None


    # -------------------------------------------------------------------------
    # Model Information
    # -------------------------------------------------------------------------

    model: str | None = None
    provider: str | None = None


    # -------------------------------------------------------------------------
    # Request Status
    # -------------------------------------------------------------------------

    cache_status: CacheStatus = CacheStatus.BYPASS

    success: bool = True
    error_class: str | None = None


    # -------------------------------------------------------------------------
    # Logging
    # -------------------------------------------------------------------------

    def emit(self) -> None:
        """
        Emit the trace as structured JSON through the telemetry logger.
        """

        json_payload = self.model_dump_json()

        if self.success:
            logger.info(json_payload)
        else:
            logger.error(json_payload)


# =============================================================================
# Request Tracing Context Manager
# =============================================================================

@contextmanager
def trace_request(
    trace_id: str,
    book_id: str | None = None,
    book_version: str | None = None,
    raw_query: str | None = None,
    user_id: str | None = None,
) -> Generator[RequestTrace, None, None]:
    """
    Trace and measure a single agent / RAG request.

    The context manager automatically:

    - hashes sensitive query/user identifiers,
    - measures request latency,
    - calculates total token usage,
    - estimates model cost,
    - records tool usage,
    - captures exception class names,
    - emits a structured JSON telemetry event.
    """

    trace = RequestTrace(
        trace_id=trace_id,
        book_id=book_id,
        book_version=book_version,
        query_hash=hash_text(raw_query),
        user_hash=hash_text(user_id),
    )

    start_time = time.perf_counter()

    try:
        yield trace

    except Exception as exc:
        trace.success = False
        trace.error_class = exc.__class__.__name__
        raise

    finally:
        # ---------------------------------------------------------------------
        # Performance Metrics
        # ---------------------------------------------------------------------

        trace.latency_ms = round(
            (time.perf_counter() - start_time) * 1000.0,
            2,
        )


        # ---------------------------------------------------------------------
        # Token Accounting
        # ---------------------------------------------------------------------

        trace.total_tokens = (
            trace.prompt_tokens
            + trace.completion_tokens
        )


        # ---------------------------------------------------------------------
        # Tool Accounting
        # ---------------------------------------------------------------------

        trace.tool_count = len(trace.tools_used)


        # ---------------------------------------------------------------------
        # Cost Estimation
        # ---------------------------------------------------------------------

        if (
            trace.estimated_cost_usd == 0.0
            and trace.total_tokens > 0
        ):
            trace.estimated_cost_usd = calculate_cost_usd(
                model=trace.model,
                prompt_tokens=trace.prompt_tokens,
                completion_tokens=trace.completion_tokens,
            )


        # ---------------------------------------------------------------------
        # Emit Telemetry
        # ---------------------------------------------------------------------

        trace.emit()
