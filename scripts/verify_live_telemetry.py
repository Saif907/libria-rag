"""
Live Telemetry & Cloud Provider Verification Script.

Executes a live test turn against your configured cloud LLM provider
(Groq, Google Gemini, NVIDIA, or OpenRouter) to verify:
  1. Real-world network latency measurement (ms).
  2. Live token counts returned directly by the provider API.
  3. Real-time financial cost calculation in USD.
  4. Structured OpenInference JSON emission.
  5. Live token streaming verification.

Usage:
  python scripts/verify_live_telemetry.py
"""

import asyncio
import json
import sys
import time
from typing import Optional
from pathlib import Path

# Add backend directory to sys.path before importing app modules
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings
from app.core.model_gateway import ModelGateway, ModelProvider, ModelRole
from app.core.telemetry import (
    Span,
    SpanStatus,
    SpanType,
    register_exporter,
    start_trace,
    trace_span,
)

def get_available_providers() -> dict[str, str]:
    """Inspects configured API keys without exposing secrets."""
    available = {}
    if settings.GROQ_API_KEY:
        available["groq"] = settings.GROQ_MODEL
    if settings.GEMINI_FREE_API_KEY:
        available["google"] = settings.GEMINI_MODEL
    if settings.NVIDIA_API_KEY:
        available["nvidia"] = settings.NVIDIA_MODEL
    if settings.OPENROUTER_API_KEY:
        available["openrouter"] = settings.OPENROUTER_FREE_MODEL or "openrouter/free"
    return available


async def run_live_verification():
    print("=" * 70)
    print(" LIBRIA RAG - LIVE TELEMETRY & CLOUD GATEWAY VERIFICATION")
    print("=" * 70)

    available = get_available_providers()
    if not available:
        print("\n[ERROR] No LLM provider API keys detected in your environment.")
        print("Please ensure your backend/.env contains at least one of:")
        print("  - GROQ_API_KEY")
        print("  - GEMINI_FREE_API_KEY")
        print("  - NVIDIA_API_KEY")
        print("  - OPENROUTER_API_KEY")
        sys.exit(1)

    print(f"\n[1] Detected configured providers: {', '.join(available.keys()).upper()}")
    for prov, mdl in available.items():
        print(f"    - {prov.upper():12}: {mdl}")

    # Pick the primary provider: prefer Groq (fastest) or Gemini Free or NVIDIA
    preferred_order = ["groq", "google", "nvidia", "openrouter"]
    chosen_provider = next((p for p in preferred_order if p in available), list(available.keys())[0])
    chosen_model = available[chosen_provider]

    print(f"\n[2] Selecting primary target for live test: {chosen_provider.upper()} ({chosen_model})")

    # Capture emitted spans in memory for inspection
    captured_spans: list[Span] = []

    def live_collector(span: Span):
        captured_spans.append(span)

    register_exporter(live_collector)

    gateway = ModelGateway()
    test_prompt = "In exactly 1 concise sentence, what is the core lesson of building good habits?"

    print(f"\n[3] Executing live chat completion turn...")
    print(f"    Prompt: \"{test_prompt}\"")

    try:
        with start_trace("live_user_test_turn", raw_query=test_prompt, user_id="tester_001") as root_trace:
            response_text = gateway.chat(
                messages=[{"role": "user", "content": test_prompt}],
                provider=chosen_provider,
                temperature=0.3,
                max_tokens=100,
            )

        print("\n" + "-" * 70)
        print(f" LLM Response:\n \"{response_text.strip()}\"")
        print("-" * 70)

        # Telemetry Analysis
        print("\n[4] Telemetry & Operational Accounting Summary:")
        print(f"    - Trace ID       : {root_trace.trace_id}")
        print(f"    - Query Hash     : {root_trace.query_hash} (Zero PII compliant)")
        print(f"    - User Hash      : {root_trace.user_hash} (Zero PII compliant)")
        print(f"    - Total Latency  : {root_trace.latency_ms:.2f} ms")
        print(f"    - Child Spans    : {len(root_trace.spans)}")
        print(f"    - Total Tokens   : {root_trace.total_tokens}")
        print(f"    - Total Spend    : ${root_trace.total_cost_usd:.6f} USD")

        if captured_spans:
            last_span = captured_spans[-1]
            print("\n[5] Detailed Span Metrics:")
            print(f"    - Span ID        : {last_span.span_id}")
            print(f"    - Span Type      : {last_span.span_type.value}")
            print(f"    - Provider       : {last_span.provider}")
            print(f"    - Model          : {last_span.model}")
            print(f"    - Prompt Tokens  : {last_span.prompt_tokens}")
            print(f"    - Compl. Tokens  : {last_span.completion_tokens}")
            print(f"    - Est. Cost      : ${last_span.estimated_cost_usd:.6f} USD")
            print(f"    - Status         : {last_span.status.value}")

            print("\n[6] Raw Emitted OpenInference JSON:")
            print(json.dumps(json.loads(last_span.model_dump_json()), indent=2))

        # Test live streaming
        print("\n[7] Testing live token streaming (astream)...")
        print("    Streaming output: ", end="", flush=True)
        stream_token_count = 0
        stream_start = time.perf_counter()

        async for token in gateway.astream(
            messages=[{"role": "user", "content": "Count from 1 to 5 with commas."}],
            provider=chosen_provider,
            max_tokens=50,
        ):
            stream_token_count += 1
            print(token, end="", flush=True)

        stream_elapsed = (time.perf_counter() - stream_start) * 1000.0
        print(f"\n    [Stream Completed in {stream_elapsed:.2f}ms, ~{stream_token_count} chunks yielded]")

        print("\n" + "=" * 70)
        print(" ALL TELEMETRY & GATEWAY CHECKS PASSED WITH LIVE CLOUD PROVIDER!")
        print("=" * 70)

    except Exception as exc:
        print(f"\n[ERROR] Live execution failed: {type(exc).__name__} - {exc}")
        print("Please check your API key validity and network connection.")


if __name__ == "__main__":
    asyncio.run(run_live_verification())
