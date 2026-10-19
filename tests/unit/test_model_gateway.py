"""
Unit tests for the Unified Model Gateway.

Verifies:
  1. Direct provider resolution (e.g. provider="groq", provider="nvidia", provider="google").
  2. Role-based fallback chain construction (FAST, THINKING, SYNTHESIS).
  3. Google Gemini Free -> Paid failover target configuration.
  4. Client caching and reuse in ClientPool.
  5. Synchronous chat execution and rate-limit fallback.
  6. Asynchronous chat execution (achat).
  7. Asynchronous token streaming (astream).
  8. Structured Pydantic extraction (chat_structured & achat_structured).
  9. Voyage AI reranker with graceful fallback on network error.
  10. Telemetry span and token accounting.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import BaseModel, Field

from app.core.config import settings
from app.core.errors import LLMError
from app.core.model_gateway import (
    ClientPool,
    ModelGateway,
    ModelProvider,
    ModelRole,
    ProviderTarget,
)
from app.core.telemetry.schemas import SpanType
from app.core.telemetry.tracer import start_trace
from app.schemas.rag_schemas import RAGSearchResult


# =============================================================================
# Test Schemas & Fixtures
# =============================================================================

class MockStructuredPlan(BaseModel):
    intent: str = Field(description="User intent")
    thought: str = Field(description="Reasoning thought")
    confidence: float = Field(default=1.0)


@pytest.fixture
def test_gateway():
    return ModelGateway()


# =============================================================================
# 1. Target Resolution & Provider Overrides
# =============================================================================

def test_resolve_targets_explicit_groq(test_gateway):
    """Verifies that passing provider='groq' targets only Groq."""
    with patch.object(settings, "GROQ_API_KEY", "mock-groq-key"):
        targets = test_gateway._resolve_targets(role=ModelRole.FAST, provider="groq")
        assert len(targets) == 1
        assert targets[0].provider == ModelProvider.GROQ
        assert targets[0].api_key == "mock-groq-key"


def test_resolve_targets_explicit_nvidia(test_gateway):
    """Verifies that passing provider='nvidia' targets the free-tier NVIDIA model."""
    with patch.object(settings, "NVIDIA_API_KEY", "mock-nv-key"):
        targets = test_gateway._resolve_targets(role=ModelRole.THINKING, provider="nvidia")
        assert len(targets) == 1
        assert targets[0].provider == ModelProvider.NVIDIA
        assert targets[0].model == "nvidia/nemotron-3.5-lightning-30b-a3b"


def test_resolve_targets_explicit_google_free_and_paid(test_gateway):
    """Verifies that provider='google' resolves free key followed by paid key as fallback."""
    with patch.object(settings, "GEMINI_FREE_API_KEY", "mock-free-key"), \
         patch.object(settings, "GEMINI_PAID_API_KEY", "mock-paid-key"):
        targets = test_gateway._resolve_targets(role=ModelRole.FAST, provider="google")
        assert len(targets) == 2
        assert targets[0].api_key == "mock-free-key"
        assert targets[1].api_key == "mock-paid-key"


def test_resolve_targets_invalid_provider(test_gateway):
    """Verifies that invalid provider strings raise ValueError with valid options."""
    with pytest.raises(ValueError, match="Unknown provider 'unsupported_vendor'"):
        test_gateway._resolve_targets(provider="unsupported_vendor")


def test_resolve_targets_fast_role_fallback_order(test_gateway):
    """Verifies FAST role orders: Groq -> Gemini Free -> Gemini Paid -> OpenRouter."""
    with patch.object(settings, "GROQ_API_KEY", "groq-key"), \
         patch.object(settings, "GEMINI_FREE_API_KEY", "gem-free"), \
         patch.object(settings, "GEMINI_PAID_API_KEY", "gem-paid"), \
         patch.object(settings, "OPENROUTER_API_KEY", "openrouter-key"):
        targets = test_gateway._resolve_targets(role=ModelRole.FAST)
        providers = [t.provider for t in targets]
        assert providers[0] == ModelProvider.GROQ
        assert providers[1] == ModelProvider.GOOGLE
        assert providers[2] == ModelProvider.GOOGLE
        assert providers[3] == ModelProvider.OPENROUTER


# =============================================================================
# 2. Client Pool Caching
# =============================================================================

def test_client_pool_reuses_instances():
    """Verifies that identical base_url, api_key, and headers reuse the same OpenAI client."""
    pool = ClientPool()
    target = ProviderTarget(
        provider=ModelProvider.GROQ,
        model="mock-model",
        base_url="https://mock.groq.com",
        api_key="secret-key",
    )

    client1 = pool.get_sync_client(target)
    client2 = pool.get_sync_client(target)
    assert client1 is client2

    async_client1 = pool.get_async_client(target)
    async_client2 = pool.get_async_client(target)
    assert async_client1 is async_client2


# =============================================================================
# 3. Synchronous Chat & Provider Fallback
# =============================================================================

def test_chat_success_first_provider(test_gateway):
    """Verifies successful synchronous chat call on primary provider."""
    mock_choice = MagicMock()
    mock_choice.message.content = "Practice deep focus for 90 minutes."
    mock_usage = MagicMock()
    mock_usage.prompt_tokens = 25
    mock_usage.completion_tokens = 15
    mock_usage.total_tokens = 40

    mock_response = MagicMock(choices=[mock_choice], usage=mock_usage)
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = mock_response

    with patch.object(test_gateway.pool, "get_sync_client", return_value=mock_client), \
         patch.object(settings, "GROQ_API_KEY", "test-key"):
        result = test_gateway.chat(
            messages=[{"role": "user", "content": "How to stay focused?"}],
            provider="groq",
        )
        assert result == "Practice deep focus for 90 minutes."
        mock_client.chat.completions.create.assert_called_once()


def test_chat_fallback_on_rate_limit(test_gateway):
    """Verifies that a 429 RateLimitError immediately falls back to the secondary target."""
    from openai import RateLimitError
    import httpx

    # Failing primary client
    failing_client = MagicMock()
    dummy_req = httpx.Request("POST", "https://api.groq.com")
    dummy_res = httpx.Response(429, request=dummy_req)
    failing_client.chat.completions.create.side_effect = RateLimitError(
        "Rate limit exceeded", response=dummy_res, body=None
    )

    # Succeeding backup client
    backup_choice = MagicMock()
    backup_choice.message.content = "Fallback advice from Google Gemini."
    backup_usage = MagicMock(prompt_tokens=10, completion_tokens=8, total_tokens=18)
    backup_client = MagicMock()
    backup_client.chat.completions.create.return_value = MagicMock(
        choices=[backup_choice], usage=backup_usage
    )

    def mock_get_client(target):
        if target.provider == ModelProvider.GROQ:
            return failing_client
        return backup_client

    with patch.object(test_gateway.pool, "get_sync_client", side_effect=mock_get_client), \
         patch.object(settings, "GROQ_API_KEY", "groq-key"), \
         patch.object(settings, "GEMINI_FREE_API_KEY", "gemini-key"):
        result = test_gateway.chat(
            messages=[{"role": "user", "content": "How to build habits?"}],
            role=ModelRole.FAST,
        )
        assert result == "Fallback advice from Google Gemini."
        assert failing_client.chat.completions.create.called
        assert backup_client.chat.completions.create.called


# =============================================================================
# 4. Asynchronous Chat & Streaming
# =============================================================================

def test_achat_execution(test_gateway):
    """Verifies async achat execution with AsyncOpenAI client."""
    async def run_test():
        mock_choice = MagicMock()
        mock_choice.message.content = "Async advice response."
        mock_response = MagicMock(choices=[mock_choice], usage=MagicMock(prompt_tokens=5, completion_tokens=5, total_tokens=10))

        mock_async_client = MagicMock()
        mock_async_client.chat.completions.create = AsyncMock(return_value=mock_response)

        with patch.object(test_gateway.pool, "get_async_client", return_value=mock_async_client), \
             patch.object(settings, "GROQ_API_KEY", "test-key"):
            res = await test_gateway.achat(
                messages=[{"role": "user", "content": "Hello"}],
                provider="groq",
            )
            assert res == "Async advice response."

    asyncio.run(run_test())


def test_astream_streaming_tokens(test_gateway):
    """Verifies async astream token generator yields individual delta pieces."""
    async def run_test():
        async def mock_stream_generator():
            chunks = ["Atomic ", "habits ", "compound ", "daily."]
            for piece in chunks:
                chunk = MagicMock()
                chunk.choices = [MagicMock(delta=MagicMock(content=piece))]
                yield chunk

        mock_async_client = MagicMock()
        mock_async_client.chat.completions.create = AsyncMock(return_value=mock_stream_generator())

        with patch.object(test_gateway.pool, "get_async_client", return_value=mock_async_client), \
             patch.object(settings, "NVIDIA_API_KEY", "nv-key"):
            accumulated = []
            async for token in test_gateway.astream(
                messages=[{"role": "user", "content": "Tell me about habits"}],
                provider="nvidia",
            ):
                accumulated.append(token)

            assert "".join(accumulated) == "Atomic habits compound daily."

    asyncio.run(run_test())


# =============================================================================
# 5. Structured Pydantic Outputs
# =============================================================================

def test_chat_structured_json_fence_stripping(test_gateway):
    """Verifies that markdown json code fences are stripped before Pydantic parsing."""
    raw_markdown_json = (
        "Here is your plan:\n"
        "```json\n"
        '{\n  "intent": "book_retrieval",\n  "thought": "User needs focus advice.",\n  "confidence": 0.95\n}\n'
        "```"
    )

    with patch.object(test_gateway, "chat", return_value=raw_markdown_json), \
         patch.object(settings, "GROQ_API_KEY", "groq-key"):
        parsed = test_gateway.chat_structured(
            messages=[{"role": "user", "content": "I want focus tips"}],
            response_model=MockStructuredPlan,
            provider="groq",
        )
        assert isinstance(parsed, MockStructuredPlan)
        assert parsed.intent == "book_retrieval"
        assert parsed.thought == "User needs focus advice."
        assert parsed.confidence == 0.95


def test_achat_structured_execution(test_gateway):
    """Verifies async structured Pydantic extraction."""
    async def run_test():
        raw_json = '{"intent": "conversational", "thought": "Small talk detected", "confidence": 1.0}'
        with patch.object(test_gateway, "achat", AsyncMock(return_value=raw_json)), \
             patch.object(settings, "GROQ_API_KEY", "groq-key"):
            parsed = await test_gateway.achat_structured(
                messages=[{"role": "user", "content": "Hi"}],
                response_model=MockStructuredPlan,
                provider="groq",
            )
            assert parsed.intent == "conversational"
            assert parsed.confidence == 1.0

    asyncio.run(run_test())


# =============================================================================
# 6. Voyage AI Cross-Encoder Reranking
# =============================================================================

def test_rerank_success(test_gateway):
    """Verifies that rerank updates candidate scores and preserves original RRF scores."""
    sample_candidates = [
        RAGSearchResult(
            score=0.45,
            chunk_id="chunk_1",
            page_content="System 1 and System 2 cognitive processing.",
            metadata={"book_id": "thinking_fast_and_slow"},
        ),
        RAGSearchResult(
            score=0.52,
            chunk_id="chunk_2",
            page_content="Make habits tiny using the two-minute rule.",
            metadata={"book_id": "atomic_habits"},
        ),
    ]

    mock_response = MagicMock()
    mock_response.raise_for_status.return_value = None
    mock_response.json.return_value = {
        "data": [
            {"index": 1, "relevance_score": 0.94},
            {"index": 0, "relevance_score": 0.31},
        ]
    }

    with patch("httpx.Client.post", return_value=mock_response), \
         patch.object(settings, "OPENROUTER_API_KEY", "mock-key"):
        reranked = test_gateway.rerank(
            query="how to build tiny habits?",
            results=sample_candidates,
            top_n=2,
        )

        assert len(reranked) == 2
        # Highest relevance score first
        assert reranked[0].chunk_id == "chunk_2"
        assert reranked[0].score == 0.94
        assert reranked[0].metadata["original_rrf_score"] == 0.52
        assert reranked[1].chunk_id == "chunk_1"
        assert reranked[1].score == 0.31
        assert reranked[1].metadata["original_rrf_score"] == 0.45


def test_rerank_graceful_fallback_on_network_failure(test_gateway):
    """Verifies that when reranking fails, original hybrid candidates are returned without throwing."""
    sample_candidates = [
        RAGSearchResult(score=0.88, chunk_id="c1", page_content="Habit loop", metadata={}),
        RAGSearchResult(score=0.77, chunk_id="c2", page_content="Deep work", metadata={}),
    ]

    with patch("httpx.Client.post", side_effect=Exception("Connection timed out")), \
         patch.object(settings, "OPENROUTER_API_KEY", "mock-key"):
        fallback_results = test_gateway.rerank(
            query="test query",
            results=sample_candidates,
        )
        assert len(fallback_results) == 2
        assert fallback_results[0].chunk_id == "c1"
        assert fallback_results[0].score == 0.88


# =============================================================================
# 7. Tracing Integration
# =============================================================================

def test_telemetry_recording_during_chat(test_gateway):
    """Verifies that an LLM call inside a root trace records child span metrics."""
    mock_choice = MagicMock(message=MagicMock(content="Answer text"))
    mock_usage = MagicMock(prompt_tokens=40, completion_tokens=20, total_tokens=60)
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = MagicMock(choices=[mock_choice], usage=mock_usage)

    with start_trace("root_test_trace") as root_trace:
        with patch.object(test_gateway.pool, "get_sync_client", return_value=mock_client), \
             patch.object(settings, "GROQ_API_KEY", "test-key"):
            test_gateway.chat(
                messages=[{"role": "user", "content": "Test prompt"}],
                provider="groq",
            )

    assert len(root_trace.spans) == 1
    span = root_trace.spans[0]
    assert span.span_type == SpanType.LLM
    assert span.provider == "groq"
    assert span.prompt_tokens == 40
    assert span.completion_tokens == 20
    assert span.total_tokens == 60
    assert span.estimated_cost_usd > 0.0
