# Chat API test placeholder.
"""
Unit tests for the Libria Chat API endpoint (/api/v1/chat).
"""

from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient

from app.agent.schemas import Citation, EffortTier, PlannerIntent
from app.main import app

client = TestClient(app)


def test_chat_endpoint_conversational():
    """Verifies that greetings return a direct conversational response with zero tool calls."""
    mock_state = {
        "execution_id": "test_conv_123",
        "effort_tier": EffortTier.LOW,
        "final_response": "Hello! How can I help you navigate your books today?",
        "citations": [],
        "total_tool_calls": 0,
        "plan": MagicMock(
            intent=PlannerIntent.CONVERSATIONAL,
            thought="User sent a simple greeting.",
        ),
    }

    with patch("app.api.v1.chat.run_low_tier_pipeline", new_callable=AsyncMock) as mock_pipeline:
        mock_pipeline.return_value = mock_state

        response = client.post("/api/v1/chat/", json={"query": "Hello there!"})

        assert response.status_code == 200
        data = response.json()
        assert data["is_conversational"] is True
        assert data["total_tool_calls"] == 0
        assert "Hello!" in data["answer"]
        assert data["effort_tier"] == "low"


def test_chat_endpoint_book_retrieval():
    """Verifies that book questions return grounded advice with structured citations."""
    mock_state = {
        "execution_id": "test_rag_456",
        "effort_tier": EffortTier.LOW,
        "final_response": "The Two-Minute Rule states that when starting a habit, make it take under 2 minutes [Atomic Habits, Ch 13].",
        "citations": [
            Citation(
                book_title="Atomic Habits",
                author="James Clear",
                section="Chapter 13",
                quote="Make it take less than two minutes.",
                chunk_id="chunk_ah_13",
                source_call_id="call_999",
                relevance_score=0.91,
            )
        ],
        "total_tool_calls": 1,
        "plan": MagicMock(
            intent=PlannerIntent.BOOK_RETRIEVAL,
            thought="Searching Atomic Habits for two-minute rule.",
        ),
    }

    with patch("app.api.v1.chat.run_low_tier_pipeline", new_callable=AsyncMock) as mock_pipeline:
        mock_pipeline.return_value = mock_state

        response = client.post(
            "/api/v1/chat/",
            json={
                "query": "What is the two-minute rule?",
                "active_book_id": "atomic_habits",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["is_conversational"] is False
        assert data["total_tool_calls"] == 1
        assert len(data["citations"]) == 1
        assert data["citations"][0]["book_title"] == "Atomic Habits"
        assert data["citations"][0]["source_call_id"] == "call_999"


def test_chat_endpoint_empty_query_validation():
    """Verifies that empty queries are rejected with 422 Unprocessable Entity."""
    response = client.post("/api/v1/chat/", json={"query": ""})
    assert response.status_code == 422
