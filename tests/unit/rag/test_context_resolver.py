# Context resolver test placeholder.
"""
Unit tests for the ContextResolver (neighbor chunk retrieval).

Uses in-memory Qdrant client mocks to test boundary conditions, point ID calculations,
and context expansion without cloud dependencies.
"""

import asyncio
from unittest.mock import MagicMock
import pytest

from app.rag.context_resolver import ContextResolver
from app.schemas.rag_schemas import RAGSearchResult


def make_mock_record(chunk_id: str, content: str, index: int, book_id: str = "atomic_habits"):
    """Helper creating mock Qdrant Record objects."""
    record = MagicMock()
    record.id = f"uuid-{chunk_id}"
    record.payload = {
        "chunk_id": chunk_id,
        "page_content": content,
        "book_id": book_id,
        "title": "Atomic Habits",
        "author": "James Clear",
        "section_path": "Chapter 1",
        "chunk_index": index,
    }
    return record


class FakeVectorStoreForResolver:
    """Mock vector store providing canned Qdrant point retrieval."""

    def __init__(self):
        self.collection_name = "test_books_rag"
        self.client = MagicMock()
        # Simulated database records
        self.records_db = {
            ContextResolver._point_id("atomic_habits_chunk_0"): make_mock_record(
                "atomic_habits_chunk_0", "Introductory sentence.", 0
            ),
            ContextResolver._point_id("atomic_habits_chunk_1"): make_mock_record(
                "atomic_habits_chunk_1", "The core rule explanation.", 1
            ),
            ContextResolver._point_id("atomic_habits_chunk_2"): make_mock_record(
                "atomic_habits_chunk_2", "Conclusion and action steps.", 2
            ),
        }
        self.client.retrieve.side_effect = self._fake_retrieve

    def _fake_retrieve(self, collection_name: str, ids: list, with_payload: bool = True):
        return [self.records_db[pid] for pid in ids if pid in self.records_db]


# =============================================================================
# TEST CASES
# =============================================================================

def test_parse_chunk_id_valid_and_invalid():
    """Validates regex splitting of book_id and chunk index."""
    resolver = ContextResolver(vector_store=FakeVectorStoreForResolver())  # type: ignore[arg-type]

    book_id, idx = resolver._parse_chunk_id("atomic_habits_chunk_42")
    assert book_id == "atomic_habits"
    assert idx == 42

    book_id, idx = resolver._parse_chunk_id("deep_work_by_cal_newport_chunk_0")
    assert book_id == "deep_work_by_cal_newport"
    assert idx == 0

    with pytest.raises(ValueError, match="Invalid chunk_id format"):
        resolver._parse_chunk_id("malformed_chunk_id_without_number")


def test_get_neighbors_both_directions():
    """Fetches center chunk plus 1 before and 1 after."""
    store = FakeVectorStoreForResolver()
    resolver = ContextResolver(vector_store=store)  # type: ignore[arg-type]

    chunks = resolver.get_neighbors(chunk_id="atomic_habits_chunk_1", before=1, after=1)

    assert len(chunks) == 3
    assert [c.chunk_id for c in chunks] == [
        "atomic_habits_chunk_0",
        "atomic_habits_chunk_1",
        "atomic_habits_chunk_2",
    ]


def test_get_neighbors_at_lower_boundary():
    """Lower index cannot drop below zero when before > current_idx."""
    store = FakeVectorStoreForResolver()
    resolver = ContextResolver(vector_store=store)  # type: ignore[arg-type]

    # chunk_0 has no preceding chunks; requesting before=2 should clamp to 0
    chunks = resolver.get_neighbors(chunk_id="atomic_habits_chunk_0", before=2, after=1)

    assert len(chunks) == 2
    assert [c.chunk_id for c in chunks] == ["atomic_habits_chunk_0", "atomic_habits_chunk_1"]


def test_async_aget_neighbors():
    """Validates non-blocking async execution."""
    store = FakeVectorStoreForResolver()
    resolver = ContextResolver(vector_store=store)  # type: ignore[arg-type]

    chunks = asyncio.run(resolver.aget_neighbors(chunk_id="atomic_habits_chunk_1", before=1, after=0))

    assert len(chunks) == 2
    assert [c.chunk_id for c in chunks] == ["atomic_habits_chunk_0", "atomic_habits_chunk_1"]


def test_format_expanded_context():
    """Validates markdown assembly with '(Original Match)' indicator."""
    resolver = ContextResolver(vector_store=FakeVectorStoreForResolver())  # type: ignore[arg-type]
    chunks = [
        RAGSearchResult(
            score=1.0,
            chunk_id="atomic_habits_chunk_0",
            page_content="Sentence one.",
            metadata={"title": "Atomic Habits", "author": "James Clear", "section_path": "Ch 1"},
        ),
        RAGSearchResult(
            score=1.0,
            chunk_id="atomic_habits_chunk_1",
            page_content="Sentence two.",
            metadata={"title": "Atomic Habits", "author": "James Clear", "section_path": "Ch 1"},
        ),
    ]

    formatted = resolver.format_expanded_context(chunks, center_chunk_id="atomic_habits_chunk_1")

    assert "### [Expanded Context] Atomic Habits by James Clear | Section: Ch 1" in formatted
    assert "[Chunk atomic_habits_chunk_0]" in formatted
    assert "[Chunk atomic_habits_chunk_1] (Original Match)" in formatted
