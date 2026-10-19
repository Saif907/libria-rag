"""
Unit tests for the BookRetriever pipeline.

Uses deterministic fakes to verify two-stage hybrid search, candidate scaling,
Voyage AI reranking thresholds, tool generation, and context formatting without
making network or cloud calls.
"""

import asyncio
from typing import Any, List, Optional, Union
from langchain_core.documents import Document

from app.rag.retriever import BookRetriever, SearchBooksInput
from app.schemas.rag_schemas import RAGSearchResult


# =============================================================================
# 1. TEST FIXTURES & DETERMINISTIC FAKES
# =============================================================================

def make_chunk(chunk_id: str, score: float, title: str = "Atomic Habits", section: str = "Chapter 1") -> RAGSearchResult:
    return RAGSearchResult(
        score=score,
        chunk_id=chunk_id,
        page_content=f"Content for {chunk_id} about building habits.",
        metadata={
            "title": title,
            "author": "James Clear",
            "section_path": section,
            "book_id": "atomic_habits",
        },
    )


class FakeVectorStore:
    """Simulates Qdrant Hybrid Search in memory."""

    def __init__(self, canned_results: Optional[List[RAGSearchResult]] = None):
        self.canned_results = (
            canned_results
            if canned_results is not None
            else [
                make_chunk("chunk-1", 0.95),
                make_chunk("chunk-2", 0.85),
                make_chunk("chunk-3", 0.70),
                make_chunk("chunk-4", 0.40),
                make_chunk("chunk-5", 0.15),
            ]
        )
        self.last_query: Optional[str] = None
        self.last_top_k: Optional[int] = None
        self.last_category_filter: Any = None
        self.last_book_filter: Any = None
        self.closed: bool = False

    def search(
        self,
        query: str,
        top_k: int = 5,
        category_filter: Optional[Union[str, List[str]]] = None,
        book_filter: Optional[Union[str, List[str]]] = None,
    ) -> List[RAGSearchResult]:
        self.last_query = query
        self.last_top_k = top_k
        self.last_category_filter = category_filter
        self.last_book_filter = book_filter
        return self.canned_results[:top_k]

    async def asearch(
        self,
        query: str,
        top_k: int = 5,
        category_filter: Optional[Union[str, List[str]]] = None,
        book_filter: Optional[Union[str, List[str]]] = None,
    ) -> List[RAGSearchResult]:
        return self.search(query, top_k, category_filter, book_filter)

    def close(self) -> None:
        self.closed = True

    async def aclose(self) -> None:
        self.closed = True


class FakeReranker:
    """Simulates Voyage AI cross-encoder reranker in memory."""

    def __init__(self, min_score: float = 0.25):
        self.min_score = min_score
        self.called_with_query: Optional[str] = None
        self.called_with_count: int = 0

    def rerank(
        self,
        query: str,
        results: List[RAGSearchResult],
        top_n: int = 5,
        min_score: Optional[float] = None,
    ) -> List[RAGSearchResult]:
        self.called_with_query = query
        self.called_with_count = len(results)
        threshold = self.min_score if min_score is None else min_score

        # Filter below threshold, but keep at least 1 if results exist
        filtered = [r for r in results if r.score >= threshold]
        if not filtered and results:
            filtered = results[:1]
        return filtered[:top_n]

    async def arerank(
        self,
        query: str,
        results: List[RAGSearchResult],
        top_n: int = 5,
        min_score: Optional[float] = None,
    ) -> List[RAGSearchResult]:
        return self.rerank(query, results, top_n, min_score)


# =============================================================================
# 2. TEST CASES
# =============================================================================

def test_candidate_multiplier_bounds():
    """Ensures candidate recall set is bounded between 15 and 100."""
    retriever = BookRetriever(
        vector_store=FakeVectorStore(),  # type: ignore[arg-type]
        reranker=FakeReranker(),         # type: ignore[arg-type]
        candidate_multiplier=4,
    )

    # top_k = 2 -> 2 * 4 = 8, but minimum is 15
    assert retriever._candidate_count(top_k=2) == 15

    # top_k = 5 -> 5 * 4 = 20
    assert retriever._candidate_count(top_k=5) == 20

    # top_k = 20 -> 20 * 4 = 80
    assert retriever._candidate_count(top_k=20) == 80


def test_empty_or_whitespace_query_returns_early():
    """Empty queries must return immediately without searching."""
    store = FakeVectorStore()
    retriever = BookRetriever(vector_store=store, reranker=FakeReranker())  # type: ignore[arg-type]

    assert retriever.retrieve("") == []
    assert retriever.retrieve("   ") == []
    assert store.last_query is None


def test_sync_retrieve_end_to_end():
    """Tests synchronous two-stage retrieval and parameter passing."""
    store = FakeVectorStore()
    reranker = FakeReranker()
    retriever = BookRetriever(vector_store=store, reranker=reranker)  # type: ignore[arg-type]

    results = retriever.retrieve(
        query="how to start habits",
        top_k=3,
        category_filter="productivity",
        book_filter="atomic_habits",
    )

    assert len(results) == 3
    assert store.last_query == "how to start habits"
    assert store.last_top_k == 15  # min candidate count
    assert store.last_category_filter == "productivity"
    assert store.last_book_filter == "atomic_habits"
    assert reranker.called_with_query == "how to start habits"


def test_async_retrieve_end_to_end():
    """Tests asynchronous two-stage retrieval (aretrieve)."""
    store = FakeVectorStore()
    reranker = FakeReranker()
    retriever = BookRetriever(vector_store=store, reranker=reranker)  # type: ignore[arg-type]

    results = asyncio.run(retriever.aretrieve(query="deep focus techniques", top_k=2))

    assert len(results) == 2
    assert store.last_query == "deep focus techniques"
    assert store.last_top_k == 15


def test_empty_candidates_bypasses_reranker():
    """When vector store returns no matches, reranker must not be invoked."""
    store = FakeVectorStore(canned_results=[])
    reranker = FakeReranker()
    retriever = BookRetriever(vector_store=store, reranker=reranker)  # type: ignore[arg-type]

    results = retriever.retrieve("obscure query with no hits")

    assert results == []
    assert reranker.called_with_query is None


def test_format_context_structure():
    """Validates markdown context generation for LLM prompt injection."""
    retriever = BookRetriever(vector_store=FakeVectorStore(), reranker=FakeReranker())  # type: ignore[arg-type]
    chunks = [
        make_chunk("chunk-1", 0.92, title="Atomic Habits", section="Chapter 13: Two-Minute Rule"),
        make_chunk("chunk-2", 0.81, title="Deep Work", section="Rule 1: Work Deeply"),
    ]

    context = retriever.format_context(chunks)

    assert "### [Source 1] Atomic Habits by James Clear | Section: Chapter 13: Two-Minute Rule (Relevance: 0.92)" in context
    assert "### [Source 2] Deep Work by James Clear | Section: Rule 1: Work Deeply (Relevance: 0.81)" in context
    assert "---" in context


def test_as_tool_agent_integration():
    """Validates that retriever generates a functional LangChain StructuredTool."""
    store = FakeVectorStore()
    retriever = BookRetriever(vector_store=store, reranker=FakeReranker())  # type: ignore[arg-type]
    tool = retriever.as_tool()

    assert tool.name == "search_books"
    assert tool.args_schema == SearchBooksInput

    # Execute tool synchronously
    output = tool.func(query="procrastination rule", top_k=2)
    assert isinstance(output, str)
    assert "[Source 1]" in output

    # Execute tool coroutine asynchronously
    async_output = asyncio.run(tool.coroutine(query="procrastination rule", top_k=2))
    assert isinstance(async_output, str)
    assert "[Source 1]" in async_output


def test_as_langchain_retriever():
    """Validates conversion to LangChain BaseRetriever for LCEL chains."""
    store = FakeVectorStore()
    retriever = BookRetriever(vector_store=store, reranker=FakeReranker())  # type: ignore[arg-type]
    lc_retriever = retriever.as_langchain_retriever(top_k=2)

    docs = lc_retriever.invoke("how to build good habits")
    assert len(docs) == 2
    assert all(isinstance(d, Document) for d in docs)
    assert docs[0].metadata["chunk_id"] == "chunk-1"


def test_lifecycle_close():
    """Ensures vector store is cleanly closed."""
    store = FakeVectorStore()
    retriever = BookRetriever(vector_store=store, reranker=FakeReranker())  # type: ignore[arg-type]

    retriever.close()
    assert store.closed is True
