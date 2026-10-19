"""
Unit tests for the OOP Agent Tools and AgentToolRegistry.

Tests BookSearchTool, BookKeywordSearchTool, ExpandChunkContextTool,
and registry lifecycle using in-memory fakes.
"""

import asyncio
from typing import List, Optional
import pytest

from app.agent.tool_registry import AgentToolRegistry
from app.agent.tools.books import (
    BookKeywordSearchTool,
    BookSearchTool,
    ExpandChunkContextTool,
)
from app.rag.context_resolver import ContextResolver
from app.rag.retriever import BookRetriever
from app.rag.vector_store import QdrantVectorStore
from app.schemas.rag_schemas import RAGSearchResult


# =============================================================================
# TEST FIXTURES & DETERMINISTIC FAKES
# =============================================================================

def sample_chunk(chunk_id: str, title: str = "Deep Work", score: float = 0.88) -> RAGSearchResult:
    return RAGSearchResult(
        score=score,
        chunk_id=chunk_id,
        page_content=f"Detailed advice for {chunk_id}.",
        metadata={
            "title": title,
            "author": "Cal Newport",
            "section_path": "Rule 1",
            "book_id": "deep_work",
            "chunk_index": 0,
        },
    )


class FakeRetrieverForTools(BookRetriever):
    """Fake retriever for BookSearchTool."""

    def __init__(self):
        pass  # Bypass vector store and model connections

    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> List[RAGSearchResult]:
        return [sample_chunk("deep_work_chunk_1")]

    async def aretrieve(self, query: str, top_k: int = 5, **kwargs) -> List[RAGSearchResult]:
        return [sample_chunk("deep_work_chunk_1")]

    def format_context(self, results: List[RAGSearchResult]) -> str:
        return f"Context formatted for {len(results)} chunks."


class FakeVectorStoreForTools(QdrantVectorStore):
    """Fake vector store for BookKeywordSearchTool."""

    def __init__(self):
        self._closed = False
        self.last_query = None
        self.last_book_filter = None

    def search_keyword(self, query: str, top_k: int = 5, book_filter=None, **kwargs) -> List[RAGSearchResult]:
        self.last_query = query
        self.last_book_filter = book_filter
        if query == "empty_hit":
            return []
        return [sample_chunk("deep_work_chunk_5", score=0.92)]

    async def asearch_keyword(self, query: str, top_k: int = 5, book_filter=None, **kwargs) -> List[RAGSearchResult]:
        return self.search_keyword(query, top_k, book_filter, **kwargs)


class FakeResolverForTools(ContextResolver):
    """Fake resolver for ExpandChunkContextTool."""

    def __init__(self):
        pass

    def get_neighbors(self, chunk_id: str, before: int = 1, after: int = 1) -> List[RAGSearchResult]:
        return [sample_chunk("deep_work_chunk_0"), sample_chunk("deep_work_chunk_1")]

    async def aget_neighbors(self, chunk_id: str, before: int = 1, after: int = 1) -> List[RAGSearchResult]:
        return self.get_neighbors(chunk_id, before, after)

    def format_expanded_context(self, chunks: List[RAGSearchResult], center_chunk_id: str) -> str:
        return f"Expanded passage containing {len(chunks)} chunks around {center_chunk_id}."


# =============================================================================
# TEST CASES
# =============================================================================

def test_book_search_tool_sync_and_async():
    """Validates BookSearchTool sync and async invocation."""
    tool = BookSearchTool(retriever=FakeRetrieverForTools())  # type: ignore[arg-type]

    sync_res = tool.invoke({"query": "deep work habits", "top_k": 3})
    assert "Context formatted for 1 chunks." in sync_res

    async_res = asyncio.run(tool.ainvoke({"query": "deep work habits", "top_k": 3}))
    assert "Context formatted for 1 chunks." in async_res


def test_keyword_search_tool_with_single_and_multiple_books():
    """Validates BookKeywordSearchTool book filtering options."""
    store = FakeVectorStoreForTools()
    tool = BookKeywordSearchTool(vector_store=store)  # type: ignore[arg-type]

    # 1. Single book filter
    res_single = tool.invoke({"query": "Time-blocking", "book_filter": "deep_work"})
    assert store.last_book_filter == "deep_work"
    assert "Keyword Match 1" in res_single

    # 2. Multiple books filter
    tool.invoke({"query": "Habit loop", "book_filter": ["atomic_habits", "power_of_habit"]})
    assert store.last_book_filter == ["atomic_habits", "power_of_habit"]

    # 3. All books (None)
    tool.invoke({"query": "Focus", "book_filter": None})
    assert store.last_book_filter is None


def test_keyword_search_tool_empty_results():
    """Validates friendly message when no keyword matches exist."""
    store = FakeVectorStoreForTools()
    tool = BookKeywordSearchTool(vector_store=store)  # type: ignore[arg-type]

    res = tool.invoke({"query": "empty_hit"})
    assert "No matching book excerpts found" in res


def test_expand_chunk_context_tool():
    """Validates ExpandChunkContextTool neighbor retrieval."""
    tool = ExpandChunkContextTool(resolver=FakeResolverForTools())  # type: ignore[arg-type]

    res = tool.invoke({"chunk_id": "deep_work_chunk_1", "before": 1, "after": 1})
    assert "Expanded passage containing 2 chunks around deep_work_chunk_1." in res


def test_tool_registry_management():
    """Validates AgentToolRegistry registration, type checking, and discovery."""
    registry = AgentToolRegistry()

    tool1 = BookSearchTool(retriever=FakeRetrieverForTools())  # type: ignore[arg-type]
    tool2 = BookKeywordSearchTool(vector_store=FakeVectorStoreForTools())  # type: ignore[arg-type]

    registry.register(tool1)
    registry.register(tool2)

    assert registry.get_tool("search_books") == tool1
    assert registry.get_tool("keyword_search_books") == tool2
    assert len(registry.get_all_tools()) == 2

    # Type safety check
    with pytest.raises(TypeError, match="Expected BaseTool instance"):
        registry.register("not_a_tool")  # type: ignore[arg-type]


def test_tool_registry_create_default():
    """Validates that create_default factory registers all 3 standard tools."""
    default_registry = AgentToolRegistry.create_default()
    tools = default_registry.get_all_tools()

    tool_names = {t.name for t in tools}
    assert tool_names == {"search_books", "keyword_search_books", "get_chunk_neighbors"}
