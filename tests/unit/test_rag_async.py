"""Focused unit tests for the RAG orchestration layer.

These tests use fakes, so they never contact Qdrant or an embedding/reranking
provider.
"""

import asyncio
from typing import Optional

from app.rag.markdown_chunker import MarkdownChunker
from app.rag.reranker import BookReranker
from app.rag.retriever import BookRetriever
from app.schemas.rag_schemas import RAGSearchResult


def result(score: float = 0.8) -> RAGSearchResult:
    return RAGSearchResult(
        score=score,
        chunk_id="chunk-1",
        page_content="A useful book excerpt.",
        metadata={"title": "Atomic Habits", "section_path": "Chapter 1"},
    )


class FakeVectorStore:
    def __init__(self) -> None:
        self.last_top_k: Optional[int] = None

    def search(self, **kwargs: object) -> list[RAGSearchResult]:
        self.last_top_k = int(kwargs["top_k"])
        return [result()]

    async def asearch(self, **kwargs: object) -> list[RAGSearchResult]:
        self.last_top_k = int(kwargs["top_k"])
        return [result()]

    def close(self) -> None:
        pass

    async def aclose(self) -> None:
        pass


class FakeReranker:
    def rerank(self, **kwargs: object) -> list[RAGSearchResult]:
        return list(kwargs["results"])

    async def arerank(self, **kwargs: object) -> list[RAGSearchResult]:
        return list(kwargs["results"])


def test_aretrieve_uses_non_blocking_dependencies() -> None:
    store = FakeVectorStore()
    retriever = BookRetriever(vector_store=store, reranker=FakeReranker())  # type: ignore[arg-type]

    results = asyncio.run(retriever.aretrieve("How do I build habits?", top_k=3))

    assert [item.chunk_id for item in results] == ["chunk-1"]
    assert store.last_top_k == 15


def test_context_uses_chunk_section_path() -> None:
    retriever = BookRetriever(vector_store=FakeVectorStore(), reranker=FakeReranker())  # type: ignore[arg-type]

    context = retriever.format_context([result()])

    assert "Section: Chapter 1" in context


def test_reranker_falls_back_when_gateway_raises() -> None:
    class FailingGateway:
        def rerank(self, **kwargs: object) -> list[RAGSearchResult]:
            raise RuntimeError("provider unavailable")

    reranker = BookReranker(gateway_instance=FailingGateway())  # type: ignore[arg-type]

    assert reranker.rerank("query", [result(0.6)], min_score=0.5) == [result(0.6)]


def test_markdown_chunks_respect_final_token_budget() -> None:
    chunker = MarkdownChunker(max_chunk_tokens=64, overlap_tokens=8, trim_front_matter=False)
    markdown = "# Chapter One\n\n" + "Useful advice about habits. " * 80

    chunks = chunker.chunk_text(markdown, title="Atomic Habits")

    assert chunks
    assert all(chunk.metadata["token_count"] <= 64 for chunk in chunks)
