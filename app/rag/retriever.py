import logging
import time
from typing import Any, List, Optional, Union
from langchain_core.callbacks import AsyncCallbackManagerForRetrieverRun, CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from app.rag.reranker import BookReranker, reranker as default_reranker
from app.rag.vector_store import QdrantVectorStore
from app.schemas.rag_schemas import RAGSearchResult

logger = logging.getLogger(__name__)


# =============================================================================
# 1. TOOL INPUT SCHEMA (FOR LANGGRAPH / LANGCHAIN AGENTS)
# =============================================================================
class SearchBooksInput(BaseModel):
    query: str = Field(
        ...,
        description="The user's self-development, productivity, psychology, or finance query.",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of relevant book excerpts to return (typically 3 to 5).",
    )
    category_filter: Optional[Union[str, List[str]]] = Field(
        default=None,
        description="Optional category or categories to filter books by (e.g. 'productivity', or ['productivity', 'finance']).",
    )
    book_filter: Optional[Union[str, List[str]]] = Field(
        default=None,
        description="Optional specific book ID or list of book IDs (e.g. 'atomic_habits', or ['atomic_habits', 'deep_work']).",
    )


# =============================================================================
# 2. CORE RETRIEVER ENGINE
# =============================================================================
class BookRetriever:
    """
    Production-grade Two-Stage Retriever for Books RAG.

    Stage 1: Qdrant Native Hybrid Search (Dense + BM25 + Reciprocal Rank Fusion)
    Stage 2: Voyage AI Cross-Encoder Reranking (voyageai/rerank-2.5-lite)
    """

    def __init__(
        self,
        vector_store: Optional[QdrantVectorStore] = None,
        reranker: Optional[BookReranker] = None,
        candidate_multiplier: int = 4,
        min_relevance_score: float = 0.25,
    ):
        self.vector_store = vector_store or QdrantVectorStore()
        self.reranker = reranker or default_reranker
        if isinstance(candidate_multiplier, bool) or not isinstance(candidate_multiplier, int) or candidate_multiplier < 1:
            raise ValueError("candidate_multiplier must be a positive integer")
        if (
            isinstance(min_relevance_score, bool)
            or not isinstance(min_relevance_score, (int, float))
            or not 0.0 <= min_relevance_score <= 1.0
        ):
            raise ValueError("min_relevance_score must be between 0 and 1")
        self.candidate_multiplier = candidate_multiplier
        self.min_relevance_score = min_relevance_score

    @staticmethod
    def _validate_top_k(top_k: int) -> None:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 20:
            raise ValueError("top_k must be an integer between 1 and 20")

    def _candidate_count(self, top_k: int) -> int:
        """Keep recall high without sending an unbounded candidate set to reranking."""
        return min(max(top_k * self.candidate_multiplier, 15), 100)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        category_filter: Optional[Union[str, List[str]]] = None,
        book_filter: Optional[Union[str, List[str]]] = None,
        min_score: Optional[float] = None,
    ) -> List[RAGSearchResult]:
        """
        Executes end-to-end two-stage retrieval:
          1. Hybrid search candidate retrieval (top_k * candidate_multiplier)
          2. Voyage AI cross-encoder reranking & score thresholding
        """
        self._validate_top_k(top_k)
        if not isinstance(query, str) or not query.strip():
            return []

        start_time = time.perf_counter()

        # Step 1: Candidate Recall (Hybrid Search: Dense + BM25 + RRF)
        num_candidates = self._candidate_count(top_k)
        candidates = self.vector_store.search(
            query=query,
            top_k=num_candidates,
            category_filter=category_filter,
            book_filter=book_filter,
        )

        if not candidates:
            logger.warning("No candidate chunks found in Qdrant for query: '%s'", query)
            return []

        # Step 2: Cross-Encoder Precision Reranking (Voyage 2.5-lite)
        threshold = self._validate_min_score(min_score)
        reranked_results = self.reranker.rerank(
            query=query,
            results=candidates,
            top_n=top_k,
            min_score=threshold,
        )

        elapsed = time.perf_counter() - start_time
        logger.info(
            "Retrieved %d final chunks (from %d candidates) in %.2fs",
            len(reranked_results),
            len(candidates),
            elapsed,
        )

        return reranked_results

    async def aretrieve(
        self,
        query: str,
        top_k: int = 5,
        category_filter: Optional[Union[str, List[str]]] = None,
        book_filter: Optional[Union[str, List[str]]] = None,
        min_score: Optional[float] = None,
    ) -> List[RAGSearchResult]:
        """
        Asynchronously executes end-to-end two-stage retrieval:
          1. Hybrid search candidate retrieval (asearch)
          2. Voyage AI cross-encoder reranking & score thresholding (arerank)
        """
        self._validate_top_k(top_k)
        if not isinstance(query, str) or not query.strip():
            return []

        start_time = time.perf_counter()

        # Step 1: Candidate Recall (Hybrid Search: Dense via OpenRouter + BM25 + RRF)
        num_candidates = self._candidate_count(top_k)
        candidates = await self.vector_store.asearch(
            query=query,
            top_k=num_candidates,
            category_filter=category_filter,
            book_filter=book_filter,
        )

        if not candidates:
            logger.warning("No candidate chunks found in Qdrant for query: '%s'", query)
            return []

        # Step 2: Cross-Encoder Precision Reranking (Voyage 2.5-lite)
        threshold = self._validate_min_score(min_score)
        reranked_results = await self.reranker.arerank(
            query=query,
            results=candidates,
            top_n=top_k,
            min_score=threshold,
        )

        elapsed = time.perf_counter() - start_time
        logger.info(
            "Async retrieved %d final chunks (from %d candidates) in %.2fs",
            len(reranked_results),
            len(candidates),
            elapsed,
        )

        return reranked_results

    def _validate_min_score(self, min_score: Optional[float]) -> float:
        threshold = self.min_relevance_score if min_score is None else min_score
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0.0 <= threshold <= 1.0:
            raise ValueError("min_score must be between 0 and 1")
        return float(threshold)

    def retrieve_documents(
        self,
        query: str,
        top_k: int = 5,
        category_filter: Optional[Union[str, List[str]]] = None,
        book_filter: Optional[Union[str, List[str]]] = None,
    ) -> List[Document]:
        """Returns results as LangChain Document objects for LangGraph / LangChain chains."""
        results = self.retrieve(
            query=query,
            top_k=top_k,
            category_filter=category_filter,
            book_filter=book_filter,
        )
        return self._to_documents(results)

    async def aretrieve_documents(
        self,
        query: str,
        top_k: int = 5,
        category_filter: Optional[Union[str, List[str]]] = None,
        book_filter: Optional[Union[str, List[str]]] = None,
    ) -> List[Document]:
        """Async document adapter for LangChain and async API handlers."""
        results = await self.aretrieve(
            query=query,
            top_k=top_k,
            category_filter=category_filter,
            book_filter=book_filter,
        )
        return self._to_documents(results)

    @staticmethod
    def _to_documents(results: List[RAGSearchResult]) -> List[Document]:
        return [
            Document(
                page_content=result.page_content,
                metadata={**result.metadata, "chunk_id": result.chunk_id, "score": result.score},
            )
            for result in results
        ]

    def format_context(self, results: List[RAGSearchResult]) -> str:
        """
        Formats retrieved chunks into clean Markdown context with citations
        ready for LLM prompt injection.
        """
        if not results:
            return "No relevant book excerpts found."

        context_blocks = []
        for i, item in enumerate(results, 1):
            book = item.metadata.get("title") or item.metadata.get("book_id", "Unknown Book")
            author = item.metadata.get("author", "Unknown Author")
            section = item.metadata.get("section_path") or item.metadata.get("section", "General")
            score = item.score

            header = f"### [Source {i}] {book} by {author} | Section: {section} (Relevance: {score:.2f})"
            context_blocks.append(f"{header}\n\n{item.page_content.strip()}")

        return "\n\n---\n\n".join(context_blocks)

    def as_langchain_retriever(self, top_k: int = 5) -> "LangChainBookRetriever":
        """Converts this engine into a LangChain BaseRetriever."""
        return LangChainBookRetriever(engine=self, top_k=top_k)

    def as_tool(self) -> StructuredTool:
        """Creates a LangGraph / LangChain agent tool for searching books."""

        def _search_books(
            query: str,
            top_k: int = 5,
            category_filter: Optional[str] = None,
            book_filter: Optional[str] = None,
        ) -> str:
            results = self.retrieve(
                query=query,
                top_k=top_k,
                category_filter=category_filter,
                book_filter=book_filter,
            )
            return self.format_context(results)

        async def _asearch_books(
            query: str,
            top_k: int = 5,
            category_filter: Optional[str] = None,
            book_filter: Optional[str] = None,
        ) -> str:
            results = await self.aretrieve(
                query=query,
                top_k=top_k,
                category_filter=category_filter,
                book_filter=book_filter,
            )
            return self.format_context(results)

        return StructuredTool.from_function(
            func=_search_books,
            coroutine=_asearch_books,
            name="search_books",
            description=(
                "Search verified self-development, productivity, psychology, and finance books. "
                "Returns authoritative excerpts, section takeaways, and author citations. "
                "Use this tool whenever the user asks for actionable advice, principles, or book insights."
            ),
            args_schema=SearchBooksInput,
        )

    def close(self) -> None:
        """Closes the vector store and releases storage locks."""
        self.vector_store.close()

    async def aclose(self) -> None:
        """Close vector resources without blocking an async application shutdown."""
        await self.vector_store.aclose()


# =============================================================================
# 3. NATIVE LANGCHAIN RETRIEVER IMPLEMENTATION
# =============================================================================
class LangChainBookRetriever(BaseRetriever):
    """LangChain BaseRetriever wrapper for seamless use in LCEL chains and LangGraph."""

    engine: BookRetriever
    top_k: int = 5
    category_filter: Optional[str] = None
    book_filter: Optional[str] = None

    class Config:
        arbitrary_types_allowed = True

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Optional[CallbackManagerForRetrieverRun] = None,
    ) -> List[Document]:
        return self.engine.retrieve_documents(
            query=query,
            top_k=self.top_k,
            category_filter=self.category_filter,
            book_filter=self.book_filter,
        )

    async def _aget_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Optional[AsyncCallbackManagerForRetrieverRun] = None,
    ) -> List[Document]:
        return await self.engine.aretrieve_documents(
            query=query,
            top_k=self.top_k,
            category_filter=self.category_filter,
            book_filter=self.book_filter,
        )


# Lazy singleton instance
_default_retriever: Optional[BookRetriever] = None


def get_retriever() -> BookRetriever:
    """Lazy getter to prevent eager lock acquisition on module import."""
    global _default_retriever
    if _default_retriever is None:
        _default_retriever = BookRetriever()
    return _default_retriever


def __getattr__(name: str) -> Any:
    """Provides backward-compatible lazy access to 'retriever'."""
    if name == "retriever":
        return get_retriever()
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


