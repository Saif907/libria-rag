from typing import Any, List, Optional, Type, Union
from langchain_core.callbacks import AsyncCallbackManagerForToolRun, CallbackManagerForToolRun
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ConfigDict, Field
from app.rag.retriever import BookRetriever, SearchBooksInput, get_retriever
from app.rag.vector_store import QdrantVectorStore
from app.schemas.rag_schemas import RAGSearchResult
from app.rag.context_resolver import ContextResolver


class BookSearchTool(BaseTool):
    """
    Production-grade agent tool for searching the verified self-development book library.
    
    Adheres to SOLID principles:
    - SRP: Dedicated exclusively to book search execution & context formatting.
    - OCP: Extensible via constructor parameter overrides (e.g. custom retriever/models).
    - LSP: Fully substitutable anywhere a LangChain BaseTool is expected.
    """
    name: str = "search_books"
    description: str = (
        "Search verified self-development, productivity, psychology, and personal finance books. "
        "Returns authoritative excerpts, section takeaways, author citations, and relevance scores. "
        "Use this tool whenever the user asks for actionable advice, principles, techniques, or summaries from books."
    )
    args_schema: Type[SearchBooksInput] = SearchBooksInput
    # Injected dependency (defaults to lazy singleton getter)
    retriever: Any = Field(default_factory=get_retriever)
    # Allow custom non-Pydantic types like BookRetriever
    model_config = ConfigDict(arbitrary_types_allowed=True)


    def _run(
        self,
        query: str,
        top_k: int = 5,
        category_filter: Optional[Union[str, List[str]]] = None,
        book_filter: Optional[Union[str, List[str]]] = None,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
    
        """
        Synchronous tool execution (used in sync scripts and evaluation pipelines).
        """

        results = self.retriever.retrieve(
            query=query,
            top_k=top_k,
            category_filter=category_filter,
            book_filter=book_filter,
        )

        return self.retriever.format_context(results)


    async def _arun(
        self,
        query: str,
        top_k: int = 5,
        category_filter: Optional[Union[str, List[str]]] = None,
        book_filter: Optional[Union[str, List[str]]] = None,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> str:
        """
        Asynchronous non-blocking tool execution (used in FastAPI & LangGraph workflows).
        """
        results = await self.retriever.aretrieve(
            query=query,
            top_k=top_k,
            category_filter=category_filter,
            book_filter=book_filter,
        )
        return self.retriever.format_context(results)


class KeywordSearchBooksInput(BaseModel):
    """Input parameters for direct keyword / exact phrase book search."""
    query: str = Field(
        ...,
        description="The exact keywords, principle name, law, formula, or quote to find (e.g. 'Two-Minute Rule', 'Parkinson's Law', 'Eisenhower Matrix').",
    )
    book_filter: Optional[Union[str, List[str]]] = Field(
        default=None,
        description=(
            "Book filtering scope: "
            "1. Pass a single book ID string (e.g. 'atomic_habits') to search ONE book. "
            "2. Pass a list of book IDs (e.g. ['atomic_habits', 'deep_work']) to search MULTIPLE books. "
            "3. Leave null/omitted to search across ALL books in the library."
        ),
    )
    category_filter: Optional[Union[str, List[str]]] = Field(
        default=None,
        description="Optional category or categories to filter books by (e.g. 'productivity', or ['productivity', 'habits']).",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of matching book excerpts to return (default: 5).",
    )
# =============================================================================
# 2. KEYWORD SEARCH TOOL CLASS (OOP)
# =============================================================================
class BookKeywordSearchTool(BaseTool):
    """
    Direct lexical / BM25 keyword search tool for the book library.
    Enables agents to retrieve exact quotes, chapter headings, and specific rules
    without dense embedding noise or reranker latency.
    """
    name: str = "keyword_search_books"
    description: str = (
        "Search books for exact keywords, principles, laws, formulas, author quotes, or chapter headings. "
        "Can target a single book (e.g. when reading in the reader), multiple tagged books (e.g. @atomic_habits), "
        "or the entire library. "
        "Use this tool when looking for specific terminology rather than broad conceptual questions."
    )
    args_schema: Type[KeywordSearchBooksInput] = KeywordSearchBooksInput
    # Injected vector store dependency
    vector_store: Any = Field(default_factory=QdrantVectorStore)
    model_config = ConfigDict(arbitrary_types_allowed=True)


    @staticmethod
    def _format_results(results: List[RAGSearchResult]) -> str:
        """Formats matched keyword chunks into clean markdown context with citations."""
        if not results:
            return "No matching book excerpts found for the specified keywords."
        context_blocks = []
        for i, item in enumerate(results, 1):
            book = item.metadata.get("title") or item.metadata.get("book_id", "Unknown Book")
            author = item.metadata.get("author", "Unknown Author")
            section = item.metadata.get("section_path") or item.metadata.get("section", "General")
            score = item.score
            header = f"### [Keyword Match {i}] {book} by {author} | Section: {section} (BM25 Score: {score:.2f})"
            context_blocks.append(f"{header}\n\n{item.page_content.strip()}")
        return "\n\n---\n\n".join(context_blocks)


    def _run(
        self,
        query: str,
        book_filter: Optional[Union[str, List[str]]] = None,
        category_filter: Optional[Union[str, List[str]]] = None,
        top_k: int = 5,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        """Synchronous tool execution."""
        results = self.vector_store.search_keyword(
            query=query,
            top_k=top_k,
            book_filter=book_filter,
            category_filter=category_filter,
        )
        return self._format_results(results)


    async def _arun(
        self,
        query: str,
        book_filter: Optional[Union[str, List[str]]] = None,
        category_filter: Optional[Union[str, List[str]]] = None,
        top_k: int = 5,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> str:
        """Asynchronous non-blocking tool execution."""
        results = await self.vector_store.asearch_keyword(
            query=query,
            top_k=top_k,
            book_filter=book_filter,
            category_filter=category_filter,
        )
        return self._format_results(results)


class ExpandChunkContextInput(BaseModel):
    """Input parameters for retrieving neighboring book chunks."""
    chunk_id: str = Field(
        ...,
        description="The exact chunk_id to expand (e.g. 'atomic_habits_chunk_42'), as seen in search results.",
    )
    before: int = Field(
        default=1,
        ge=0,
        le=3,
        description="Number of preceding chunks to fetch (default: 1, max: 3).",
    )
    after: int = Field(
        default=1,
        ge=0,
        le=3,
        description="Number of subsequent chunks to fetch (default: 1, max: 3).",
    )

    
class ExpandChunkContextTool(BaseTool):
    """
    Progressive context expansion tool for resolving cut-off sentences and reading surrounding passages.
    """
    name: str = "get_chunk_neighbors"
    description: str = (
        "Retrieve preceding and succeeding chunks for a specific chunk_id from the same book. "
        "Use this tool when a search excerpt cuts off mid-sentence, references steps/rules in subsequent paragraphs, "
        "or when you need broader context around a key quote."
    )
    args_schema: Type[ExpandChunkContextInput] = ExpandChunkContextInput
    # Injected resolver dependency
    resolver: Any = Field(default_factory=ContextResolver)
    model_config = ConfigDict(arbitrary_types_allowed=True)

    
    def _run(
        self,
        chunk_id: str,
        before: int = 1,
        after: int = 1,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ):
        """Synchronous neighbor retrieval."""
        chunks = self.resolver.get_neighbors(chunk_id=chunk_id, before=before, after=after)
        return self.resolver.format_expanded_context(chunks, center_chunk_id=chunk_id)


    async def _arun(
        self,
        chunk_id: str,
        before: int = 1,
        after: int = 1,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ):
        """Asynchronous non-blocking neighbor retrieval."""
        chunks = await self.resolver.aget_neighbors(chunk_id=chunk_id, before=before, after=after)
        return self.resolver.format_expanded_context(chunks, center_chunk_id=chunk_id)