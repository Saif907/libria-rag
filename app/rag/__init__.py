"""Public interfaces for chunking, storage, reranking, and retrieval.

Imports are lazy so a markdown-only workflow does not require the vector-store
or model-client dependencies to be imported at application startup.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.rag.markdown_chunker import MarkdownChunker
    from app.rag.pdf_chunker import PDFChunker
    from app.rag.reranker import BookReranker
    from app.rag.retriever import BookRetriever, LangChainBookRetriever
    from app.rag.vector_store import QdrantVectorStore

__all__ = [
    "BookReranker",
    "BookRetriever",
    "LangChainBookRetriever",
    "MarkdownChunker",
    "PDFChunker",
    "QdrantVectorStore",
]

_EXPORTS = {
    "BookReranker": ("app.rag.reranker", "BookReranker"),
    "BookRetriever": ("app.rag.retriever", "BookRetriever"),
    "LangChainBookRetriever": ("app.rag.retriever", "LangChainBookRetriever"),
    "MarkdownChunker": ("app.rag.markdown_chunker", "MarkdownChunker"),
    "PDFChunker": ("app.rag.pdf_chunker", "PDFChunker"),
    "QdrantVectorStore": ("app.rag.vector_store", "QdrantVectorStore"),
}


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute_name = _EXPORTS[name]
    except KeyError as error:
        raise AttributeError(f"module '{__name__}' has no attribute '{name}'") from error
    return getattr(import_module(module_name), attribute_name)
