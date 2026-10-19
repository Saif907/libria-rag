from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field


class BookMetadata(BaseModel):
    """Metadata schema representing book properties from book_categories.json."""
    title: str = Field(default="Unknown Title", description="Full title of the book")
    author: str = Field(default="Unknown Author", description="Author(s) of the book")
    published_date: Optional[str] = Field(default=None, description="Publication date or year")
    format: str = Field(default="md", description="Document format (e.g., md)")
    categories: List[str] = Field(default_factory=list, description="Self-development categories")
    description: str = Field(default="", description="Summary and core themes of the book")


class StreamedDocument(BaseModel):
    """Standard Data Transfer Object (DTO) for a book streamed from GCS."""
    filename: str = Field(..., description="Filename in GCS (e.g., 'atomic_habits_by_james_clear.md')")
    book_id: str = Field(..., description="Normalized book slug without file extension")
    content: str = Field(..., description="Raw Markdown text content")
    size_bytes: int = Field(..., description="Document size in bytes")
    gcs_uri: str = Field(..., description="Full GCS URI (gs://bucket/prefix/file.md)")
    etag: Optional[str] = Field(default=None, description="GCS object ETag for version tracking")
    metadata: BookMetadata = Field(default_factory=BookMetadata, description="Domain metadata")


class RAGChunk(BaseModel):
    chunk_id: str = Field(..., description="Unique chunk ID (e.g., hash or msg_id_chunk_0)")
    page_content: str = Field(..., description="Header-formatted text block embedded into vector DB")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Rich payload metadata for Qdrant filtering")


class RAGQueryRequest(BaseModel):
    query: str = Field(..., description="User question or search query")
    top_k: int = Field(default=5, description="Number of vector results to retrieve")
    category_filter: Optional[str] = Field(default=None, description="Filter by book category (e.g. productivity)")
    book_filter: Optional[str] = Field(default=None, description="Filter by specific book ID")


class RAGSearchResult(BaseModel):
    score: float = Field(..., description="Cosine similarity score (0.0 to 1.0)")
    chunk_id: str
    page_content: str
    metadata: Dict[str, Any]


class RAGQueryResponse(BaseModel):
    query: str
    answer: str
    sources: List[Dict[str, Any]] = Field(default_factory=list)
