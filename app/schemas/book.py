"""
Data schemas for Book Entities, Multi-Tenant Metadata, Version Tracking,
and Background Ingestion Jobs in Libria RAG.
"""

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    """Returns current UTC timestamp in ISO 8601 format."""
    return datetime.now(timezone.utc).isoformat()


# =====================================================================
# Enums
# =====================================================================

class BookFormat(str, Enum):
    """Supported raw file formats."""
    PDF = "pdf"
    MARKDOWN = "md"


class IndexingStatus(str, Enum):
    """Discrete lifecycle states for a book's vector index."""
    NOT_INDEXED = "not_indexed"
    PARSING_PDF = "parsing_pdf"
    STORING = "storing"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    INDEXED = "indexed"
    FAILED = "failed"


# =====================================================================
# Book Entity & Version Metadata
# =====================================================================

class BookMetadata(BaseModel):
    """Core book metadata representing the published work and ownership."""
    book_id: str = Field(..., description="Normalized URL-safe slug (e.g. 'atomic_habits_by_james_clear')")
    title: str = Field(..., description="Full book title")
    author: str = Field(default="Unknown Author", description="Author(s) of the book")
    description: str = Field(default="", description="Summary and core themes of the book")
    categories: List[str] = Field(default_factory=list, description="Self-development categories/tags")
    published_date: Optional[str] = Field(default=None, description="Publication year or ISO date")
    format: BookFormat = Field(default=BookFormat.MARKDOWN, description="Original uploaded format")
    user_id: str = Field(..., description="Owner user UID (multi-tenant boundary)")
    is_public: bool = Field(default=False, description="Whether available in global library")


class BookVersionRecord(BaseModel):
    """Tracks version history, content hash deduplication, and vector status."""
    version: int = Field(default=1, ge=1, description="Incremental version number (v1, v2...)")
    content_hash: str = Field(
        default="",
        description="SHA-256 hash of the markdown text to prevent redundant embedding runs",
    )
    indexing_status: IndexingStatus = Field(
        default=IndexingStatus.NOT_INDEXED,
        description="Current state in the indexing pipeline",
    )
    chunks_count: int = Field(default=0, ge=0, description="Number of vector points active in Qdrant Cloud")
    total_tokens: int = Field(default=0, ge=0, description="Total tokens embedded across all chunks")
    last_indexed_at: Optional[str] = Field(default=None, description="ISO timestamp of last successful indexing")
    indexing_error: Optional[str] = Field(default=None, description="Error message if indexing failed")


class BookCatalogItem(BaseModel):
    """
    Complete consolidated representation of a book in the catalog.
    Used by both the backend API and frontend library views.
    """
    book_id: str
    title: str
    author: str
    description: str = ""
    categories: List[str] = Field(default_factory=list)
    format: str = "md"
    has_pdf: bool = False
    has_markdown: bool = False
    pdf_path: Optional[str] = None
    markdown_path: Optional[str] = None
    version: int = 1
    content_hash: Optional[str] = None
    indexing_status: IndexingStatus = IndexingStatus.NOT_INDEXED
    is_indexed: bool = False
    chunks_count: int = 0
    user_id: str
    is_public: bool = False
    last_indexed_at: Optional[str] = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


# =====================================================================
# Background Job & API Request/Response Schemas
# =====================================================================

class IndexingJob(BaseModel):
    """Live state tracking for an asynchronous indexing background task."""
    job_id: str = Field(..., description="Unique job identifier (e.g. 'job_01j7abc123')")
    book_id: str = Field(..., description="Target book slug")
    user_id: str = Field(..., description="Owner user UID")
    file_name: str = Field(..., description="Uploaded file name")
    file_type: Literal["pdf", "md"]
    status: Literal["queued", "in_progress", "completed", "failed", "cancelling", "cancelled"] = "queued"
    current_stage: IndexingStatus = IndexingStatus.NOT_INDEXED
    progress_percent: int = Field(default=0, ge=0, le=100)
    chunks_indexed: int = 0
    total_tokens: int = 0
    version: int = 1
    cancel_requested: bool = Field(
        default=False,
        description="True if client requested cancellation and atomic rollback",
    )
    skipped_duplicate: bool = Field(
        default=False,
        description="True if identical content_hash already existed (saved embedding tokens)",
    )
    error_message: Optional[str] = None
    started_at: str = Field(default_factory=utc_now_iso)
    completed_at: Optional[str] = None
    elapsed_seconds: Optional[float] = None


class BookUploadResponse(BaseModel):
    """Immediate response returned when a file upload is accepted."""
    job_id: str
    book_id: str
    status: str = "queued"
    current_stage: str = "parsing_pdf"
    message: str
    poll_url: str


class BookIndexRequest(BaseModel):
    """Request payload to trigger indexing for an existing book in Supabase."""
    force_reindex: bool = Field(
        default=False,
        description="If True, bypasses hash deduplication and forces re-embedding",
    )


class BookListResponse(BaseModel):
    """Paginated or complete list of books with verified indexing status."""
    total_count: int
    books: List[BookCatalogItem]
