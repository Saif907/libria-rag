"""
FastAPI router for Book Upload, Indexing Jobs, and Catalog Management.
"""

import asyncio
import json
import logging
from typing import List, Optional
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile, status

from app.core.config import settings
from app.schemas.book import (
    BookCatalogItem,
    BookIndexRequest,
    BookListResponse,
    BookUploadResponse,
    IndexingJob,
    IndexingStatus,
)
from app.services.indexing_service import IndexingService, slugify

logger = logging.getLogger(__name__)

router = APIRouter()

# Shared singleton indexing service instance (lazy loaded to prevent blocking startup)
_indexing_service: Optional[IndexingService] = None


def get_indexing_service() -> IndexingService:
    """Lazy-initializes IndexingService to keep API startup sub-second."""
    global _indexing_service
    if _indexing_service is None:
        _indexing_service = IndexingService()
    return _indexing_service


class _IndexingServiceProxy:
    """Transparent proxy delegating attributes to the lazy IndexingService singleton."""

    def __getattr__(self, name: str):
        return getattr(get_indexing_service(), name)


indexing_service = _IndexingServiceProxy()

DEFAULT_USER_ID = "0495ddf4-f683-4205-9ba9-6375329b0cc4"


# =====================================================================
# 1. Upload & Index New Book (Multipart Async Endpoint)
# =====================================================================

@router.post(
    "/upload",
    response_model=BookUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload a PDF or Markdown book and enqueue background indexing",
)
async def upload_book(
    file: UploadFile = File(..., description="PDF or Markdown document file"),
    title: str = Form(..., description="Full title of the book"),
    author: str = Form(default="Unknown Author", description="Author(s)"),
    categories: str = Form(
        default="general",
        description="Comma-separated or JSON list of categories (e.g. 'productivity, habits')",
    ),
    description: str = Form(default="", description="Book summary or synopsis"),
    is_public: bool = Form(default=True, description="Make available in global library"),
    force_reindex: bool = Form(default=False, description="Bypass hash deduplication"),
    mode: str = Form(
        default="index",
        description="Ingestion mode: 'index' (default, Docling+Qdrant) or 'attach_only' (store PDF/MD without re-embedding)",
    ),
    user_id: Optional[str] = Form(default=None, description="Owner user UID"),
) -> BookUploadResponse:
    """
    Receives a PDF or Markdown file, immediately returns 202 Accepted with a job ID,
    and processes the document asynchronously in the background.
    """
    filename = file.filename or "uploaded_book.pdf"
    ext = filename.lower().split(".")[-1]
    if ext not in ["pdf", "md", "markdown"]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '.{ext}'. Only PDF and Markdown are supported.",
        )

    # Parse categories list
    parsed_categories: List[str] = []
    if categories.startswith("["):
        try:
            parsed_categories = json.loads(categories)
        except Exception:
            parsed_categories = [c.strip() for c in categories.split(",") if c.strip()]
    else:
        parsed_categories = [c.strip() for c in categories.split(",") if c.strip()]

    target_user_id = user_id or DEFAULT_USER_ID
    book_slug = slugify(f"{title}_by_{author}" if author != "Unknown Author" else title)

    # Read uploaded file bytes into memory
    file_bytes = await file.read()
    if len(file_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty (0 bytes).",
        )

    # Register the background job
    job = indexing_service.create_job(
        book_id=book_slug,
        user_id=target_user_id,
        file_name=filename,
        file_type="pdf" if ext == "pdf" else "md",
    )

    # Enqueue background processing as a non-blocking asyncio Task
    asyncio.create_task(
        indexing_service.process_book_upload(
            job_id=job.job_id,
            file_bytes=file_bytes,
            file_name=filename,
            title=title,
            author=author,
            categories=parsed_categories,
            user_id=target_user_id,
            description=description,
            is_public=is_public,
            force_reindex=force_reindex,
            mode=mode,
        )
    )

    return BookUploadResponse(
        job_id=job.job_id,
        book_id=book_slug,
        status="queued",
        current_stage="parsing_pdf" if ext == "pdf" else "storing",
        message=f"Book '{title}' accepted for processing. Check progress via the poll URL.",
        poll_url=f"/api/v1/books/jobs/{job.job_id}",
    )


# =====================================================================
# 2. Trigger Indexing for Existing Book in Supabase Storage
# =====================================================================

@router.post(
    "/{book_id}/index",
    response_model=BookUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Index an existing book already stored in Supabase Storage",
)
async def index_existing_book(
    book_id: str,
    payload: BookIndexRequest,
    user_id: Optional[str] = Query(default=None),
) -> BookUploadResponse:
    """
    On-demand indexing trigger for books already present in Supabase Storage.
    Fetches content.md (or original.pdf) directly from the bucket and embeds into Qdrant Cloud.
    """
    target_user_id = user_id or DEFAULT_USER_ID
    book_dir = indexing_service.storage.book_dir(target_user_id, book_id)

    # Check which file is available in Supabase
    has_md = await indexing_service.storage.file_exists(f"{book_dir}/content.md")
    has_pdf = await indexing_service.storage.file_exists(f"{book_dir}/original.pdf")

    if not has_md and not has_pdf:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Book '{book_id}' has no content.md or original.pdf in Supabase Storage.",
        )

    # Lookup existing metadata from catalog
    catalog = await indexing_service.storage.get_catalog(target_user_id)
    book_meta = next((b for b in catalog if b.get("book_id") == book_id), {})

    title = book_meta.get("title", book_id.replace("_", " ").title())
    author = book_meta.get("author", "Unknown Author")
    categories = book_meta.get("categories", ["general"])

    # Download content bytes
    if has_md:
        file_bytes = await indexing_service.storage.download_file(f"{book_dir}/content.md")
        file_name = f"{book_id}.md"
    else:
        file_bytes = await indexing_service.storage.download_file(f"{book_dir}/original.pdf")
        file_name = f"{book_id}.pdf"

    job = indexing_service.create_job(
        book_id=book_id,
        user_id=target_user_id,
        file_name=file_name,
        file_type="md" if has_md else "pdf",
    )

    # Enqueue background processing as a non-blocking asyncio Task
    asyncio.create_task(
        indexing_service.process_book_upload(
            job_id=job.job_id,
            file_bytes=file_bytes,
            file_name=file_name,
            title=title,
            author=author,
            categories=categories,
            user_id=target_user_id,
            description=book_meta.get("description", ""),
            is_public=book_meta.get("is_public", True),
            force_reindex=payload.force_reindex,
        )
    )

    return BookUploadResponse(
        job_id=job.job_id,
        book_id=book_id,
        status="queued",
        current_stage="chunking" if has_md else "parsing_pdf",
        message=f"Indexing job queued for '{title}'.",
        poll_url=f"/api/v1/books/jobs/{job.job_id}",
    )


# =====================================================================
# 3. Poll Background Job Progress
# =====================================================================

@router.get(
    "/jobs/{job_id}",
    response_model=IndexingJob,
    summary="Get the live progress and terminal outcome of an indexing job",
)
async def get_job_status(job_id: str) -> IndexingJob:
    """
    Returns real-time indexing status for UI progress bars:
    - parsing_pdf ➔ storing ➔ chunking ➔ embedding ➔ indexed
    """
    job = indexing_service.get_job(job_id)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job with ID '{job_id}' not found.",
        )
    return job


@router.post(
    "/jobs/{job_id}/cancel",
    response_model=IndexingJob,
    summary="Request atomic cancellation and rollback of an active indexing job",
)
async def cancel_job(job_id: str) -> IndexingJob:
    """
    Signals the background indexing worker to abort pipeline execution.
    Triggers an atomic rollback that purges any uncommitted vector embeddings
    from Qdrant Cloud and leaves existing catalog data and older versions intact.
    """
    job = indexing_service.request_cancel(job_id)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job with ID '{job_id}' not found.",
        )
    return job


# =====================================================================
# 4. List Books with Verified Indexing Status
# =====================================================================

@router.get(
    "",
    response_model=BookListResponse,
    summary="List all books with verified indexing status and vector counts",
)
async def list_books(
    user_id: Optional[str] = Query(default=None),
    category: Optional[str] = Query(default=None),
) -> BookListResponse:
    """
    Returns all catalog books for the user with live ground truth:
    - is_indexed boolean
    - chunks_count in Qdrant Cloud
    - active version number
    """
    target_user_id = user_id or DEFAULT_USER_ID
    raw_catalog = await indexing_service.storage.get_catalog(target_user_id)

    books: List[BookCatalogItem] = []
    for item in raw_catalog:
        if category and category.lower() not in [c.lower() for c in item.get("categories", [])]:
            continue
        try:
            books.append(BookCatalogItem(**item))
        except Exception:
            # Fallback parsing if extra/missing fields
            books.append(
                BookCatalogItem(
                    book_id=item.get("book_id") or item.get("id", "unknown"),
                    title=item.get("title", "Untitled"),
                    author=item.get("author", "Unknown"),
                    description=item.get("description", ""),
                    categories=item.get("categories", []),
                    format=item.get("format", "md"),
                    has_pdf=item.get("has_pdf", False),
                    has_markdown=item.get("has_markdown", True),
                    version=item.get("version", 1),
                    indexing_status=IndexingStatus(item.get("indexing_status", "indexed")),
                    is_indexed=item.get("is_indexed", True),
                    chunks_count=item.get("chunks_count", 0),
                    user_id=target_user_id,
                )
            )

    return BookListResponse(total_count=len(books), books=books)


# =====================================================================
# 5. Get Single Book Detail
# =====================================================================

@router.get(
    "/{book_id}",
    response_model=BookCatalogItem,
    summary="Get details and indexing status for a single book",
)
async def get_book(
    book_id: str,
    user_id: Optional[str] = Query(default=None),
) -> BookCatalogItem:
    """Fetches details, version, and chunk count for a specific book."""
    target_user_id = user_id or DEFAULT_USER_ID
    catalog = await indexing_service.storage.get_catalog(target_user_id)
    book = next((b for b in catalog if (b.get("book_id") or b.get("id")) == book_id), None)

    if not book:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Book '{book_id}' not found in catalog.",
        )

    return BookCatalogItem(**book)
