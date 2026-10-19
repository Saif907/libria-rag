"""
End-to-End Book Ingestion and Indexing Service for Libria RAG.

Coordinates:
1. PDF conversion via Docling / Fast-path Markdown ingestion
2. SHA-256 hash deduplication to prevent redundant embedding costs
3. Multi-tenant chunking with user_id, is_public, and version tags
4. Dense + BM25 Sparse hybrid vector upsert to Qdrant Cloud
5. Atomic blue/green cleanup of outdated book versions
6. Supabase Storage artifact and catalog synchronization
"""

import asyncio
import hashlib
import logging
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid

from qdrant_client import models

from app.core.config import settings
from app.ingestion.docling_converter import DoclingPDFConverter
from app.rag.markdown_chunker import MarkdownChunker
from app.rag.vector_store import QdrantVectorStore
from app.schemas.book import (
    BookCatalogItem,
    BookFormat,
    IndexingJob,
    IndexingStatus,
    utc_now_iso,
)
from app.storage.supabase_storage import AsyncSupabaseStorageClient

logger = logging.getLogger(__name__)


def slugify(text: str) -> str:
    """Converts a title or filename into a clean URL-safe slug."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s-]", "", text)
    return re.sub(r"[-\s]+", "_", text)


class IndexingService:
    """
    Singleton service coordinating book ingestion, background task tracking,
    and multi-tenant Qdrant Cloud indexing.
    """

    def __init__(
        self,
        storage_client: Optional[AsyncSupabaseStorageClient] = None,
        docling_converter: Optional[DoclingPDFConverter] = None,
        chunker: Optional[MarkdownChunker] = None,
        vector_store: Optional[QdrantVectorStore] = None,
    ) -> None:
        self.storage = storage_client or AsyncSupabaseStorageClient()
        self.converter = docling_converter or DoclingPDFConverter(do_ocr=False)
        self.chunker = chunker or MarkdownChunker()
        self.vector_store = vector_store or QdrantVectorStore()
        
        # In-memory registry of live/recent background jobs (keyed by job_id)
        self._jobs: Dict[str, IndexingJob] = {}

    # -----------------------------------------------------------------
    # Job Registry
    # -----------------------------------------------------------------

    def create_job(
        self,
        book_id: str,
        user_id: str,
        file_name: str,
        file_type: str,
    ) -> IndexingJob:
        """Registers a new pending background indexing job."""
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        job = IndexingJob(
            job_id=job_id,
            book_id=book_id,
            user_id=user_id,
            file_name=file_name,
            file_type="pdf" if file_type.lower().endswith("pdf") else "md",
            status="in_progress",
            current_stage=IndexingStatus.NOT_INDEXED,
            progress_percent=5,
        )
        self._jobs[job_id] = job
        return job

    def get_job(self, job_id: str) -> Optional[IndexingJob]:
        """Fetches current status of a background job."""
        return self._jobs.get(job_id)

    def request_cancel(self, job_id: str) -> Optional[IndexingJob]:
        """
        Signals cancellation to an active or queued indexing job.
        Sets cancel_requested = True and switches status to 'cancelling'.
        The pipeline checkpoints will detect this, roll back uncommitted vectors,
        and mark the job as 'cancelled' with zero partial data.
        """
        job = self._jobs.get(job_id)
        if not job:
            return None
        if job.status in ("completed", "failed", "cancelled"):
            return job

        job.cancel_requested = True
        job.status = "cancelling"
        logger.info("[Job %s] Cancellation requested by client.", job_id)
        return job

    async def _rollback_uncommitted_version(self, book_id: str, version: int) -> None:
        """
        Atomically purges any chunks upserted to Qdrant for this specific uncommitted version.
        Guarantees that cancellation leaves zero partial or corrupted vectors in Qdrant,
        while keeping any previously indexed versions 100% intact.
        """
        try:
            await asyncio.to_thread(
                self.vector_store.client.delete,
                collection_name=self.vector_store.collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="book_id", match=models.MatchValue(value=book_id)
                            ),
                            models.FieldCondition(
                                key="doc_version", match=models.MatchValue(value=version)
                            ),
                        ]
                    )
                ),
            )
            logger.info("[%s] Successfully rolled back all uncommitted v%d vectors from Qdrant.", book_id, version)
        except Exception as rollback_err:
            logger.error("[%s] Error rolling back uncommitted v%d vectors: %s", book_id, version, rollback_err)

    # -----------------------------------------------------------------
    # Core Pipeline: Upload ➔ Docling/MD ➔ Chunk ➔ Qdrant ➔ Supabase
    # -----------------------------------------------------------------

    async def process_book_upload(
        self,
        job_id: str,
        file_bytes: bytes,
        file_name: str,
        title: str,
        author: str,
        categories: List[str],
        user_id: str,
        description: str = "",
        is_public: bool = False,
        force_reindex: bool = False,
        mode: str = "index",
    ) -> IndexingJob:
        """
        Executes the full asynchronous ingestion pipeline for an uploaded file.
        Supports:
          - mode='index': Docling parsing -> semantic chunking -> Qdrant Cloud hybrid upsert -> atomic version swap.
          - mode='attach_only': Archives PDF or Markdown directly to Supabase Storage without re-embedding ($0 cost).
        """
        job = self._jobs.get(job_id)
        if not job:
            job = self.create_job(slugify(title), user_id, file_name, file_name.split(".")[-1])

        start_time = time.perf_counter()
        book_id = job.book_id
        is_pdf = file_name.lower().endswith(".pdf")
        format_type = BookFormat.PDF if is_pdf else BookFormat.MARKDOWN

        logger.info(
            "Starting ingestion for book '%s' (Format: %s, Mode: %s, User: %s)",
            book_id,
            format_type,
            mode,
            user_id,
        )

        try:
            # ---------------------------------------------------------
            # Fast-path: Mode 'attach_only' (Option 3: Store file, skip re-embedding)
            # ---------------------------------------------------------
            if mode == "attach_only":
                job.current_stage = IndexingStatus.STORING
                job.progress_percent = 40
                logger.info("[%s] Mode 'attach_only' active. Archiving file without re-embedding.", book_id)

                book_dir = self.storage.book_dir(user_id, book_id)
                pdf_path = None
                md_path = None
                if is_pdf:
                    pdf_path = f"{book_dir}/original.pdf"
                    await self.storage.upload_file(pdf_path, file_bytes, content_type="application/pdf")
                else:
                    md_path = f"{book_dir}/content.md"
                    await self.storage.upload_text(md_path, file_bytes.decode("utf-8"))

                catalog = await self.storage.get_catalog(user_id)
                existing_item = next(
                    (b for b in catalog if b.get("book_id") == book_id or b.get("id") == book_id),
                    None,
                )

                if existing_item:
                    if is_pdf:
                        existing_item["has_pdf"] = True
                        existing_item["pdf_path"] = pdf_path
                        existing_item["pdf_size_bytes"] = len(file_bytes)
                    else:
                        existing_item["has_markdown"] = True
                        existing_item["markdown_path"] = md_path
                        existing_item["markdown_size_bytes"] = len(file_bytes)
                    existing_item["updated_at"] = utc_now_iso()
                    await self.storage.save_catalog(user_id, catalog)

                    job.version = int(existing_item.get("version", 1))
                    job.chunks_indexed = int(existing_item.get("chunks_count", 0))
                else:
                    catalog_item = BookCatalogItem(
                        book_id=book_id,
                        title=title,
                        author=author,
                        description=description,
                        categories=categories,
                        format="pdf" if is_pdf else "md",
                        has_pdf=is_pdf,
                        has_markdown=not is_pdf,
                        pdf_path=pdf_path,
                        markdown_path=md_path,
                        version=1,
                        indexing_status=IndexingStatus.NOT_INDEXED,
                        is_indexed=False,
                        chunks_count=0,
                        user_id=user_id,
                        is_public=is_public,
                    )
                    await self.storage.update_catalog_item(user_id, catalog_item)
                    job.version = 1
                    job.chunks_indexed = 0

                elapsed = round(time.perf_counter() - start_time, 2)
                job.status = "completed"
                job.current_stage = IndexingStatus.INDEXED
                job.progress_percent = 100
                job.completed_at = utc_now_iso()
                job.elapsed_seconds = elapsed
                logger.info("[%s] Successfully attached file in %.2fs ($0 embedding cost).", book_id, elapsed)
                return job

            # ---------------------------------------------------------
            # Stage 1: Text Extraction (Docling for PDF or Direct MD)
            # ---------------------------------------------------------
            markdown_content: str = ""

            if is_pdf:
                job.current_stage = IndexingStatus.PARSING_PDF
                job.progress_percent = 15
                logger.info("[%s] Parsing PDF via Docling...", book_id)

                # Write bytes to a secure temporary file for Docling
                with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp_pdf:
                    tmp_pdf.write(file_bytes)
                    tmp_pdf_path = Path(tmp_pdf.name)

                try:
                    markdown_content = await self.converter.aconvert(tmp_pdf_path)
                finally:
                    if tmp_pdf_path.exists():
                        tmp_pdf_path.unlink()
            else:
                job.current_stage = IndexingStatus.STORING
                job.progress_percent = 20
                logger.info("[%s] Fast-path: Reading Markdown directly...", book_id)
                markdown_content = file_bytes.decode("utf-8")

            # Compute content hash
            content_hash = hashlib.sha256(markdown_content.encode("utf-8")).hexdigest()

            # ---------------------------------------------------------
            # Stage 2: Deduplication Check & Version Calculation
            # ---------------------------------------------------------
            catalog = await self.storage.get_catalog(user_id)
            existing_book = next(
                (b for b in catalog if b.get("book_id") == book_id or b.get("id") == book_id),
                None,
            )
            
            existing_version = int(existing_book.get("version", 0)) if existing_book else 0
            existing_hash = existing_book.get("content_hash") if existing_book else None

            # Skip redundant re-embedding if content has not changed
            if existing_book and existing_hash == content_hash and not force_reindex:
                logger.info("[%s] Content hash matches existing v%d. Skipping re-embedding.", book_id, existing_version)
                job.status = "completed"
                job.current_stage = IndexingStatus.INDEXED
                job.progress_percent = 100
                job.skipped_duplicate = True
                job.version = existing_version
                job.chunks_indexed = int(existing_book.get("chunks_count", 0))
                job.completed_at = utc_now_iso()
                job.elapsed_seconds = round(time.perf_counter() - start_time, 2)
                return job

            new_version = existing_version + 1
            job.version = new_version

            # Checkpoint: Cancelled before storage / chunking
            if job.cancel_requested:
                logger.info("[%s] Job %s cancelled before storage/chunking.", book_id, job_id)
                job.status = "cancelled"
                job.current_stage = IndexingStatus.NOT_INDEXED
                job.progress_percent = 0
                job.completed_at = utc_now_iso()
                job.error_message = "Indexing was cancelled by user."
                return job

            # ---------------------------------------------------------
            # Stage 3: Store Raw Artifacts in Supabase Storage
            # ---------------------------------------------------------
            job.current_stage = IndexingStatus.STORING
            job.progress_percent = 35
            book_dir = self.storage.book_dir(user_id, book_id)

            pdf_path = None
            if is_pdf:
                pdf_storage_path = f"{book_dir}/original.pdf"
                await self.storage.upload_file(pdf_storage_path, file_bytes, content_type="application/pdf")
                pdf_path = pdf_storage_path

            md_storage_path = f"{book_dir}/content.md"
            await self.storage.upload_text(md_storage_path, markdown_content)

            # Checkpoint: Cancelled before chunking
            if job.cancel_requested:
                logger.info("[%s] Job %s cancelled before chunking.", book_id, job_id)
                job.status = "cancelled"
                job.current_stage = IndexingStatus.NOT_INDEXED
                job.progress_percent = 0
                job.completed_at = utc_now_iso()
                job.error_message = "Indexing was cancelled by user."
                return job

            # ---------------------------------------------------------
            # Stage 4: Hierarchical Chunking
            # ---------------------------------------------------------
            job.current_stage = IndexingStatus.CHUNKING
            job.progress_percent = 50
            logger.info("[%s] Chunking document for v%d...", book_id, new_version)

            chunks = self.chunker.chunk_text(
                markdown_text=markdown_content,
                book_id=book_id,
                title=title,
                author=author,
                categories=categories,
                extra_metadata={
                    "user_id": user_id,
                    "is_public": is_public,
                    "version": new_version,
                    "doc_version": new_version,
                    "content_hash": content_hash,
                },
            )

            if not chunks:
                raise RuntimeError("No chunks were produced from the document content.")

            total_tokens = sum(int(c.metadata.get("token_count", 0)) for c in chunks)
            logger.info("[%s] Generated %d chunks (%d tokens)", book_id, len(chunks), total_tokens)

            # Checkpoint: Cancelled before embedding
            if job.cancel_requested:
                logger.info("[%s] Job %s cancelled before embedding.", book_id, job_id)
                job.status = "cancelled"
                job.current_stage = IndexingStatus.NOT_INDEXED
                job.progress_percent = 0
                job.completed_at = utc_now_iso()
                job.error_message = "Indexing was cancelled by user."
                return job

            # ---------------------------------------------------------
            # Stage 5: Hybrid Vector Upsert to Qdrant Cloud (Batched with Rollback Guard)
            # ---------------------------------------------------------
            job.current_stage = IndexingStatus.EMBEDDING
            job.progress_percent = 70
            logger.info("[%s] Upserting %d chunks to Qdrant Cloud in batches...", book_id, len(chunks))

            batch_size = 64
            upserted_count = 0
            for start_idx in range(0, len(chunks), batch_size):
                if job.cancel_requested:
                    logger.warning(
                        "[%s] Cancellation detected during vector upsert (batch %d). Rolling back uncommitted vectors...",
                        book_id,
                        (start_idx // batch_size) + 1,
                    )
                    await self._rollback_uncommitted_version(book_id, new_version)
                    job.status = "cancelled"
                    job.current_stage = IndexingStatus.NOT_INDEXED
                    job.progress_percent = 0
                    job.completed_at = utc_now_iso()
                    job.error_message = "Indexing was cancelled by user. Partial vectors were rolled back."
                    return job

                batch = chunks[start_idx : start_idx + batch_size]
                batch_count = await asyncio.to_thread(
                    self.vector_store.upsert_chunks, batch, batch_size=batch_size
                )
                upserted_count += batch_count
                job.progress_percent = 70 + int(18 * (start_idx + len(batch)) / len(chunks))

            logger.info("[%s] Successfully upserted %d points to Qdrant Cloud", book_id, upserted_count)

            # Checkpoint: Cancelled before commit
            if job.cancel_requested:
                logger.warning("[%s] Cancellation detected before catalog commit. Rolling back...", book_id)
                await self._rollback_uncommitted_version(book_id, new_version)
                job.status = "cancelled"
                job.current_stage = IndexingStatus.NOT_INDEXED
                job.progress_percent = 0
                job.completed_at = utc_now_iso()
                job.error_message = "Indexing was cancelled by user before committing."
                return job

            # ---------------------------------------------------------
            # Stage 6: Atomic Old-Version Purge (Blue/Green Cleanup)
            # ---------------------------------------------------------
            if new_version > 1:
                logger.info("[%s] Purging outdated chunks from version < %d...", book_id, new_version)
                try:
                    await asyncio.to_thread(
                        self.vector_store.client.delete,
                        collection_name=self.vector_store.collection_name,
                        points_selector=models.FilterSelector(
                            filter=models.Filter(
                                must=[
                                    models.FieldCondition(
                                        key="book_id", match=models.MatchValue(value=book_id)
                                    ),
                                    models.FieldCondition(
                                        key="doc_version", range=models.Range(lt=new_version)
                                    ),
                                ]
                            )
                        ),
                    )
                    logger.info("[%s] Cleaned up legacy version chunks successfully.", book_id)
                except Exception as purge_err:
                    logger.warning("[%s] Failed to purge older chunks: %s", book_id, purge_err)

            # ---------------------------------------------------------
            # Stage 7: Update Supabase Master Catalog
            # ---------------------------------------------------------
            job.current_stage = IndexingStatus.STORING
            job.progress_percent = 90

            catalog_item = BookCatalogItem(
                book_id=book_id,
                title=title,
                author=author,
                description=description,
                categories=categories,
                format="pdf" if is_pdf else "md",
                has_pdf=is_pdf,
                has_markdown=True,
                pdf_path=pdf_path,
                markdown_path=md_storage_path,
                version=new_version,
                content_hash=content_hash,
                indexing_status=IndexingStatus.INDEXED,
                is_indexed=True,
                chunks_count=upserted_count,
                user_id=user_id,
                is_public=is_public,
                last_indexed_at=utc_now_iso(),
            )
            await self.storage.update_catalog_item(user_id, catalog_item)

            # ---------------------------------------------------------
            # Completion
            # ---------------------------------------------------------
            elapsed = round(time.perf_counter() - start_time, 2)
            job.status = "completed"
            job.current_stage = IndexingStatus.INDEXED
            job.progress_percent = 100
            job.chunks_indexed = upserted_count
            job.total_tokens = total_tokens
            job.completed_at = utc_now_iso()
            job.elapsed_seconds = elapsed

            logger.info("🎉 Ingestion complete for '%s' in %.2fs!", book_id, elapsed)
            return job

        except Exception as e:
            logger.exception("Ingestion failed for book '%s': %s", book_id, str(e))
            job.status = "failed"
            job.current_stage = IndexingStatus.FAILED
            job.error_message = str(e)
            job.completed_at = utc_now_iso()
            job.elapsed_seconds = round(time.perf_counter() - start_time, 2)
            return job
