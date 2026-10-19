import argparse
import logging
import sys
import time
from typing import List, Literal, Optional
from pydantic import BaseModel, Field

from app.ingestion.gcs_streamer import GCSStreamer, GCSStreamerError
from app.rag.markdown_chunker import MarkdownChunker
from app.rag.vector_store import QdrantVectorStore
from app.schemas.rag_schemas import StreamedDocument

logger = logging.getLogger(__name__)


class BookIngestionResult(BaseModel):
    """Telemetry report for a single book ingestion."""
    book_id: str
    title: str
    chunks_count: int = 0
    total_tokens: int = 0
    status: Literal["pending", "success", "failed"] = Field(
        default="pending", description="Terminal outcome for this document"
    )
    error_message: Optional[str] = None


class PipelineSummary(BaseModel):
    """Aggregate telemetry report for an entire ingestion run."""
    status: Literal["success", "partial_success", "failed"] = "success"
    fatal_error: Optional[str] = None
    total_books_attempted: int = 0
    total_books_succeeded: int = 0
    total_books_failed: int = 0
    total_chunks_indexed: int = 0
    elapsed_seconds: float = 0.0
    results: List[BookIngestionResult] = Field(default_factory=list)


class IndexingPipeline:
    """
    Production-grade end-to-end RAG indexing pipeline.
    
    Coordinates:
      GCSStreamer (Cloud Data Stream) 
        ──> MarkdownChunker (Sanitization + Hierarchical Chunking)
        ──> QdrantVectorStore (Dual Dense + BM25 Embedding Upsert)
    """

    def __init__(
        self,
        streamer: Optional[GCSStreamer] = None,
        chunker: Optional[MarkdownChunker] = None,
        vector_store: Optional[QdrantVectorStore] = None,
    ):
        logger.info("Initializing IndexingPipeline components...")
        self.streamer = streamer or GCSStreamer()
        self.chunker = chunker or MarkdownChunker()
        self.vector_store = vector_store or QdrantVectorStore()

    @staticmethod
    def _validate_batch_size(batch_size: int) -> None:
        """Reject invalid values before they can cause a stalled range loop."""
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")

    @staticmethod
    def _finalize_summary(summary: PipelineSummary) -> None:
        """Derive a machine-readable terminal status from the run outcome."""
        if summary.fatal_error:
            summary.status = "partial_success" if summary.total_books_succeeded else "failed"
        elif summary.total_books_failed:
            summary.status = "partial_success" if summary.total_books_succeeded else "failed"
        else:
            summary.status = "success"

    def index_document(self, doc: StreamedDocument, batch_size: int = 64) -> BookIngestionResult:
        """
        Processes and indexes a single StreamedDocument into Qdrant.
        """
        self._validate_batch_size(batch_size)
        book_title = doc.metadata.title or doc.book_id
        logger.info("Starting ingestion for book '%s' (%s)...", doc.book_id, book_title)

        try:
            # 1. Sanitize and chunk document
            chunks = self.chunker.chunk(doc)
            if not chunks:
                logger.warning("No chunks generated for book: %s", doc.book_id)
                return BookIngestionResult(
                    book_id=doc.book_id,
                    title=book_title,
                    chunks_count=0,
                    status="failed",
                    error_message="Zero chunks generated after preprocessing.",
                )

            total_tokens = sum(int(c.metadata.get("token_count", 0)) for c in chunks)

            # 2. Upsert into Qdrant (Dense + Sparse BM25)
            upserted_count = self.vector_store.upsert_chunks(chunks, batch_size=batch_size)
            if upserted_count != len(chunks):
                raise RuntimeError(
                    f"Vector store acknowledged {upserted_count} of {len(chunks)} chunks. "
                    "The document may not be fully indexed."
                )

            logger.info("Successfully indexed '%s': %d chunks (%d tokens).", doc.book_id, upserted_count, total_tokens)
            return BookIngestionResult(
                book_id=doc.book_id,
                title=book_title,
                chunks_count=upserted_count,
                total_tokens=total_tokens,
                status="success",
            )

        except Exception as e:
            logger.exception("Failed to index book '%s': %s", doc.book_id, str(e))
            return BookIngestionResult(
                book_id=doc.book_id,
                title=book_title,
                chunks_count=0,
                status="failed",
                error_message=str(e),
            )

    def index_single_book(self, filename: str, batch_size: int = 64) -> BookIngestionResult:
        """
        Fetches a specific book from GCS by filename and indexes it.
        """
        self._validate_batch_size(batch_size)
        try:
            doc = self.streamer.get_document(filename)
        except Exception as error:
            logger.exception("Failed to fetch book '%s' from GCS", filename)
            return BookIngestionResult(
                book_id=filename,
                title=filename,
                chunks_count=0,
                status="failed",
                error_message=f"Could not fetch document from GCS: {error}",
            )

        if not doc:
            return BookIngestionResult(
                book_id=filename,
                title=filename,
                chunks_count=0,
                status="failed",
                error_message=f"File '{filename}' not found in GCS bucket.",
            )
        return self.index_document(doc, batch_size=batch_size)

    def index_all(
        self,
        target_categories: Optional[List[str]] = None,
        target_books: Optional[List[str]] = None,
        batch_size: int = 64,
    ) -> PipelineSummary:
        """
        Streams and indexes all matching books from GCS with comprehensive error isolation.
        """
        self._validate_batch_size(batch_size)
        start_time = time.perf_counter()
        summary = PipelineSummary()

        logger.info(
            "Starting batch indexing run (Categories: %s, Target Books: %s)...",
            target_categories,
            target_books,
        )

        try:
            document_stream = self.streamer.stream_documents(
                target_categories=target_categories,
                target_books=target_books,
            )

            for doc in document_stream:
                summary.total_books_attempted += 1
                result = self.index_document(doc, batch_size=batch_size)
                summary.results.append(result)

                if result.status == "success":
                    summary.total_books_succeeded += 1
                    summary.total_chunks_indexed += result.chunks_count
                else:
                    summary.total_books_failed += 1

        except GCSStreamerError as e:
            logger.critical("Fatal GCS streaming error during pipeline execution: %s", e)
            summary.fatal_error = f"GCS streaming failed: {e}"
        except Exception as e:
            logger.exception("Unexpected error during pipeline execution: %s", e)
            summary.fatal_error = f"Unexpected pipeline error: {e}"

        summary.elapsed_seconds = round(time.perf_counter() - start_time, 2)
        self._finalize_summary(summary)
        if not summary.total_books_attempted and not summary.fatal_error:
            logger.warning("No documents matched the requested ingestion filters.")
        logger.info(
            "Indexing run completed with status '%s' in %.2fs. Succeeded: %d, Failed: %d, Total Chunks: %d.",
            summary.status,
            summary.elapsed_seconds,
            summary.total_books_succeeded,
            summary.total_books_failed,
            summary.total_chunks_indexed,
        )
        return summary

    def close(self) -> None:
        """Release resources held by pipeline components, including local Qdrant locks."""
        close = getattr(self.vector_store, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                logger.exception("Failed to close vector store cleanly")


def _positive_int(value: str) -> int:
    """argparse validator for positive integer CLI arguments."""
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def main() -> int:
    """CLI entrypoint for triggering the indexing pipeline."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    parser = argparse.ArgumentParser(description="Books RAG Cloud Indexing Pipeline")
    parser.add_argument("--book", type=str, help="Specific book filename to index (e.g. atomic_habits_by_james_clear.md)")
    parser.add_argument("--categories", nargs="+", help="Filter ingestion by categories (e.g. productivity psychology)")
    parser.add_argument("--batch-size", type=_positive_int, default=64, help="Embedding and upsert batch size")
    args = parser.parse_args()

    pipeline: Optional[IndexingPipeline] = None
    try:
        pipeline = IndexingPipeline()
        if args.book:
            result = pipeline.index_single_book(args.book, batch_size=args.batch_size)
            print(result.model_dump_json(indent=2))
            return 0 if result.status == "success" else 1

        summary = pipeline.index_all(target_categories=args.categories, batch_size=args.batch_size)
        print(summary.model_dump_json(indent=2))
        return 0 if summary.status == "success" else 1
    except Exception as error:
        logger.exception("Unable to initialize or execute indexing pipeline")
        print(f"Pipeline failed before completion: {error}", file=sys.stderr)
        return 1
    finally:
        if pipeline:
            pipeline.close()


if __name__ == "__main__":
    raise SystemExit(main())
