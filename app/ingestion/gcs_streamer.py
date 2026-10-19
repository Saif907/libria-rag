import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional
try:
    from google.cloud import storage
    from google.cloud.exceptions import GoogleCloudError, NotFound
except ImportError:
    storage = None
    GoogleCloudError = Exception  # type: ignore
    NotFound = Exception  # type: ignore

from app.schemas.rag_schemas import BookMetadata, StreamedDocument

logger = logging.getLogger(__name__)


class GCSStreamerError(Exception):
    """Base exception for GCS streaming operations."""
    pass


class GCSStreamer:
    """
    High-performance, memory-efficient GCS document streamer.
    
    Features:
    - O(1) memory consumption using Python generators.
    - Cloud-native metadata loading from `book_categories.json` in GCS.
    - Resilient error handling per blob with GCS retry policies.
    - Filtering by category and target books.
    """

    def __init__(
        self,
        bucket_name: str = "libria-rag-ebooks-storage",
        prefix: str = "outputs_md/docling_v1",
        metadata_filename: str = "book_categories.json",
        client: Optional[storage.Client] = None,
    ):
        self.bucket_name = bucket_name
        self.prefix = prefix.strip("/")
        self.metadata_filename = metadata_filename

        try:
            self.client = client or storage.Client()
            self.bucket = self.client.bucket(self.bucket_name)
        except Exception as e:
            logger.error("Failed to initialize Google Cloud Storage client: %s", str(e), exc_info=True)
            raise GCSStreamerError(f"GCS client initialization failed: {e}") from e

        # In-memory metadata cache loaded from GCS on startup
        self._metadata_cache: Dict[str, BookMetadata] = self._load_metadata_from_gcs()

    def _normalize_key(self, key: str) -> str:
        """Strips path and extensions (.md, .pdf) for flexible dictionary lookup."""
        return Path(key).stem.lower()

    def _load_metadata_from_gcs(self) -> Dict[str, BookMetadata]:
        """
        Loads and parses `book_categories.json` directly from GCS into an in-memory dictionary.
        Returns a dictionary mapped by both raw keys and normalized stems.
        """
        metadata_blob_path = f"{self.prefix}/{self.metadata_filename}"
        logger.info("Loading book categories metadata from gs://%s/%s", self.bucket_name, metadata_blob_path)

        try:
            blob = self.bucket.blob(metadata_blob_path)
            raw_text = blob.download_as_text(encoding="utf-8")
            raw_categories: Dict[str, Any] = json.loads(raw_text)

            lookup_table: Dict[str, BookMetadata] = {}
            for key, val in raw_categories.items():
                parsed_meta = BookMetadata(**val) if isinstance(val, dict) else BookMetadata()
                lookup_table[key] = parsed_meta
                lookup_table[self._normalize_key(key)] = parsed_meta

            logger.info("Loaded metadata for %d unique book entries from GCS.", len(raw_categories))
            return lookup_table

        except NotFound:
            logger.warning(
                "Metadata file not found at gs://%s/%s. Ingestion will proceed with default metadata.",
                self.bucket_name,
                metadata_blob_path,
            )
            return {}
        except json.JSONDecodeError as e:
            logger.error("Failed to parse JSON metadata from gs://%s/%s: %s", self.bucket_name, metadata_blob_path, str(e))
            return {}
        except Exception as e:
            logger.error("Unexpected error loading metadata from GCS: %s", str(e), exc_info=True)
            return {}

    def _resolve_metadata(self, filename: str) -> BookMetadata:
        """
        Resolves book metadata from the cached lookup table with safe fallbacks.
        """
        normalized = self._normalize_key(filename)
        metadata = self._metadata_cache.get(filename) or self._metadata_cache.get(normalized)

        if metadata:
            return metadata

        title_inferred = normalized.replace("_", " ").title()
        return BookMetadata(
            title=title_inferred,
            author="Unknown",
            format="md",
            categories=["general"],
            description="No description available in book_categories.json",
        )

    def list_markdown_files(self) -> List[str]:
        """
        Lists all available Markdown (.md) filenames under the configured GCS prefix.
        Excludes non-markdown files and metadata JSON.
        """
        try:
            blobs = self.client.list_blobs(self.bucket, prefix=f"{self.prefix}/")
            md_files = []
            for blob in blobs:
                name = blob.name
                if name.endswith(".md") and not name.endswith(self.metadata_filename):
                    filename = Path(name).name
                    md_files.append(filename)
            return md_files
        except GoogleCloudError as e:
            logger.error("Failed to list blobs from gs://%s/%s: %s", self.bucket_name, self.prefix, str(e))
            raise GCSStreamerError(f"Error listing GCS blobs: {e}") from e

    def get_document(self, filename: str) -> Optional[StreamedDocument]:
        """
        Fetches and returns a single Markdown document from GCS by filename.
        """
        clean_filename = Path(filename).name
        blob_path = f"{self.prefix}/{clean_filename}"
        blob = self.bucket.blob(blob_path)

        try:
            content = blob.download_as_text(encoding="utf-8")
            blob.reload()
            
            metadata = self._resolve_metadata(clean_filename)
            return StreamedDocument(
                filename=clean_filename,
                book_id=self._normalize_key(clean_filename),
                content=content,
                size_bytes=blob.size or len(content.encode("utf-8")),
                gcs_uri=f"gs://{self.bucket_name}/{blob_path}",
                etag=blob.etag,
                metadata=metadata,
            )
        except NotFound:
            logger.warning("Document not found at gs://%s/%s", self.bucket_name, blob_path)
            return None
        except Exception as e:
            logger.error("Failed to download document gs://%s/%s: %s", self.bucket_name, blob_path, str(e), exc_info=True)
            raise GCSStreamerError(f"Error reading {blob_path}: {e}") from e

    def stream_documents(
        self,
        target_categories: Optional[List[str]] = None,
        target_books: Optional[List[str]] = None,
    ) -> Iterator[StreamedDocument]:
        """
        Streams Markdown documents one by one from GCS as an iterator.
        """
        target_books_normalized = {self._normalize_key(b) for b in target_books} if target_books else None
        target_categories_set = {c.lower() for c in target_categories} if target_categories else None

        logger.info(
            "Starting document stream from gs://%s/%s (Filter categories: %s, Filter books: %s)",
            self.bucket_name,
            self.prefix,
            target_categories,
            target_books,
        )

        try:
            blobs = self.client.list_blobs(self.bucket, prefix=f"{self.prefix}/")
        except GoogleCloudError as e:
            logger.error("Failed to list blobs from GCS: %s", str(e), exc_info=True)
            raise GCSStreamerError(f"Could not list blobs: {e}") from e

        streamed_count = 0
        for blob in blobs:
            blob_name = blob.name
            if not blob_name.endswith(".md") or blob_name.endswith(self.metadata_filename):
                continue

            filename = Path(blob_name).name
            book_id = self._normalize_key(filename)

            if target_books_normalized and book_id not in target_books_normalized:
                continue

            metadata = self._resolve_metadata(filename)
            book_categories = [c.lower() for c in metadata.categories]
            if target_categories_set and not target_categories_set.intersection(book_categories):
                logger.debug("Skipping '%s': categories %s do not match filter %s", filename, book_categories, target_categories)
                continue

            try:
                content = blob.download_as_text(encoding="utf-8")
                size_bytes = blob.size or len(content.encode("utf-8"))
                
                doc = StreamedDocument(
                    filename=filename,
                    book_id=book_id,
                    content=content,
                    size_bytes=size_bytes,
                    gcs_uri=f"gs://{self.bucket_name}/{blob_name}",
                    etag=blob.etag,
                    metadata=metadata,
                )
                streamed_count += 1
                logger.info("Streamed [%d]: '%s' (%d bytes, categories: %s)", streamed_count, filename, size_bytes, book_categories)
                yield doc

            except Exception as e:
                logger.error("Error streaming blob gs://%s/%s: %s. Skipping to next file.", self.bucket_name, blob_name, str(e))
                continue

        logger.info("Completed streaming %d documents from GCS.", streamed_count)
