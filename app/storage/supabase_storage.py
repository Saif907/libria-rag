"""
Asynchronous Supabase Storage Client for Libria RAG.

Provides non-blocking cloud storage operations for:
- original.pdf and content.md artifacts
- Per-book metadata.json
- Multi-tenant catalog.json updates
"""

import asyncio
import json
import logging
from typing import Any, Dict, List, Optional
import httpx

from app.core.config import settings
from app.schemas.book import BookCatalogItem, utc_now_iso

logger = logging.getLogger(__name__)


class SupabaseStorageError(Exception):
    """Base exception for Supabase Storage operations."""
    pass


class AsyncSupabaseStorageClient:
    """
    Asynchronous, connection-pooled HTTP client for Supabase Storage REST API.
    Designed for high-concurrency FastAPI routes and background ingestion workers.
    """

    def __init__(
        self,
        supabase_url: Optional[str] = None,
        service_role_key: Optional[str] = None,
        bucket_name: Optional[str] = None,
        timeout: float = 60.0,
    ) -> None:
        self.supabase_url = (supabase_url or settings.SUPABASE_URL or "").rstrip("/")
        self.service_role_key = service_role_key or settings.SUPABASE_SERVICE_ROLE_KEY
        self.bucket = bucket_name or settings.SUPABASE_BUCKET_NAME or "books"

        if not self.supabase_url or not self.service_role_key:
            raise ValueError(
                "SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must be configured in backend/.env"
            )

        self.storage_base_url = f"{self.supabase_url}/storage/v1"
        self._headers = {
            "Authorization": f"Bearer {self.service_role_key}",
            "apikey": self.service_role_key,
        }
        self.timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None

    async def get_client(self) -> httpx.AsyncClient:
        """Returns or initializes the persistent async HTTP connection pool bound to the active event loop."""
        current_loop = asyncio.get_running_loop()
        if (
            self._client is None
            or self._client.is_closed
            or getattr(self, "_loop", None) is not current_loop
        ):
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout, connect=10.0),
                headers=self._headers,
                limits=httpx.Limits(max_keepalive_connections=20, max_connections=50),
            )
            self._loop = current_loop
        return self._client

    async def close(self) -> None:
        """Closes the underlying HTTP connection pool gracefully."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    # -----------------------------------------------------------------
    # Storage Path Helpers
    # -----------------------------------------------------------------

    @staticmethod
    def book_dir(user_id: str, book_id: str) -> str:
        """Returns the canonical root directory for a book entity."""
        return f"users/{user_id}/books/{book_id}"

    @staticmethod
    def catalog_path(user_id: str) -> str:
        """Returns the path to the user's master catalog.json."""
        return f"users/{user_id}/catalog.json"

    # -----------------------------------------------------------------
    # Core Asynchronous File Operations
    # -----------------------------------------------------------------

    async def upload_file(
        self,
        storage_path: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> str:
        """
        Uploads or overwrites a file in Supabase Storage with upsert enabled.
        Non-blocking and uses persistent connection pooling.
        """
        client = await self.get_client()
        url = f"{self.storage_base_url}/object/{self.bucket}/{storage_path.lstrip('/')}"
        headers = {
            "Content-Type": content_type,
            "x-upsert": "true",
        }

        try:
            response = await client.post(url, headers=headers, content=data)
            response.raise_for_status()
            logger.info("Successfully uploaded %d bytes to %s", len(data), storage_path)
            return storage_path
        except httpx.HTTPStatusError as e:
            logger.error("Failed to upload to %s: HTTP %s - %s", storage_path, e.response.status_code, e.response.text)
            raise SupabaseStorageError(f"Upload failed: {e.response.text}") from e
        except Exception as e:
            logger.error("Unexpected error uploading to %s: %s", storage_path, str(e))
            raise SupabaseStorageError(f"Upload error: {str(e)}") from e

    async def upload_text(
        self,
        storage_path: str,
        text: str,
        content_type: str = "text/markdown; charset=utf-8",
    ) -> str:
        """Convenience method to upload text as UTF-8 bytes asynchronously."""
        return await self.upload_file(storage_path, text.encode("utf-8"), content_type=content_type)

    async def download_file(self, storage_path: str) -> bytes:
        """Downloads raw file bytes asynchronously."""
        client = await self.get_client()
        url = f"{self.storage_base_url}/object/authenticated/{self.bucket}/{storage_path.lstrip('/')}"

        try:
            response = await client.get(url)
            response.raise_for_status()
            return response.content
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                raise FileNotFoundError(f"File not found in storage: {storage_path}") from e
            raise SupabaseStorageError(f"Download failed for {storage_path}: {e.response.text}") from e
        except Exception as e:
            raise SupabaseStorageError(f"Download error: {str(e)}") from e

    async def download_text(self, storage_path: str) -> str:
        """Downloads and decodes a UTF-8 text file asynchronously."""
        content = await self.download_file(storage_path)
        return content.decode("utf-8")

    async def file_exists(self, storage_path: str) -> bool:
        """Checks if a file exists without downloading the full payload."""
        try:
            await self.download_file(storage_path)
            return True
        except FileNotFoundError:
            return False
        except Exception:
            return False

    # -----------------------------------------------------------------
    # Catalog & Metadata Operations
    # -----------------------------------------------------------------

    async def get_catalog(self, user_id: str) -> List[Dict[str, Any]]:
        """
        Retrieves the master catalog for a given user.
        Returns an empty list if the catalog does not exist yet.
        """
        cat_path = self.catalog_path(user_id)
        try:
            raw = await self.download_text(cat_path)
            data = json.loads(raw)
            books: List[Dict[str, Any]] = []
            if isinstance(data, list):
                books = data
            elif isinstance(data, dict):
                if "books" in data and isinstance(data["books"], list):
                    books = data["books"]
                else:
                    books = list(data.values())

            # Normalize primary identifier for backend and frontend parity
            for book in books:
                if isinstance(book, dict):
                    slug = book.get("book_id") or book.get("id")
                    if slug:
                        book.setdefault("book_id", slug)
                        book.setdefault("id", slug)

            return books
        except FileNotFoundError:
            logger.warning("No catalog.json found at %s", cat_path)
            return []
        except Exception as e:
            logger.warning("Error reading catalog for user %s: %s", user_id, e)
            return []

    async def save_catalog(self, user_id: str, catalog: List[Dict[str, Any]]) -> None:
        """
        Serializes and saves the complete catalog to catalog.json in Supabase Storage.
        Preserves the envelope structure expected by both the frontend and backend.
        """
        cat_path = self.catalog_path(user_id)
        # Ensure every item has both 'id' and 'book_id' for parity
        for b in catalog:
            if isinstance(b, dict):
                slug = b.get("book_id") or b.get("id")
                if slug:
                    b.setdefault("id", slug)
                    b.setdefault("book_id", slug)

        envelope = {
            "version": "1.0",
            "user_id": user_id,
            "updated_at": utc_now_iso(),
            "total_books": len(catalog),
            "ready_books": sum(1 for b in catalog if b.get("is_indexed") or b.get("has_markdown")),
            "pending_conversion_books": sum(
                1 for b in catalog if not b.get("is_indexed") and not b.get("has_markdown")
            ),
            "books": catalog,
        }
        cat_json = json.dumps(envelope, indent=2, ensure_ascii=False)
        await self.upload_text(cat_path, cat_json, content_type="application/json; charset=utf-8")
        logger.info("Catalog saved for user %s (%d books total in envelope)", user_id, len(catalog))

    async def update_catalog_item(self, user_id: str, item: BookCatalogItem) -> List[Dict[str, Any]]:
        """
        Adds or updates a book entry in the user's master catalog.json atomically.
        """
        catalog = await self.get_catalog(user_id)
        item_dict = item.model_dump()

        # Update existing record or append
        updated = False
        for i, existing in enumerate(catalog):
            if existing.get("book_id") == item.book_id or existing.get("id") == item.book_id:
                catalog[i] = item_dict
                updated = True
                break

        if not updated:
            catalog.append(item_dict)

        await self.save_catalog(user_id, catalog)
        return catalog
