"""
Live integration tests for AsyncSupabaseStorageClient.
Verifies real connection to Supabase Storage, catalog reads, and file streaming.
"""

import asyncio
import json
import time
import pytest

from app.core.config import settings
from app.storage.supabase_storage import AsyncSupabaseStorageClient

TEST_USER_ID = "0495ddf4-f683-4205-9ba9-6375329b0cc4"


def test_live_supabase_credentials():
    """Verifies that Supabase settings are present and correctly formatted."""
    assert settings.SUPABASE_URL, "SUPABASE_URL is missing in backend/.env"
    assert settings.SUPABASE_SERVICE_ROLE_KEY, "SUPABASE_SERVICE_ROLE_KEY is missing in backend/.env"
    assert settings.SUPABASE_URL.startswith("https://"), "SUPABASE_URL must be a valid https URL"


def test_live_supabase_catalog_read():
    """Verifies async reading of the master catalog from Supabase Storage."""
    async def _test():
        client = AsyncSupabaseStorageClient()
        try:
            cat_path = client.catalog_path(TEST_USER_ID)
            exists = await client.file_exists(cat_path)
            print(f"\n[LIVE TEST] Checking catalog at '{cat_path}': exists={exists}")

            catalog = await client.get_catalog(TEST_USER_ID)
            print(f"[LIVE TEST] Loaded catalog: {len(catalog)} books found.")
            assert len(catalog) > 0, f"Catalog is empty or missing at {cat_path}."

            # Verify required schema attributes on catalog books
            first_book = catalog[0]
            assert "book_id" in first_book
            assert "title" in first_book
            assert "author" in first_book
            print(f"  Sample: \"{first_book['title']}\" by {first_book['author']} (ID: {first_book['book_id']})")
        finally:
            await client.close()

    asyncio.run(_test())


def test_live_supabase_download_book_content():
    """Verifies downloading and reading an existing book content file."""
    async def _test():
        client = AsyncSupabaseStorageClient()
        try:
            target_path = f"users/{TEST_USER_ID}/books/atomic_habits_by_james_clear/content.md"
            exists = await client.file_exists(target_path)
            assert exists, f"Expected file {target_path} not found in Supabase bucket."

            text = await client.download_text(target_path)
            assert len(text) > 1000, "Book content unexpectedly small or empty."
            assert "Atomic Habits" in text or "Clear" in text, "Content did not match expected book."
            print(f"\n[LIVE TEST] Downloaded {len(text):,} chars of content.md successfully.")
        finally:
            await client.close()

    asyncio.run(_test())


def test_live_supabase_write_and_read_probe():
    """Verifies write permissions and read-after-write consistency."""
    async def _test():
        client = AsyncSupabaseStorageClient()
        probe_path = f"users/{TEST_USER_ID}/.test_probe.json"
        probe_data = json.dumps({"status": "active", "timestamp": time.time()})

        try:
            # 1. Upload probe
            t0 = time.perf_counter()
            uploaded_path = await client.upload_text(probe_path, probe_data, content_type="application/json")
            assert uploaded_path == probe_path

            # 2. Read probe back
            read_back = await client.download_text(probe_path)
            elapsed_ms = (time.perf_counter() - t0) * 1000

            assert "active" in read_back
            print(f"\n[LIVE TEST] Write/Read round-trip verified in {elapsed_ms:.1f}ms.")
        finally:
            await client.close()

    asyncio.run(_test())
