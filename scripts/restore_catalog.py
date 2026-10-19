#!/usr/bin/env python3
"""
Restores the Supabase master catalog.json to the correct envelope format
and re-indexes 'The Charisma Myth' to restore its ~451 chunks in Qdrant Cloud.

Run from backend dir:  python scripts/restore_catalog.py
"""

import asyncio
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.indexing_service import IndexingService

ROOT_DIR = BACKEND_DIR.parent
OUTPUTS_DIR = ROOT_DIR / "outputs"
DEFAULT_USER_ID = "0495ddf4-f683-4205-9ba9-6375329b0cc4"


async def main():
    service = IndexingService()
    storage = service.storage

    print(f"📡 Fetching catalog for user {DEFAULT_USER_ID}...")
    catalog = await storage.get_catalog(DEFAULT_USER_ID)
    print(f"📦 Retrieved {len(catalog)} books from Supabase Storage.")

    # 1. Re-index 'The Charisma Myth' from local outputs markdown
    charisma_md_path = OUTPUTS_DIR / "the_charisma_myth_by_olivia_fox_cabane.md"
    if charisma_md_path.exists():
        print("\n📄 Re-indexing The Charisma Myth (full markdown → Qdrant Cloud)...")
        full_md_bytes = charisma_md_path.read_bytes()

        job = service.create_job(
            book_id="the_charisma_myth_by_olivia_fox_cabane",
            user_id=DEFAULT_USER_ID,
            file_name="the_charisma_myth_by_olivia_fox_cabane.md",
            file_type="md",
        )
        completed_job = await service.process_book_upload(
            job_id=job.job_id,
            file_bytes=full_md_bytes,
            file_name="the_charisma_myth_by_olivia_fox_cabane.md",
            title="The Charisma Myth",
            author="Olivia Fox Cabane",
            categories=["psychology", "personal_growth"],
            user_id=DEFAULT_USER_ID,
            is_public=True,
            force_reindex=True,
            mode="index",
        )
        if completed_job.status == "completed":
            print(f"✅ Re-indexed: {completed_job.chunks_indexed} chunks in {completed_job.elapsed_seconds}s")
        else:
            print(f"❌ Re-index failed: {completed_job.error_message}")
            return
    else:
        print(f"⚠️  Markdown not found at {charisma_md_path}, skipping re-index.")

    # 2. Re-fetch updated catalog and remove test artifacts
    catalog = await storage.get_catalog(DEFAULT_USER_ID)
    clean_catalog = [
        b for b in catalog
        if not (b.get("book_id") or b.get("id", "")).startswith("test_attach_only_book")
    ]

    if len(clean_catalog) < len(catalog):
        print(f"🧹 Removed {len(catalog) - len(clean_catalog)} test artifact(s) from catalog.")

    # 3. Save with envelope format
    print("💾 Saving catalog in envelope format...")
    await storage.save_catalog(DEFAULT_USER_ID, clean_catalog)
    print(f"🎉 Restored catalog: {len(clean_catalog)} books in envelope format.\n")


if __name__ == "__main__":
    asyncio.run(main())
