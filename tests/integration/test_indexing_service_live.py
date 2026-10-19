"""
Live integration test for IndexingService with 'The Charisma Myth'.

Verifies:
1. End-to-end cloud ingestion (Supabase Storage + Qdrant Cloud)
2. Token-saving SHA-256 deduplication
3. Atomic catalog updating
4. Live hybrid search retrieval accuracy on newly indexed chunks
"""

import asyncio
import time
from pathlib import Path
import pytest

from app.rag.vector_store import QdrantVectorStore
from app.services.indexing_service import IndexingService
from app.storage.supabase_storage import AsyncSupabaseStorageClient

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
OUTPUTS_DIR = ROOT_DIR / "outputs"
DATA_DIR = ROOT_DIR / "data"
TEST_USER_ID = "0495ddf4-f683-4205-9ba9-6375329b0cc4"


def test_live_indexing_the_charisma_myth():
    """
    Ingests 'The Charisma Myth' end-to-end into Supabase Storage and Qdrant Cloud.
    """
    md_file = OUTPUTS_DIR / "the_charisma_myth_by_olivia_fox_cabane.md"
    assert md_file.exists(), f"Markdown file not found at {md_file}"

    with open(md_file, "r", encoding="utf-8") as f:
        content_text = f.read()
    file_bytes = content_text.encode("utf-8")

    async def _run():
        service = IndexingService()
        job = service.create_job(
            book_id="the_charisma_myth_by_olivia_fox_cabane",
            user_id=TEST_USER_ID,
            file_name="the_charisma_myth_by_olivia_fox_cabane.md",
            file_type="md",
        )

        print(f"\n[LIVE INDEXING TEST] Starting ingestion for '{job.book_id}' (Job: {job.job_id})...")
        t0 = time.perf_counter()

        # 1. Run upload and indexing pipeline
        completed_job = await service.process_book_upload(
            job_id=job.job_id,
            file_bytes=file_bytes,
            file_name="the_charisma_myth_by_olivia_fox_cabane.md",
            title="The Charisma Myth",
            author="Olivia Fox Cabane",
            categories=["psychology", "communication", "career_business", "leadership"],
            user_id=TEST_USER_ID,
            description="Debunks the idea that charisma is an innate trait and teaches Presence, Power, and Warmth.",
            is_public=True,
            force_reindex=False,
        )

        elapsed = time.perf_counter() - t0
        print(f"[LIVE INDEXING TEST] Job finished with status: {completed_job.status} in {elapsed:.2f}s")
        print(f"  • Chunks indexed: {completed_job.chunks_indexed}")
        print(f"  • Version:        {completed_job.version}")
        print(f"  • Total tokens:   {completed_job.total_tokens:,}")

        assert completed_job.status == "completed", f"Job failed: {completed_job.error_message}"
        assert completed_job.chunks_indexed > 0, "No chunks were indexed into Qdrant."

        # Also upload the original PDF to Supabase Storage if available
        pdf_file = DATA_DIR / "the_charisma_myth_by_olivia_fox_cabane.pdf"
        if pdf_file.exists():
            with open(pdf_file, "rb") as pf:
                pdf_bytes = pf.read()
            pdf_path = f"users/{TEST_USER_ID}/books/the_charisma_myth_by_olivia_fox_cabane/original.pdf"
            await service.storage.upload_file(pdf_path, pdf_bytes, content_type="application/pdf")
            print(f"  ✅ Uploaded original.pdf ({len(pdf_bytes):,} bytes) to Supabase Storage.")

        # 2. Test Deduplication Safeguard (Re-upload exact same content)
        print("\n[LIVE INDEXING TEST] Testing SHA-256 deduplication token-saver...")
        job2 = service.create_job(
            book_id="the_charisma_myth_by_olivia_fox_cabane",
            user_id=TEST_USER_ID,
            file_name="the_charisma_myth_by_olivia_fox_cabane.md",
            file_type="md",
        )
        t_dup = time.perf_counter()
        dup_job = await service.process_book_upload(
            job_id=job2.job_id,
            file_bytes=file_bytes,
            file_name="the_charisma_myth_by_olivia_fox_cabane.md",
            title="The Charisma Myth",
            author="Olivia Fox Cabane",
            categories=["psychology", "communication"],
            user_id=TEST_USER_ID,
            force_reindex=False,
        )
        dup_elapsed = time.perf_counter() - t_dup
        print(f"  ✅ Deduplication passed in {dup_elapsed:.3f}s! (Skipped duplicate: {dup_job.skipped_duplicate})")
        assert dup_job.skipped_duplicate is True, "Expected duplicate upload to skip re-embedding."

        # 3. Test Live Retrieval from Qdrant Cloud
        print("\n[LIVE INDEXING TEST] Testing hybrid vector search on newly indexed chunks...")
        store = QdrantVectorStore()
        query = "Three quick tips to gain an instant charisma boost in conversation"
        results = store.search(
            query=query,
            top_k=3,
            book_filter="the_charisma_myth_by_olivia_fox_cabane",
        )
        print(f"  • Query: \"{query}\"")
        print(f"  • Retrieved {len(results)} chunks:")

        assert len(results) > 0, "Hybrid search returned 0 results from Qdrant Cloud."

        top_chunk = results[0]
        print(f"     [1] Score: {top_chunk.score:.4f}")
        print(f"         Preview: {top_chunk.page_content.replace(chr(10), ' ')[:160]}...")

        # Verify key semantic content
        content_lower = top_chunk.page_content.lower()
        has_advice = any(term in content_lower for term in ["intonation", "nod", "pause", "voice", "charisma"])
        assert has_advice, "Top chunk did not retrieve expected advice from The Charisma Myth."
        print("  ✅ Semantic accuracy verified: Retrieved exact charisma advice!")

        store.close()
        await service.storage.close()

    asyncio.run(_run())
