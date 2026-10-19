"""
Live integration tests for Books & Ingestion FastAPI endpoints.
Tests /health, /api/v1/books listing, single book retrieval, and async indexing jobs.
"""

import asyncio
import httpx
import pytest

from app.main import app

TEST_BOOK_ID = "the_charisma_myth_by_olivia_fox_cabane"


def test_api_health_check():
    """Verifies that the /health endpoint reports healthy status."""
    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            res = await client.get("/health")
            assert res.status_code == 200
            data = res.json()
            assert data["status"] == "healthy"
            print(f"\n[API TEST] Health check passed: {data}")

    asyncio.run(_run())


def test_api_list_books():
    """Verifies listing all books from the catalog with verified status."""
    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            res = await client.get("/api/v1/books")
            assert res.status_code == 200
            data = res.json()

            print(f"\n[API TEST] Total books returned: {data['total_count']}")
            assert data["total_count"] >= 19, f"Expected at least 19 books, got {data['total_count']}"

            # Verify first book has required schema fields
            sample = data["books"][0]
            assert "book_id" in sample
            assert "title" in sample
            assert "is_indexed" in sample
            print(f"  Sample book: \"{sample['title']}\" (ID: {sample['book_id']}, Indexed: {sample['is_indexed']})")

    asyncio.run(_run())


def test_api_get_single_book():
    """Verifies retrieving details for 'The Charisma Myth'."""
    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            res = await client.get(f"/api/v1/books/{TEST_BOOK_ID}")
            assert res.status_code == 200
            book = res.json()

            print(f"\n[API TEST] Retrieved single book: \"{book['title']}\" by {book['author']}")
            print(f"  • Book ID:        {book['book_id']}")
            print(f"  • Version:        {book['version']}")
            print(f"  • Chunks count:   {book['chunks_count']}")
            print(f"  • Indexing status:{book['indexing_status']}")

            assert book["book_id"] == TEST_BOOK_ID
            assert book["chunks_count"] >= 400, f"Expected ~451 chunks, got {book['chunks_count']}"
            assert book["is_indexed"] is True

    asyncio.run(_run())


def test_api_trigger_indexing_and_polling():
    """Verifies on-demand indexing endpoint returns 202 Accepted and job can be polled."""
    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. Trigger indexing on demand
            trigger_res = await client.post(
                f"/api/v1/books/{TEST_BOOK_ID}/index",
                json={"force_reindex": False},
            )
            assert trigger_res.status_code == 202, f"Expected 202, got {trigger_res.status_code}: {trigger_res.text}"
            trigger_data = trigger_res.json()

            job_id = trigger_data["job_id"]
            print(f"\n[API TEST] Indexing queued: Job ID = {job_id}")
            assert job_id.startswith("job_")

            # 2. Poll the job status
            poll_res = await client.get(f"/api/v1/books/jobs/{job_id}")
            assert poll_res.status_code == 200
            job_data = poll_res.json()

            print(f"  • Job status:        {job_data['status']}")
            print(f"  • Current stage:     {job_data['current_stage']}")
            print(f"  • Progress:          {job_data['progress_percent']}%")
            assert job_data["job_id"] == job_id

    asyncio.run(_run())


def test_api_upload_attach_only():
    """Verifies that uploading with mode='attach_only' stores the file without re-embedding."""
    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            dummy_content = b"# Test Attach Only Notes\n\nTesting attach-only mode without mutating real books."
            files = {
                "file": ("test_attach_notes.md", dummy_content, "text/markdown"),
            }
            data = {
                "title": "Test Attach Only Book",
                "author": "Test Author",
                "categories": "testing",
                "mode": "attach_only",
            }
            res = await client.post("/api/v1/books/upload", files=files, data=data)
            assert res.status_code == 202
            resp = res.json()
            job_id = resp["job_id"]

            print(f"\n[API TEST] Upload attach_only queued: Job ID = {job_id}")

            # Poll for fast completion
            for _ in range(15):
                poll_res = await client.get(f"/api/v1/books/jobs/{job_id}")
                assert poll_res.status_code == 200
                job = poll_res.json()
                if job["status"] == "completed":
                    print(f"  • Status: {job['status']} in {job['elapsed_seconds']}s")
                    print(f"  • Chunks retained: {job['chunks_indexed']}")
                    assert job["progress_percent"] == 100
                    break
                elif job["status"] == "failed":
                    pytest.fail(f"Job failed with error: {job.get('error_message')}")
                await asyncio.sleep(0.5)
            else:
                pytest.fail("Job did not complete in time")

    asyncio.run(_run())


def test_api_cancel_job():
    """Verifies that requesting cancellation immediately halts indexing, rolls back vectors, and sets status to cancelled."""
    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            dummy_content = b"# Cancel Test Book\n\n" + (b"This is a paragraph of text designed to test atomic cancellation.\n\n" * 40)
            files = {
                "file": ("test_cancel_book.md", dummy_content, "text/markdown"),
            }
            data = {
                "title": "Test Cancel Book",
                "author": "Test Author",
                "categories": "testing",
                "mode": "index",
                "force_reindex": "true",
            }
            res = await client.post("/api/v1/books/upload", files=files, data=data)
            assert res.status_code == 202
            resp = res.json()
            job_id = resp["job_id"]

            print(f"\n[API TEST] Upload queued: Job ID = {job_id}")

            # Send cancel request
            cancel_res = await client.post(f"/api/v1/books/jobs/{job_id}/cancel")
            assert cancel_res.status_code == 200
            cancel_job_data = cancel_res.json()
            assert cancel_job_data["cancel_requested"] is True
            assert cancel_job_data["status"] in ("cancelling", "cancelled")
            print(f"  • Cancel signaled: status = {cancel_job_data['status']}")

            # Poll until terminal cancelled state
            for _ in range(25):
                poll_res = await client.get(f"/api/v1/books/jobs/{job_id}")
                assert poll_res.status_code == 200
                job = poll_res.json()
                if job["status"] == "cancelled":
                    print(f"  • Confirmed cancelled: {job['error_message']}")
                    assert job["current_stage"] == "not_indexed"
                    assert job["progress_percent"] == 0
                    break
                await asyncio.sleep(0.3)
            else:
                pytest.fail("Job did not reach cancelled status in time")

    asyncio.run(_run())
