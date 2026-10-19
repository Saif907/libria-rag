from unittest.mock import MagicMock

import pytest

from app.ingestion.gcs_streamer import GCSStreamerError
from app.ingestion.indexing_pipeline import IndexingPipeline
from app.schemas.rag_schemas import BookMetadata, RAGChunk, StreamedDocument


def make_document() -> StreamedDocument:
    return StreamedDocument(
        filename="atomic_habits.md",
        book_id="atomic_habits",
        content="# Atomic Habits",
        size_bytes=16,
        gcs_uri="gs://test/atomic_habits.md",
        metadata=BookMetadata(title="Atomic Habits"),
    )


def make_chunk() -> RAGChunk:
    return RAGChunk(
        chunk_id="atomic_habits_chunk_0",
        page_content="Useful content",
        metadata={"token_count": 3},
    )


def make_pipeline(streamer: MagicMock, chunker: MagicMock, store: MagicMock) -> IndexingPipeline:
    return IndexingPipeline(streamer=streamer, chunker=chunker, vector_store=store)


def test_index_document_returns_failure_for_partial_upsert() -> None:
    streamer, chunker, store = MagicMock(), MagicMock(), MagicMock()
    chunker.chunk.return_value = [make_chunk()]
    store.upsert_chunks.return_value = 0

    result = make_pipeline(streamer, chunker, store).index_document(make_document())

    assert result.status == "failed"
    assert "may not be fully indexed" in result.error_message


def test_index_single_book_converts_gcs_error_to_result() -> None:
    streamer, chunker, store = MagicMock(), MagicMock(), MagicMock()
    streamer.get_document.side_effect = GCSStreamerError("credentials unavailable")

    result = make_pipeline(streamer, chunker, store).index_single_book("atomic_habits.md")

    assert result.status == "failed"
    assert "credentials unavailable" in result.error_message


def test_index_all_marks_fatal_stream_failure() -> None:
    streamer, chunker, store = MagicMock(), MagicMock(), MagicMock()
    streamer.stream_documents.side_effect = GCSStreamerError("bucket unavailable")

    summary = make_pipeline(streamer, chunker, store).index_all()

    assert summary.status == "failed"
    assert summary.fatal_error == "GCS streaming failed: bucket unavailable"


def test_index_all_marks_partial_success_when_one_document_fails() -> None:
    streamer, chunker, store = MagicMock(), MagicMock(), MagicMock()
    first_document, second_document = make_document(), make_document()
    second_document.book_id = "deep_work"
    streamer.stream_documents.return_value = iter([first_document, second_document])
    chunker.chunk.side_effect = [[make_chunk()], []]
    store.upsert_chunks.return_value = 1

    summary = make_pipeline(streamer, chunker, store).index_all()

    assert summary.status == "partial_success"
    assert summary.total_books_succeeded == 1
    assert summary.total_books_failed == 1


@pytest.mark.parametrize("batch_size", [0, -1, True, 1.5])
def test_index_document_rejects_invalid_batch_size(batch_size: object) -> None:
    pipeline = make_pipeline(MagicMock(), MagicMock(), MagicMock())

    with pytest.raises(ValueError, match="positive integer"):
        pipeline.index_document(make_document(), batch_size=batch_size)  # type: ignore[arg-type]
