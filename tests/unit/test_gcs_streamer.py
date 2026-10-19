import json
import pytest
from unittest.mock import MagicMock, patch
from google.cloud.exceptions import NotFound

from app.ingestion.gcs_streamer import GCSStreamer, GCSStreamerError
from app.schemas.rag_schemas import BookMetadata, StreamedDocument


SAMPLE_METADATA_JSON = json.dumps({
    "atomic_habits_by_james_clear.md": {
        "title": "Atomic Habits",
        "author": "James Clear",
        "published_date": "2018-01-16",
        "format": "md",
        "categories": ["productivity", "psychology"],
        "description": "A practical system for building good habits."
    },
    "deep_work_by_cal_newport.md": {
        "title": "Deep Work",
        "author": "Cal Newport",
        "published_date": "2016-01-05",
        "format": "md",
        "categories": ["productivity", "career_business"],
        "description": "Rules for focused success in a distracted world."
    }
})


@pytest.fixture
def mock_storage():
    """Mocks the Google Cloud Storage Client and Bucket."""
    mock_client = MagicMock()
    mock_bucket = MagicMock()
    mock_client.bucket.return_value = mock_bucket

    # Mock metadata blob
    mock_metadata_blob = MagicMock()
    mock_metadata_blob.download_as_text.return_value = SAMPLE_METADATA_JSON
    
    def get_blob_side_effect(blob_path: str):
        if "book_categories.json" in blob_path:
            return mock_metadata_blob
        mock_doc_blob = MagicMock()
        mock_doc_blob.download_as_text.return_value = "# Sample Book Header\n\nSample content."
        mock_doc_blob.size = 1024
        mock_doc_blob.etag = "sample-etag-123"
        return mock_doc_blob

    mock_bucket.blob.side_effect = get_blob_side_effect
    return mock_client, mock_bucket


def test_initialization_and_metadata_loading(mock_storage):
    mock_client, mock_bucket = mock_storage
    streamer = GCSStreamer(client=mock_client)

    assert streamer.bucket_name == "libria-rag-ebooks-storage"
    assert "atomic_habits_by_james_clear" in streamer._metadata_cache
    assert streamer._metadata_cache["atomic_habits_by_james_clear"].title == "Atomic Habits"


def test_normalize_key(mock_storage):
    mock_client, _ = mock_storage
    streamer = GCSStreamer(client=mock_client)

    assert streamer._normalize_key("outputs_md/docling_v1/deep_work_by_cal_newport.md") == "deep_work_by_cal_newport"
    assert streamer._normalize_key("deep_work_by_cal_newport.pdf") == "deep_work_by_cal_newport"


def test_resolve_metadata_fallback(mock_storage):
    mock_client, _ = mock_storage
    streamer = GCSStreamer(client=mock_client)

    fallback_meta = streamer._resolve_metadata("unknown_book_title.md")
    assert isinstance(fallback_meta, BookMetadata)
    assert fallback_meta.title == "Unknown Book Title"
    assert fallback_meta.categories == ["general"]


def test_list_markdown_files(mock_storage):
    mock_client, mock_bucket = mock_storage
    
    blob1 = MagicMock(name="atomic_habits_by_james_clear.md")
    blob1.name = "outputs_md/docling_v1/atomic_habits_by_james_clear.md"
    
    blob2 = MagicMock(name="book_categories.json")
    blob2.name = "outputs_md/docling_v1/book_categories.json"
    
    blob3 = MagicMock(name="deep_work_by_cal_newport.md")
    blob3.name = "outputs_md/docling_v1/deep_work_by_cal_newport.md"

    mock_client.list_blobs.return_value = [blob1, blob2, blob3]

    streamer = GCSStreamer(client=mock_client)
    files = streamer.list_markdown_files()

    assert len(files) == 2
    assert "atomic_habits_by_james_clear.md" in files
    assert "deep_work_by_cal_newport.md" in files
    assert "book_categories.json" not in files


def test_stream_documents_with_category_filter(mock_storage):
    mock_client, _ = mock_storage
    
    blob1 = MagicMock()
    blob1.name = "outputs_md/docling_v1/atomic_habits_by_james_clear.md"
    blob1.download_as_text.return_value = "Content of Atomic Habits"
    blob1.size = 500
    blob1.etag = "etag-1"

    blob2 = MagicMock()
    blob2.name = "outputs_md/docling_v1/deep_work_by_cal_newport.md"
    blob2.download_as_text.return_value = "Content of Deep Work"
    blob2.size = 600
    blob2.etag = "etag-2"

    mock_client.list_blobs.return_value = [blob1, blob2]

    streamer = GCSStreamer(client=mock_client)
    # Filter for category only present in deep work
    streamed = list(streamer.stream_documents(target_categories=["career_business"]))

    assert len(streamed) == 1
    assert streamed[0].filename == "deep_work_by_cal_newport.md"
    assert streamed[0].metadata.title == "Deep Work"


def test_stream_documents_error_isolation(mock_storage):
    mock_client, _ = mock_storage
    
    blob_corrupted = MagicMock()
    blob_corrupted.name = "outputs_md/docling_v1/corrupted_book.md"
    blob_corrupted.download_as_text.side_effect = Exception("Simulated network timeout")

    blob_valid = MagicMock()
    blob_valid.name = "outputs_md/docling_v1/atomic_habits_by_james_clear.md"
    blob_valid.download_as_text.return_value = "Valid text"
    blob_valid.size = 400
    blob_valid.etag = "etag-ok"

    mock_client.list_blobs.return_value = [blob_corrupted, blob_valid]

    streamer = GCSStreamer(client=mock_client)
    docs = list(streamer.stream_documents())

    # Ensure valid document is yielded despite corrupted one failing
    assert len(docs) == 1
    assert docs[0].filename == "atomic_habits_by_james_clear.md"
