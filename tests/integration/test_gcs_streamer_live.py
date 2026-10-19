import pytest
from app.ingestion.gcs_streamer import GCSStreamer
from app.schemas.rag_schemas import StreamedDocument


def test_live_gcs_connection_and_listing():
    """Verifies live connection and listing of markdown files from GCS bucket."""
    streamer = GCSStreamer()
    files = streamer.list_markdown_files()

    print(f"\n[LIVE TEST] Total markdown files found in GCS: {len(files)}")
    assert len(files) > 0, "No markdown files found in GCS bucket."
    assert any("atomic_habits" in f for f in files)


def test_live_gcs_stream_single_document():
    """Verifies streaming one live document and checks metadata enrichment."""
    streamer = GCSStreamer()
    doc_generator = streamer.stream_documents()
    
    doc = next(doc_generator)
    assert isinstance(doc, StreamedDocument)
    assert doc.filename.endswith(".md")
    assert len(doc.content) > 1000, "Document content is unexpectedly empty."
    assert doc.metadata.title != "Unknown Title", "Metadata enrichment failed."
    assert len(doc.metadata.categories) > 0, "No categories assigned to document."

    print(f"\n[LIVE TEST] Successfully streamed: {doc.filename}")
    print(f"  Title: {doc.metadata.title}")
    print(f"  Author: {doc.metadata.author}")
    print(f"  Categories: {doc.metadata.categories}")
    print(f"  Size: {doc.size_bytes} bytes")
