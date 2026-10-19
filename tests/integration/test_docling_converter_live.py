"""
Live integration test for DoclingPDFConverter.
Verifies real PDF conversion, layout analysis, and markdown generation.
"""

import asyncio
import time
from pathlib import Path
import pytest

from app.ingestion.docling_converter import DoclingPDFConverter, DoclingConversionError

DATA_DIR = Path(__file__).resolve().parent.parent.parent.parent / "data"


def test_docling_file_not_found():
    """Verifies that missing PDF paths raise FileNotFoundError."""
    converter = DoclingPDFConverter()
    with pytest.raises(FileNotFoundError):
        converter.convert_sync("non_existent_file.pdf")


def test_live_docling_conversion():
    """
    Verifies live Docling conversion of a real PDF from data/ directory.
    Uses max_num_pages=2 to test parsing in ~3-5 seconds without overloading CPU.
    """
    # Prioritize testing with the newly added book
    candidates = [
        DATA_DIR / "the_charisma_myth_by_olivia_fox_cabane.pdf",
        DATA_DIR / "make_it_stick_by_peter_c_brown.pdf",
        DATA_DIR / "the_power_of_now_by_eckhart_tolle.pdf",
    ]

    sample_pdf = None
    for c in candidates:
        if c.exists():
            sample_pdf = c
            break

    assert sample_pdf is not None, f"No sample PDF found in {DATA_DIR}"
    print(f"\n[LIVE DOCLING TEST] Testing with: {sample_pdf.name}")

    async def _run():
        # Test with fast options: OCR disabled, first 2 pages
        converter = DoclingPDFConverter(do_ocr=False, do_table_structure=True, max_num_pages=2)

        t0 = time.perf_counter()
        markdown_output = await converter.aconvert(sample_pdf)
        elapsed = time.perf_counter() - t0

        print(f"[LIVE DOCLING TEST] Conversion completed in {elapsed:.2f}s!")
        print(f"  • Produced: {len(markdown_output):,} characters of Markdown")
        print(f"  • Preview snippet:\n{'─' * 50}\n{markdown_output[:250].strip()}\n{'─' * 50}")

        # Assertions
        assert isinstance(markdown_output, str)
        assert len(markdown_output.strip()) > 50, "Output markdown is unexpectedly empty."

    asyncio.run(_run())
