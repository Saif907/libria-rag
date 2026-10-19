"""
Docling PDF-to-Markdown Document Converter for Libria 

Wraps IBM Docling's DocumentConverter with:
- Non-blocking execution via asyncio.to_thread
- Configurable OCR / fast digital PDF parsing
- Markdown export with preserved headers and tables
"""

import asyncio
import logging
import os
from pathlib import Path
from typing import Optional, Union

# Disable PyTorch Dynamo / Inductor C++ compilation on Windows.
# This forces standard eager inference mode and prevents "Compiler: cl is not found" errors.
os.environ["TORCHDYNAMO_DISABLE"] = "1"
os.environ["TORCH_COMPILE_DISABLE"] = "1"

try:
    import torch
    if hasattr(torch, "_dynamo"):
        torch._dynamo.config.disable = True
        torch._dynamo.config.suppress_errors = True
except Exception:
    pass

try:
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    HAS_DOCLING = True
except ImportError:
    HAS_DOCLING = False
    InputFormat = None  # type: ignore
    PdfPipelineOptions = None  # type: ignore
    DocumentConverter = None  # type: ignore
    PdfFormatOption = None  # type: ignore

logger = logging.getLogger(__name__)


class DoclingConversionError(Exception):
    """Raised when PDF conversion via Docling fails."""
    pass


class DoclingPDFConverter:
    """
    High-accuracy PDF-to-Markdown converter powered by Docling.
    Extracts structural headings, paragraphs, and markdown tables.
    """

    def __init__(
        self,
        do_ocr: bool = False,
        do_table_structure: bool = True,
        max_num_pages: Optional[int] = None,
    ) -> None:
        self.do_ocr = do_ocr
        self.do_table_structure = do_table_structure
        self.max_num_pages = max_num_pages
        self._converter: Optional[DocumentConverter] = None

    def _get_converter(self) -> DocumentConverter:
        """Lazy-initializes DocumentConverter to keep startup fast."""
        if not HAS_DOCLING:
            raise DoclingConversionError(
                "IBM Docling is not installed in this environment. "
                "PDF conversion is an offline ingestion task. "
                "Please upload a pre-converted Markdown (.md) book or convert locally."
            )

        if self._converter is None:
            pipeline_options = PdfPipelineOptions()
            pipeline_options.do_ocr = self.do_ocr
            pipeline_options.do_table_structure = self.do_table_structure

            self._converter = DocumentConverter(
                format_options={
                    InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
                }
            )
        return self._converter

    def convert_sync(self, source: Union[str, Path]) -> str:
        """
        Synchronously converts a local PDF file path to structured Markdown text.
        """
        path_obj = Path(source)
        if not path_obj.exists():
            raise FileNotFoundError(f"PDF file not found at: {path_obj}")

        logger.info(
            "Starting Docling conversion for: %s (OCR=%s, max_pages=%s)",
            path_obj.name,
            self.do_ocr,
            self.max_num_pages,
        )
        try:
            converter = self._get_converter()
            kwargs = {}
            if self.max_num_pages is not None and self.max_num_pages >= 1:
                kwargs["page_range"] = (1, self.max_num_pages)

            conv_result = converter.convert(path_obj, **kwargs)
            markdown_text = conv_result.document.export_to_markdown()

            if not markdown_text or not markdown_text.strip():
                raise DoclingConversionError(f"Docling produced empty output for: {path_obj.name}")

            logger.info(
                "Docling successfully converted '%s' (%d characters produced)",
                path_obj.name,
                len(markdown_text),
            )
            return markdown_text

        except Exception as e:
            logger.exception("Docling conversion failed for '%s': %s", path_obj.name, str(e))
            raise DoclingConversionError(f"Failed to convert PDF '{path_obj.name}': {str(e)}") from e

    async def aconvert(self, source: Union[str, Path]) -> str:
        """
        Asynchronously converts a PDF file to Markdown without blocking the event loop.
        """
        return await asyncio.to_thread(self.convert_sync, source)
