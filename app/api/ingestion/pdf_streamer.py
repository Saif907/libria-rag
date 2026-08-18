import logging
import time
from pathlib import Path
from typing import Iterator, Optional

# pyrefly: ignore [missing-import]
from docling.datamodel.base_models import InputFormat
# pyrefly: ignore [missing-import]
from docling.datamodel.pipeline_options import PdfPipelineOptions
# pyrefly: ignore [missing-import]
from docling.document_converter import (
    DocumentConverter,
    PdfFormatOption,
)

logger = logging.getLogger(__name__)


class PDFStreamer:
    def __init__(
        self,
        file_dir: str | Path,
        converter: Optional[DocumentConverter] = None,
    ):
        self.file_dir = Path(file_dir)

        if not self.file_dir.exists():
            raise ValueError(
                f"File directory doesn't exist: {self.file_dir}"
            )

        if not self.file_dir.is_dir():
            raise ValueError(
                f"Expected a directory: {self.file_dir}"
            )

        self._converter = converter

    @property
    def converter(self) -> DocumentConverter:
        """Lazily create and reuse one Docling converter."""
        if self._converter is None:
            logger.info("Initializing Docling DocumentConverter...")

            pipeline_options = PdfPipelineOptions()

            # ---- Fast path for normal ebook PDFs ----

            # Commercial ebook PDFs generally already contain text.
            pipeline_options.do_ocr = False

            # Use the PDF's native/backend text instead of relying
            # on the layout model for text detection.
            pipeline_options.force_backend_text = True

            # Disable expensive table structure extraction for now.
            # We can make this conditional later for books that need it.
            pipeline_options.do_table_structure = False

            # Don't generate image artifacts unless needed.
            pipeline_options.generate_page_images = False
            pipeline_options.generate_picture_images = False
            pipeline_options.generate_table_images = False

            self._converter = DocumentConverter(
                format_options={
                    InputFormat.PDF: PdfFormatOption(
                        pipeline_options=pipeline_options
                    )
                }
            )

        return self._converter

    def iter_pdfs(self) -> Iterator[Path]:
        """Yield PDF files recursively."""
        for path in self.file_dir.rglob("*.pdf"):
            if path.is_file():
                yield path

    def convert(self, file_path: str | Path):
        """
        Convert a PDF into a DoclingDocument.

        Markdown export is intentionally separate because the
        DoclingDocument should remain the source representation
        for downstream RAG processing.
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(
                f"PDF file not found: {file_path}"
            )

        if not file_path.is_file():
            raise ValueError(
                f"Expected a file: {file_path}"
            )

        logger.info("Processing PDF: %s", file_path)

        start = time.perf_counter()

        try:
            result = self.converter.convert(str(file_path))
        except Exception:
            logger.exception(
                "Failed to process PDF: %s",
                file_path,
            )
            raise

        elapsed = time.perf_counter() - start

        logger.info(
            "Processed %s in %.2f seconds",
            file_path.name,
            elapsed,
        )

        return result, elapsed

    def convert_to_markdown(
        self,
        file_path: str | Path,
        output_md_path: str | Path,
    ):
        """
        Convert PDF and export its DoclingDocument to Markdown.
        """
        result, elapsed = self.convert(file_path)

        start_export = time.perf_counter()

        markdown = result.document.export_to_markdown()

        export_elapsed = time.perf_counter() - start_export

        output_path = Path(output_md_path)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path.write_text(
            markdown,
            encoding="utf-8",
        )

        logger.info(
            "Markdown export for %s took %.2f seconds",
            Path(file_path).name,
            export_elapsed,
        )

        return {
            "result": result,
            "markdown": markdown,
            "processing_seconds": elapsed,
            "export_seconds": export_elapsed,
            "total_seconds": elapsed + export_elapsed,
            "output_path": output_path,
        }