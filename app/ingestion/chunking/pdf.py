"""Chunk Docling-generated Markdown originating from PDF books."""

import asyncio
import logging
import re
from pathlib import Path
from typing import Any, Optional

import tiktoken
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from app.schemas.rag_schemas import RAGChunk

logger = logging.getLogger(__name__)


class PDFChunker:
    """Create retrieval-ready, token-bounded chunks from PDF-derived Markdown.

    PDF extraction is CPU-bound. Use :meth:`aprocess_pdf_markdown` from async
    request handlers; it moves the synchronous tokenizer work to a thread.
    """

    def __init__(
        self,
        max_chunk_tokens: int = 400,
        overlap_tokens: int = 40,
        encoding_name: str = "cl100k_base",
    ) -> None:
        if isinstance(max_chunk_tokens, bool) or not isinstance(max_chunk_tokens, int) or max_chunk_tokens < 32:
            raise ValueError("max_chunk_tokens must be an integer of at least 32")
        if isinstance(overlap_tokens, bool) or not isinstance(overlap_tokens, int) or not 0 <= overlap_tokens < max_chunk_tokens:
            raise ValueError("overlap_tokens must be non-negative and smaller than max_chunk_tokens")

        self.max_chunk_tokens = max_chunk_tokens
        self.overlap_tokens = overlap_tokens
        self.tokenizer = tiktoken.get_encoding(encoding_name)
        self.headers_to_split_on = [("#", "Header_1"), ("##", "Header_2"), ("###", "Header_3")]
        self.header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=self.headers_to_split_on,
            strip_headers=False,
        )

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text)) if text else 0

    def create_sections(self, markdown_text: str) -> list[Any]:
        if not isinstance(markdown_text, str) or not markdown_text.strip():
            return []
        return self.header_splitter.split_text(markdown_text)

    @staticmethod
    def extract_book_metadata(file_path: str | Path) -> dict[str, str]:
        """Derive readable metadata, even when the source filename is irregular."""
        stem = Path(file_path).stem.strip()
        match = re.match(r"^(.*?)_by_(.+)$", stem, re.IGNORECASE)
        if match:
            raw_title, raw_author = match.groups()
        else:
            raw_title, raw_author = stem, "Unknown Author"
            logger.warning("Could not infer author from filename '%s'", Path(file_path).name)
        return {
            "title": raw_title.replace("_", " ").strip().title() or "Unknown Title",
            "author": raw_author.replace("_", " ").strip().title() or "Unknown Author",
        }

    def build_section_path(self, metadata: dict[str, Any]) -> str:
        headers = [
            str(metadata[key]).strip()
            for _, key in self.headers_to_split_on
            if metadata.get(key)
        ]
        return " > ".join(headers) if headers else "Root Section"

    def _split_text(self, text: str, budget: int) -> list[str]:
        if self.count_tokens(text) <= budget:
            return [text]
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=budget,
            chunk_overlap=min(self.overlap_tokens, max(budget - 1, 0)),
            length_function=self.count_tokens,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        return splitter.split_text(text)

    def process_pdf_markdown(
        self,
        markdown_text: str,
        file_path: str | Path,
        doc_id: Optional[str] = None,
    ) -> list[RAGChunk]:
        """Synchronously transform PDF Markdown into consistent RAG chunks."""
        sections = self.create_sections(markdown_text)
        if not sections:
            return []

        source_path = Path(file_path)
        document_id = doc_id or source_path.stem
        if not document_id.strip():
            raise ValueError("doc_id must not be empty")
        book = self.extract_book_metadata(source_path)
        interim: list[dict[str, Any]] = []

        for section in sections:
            section_text = section.page_content.strip()
            if not section_text:
                continue
            section_metadata = section.metadata.copy()
            section_path = self.build_section_path(section_metadata)
            prefix = f"[Book: {book['title']} | Section: {section_path}]\n\n"
            budget = self.max_chunk_tokens - self.count_tokens(prefix)
            if budget < 1:
                raise ValueError("Chunk metadata exceeds the configured token budget")

            for sub_index, content in enumerate(self._split_text(section_text, budget)):
                content = content.strip()
                if not content:
                    continue
                contextual_content = f"{prefix}{content}"
                interim.append(
                    {
                        "content": contextual_content,
                        "metadata": {
                            **section_metadata,
                            "section_path": section_path,
                            "sub_chunk_index": sub_index,
                            "contains_table": "|" in content,
                            "token_count": self.count_tokens(contextual_content),
                        },
                    }
                )

        total_chunks = len(interim)
        chunks = [
            RAGChunk(
                chunk_id=f"{document_id}_chunk_{index}",
                page_content=chunk_data["content"],
                metadata={
                    **chunk_data["metadata"],
                    "chunk_id": f"{document_id}_chunk_{index}",
                    "doc_id": document_id,
                    "book_id": document_id,
                    "title": book["title"],
                    "author": book["author"],
                    "file_path": str(source_path),
                    "source_type": "pdf_markdown",
                    "chunk_index": index,
                    "total_chunks": total_chunks,
                },
            )
            for index, chunk_data in enumerate(interim)
        ]
        logger.info("Chunked PDF source '%s' into %d chunks", source_path.name, len(chunks))
        return chunks

    async def aprocess_pdf_markdown(
        self,
        markdown_text: str,
        file_path: str | Path,
        doc_id: Optional[str] = None,
    ) -> list[RAGChunk]:
        """Async wrapper that keeps CPU-bound chunking off the event loop."""
        return await asyncio.to_thread(self.process_pdf_markdown, markdown_text, file_path, doc_id)
