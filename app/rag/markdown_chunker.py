import asyncio
import logging
from typing import Any, Dict, List, Optional, Union
import tiktoken
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from app.ingestion.preprocessor import MarkdownPreprocessor
from app.schemas.rag_schemas import RAGChunk, StreamedDocument

logger = logging.getLogger(__name__)


class MarkdownChunker:
    """
    Industry-standard, flexible two-stage Markdown Chunker for self-development books.
    
    Features:
      1. Preprocesses & sanitizes text (fixes OCR spacing, punctuation boundaries, HTML entities).
      2. Trims front-matter & non-actionable TOC publisher fluff.
      3. Splits hierarchically on Markdown headers (#, ##, ###).
      4. Recursively splits oversized sections using BPE token limits.
      5. Injects document & section breadcrumbs for high-accuracy dense vector & BM25 retrieval.
      6. Supports polymorphic input: StreamedDocument DTOs, raw text strings, or lists of either.
    """

    def __init__(
        self,
        max_chunk_tokens: int = 450,
        overlap_tokens: int = 50,
        encoding_name: str = "cl100k_base",
        trim_front_matter: bool = True,
    ):
        if isinstance(max_chunk_tokens, bool) or not isinstance(max_chunk_tokens, int) or max_chunk_tokens < 32:
            raise ValueError("max_chunk_tokens must be an integer of at least 32")
        if isinstance(overlap_tokens, bool) or not isinstance(overlap_tokens, int) or not 0 <= overlap_tokens < max_chunk_tokens:
            raise ValueError("overlap_tokens must be non-negative and smaller than max_chunk_tokens")
        self.max_chunk_tokens = max_chunk_tokens
        self.overlap_tokens = overlap_tokens
        self.trim_front_matter = trim_front_matter

        # Initialize BPE Tokenizer
        self.tokenizer = tiktoken.get_encoding(encoding_name)

        # Markdown Header Splitter Configuration
        self.headers_to_split_on = [
            ("#", "Header_1"),
            ("##", "Header_2"),
            ("###", "Header_3"),
        ]
        self.header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=self.headers_to_split_on,
            strip_headers=False,
        )

        # Front-matter and text sanitizer preprocessor
        self.preprocessor = MarkdownPreprocessor()

    def count_tokens(self, text: str) -> int:
        """Calculates exact BPE token count for a text string using tiktoken."""
        if not text:
            return 0
        return len(self.tokenizer.encode(text))

    def build_section_path(self, header_metadata: Dict[str, Any]) -> str:
        """
        Builds a human-readable breadcrumb path from header metadata.
        e.g. {"Header_1": "Chapter 1", "Header_2": "The 1st Law"} -> "Chapter 1 > The 1st Law"
        """
        headers = []
        for _, header_key in self.headers_to_split_on:
            if header_key in header_metadata and header_metadata[header_key]:
                headers.append(str(header_metadata[header_key]).strip())
        return " > ".join(headers) if headers else "Root Section"

    def split_headers(self, markdown_text: str):
        """Splits markdown text into structural sections based on headers."""
        if not markdown_text or not markdown_text.strip():
            return []
        return self.header_splitter.split_text(markdown_text)

    def _context_prefix(self, book_title: str, section_path: str) -> str:
        if section_path == "Root Section":
            return f"[Book: {book_title}]\n\n"
        return f"[Book: {book_title} | Section: {section_path}]\n\n"

    def _split_section(self, text: str, content_budget: int) -> List[str]:
        """Split content using the token budget left after retrieval context is added."""
        if self.count_tokens(text) <= content_budget:
            return [text]
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=content_budget,
            chunk_overlap=min(self.overlap_tokens, max(content_budget - 1, 0)),
            length_function=self.count_tokens,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        return splitter.split_text(text)

    def _process_markdown(
        self,
        raw_text: str,
        book_id: str,
        book_title: str,
        base_metadata: Dict[str, Any],
    ) -> List[RAGChunk]:
        """
        Internal core chunking engine shared across both Document and Raw Text inputs.
        """
        trimmed_chars = 0

        # Step 1: Preprocess, sanitize text, and trim front-matter if enabled
        if self.trim_front_matter:
            raw_text, trimmed_chars = self.preprocessor.preprocess(raw_text)
        else:
            raw_text = self.preprocessor.sanitize_text(raw_text)

        # Step 2: Split by Markdown Header hierarchy
        sections = self.split_headers(raw_text)
        if not sections:
            logger.warning("No sections produced for document: %s", book_id)
            return []

        intermediate_chunks: List[Dict[str, Any]] = []

        try:
            for section in sections:
                section_text = section.page_content.strip()
                if not section_text:
                    continue

                section_metadata = section.metadata.copy()
                section_path = self.build_section_path(section_metadata)
                context_prefix = self._context_prefix(book_title, section_path)
                content_budget = self.max_chunk_tokens - self.count_tokens(context_prefix)
                if content_budget < 1:
                    raise ValueError("Chunk metadata exceeds the configured token budget")

                # Reserve space for book and section context so final embedded chunks
                # never exceed max_chunk_tokens.
                for sub_idx, sub_content in enumerate(self._split_section(section_text, content_budget)):
                    sub_content = sub_content.strip()
                    if not sub_content:
                        continue
                    content_with_context = f"{context_prefix}{sub_content}"
                    intermediate_chunks.append({
                        "content": content_with_context,
                        "metadata": {
                            **section_metadata,
                            "section_path": section_path,
                            "sub_chunk_index": sub_idx,
                            "contains_table": "|" in sub_content,
                            "token_count": self.count_tokens(content_with_context),
                        },
                    })

            # Step 4: Assemble finalized RAGChunk objects with complete payload
            total_chunks = len(intermediate_chunks)
            final_rag_chunks: List[RAGChunk] = []

            for idx, chunk_data in enumerate(intermediate_chunks):
                chunk_id = f"{book_id}_chunk_{idx}"

                payload_metadata = {
                    **base_metadata,
                    **chunk_data["metadata"],
                    "chunk_id": chunk_id,
                    "doc_id": book_id,
                    "book_id": book_id,
                    "chunk_index": idx,
                    "total_chunks": total_chunks,
                    "trimmed_frontmatter_chars": trimmed_chars,
                }

                final_rag_chunks.append(
                    RAGChunk(
                        chunk_id=chunk_id,
                        page_content=chunk_data["content"],
                        metadata=payload_metadata,
                    )
                )

            logger.info(
                "Successfully chunked '%s' into %d chunks (trimmed %d chars front-matter).",
                book_id,
                total_chunks,
                trimmed_chars,
            )
            return final_rag_chunks

        except Exception as e:
            logger.exception("Failed to chunk markdown text for %s: %s", book_id, e)
            raise

    def chunk_document(self, document: StreamedDocument) -> List[RAGChunk]:
        """Processes a StreamedDocument DTO from GCS into standardized RAGChunk objects."""
        book_title = document.metadata.title or document.book_id.replace("_", " ").title()
        base_metadata = {
            "title": document.metadata.title,
            "author": document.metadata.author,
            "categories": document.metadata.categories,
            "published_date": document.metadata.published_date,
            "description": document.metadata.description,
            "gcs_uri": document.gcs_uri,
            "etag": document.etag,
            "source_type": "gcs_markdown",
        }
        return self._process_markdown(
            raw_text=document.content,
            book_id=document.book_id,
            book_title=book_title,
            base_metadata=base_metadata,
        )

    def chunk_text(
        self,
        markdown_text: str,
        book_id: str = "custom_doc",
        title: Optional[str] = None,
        author: Optional[str] = None,
        categories: Optional[List[str]] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[RAGChunk]:
        """
        Direct text chunking for strings, notebooks, and unit tests.
        """
        book_title = title or book_id.replace("_", " ").title()
        base_metadata = {
            "title": book_title,
            "author": author or "Unknown Author",
            "categories": categories or ["general"],
            "source_type": "raw_markdown",
            **(extra_metadata or {}),
        }
        return self._process_markdown(
            raw_text=markdown_text,
            book_id=book_id,
            book_title=book_title,
            base_metadata=base_metadata,
        )

    def chunk(
        self,
        target: Union[StreamedDocument, str, List[Union[StreamedDocument, str]]],
        **kwargs: Any,
    ) -> List[RAGChunk]:
        """
        Unified polymorphic dispatcher.
        Accepts:
          - StreamedDocument instance
          - Raw markdown text string
          - List of StreamedDocuments or strings
        """
        if isinstance(target, list):
            all_chunks: List[RAGChunk] = []
            for item in target:
                all_chunks.extend(self.chunk(item, **kwargs))
            return all_chunks

        if isinstance(target, StreamedDocument):
            return self.chunk_document(target)

        if isinstance(target, str):
            return self.chunk_text(markdown_text=target, **kwargs)

        raise TypeError(
            f"Unsupported target type for chunking: {type(target)}. Expected StreamedDocument, str, or list."
        )

    async def achunk(
        self,
        target: Union[StreamedDocument, str, List[Union[StreamedDocument, str]]],
        **kwargs: Any,
    ) -> List[RAGChunk]:
        """Run CPU-bound tokenization and splitting without blocking an async request loop."""
        return await asyncio.to_thread(self.chunk, target, **kwargs)


if __name__ == "__main__":
    chunker = MarkdownChunker()
