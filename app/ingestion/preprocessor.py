import html
import logging
import re
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

# Precompiled regex targeting real content headers (Markdown levels 1-3).
_START_MARKER_PATTERNS = [
    r"^#{1,3}\s+(?:introduction|prologue|preface)\b",
    r"^#{1,3}\s+chapter\s+(?:[0-9]+|[a-z]+)\b",
    r"^#{1,3}\s+part\s+(?:[0-9]+|[a-z]+)\b",
    r"^#{1,3}\s+[0-9]+\.\s+[A-Za-z]",  # e.g., "## 1. The Power of Habits"
]

_START_MARKER_REGEX = re.compile(
    "|".join(f"(?:{p})" for p in _START_MARKER_PATTERNS),
    re.IGNORECASE | re.MULTILINE,
)

_TOC_LINE_REGEX = re.compile(r"^\s*\||\[.*?\]\(.*?\)", re.MULTILINE)


class MarkdownPreprocessor:
    """
    Handles text cleaning, OCR artifact repair, front-matter trimming,
    and whitespace normalization for markdown books to maximize BM25 and vector search recall.
    """

    def __init__(self, min_content_length: int = 500):
        self.min_content_length = min_content_length

    def sanitize_text(self, text: str) -> str:
        """
        Sanitizes raw markdown text by repairing OCR spacing glitches,
        joined punctuation boundaries, unescaped HTML entities, and formatting artifacts.
        """
        if not text:
            return ""

        # Step 1: Decode HTML entities (&amp; -> &, &quot; -> ", etc.)
        cleaned = html.unescape(text)

        # Step 2: Replace tabs, non-breaking spaces (\xa0), and zero-width spaces with regular space
        cleaned = re.sub(r"[\t\u00a0\u200b\u200e\u200f]", " ", cleaned)

        # Step 3: Repair missing space after Markdown Header hashes (e.g., "##Benefit" -> "## Benefit")
        cleaned = re.sub(r"^(#{1,6})([^\s#])", r"\1 \2", cleaned, flags=re.MULTILINE)

        # Step 4: Repair inline hash glued to words/numbers (e.g., "Benefit#2" -> "Benefit #2")
        cleaned = re.sub(r"([a-zA-Z0-9])#([0-9a-zA-Z])", r"\1 #\2", cleaned)

        # Step 5: Fix missing space after punctuation before capital letters or words (e.g., "progress.When" -> "progress. When")
        cleaned = re.sub(r"([a-z0-9])\.([A-Z])", r"\1. \2", cleaned)
        cleaned = re.sub(r"([a-zA-Z0-9])([,;:])([a-zA-Z])", r"\1\2 \3", cleaned)
        cleaned = re.sub(r"([a-zA-Z0-9])([?!])([A-Z])", r"\1\2 \3", cleaned)

        # Step 6: Fix glued dashes/hyphens between words (e.g., "work-asubtle" -> "work - asubtle")
        cleaned = re.sub(r"([a-zA-Z]{2,})[-—]([a-zA-Z]{2,})", r"\1 - \2", cleaned)

        # Step 7: Collapse redundant horizontal spaces while preserving newlines
        cleaned = re.sub(r"[^\S\r\n]+", " ", cleaned)

        # Step 8: Clean trailing spaces on each line and collapse 3+ newlines to 2
        cleaned = re.sub(r" +$", "", cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

        return cleaned.strip()

    def find_content_start_index(self, markdown_text: str) -> Optional[int]:
        """
        Scans for the first real section header while filtering out TOC and table false positives.
        """
        if not markdown_text:
            return None

        for match in _START_MARKER_REGEX.finditer(markdown_text):
            matched_str = match.group(0)
            if _TOC_LINE_REGEX.search(matched_str):
                continue
            return match.start()

        return None

    def trim_front_matter(self, markdown_text: str) -> Tuple[str, int]:
        """
        Trims front matter (title, copyright, TOC) from a Markdown book.
        
        Returns:
            Tuple[str, int]: (processed_markdown_text, trimmed_character_count)
        """
        start_idx = self.find_content_start_index(markdown_text)

        if start_idx is None or start_idx == 0:
            logger.info("No valid start marker found. Keeping full document intact.")
            return markdown_text, 0

        remaining_length = len(markdown_text) - start_idx
        if remaining_length < self.min_content_length:
            logger.warning(
                "Start marker matched too close to EOF (%d chars left). Keeping original text.",
                remaining_length,
            )
            return markdown_text, 0

        logger.info("Trimmed %d characters of front-matter.", start_idx)
        return markdown_text[start_idx:], start_idx

    def preprocess(self, markdown_text: str) -> Tuple[str, int]:
        """
        Full preprocessing pipeline:
        1. Trims front matter (copyright, TOC).
        2. Sanitizes text and repairs punctuation/spacing artifacts for BM25 and vector search.
        
        Returns:
            Tuple[str, int]: (cleaned_markdown_text, trimmed_character_count)
        """
        # Step 1: Trim front matter
        trimmed_text, trimmed_chars = self.trim_front_matter(markdown_text)

        # Step 2: Sanitize and normalize spacing
        sanitized_text = self.sanitize_text(trimmed_text)

        return sanitized_text, trimmed_chars
