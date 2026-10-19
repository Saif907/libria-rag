# Progressive context resolver placeholder.
"""
Progressive Context Resolver for Books RAG.
Retrieves neighboring preceding and succeeding chunks around any given chunk_id
in O(1) time using deterministic point IDs, enabling agents to resolve cut-off
sentences and view surrounding paragraphs with zero embedding costs.
"""
import asyncio
import logging
import re
import uuid
from typing import List, Optional
from app.rag.vector_store import QdrantVectorStore
from app.schemas.rag_schemas import RAGSearchResult


logger = logging.getLogger(__name__)


class ContextResolver:
    """
    Resolves neighboring chunks around a given chunk_id in Qdrant.
    """
    def __init__(self, vector_store: Optional[QdrantVectorStore] = None) -> None:
        self.vector_store = vector_store or QdrantVectorStore()
    @staticmethod
    def _point_id(chunk_id: str) -> str:
        """Computes deterministic UUID5 matching Qdrant point storage."""
        return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))
    def _parse_chunk_id(self, chunk_id: str) -> tuple[str, int]:
        """Extracts book_id and chunk index from 'book_id_chunk_12' format."""
        match = re.match(r"^(.*)_chunk_(\d+)$", chunk_id.strip())
        if not match:
            raise ValueError(f"Invalid chunk_id format: '{chunk_id}'. Expected format '<book_id>_chunk_<index>'.")
        return match.group(1), int(match.group(2))


    def get_neighbors(
        self,
        chunk_id: str,
        before: int = 1,
        after: int = 1,
    ) -> List[RAGSearchResult]:
        """
        Synchronously retrieves the target chunk along with its surrounding neighbors.
        """
        if not chunk_id or not chunk_id.strip():
            return []
        book_id, current_idx = self._parse_chunk_id(chunk_id)
        start_idx = max(0, current_idx - before)
        end_idx = current_idx + after
        # Generate sequential neighbor chunk IDs
        neighbor_chunk_ids = [f"{book_id}_chunk_{idx}" for idx in range(start_idx, end_idx + 1)]
        point_ids = [self._point_id(cid) for cid in neighbor_chunk_ids]
        # Retrieve points directly by UUID from Qdrant (O(1) lookup, zero embedding cost)
        try:
            records = self.vector_store.client.retrieve(
                collection_name=self.vector_store.collection_name,
                ids=point_ids,
                with_payload=True,
            )
        except Exception as error:
            logger.warning("Failed to retrieve chunk neighbors for '%s': %s", chunk_id, error)
            return []
        results: List[RAGSearchResult] = []
        for point in records:
            payload = point.payload or {}
            results.append(
                RAGSearchResult(
                    score=1.0,
                    chunk_id=str(payload.get("chunk_id", point.id)),
                    page_content=str(payload.get("page_content", "")),
                    metadata={k: v for k, v in payload.items() if k != "page_content"},
                )
            )
        # Sort chronologically by chunk_index
        results.sort(key=lambda r: int(r.metadata.get("chunk_index", 0)))
        return results

        
    async def aget_neighbors(
        self,
        chunk_id: str,
        before: int = 1,
        after: int = 1,
    ) -> List[RAGSearchResult]:
        """
        Asynchronously retrieves neighboring chunks off the main event loop.
        """
        return await asyncio.to_thread(self.get_neighbors, chunk_id, before, after)
    def format_expanded_context(self, chunks: List[RAGSearchResult], center_chunk_id: str) -> str:
        """
        Formats neighboring chunks into a continuous, readable book passage.
        """
        if not chunks:
            return f"No neighbor context found for chunk_id '{center_chunk_id}'."
        first_chunk = chunks[0]
        book = first_chunk.metadata.get("title") or first_chunk.metadata.get("book_id", "Book")
        author = first_chunk.metadata.get("author", "Author")
        section = first_chunk.metadata.get("section_path") or first_chunk.metadata.get("section", "General")
        header = f"### [Expanded Context] {book} by {author} | Section: {section}\n"
        passage_blocks = []
        for chunk in chunks:
            cid = chunk.chunk_id
            is_center = cid == center_chunk_id
            label = f"[Chunk {cid}] (Original Match)" if is_center else f"[Chunk {cid}]"
            passage_blocks.append(f"**{label}**:\n{chunk.page_content.strip()}")
        return header + "\n\n".join(passage_blocks)