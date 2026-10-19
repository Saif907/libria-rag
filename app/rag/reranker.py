import logging
import time
from typing import List, Optional

from app.core.model_gateway import ModelGateway, gateway
from app.schemas.rag_schemas import RAGSearchResult

logger = logging.getLogger(__name__)


class BookReranker:
    """
    Domain-specific Reranker for the Books RAG system.

    Uses Voyage AI (voyageai/rerank-2.5-lite) via ModelGateway:
      1. Cross-encoder precision rescoring over hybrid search candidates.
      2. Relevance score thresholding (drops low-relevance noise/distracters).
      3. Fallback safety (if reranking fails, falls back gracefully to Qdrant RRF scores).
      4. Auditable metadata tracking (keeps original RRF score and rerank score).
    """

    def __init__(
        self,
        gateway_instance: Optional[ModelGateway] = None,
        default_top_n: int = 5,
        default_min_score: float = 0.25,
    ):
        self.gateway = gateway_instance or gateway
        self._validate_parameters(default_top_n, default_min_score)
        self.default_top_n = default_top_n
        self.default_min_score = default_min_score

    @staticmethod
    def _validate_parameters(top_n: int, min_score: float) -> None:
        if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
            raise ValueError("top_n must be a positive integer")
        if isinstance(min_score, bool) or not isinstance(min_score, (int, float)) or not 0.0 <= min_score <= 1.0:
            raise ValueError("min_score must be between 0 and 1")

    def _resolve_parameters(self, top_n: Optional[int], min_score: Optional[float]) -> tuple[int, float]:
        target_top_n = self.default_top_n if top_n is None else top_n
        threshold = self.default_min_score if min_score is None else min_score
        self._validate_parameters(target_top_n, threshold)
        return target_top_n, float(threshold)

    @staticmethod
    def _apply_threshold(
        results: List[RAGSearchResult], threshold: float, top_n: int
    ) -> List[RAGSearchResult]:
        filtered = [result for result in results if result.score >= threshold]
        if not filtered and results:
            logger.info(
                "All %d reranked chunks fell below %.2f; retaining the strongest result.",
                len(results),
                threshold,
            )
            filtered = results[:1]
        return filtered[:top_n]

    def rerank(
        self,
        query: str,
        results: List[RAGSearchResult],
        top_n: Optional[int] = None,
        min_score: Optional[float] = None,
        model: Optional[str] = None,
    ) -> List[RAGSearchResult]:
        """
        Reranks hybrid search candidates and filters low-confidence matches.

        Args:
            query: User's advice or question query.
            results: List of candidate RAGSearchResults from Qdrant Hybrid search.
            top_n: Number of top chunks to return. Defaults to 5.
            min_score: Minimum relevance threshold (0.0 to 1.0). Chunks below this
                       score are filtered out. Defaults to 0.25.
            model: Optional model override. Defaults to config (voyageai/rerank-2.5-lite).

        Returns:
            List[RAGSearchResult] filtered and ordered by descending relevance.
        """
        if not results or not isinstance(query, str) or not query.strip():
            return []

        target_top_n, threshold = self._resolve_parameters(top_n, min_score)

        start_time = time.perf_counter()

        # 1. Call ModelGateway to execute cross-encoder rerank with Voyage 2.5-lite
        try:
            reranked_results = self.gateway.rerank(
                query=query,
                results=results,
                top_n=len(results),
                model=model,
            )
        except Exception as error:
            logger.warning("Reranking failed; using hybrid-search order: %s", error)
            reranked_results = results

        final_results = self._apply_threshold(reranked_results, threshold, target_top_n)
        elapsed = time.perf_counter() - start_time

        logger.info(
            "Reranked %d candidates -> %d final chunks (top_n=%d, min_score=%.2f) in %.2fs",
            len(results),
            len(final_results),
            target_top_n,
            threshold,
            elapsed,
        )

        return final_results

    async def arerank(
        self,
        query: str,
        results: List[RAGSearchResult],
        top_n: Optional[int] = None,
        min_score: Optional[float] = None,
        model: Optional[str] = None,
    ) -> List[RAGSearchResult]:
        """
        Asynchronously reranks hybrid search candidates and filters low-confidence matches.
        """
        if not results or not isinstance(query, str) or not query.strip():
            return []

        target_top_n, threshold = self._resolve_parameters(top_n, min_score)

        start_time = time.perf_counter()

        # 1. Call ModelGateway asynchronously to execute cross-encoder rerank
        try:
            reranked_results = await self.gateway.arerank(
                query=query,
                results=results,
                top_n=len(results),
                model=model,
            )
        except Exception as error:
            logger.warning("Async reranking failed; using hybrid-search order: %s", error)
            reranked_results = results

        final_results = self._apply_threshold(reranked_results, threshold, target_top_n)
        elapsed = time.perf_counter() - start_time

        logger.info(
            "Async reranked %d candidates -> %d final chunks (top_n=%d, min_score=%.2f) in %.2fs",
            len(results),
            len(final_results),
            target_top_n,
            threshold,
            elapsed,
        )

        return final_results


# Reusable alias and default singleton instance
Reranker = BookReranker
reranker = BookReranker()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    test_query = "How to build a habit without feeling overwhelmed?"
    sample_candidates = [
        RAGSearchResult(
            score=0.42,
            chunk_id="c1",
            page_content="[Book: Thinking, Fast and Slow | Section: SYSTEM 1 AND SYSTEM 2]\nSystem 1 operates automatically and quickly, with little or no effort and no sense of voluntary control.",
            metadata={"book_id": "thinking_fast_and_slow", "category": "psychology"},
        ),
        RAGSearchResult(
            score=0.55,
            chunk_id="c2",
            page_content="[Book: Atomic Habits | Section: THE 2-MINUTE RULE]\nWhen you start a new habit, it should take less than two minutes to do. Make it so easy you can't say no.",
            metadata={"book_id": "atomic_habits", "category": "productivity"},
        ),
        RAGSearchResult(
            score=0.38,
            chunk_id="c3",
            page_content="[Book: The Psychology of Money | Section: FREEDOM]\nThe highest form of wealth is the ability to wake up every morning and say, 'I can do whatever I want today.'",
            metadata={"book_id": "the_psychology_of_money", "category": "finance"},
        ),
    ]

    print("=== Testing BookReranker with Voyage AI ===")
    reranked = reranker.rerank(test_query, sample_candidates, top_n=2, min_score=0.20)

    for idx, item in enumerate(reranked, 1):
        print(f"\nRank {idx} | Rerank Score: {item.score:.4f} | Original RRF: {item.metadata.get('original_rrf_score')}")
        print(f"Book: {item.metadata.get('book_id')}")
        print(f"Excerpt: {item.page_content[:150]}...")
