import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
import re

from app.core.config import settings
from app.rag.reranker import BookReranker
from app.rag.retriever import BookRetriever
from app.rag.vector_store import QdrantVectorStore
from app.schemas.rag_schemas import RAGSearchResult

# Configure logging
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

DATA_PATH = Path(__file__).resolve().parent / "data" / "retrieval_eval_30.json"
CACHE_PATH = Path(__file__).resolve().parent / "data" / "retrieval_benchmark_cache.json"
OUTPUT_PATH = Path(__file__).resolve().parent / "data" / "benchmark_results.json"


# =============================================================================
# 1. DETERMINISTIC HIT EVALUATION
# =============================================================================

STOPWORDS = {"the", "a", "an", "of", "and", "in", "on", "at", "to", "for", "chapter", "part", "section"}
def normalize(text: str) -> str:
    """Removes punctuation, special characters, and normalizes whitespace."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def is_relevant_chunk(
    chunk: RAGSearchResult,
    target_book_id: str,
    target_section: str,
    target_keywords: List[str],
) -> bool:
    # 1. Book ID Verification (flexible slug matching)
    chunk_book = chunk.metadata.get("book_id") or chunk.metadata.get("title", "")
    norm_chunk_book = normalize(chunk_book)
    norm_target_book = normalize(target_book_id)
    if norm_target_book not in norm_chunk_book and norm_chunk_book not in norm_target_book:
        return False
    norm_content = normalize(chunk.page_content)
    norm_meta_section = normalize(chunk.metadata.get("section", ""))
    # 2. Robust Section Matching
    if target_section:
        norm_target_sec = normalize(target_section)
        # 2a. Direct normalized substring check
        if norm_target_sec in norm_meta_section or norm_target_sec in norm_content:
            return True
        # 2b. Significant Word Overlap (e.g., handles "Chapter 13: Two-Minute Rule" vs "Two Minute Rule")
        target_words = [w for w in norm_target_sec.split() if w not in STOPWORDS and len(w) > 1]
        if target_words:
            matched_words = [w for w in target_words if w in norm_meta_section or w in norm_content]
            if (len(matched_words) / len(target_words)) >= 0.75:
                return True
    # 3. Concept Keyword Safety Net (at least one key concept must be present)
    for kw in target_keywords:
        norm_kw = normalize(kw)
        if norm_kw in norm_content:
            return True
    return False



def calculate_ir_metrics(
    results_per_query: List[List[RAGSearchResult]],
    dataset: List[Dict[str, Any]],
    k_list: List[int] = [1, 3, 5],
) -> Dict[str, float]:
    """
    Calculates pure-Python Information Retrieval (IR) metrics:
      - Recall@K (Hit Rate@K)
      - Precision@K
      - Mean Reciprocal Rank (MRR)
      - NDCG@K (Normalized Discounted Cumulative Gain)
    """
    total_q = len(dataset)
    if total_q == 0:
        return {}

    recalls = {k: [] for k in k_list}
    precisions = {k: [] for k in k_list}
    ndcgs = {k: [] for k in k_list}
    reciprocal_ranks: List[float] = []

    for results, item in zip(results_per_query, dataset):
        target_book = item["target_book_id"]
        target_sec = item.get("target_section", "")
        target_kws = item.get("target_keywords", [])

        # Build binary relevance vector for this query's top chunks: e.g. [1, 0, 1, 0, 0]
        rel_vector = [
            1 if is_relevant_chunk(chunk, target_book, target_sec, target_kws) else 0
            for chunk in results
        ]

        # 1. Reciprocal Rank (first hit rank)
        first_hit = next((rank for rank, r in enumerate(rel_vector, 1) if r == 1), None)
        reciprocal_ranks.append(1.0 / first_hit if first_hit else 0.0)

        # 2. Metrics at each cutoff K (1, 3, 5)
        for k in k_list:
            k_slice = rel_vector[:k]
            # Recall@K (single-target: 1.0 if any relevant chunk found in top-K)
            recalls[k].append(1.0 if any(k_slice) else 0.0)
            # Precision@K (ratio of relevant chunks in top-K)
            precisions[k].append(sum(k_slice) / k)
            # NDCG@K
            dcg = sum(r / math.log2(idx + 1) for idx, r in enumerate(k_slice, 1))
            ideal_slice = sorted(k_slice, reverse=True)
            idcg = sum(r / math.log2(idx + 1) for idx, r in enumerate(ideal_slice, 1))
            ndcgs[k].append(dcg / idcg if idcg > 0 else 0.0)

    metrics = {}
    for k in k_list:
        metrics[f"recall@{k}"] = (sum(recalls[k]) / total_q) * 100
        metrics[f"hit_rate@{k}"] = metrics[f"recall@{k}"]  # backward-compatible alias
        metrics[f"precision@{k}"] = (sum(precisions[k]) / total_q) * 100
        metrics[f"ndcg@{k}"] = sum(ndcgs[k]) / total_q

    metrics["mrr"] = sum(reciprocal_ranks) / total_q
    return metrics
# =============================================================================
# 2. MAIN BENCHMARK RUNNER
# =============================================================================
def run_benchmark():
    print("==================================================================")
    print("      LIBRIA RAG: TWO-TIER RETRIEVAL BENCHMARK & EVALUATION       ")
    print("==================================================================")
    if not DATA_PATH.exists():
        print(f"Error: Dataset not found at {DATA_PATH}")
        return
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    # Containers for results and latency
    hybrid_raw_results: List[List[RAGSearchResult]] = []
    hybrid_reranked_results: List[List[RAGSearchResult]] = []
    hybrid_latencies: List[float] = []
    rerank_latencies: List[float] = []

    # Step 1: Check if retrieval cache exists on disk
    if CACHE_PATH.exists():
        print(f"Step 1/3: Loading cached retrieval results from: {CACHE_PATH.name}")
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            cached_entries = json.load(f)

        for entry in cached_entries:
            raw_chunks = [
                RAGSearchResult(
                    chunk_id=c["chunk_id"],
                    page_content=c["page_content"],
                    metadata=c["metadata"],
                    score=c["score"],
                )
                for c in entry["hybrid_raw_top5"]
            ]
            reranked_chunks = [
                RAGSearchResult(
                    chunk_id=c["chunk_id"],
                    page_content=c["page_content"],
                    metadata=c["metadata"],
                    score=c["score"],
                )
                for c in entry["hybrid_reranked_top5"]
            ]
            hybrid_raw_results.append(raw_chunks)
            hybrid_reranked_results.append(reranked_chunks)
            hybrid_latencies.append(entry["hybrid_latency_ms"])
            rerank_latencies.append(entry["rerank_latency_ms"])

        print(f"  -> Successfully loaded {len(cached_entries)} query results from cache (0 API calls).")
    else:
        print("Step 1/3: Executing Live Retrieval for all queries (Qdrant + Voyage AI)...")
        print("-" * 66)
        # Initialize Engine Components (Single instance to avoid lock contention)
        retriever = BookRetriever()
        vector_store = retriever.vector_store
        reranker = retriever.reranker

        cache_to_save = []
        for idx, item in enumerate(dataset, 1):
            query = item["query"]
            print(f"[{idx:02d}/{len(dataset):02d}] Query: {query[:60]}...")
            # 1. Pipeline A: Raw Qdrant Hybrid Search (Dense + BM25 + RRF)
            t0 = time.perf_counter()
            candidates = vector_store.search(query=query, top_k=20)
            t1 = time.perf_counter()
            raw_top5 = candidates[:5]
            hybrid_raw_results.append(raw_top5)
            h_lat = (t1 - t0) * 1000
            hybrid_latencies.append(h_lat)

            # 2. Pipeline B: Qdrant Hybrid + Voyage AI Cross-Encoder Rerank
            t2 = time.perf_counter()
            reranked_top5 = reranker.rerank(query=query, results=candidates, top_n=5)
            t3 = time.perf_counter()
            hybrid_reranked_results.append(reranked_top5)
            r_lat = (t3 - t0) * 1000  # Total end-to-end time
            rerank_latencies.append(r_lat)

            # Prepare serializable entry for disk cache
            cache_to_save.append({
                "query": query,
                "hybrid_raw_top5": [
                    {
                        "chunk_id": r.chunk_id,
                        "page_content": r.page_content,
                        "metadata": r.metadata,
                        "score": r.score,
                    }
                    for r in raw_top5
                ],
                "hybrid_reranked_top5": [
                    {
                        "chunk_id": r.chunk_id,
                        "page_content": r.page_content,
                        "metadata": r.metadata,
                        "score": r.score,
                    }
                    for r in reranked_top5
                ],
                "hybrid_latency_ms": h_lat,
                "rerank_latency_ms": r_lat,
            })

        # Immediately save cache to disk so results survive crashes or rate limits
        with open(CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(cache_to_save, f, indent=2)
        print(f"\nSaved {len(cache_to_save)} retrieval results to disk cache: {CACHE_PATH.name}")

        # Close retriever and release Qdrant local disk lock immediately
        retriever.close()

    # Calculate Deterministic IR Metrics
    print("\nStep 2/3: Computing Deterministic IR Metrics (Hit Rate & MRR)...")
    raw_ir = calculate_ir_metrics(hybrid_raw_results, dataset)
    rerank_ir = calculate_ir_metrics(hybrid_reranked_results, dataset)

    avg_hybrid_lat = sum(hybrid_latencies) / len(hybrid_latencies)
    avg_rerank_lat = sum(rerank_latencies) / len(rerank_latencies)

    # Immediately print IR Benchmark Table so results are visible without waiting for Ragas
    print("\n" + "=" * 80)
    print("                DETERMINISTIC RETRIEVAL BENCHMARK RESULTS                 ")
    print("=" * 80)
    print(f"{'Metric':<28} | {'Raw Hybrid RRF':<16} | {'Hybrid + Voyage':<16} | {'Lift'}")
    print("-" * 80)
    print(f"{'Recall@1 (Hit Rate@1)':<28} | {raw_ir['recall@1']:>14.1f}% | {rerank_ir['recall@1']:>14.1f}% | {rerank_ir['recall@1'] - raw_ir['recall@1']:>+6.1f}%")
    print(f"{'Recall@3 (Hit Rate@3)':<28} | {raw_ir['recall@3']:>14.1f}% | {rerank_ir['recall@3']:>14.1f}% | {rerank_ir['recall@3'] - raw_ir['recall@3']:>+6.1f}%")
    print(f"{'Recall@5 (Hit Rate@5)':<28} | {raw_ir['recall@5']:>14.1f}% | {rerank_ir['recall@5']:>14.1f}% | {rerank_ir['recall@5'] - raw_ir['recall@5']:>+6.1f}%")
    print(f"{'Precision@3':<28} | {raw_ir['precision@3']:>14.1f}% | {rerank_ir['precision@3']:>14.1f}% | {rerank_ir['precision@3'] - raw_ir['precision@3']:>+6.1f}%")
    print(f"{'Precision@5':<28} | {raw_ir['precision@5']:>14.1f}% | {rerank_ir['precision@5']:>14.1f}% | {rerank_ir['precision@5'] - raw_ir['precision@5']:>+6.1f}%")
    print(f"{'MRR (Mean Reciprocal Rank)':<28} | {raw_ir['mrr']:>15.3f} | {rerank_ir['mrr']:>15.3f} | {rerank_ir['mrr'] - raw_ir['mrr']:>+6.3f}")
    print(f"{'NDCG@3':<28} | {raw_ir['ndcg@3']:>15.3f} | {rerank_ir['ndcg@3']:>15.3f} | {rerank_ir['ndcg@3'] - raw_ir['ndcg@3']:>+6.3f}")
    print(f"{'NDCG@5':<28} | {raw_ir['ndcg@5']:>15.3f} | {rerank_ir['ndcg@5']:>15.3f} | {rerank_ir['ndcg@5'] - raw_ir['ndcg@5']:>+6.3f}")
    print("-" * 80)
    print(f"{'Average Latency':<28} | {avg_hybrid_lat:>13.1f} ms | {avg_rerank_lat:>13.1f} ms | {avg_rerank_lat - avg_hybrid_lat:>+6.1f} ms")
    print("=" * 80 + "\n")

    # Step 3: Run Semantic Evaluation with Gemini Enterprise Judge (google-genai)
    gemini_model = settings.GEMINI_MODEL or "gemini-2.5-flash"
    if gemini_model.startswith("google/"):
        gemini_model = gemini_model.replace("google/", "")
    print(f"Step 3/3: Running Semantic Evaluation (Gemini Enterprise Judge: {gemini_model})...")
    ragas_raw_scores = {"context_precision": 0.0, "context_recall": 0.0}
    ragas_rerank_scores = {"context_precision": 0.0, "context_recall": 0.0}
    try:
        import asyncio
        from google import genai
        from google.genai import types

        client = genai.Client(
            vertexai=True,
            project=getattr(settings, "GCP_PROJECT_ID", "996542170705"),
            location=getattr(settings, "GCP_LOCATION", "us-central1"),
            api_key=settings.GEMINI_API_KEY,
        )

        semaphore = asyncio.Semaphore(5)

        async def eval_single_query(query: str, reference: str, chunks: List[RAGSearchResult]):
            async with semaphore:
                contexts_text = "\n\n".join([f"[Chunk {i}]: {c.page_content}" for i, c in enumerate(chunks, 1)])
                precision_prompt = (
                    f"You are an expert evaluator for an Information Retrieval system.\n"
                    f"Question: {query}\n"
                    f"Reference Ground-Truth Answer: {reference}\n\n"
                    f"Retrieved Context Chunks (ranked from 1 to {len(chunks)}):\n{contexts_text}\n\n"
                    f"Task: For each chunk from 1 to {len(chunks)}, determine if it contains information useful (1) or irrelevant (0) to the Reference Answer.\n"
                    f"Return JSON: {{\"verdicts\": [1, 0, ...]}}"
                )

                recall_prompt = (
                    f"You are an expert evaluator for an Information Retrieval system.\n"
                    f"Question: {query}\n"
                    f"Reference Ground-Truth Answer: {reference}\n\n"
                    f"Retrieved Context Chunks:\n{contexts_text}\n\n"
                    f"Task:\n"
                    f"1. Break down the Reference Ground-Truth Answer into atomic factual claims.\n"
                    f"2. For each claim, check if it can be directly inferred (attributed=1) or cannot be inferred (attributed=0) from the Retrieved Context Chunks.\n"
                    f"Return JSON: {{\"claims\": [{{\"statement\": \"...\", \"attributed\": 1}}]}}"
                )

                config = types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                )

                res_p, res_r = await asyncio.gather(
                    client.aio.models.generate_content(model=gemini_model, contents=precision_prompt, config=config),
                    client.aio.models.generate_content(model=gemini_model, contents=recall_prompt, config=config),
                )

                # 1. Context Precision (mAP)
                try:
                    p_data = json.loads(res_p.text)
                    verdicts = p_data.get("verdicts", [])
                    cum_hits = 0
                    prec_sum = 0.0
                    total_hits = sum(verdicts)
                    for rank, v in enumerate(verdicts, 1):
                        if v == 1:
                            cum_hits += 1
                            prec_sum += cum_hits / rank
                    p_score = (prec_sum / total_hits) if total_hits > 0 else 0.0
                except Exception:
                    p_score = 0.0

                # 2. Context Recall (attributable claims)
                try:
                    r_data = json.loads(res_r.text)
                    claims = r_data.get("claims", [])
                    attr_count = sum(1 for c in claims if c.get("attributed") == 1)
                    r_score = (attr_count / len(claims)) if claims else 0.0
                except Exception:
                    r_score = 0.0

                return p_score, r_score

        async def run_semantic_eval():
            print("  Evaluating Pipeline A (Raw Hybrid) with Gemini Enterprise...")
            tasks_raw = [
                eval_single_query(item["query"], item["ground_truth_answer"], chunks)
                for item, chunks in zip(dataset, hybrid_raw_results)
            ]
            raw_scores = await asyncio.gather(*tasks_raw)

            print("  Evaluating Pipeline B (Hybrid + Voyage Reranker) with Gemini Enterprise...")
            tasks_rerank = [
                eval_single_query(item["query"], item["ground_truth_answer"], chunks)
                for item, chunks in zip(dataset, hybrid_reranked_results)
            ]
            rerank_scores = await asyncio.gather(*tasks_rerank)

            avg_p_raw = sum(s[0] for s in raw_scores) / len(raw_scores)
            avg_r_raw = sum(s[1] for s in raw_scores) / len(raw_scores)
            avg_p_rerank = sum(s[0] for s in rerank_scores) / len(rerank_scores)
            avg_r_rerank = sum(s[1] for s in rerank_scores) / len(rerank_scores)

            return {
                "raw": {"context_precision": avg_p_raw, "context_recall": avg_r_raw},
                "rerank": {"context_precision": avg_p_rerank, "context_recall": avg_r_rerank},
            }

        scores = asyncio.run(run_semantic_eval())
        ragas_raw_scores = scores["raw"]
        ragas_rerank_scores = scores["rerank"]
    except Exception as e:
        print(f"Warning: Semantic evaluation encountered an issue ({e}). Skipping semantic tier.")

    # =========================================================================
    # PRINT RESULTS COMPARISON TABLE
    # =========================================================================
    avg_hybrid_lat = sum(hybrid_latencies) / len(hybrid_latencies)
    avg_rerank_lat = sum(rerank_latencies) / len(rerank_latencies)
    print("\n" + "=" * 80)
    print("                     FINAL RETRIEVAL BENCHMARK REPORT                     ")
    print("=" * 80)
    print(f"{'Metric':<28} | {'Raw Hybrid RRF':<16} | {'Hybrid + Voyage':<16} | {'Lift'}")
    print("-" * 80)
    # Deterministic IR Metrics
    print(f"{'Recall@1 (Hit Rate@1)':<28} | {raw_ir['recall@1']:>14.1f}% | {rerank_ir['recall@1']:>14.1f}% | {rerank_ir['recall@1'] - raw_ir['recall@1']:>+6.1f}%")
    print(f"{'Recall@3 (Hit Rate@3)':<28} | {raw_ir['recall@3']:>14.1f}% | {rerank_ir['recall@3']:>14.1f}% | {rerank_ir['recall@3'] - raw_ir['recall@3']:>+6.1f}%")
    print(f"{'Recall@5 (Hit Rate@5)':<28} | {raw_ir['recall@5']:>14.1f}% | {rerank_ir['recall@5']:>14.1f}% | {rerank_ir['recall@5'] - raw_ir['recall@5']:>+6.1f}%")
    print(f"{'Precision@3':<28} | {raw_ir['precision@3']:>14.1f}% | {rerank_ir['precision@3']:>14.1f}% | {rerank_ir['precision@3'] - raw_ir['precision@3']:>+6.1f}%")
    print(f"{'Precision@5':<28} | {raw_ir['precision@5']:>14.1f}% | {rerank_ir['precision@5']:>14.1f}% | {rerank_ir['precision@5'] - raw_ir['precision@5']:>+6.1f}%")
    print(f"{'MRR (Mean Reciprocal Rank)':<28} | {raw_ir['mrr']:>15.3f} | {rerank_ir['mrr']:>15.3f} | {rerank_ir['mrr'] - raw_ir['mrr']:>+6.3f}")
    print(f"{'NDCG@3':<28} | {raw_ir['ndcg@3']:>15.3f} | {rerank_ir['ndcg@3']:>15.3f} | {rerank_ir['ndcg@3'] - raw_ir['ndcg@3']:>+6.3f}")
    print(f"{'NDCG@5':<28} | {raw_ir['ndcg@5']:>15.3f} | {rerank_ir['ndcg@5']:>15.3f} | {rerank_ir['ndcg@5'] - raw_ir['ndcg@5']:>+6.3f}")
    # Ragas Semantic Metrics
    if ragas_rerank_scores["context_precision"] > 0 or ragas_rerank_scores["context_recall"] > 0:
        print("-" * 80)
        p_lift = ragas_rerank_scores["context_precision"] - ragas_raw_scores["context_precision"]
        r_lift = ragas_rerank_scores["context_recall"] - ragas_raw_scores["context_recall"]
        print(f"{'Ragas Context Precision':<28} | {ragas_raw_scores['context_precision']:>15.3f} | {ragas_rerank_scores['context_precision']:>15.3f} | {p_lift:>+6.3f}")
        print(f"{'Ragas Context Recall':<28} | {ragas_raw_scores['context_recall']:>15.3f} | {ragas_rerank_scores['context_recall']:>15.3f} | {r_lift:>+6.3f}")
    print("-" * 80)
    print(f"{'Average Latency':<28} | {avg_hybrid_lat:>13.1f} ms | {avg_rerank_lat:>13.1f} ms | {avg_rerank_lat - avg_hybrid_lat:>+6.1f} ms")
    print("=" * 80)

    # Save detailed JSON report
    report_data = {
        "dataset_size": len(dataset),
        "raw_hybrid_ir": raw_ir,
        "reranked_ir": rerank_ir,
        "ragas_raw": ragas_raw_scores,
        "ragas_reranked": ragas_rerank_scores,
        "latency_ms": {
            "raw_hybrid_avg": avg_hybrid_lat,
            "reranked_avg": avg_rerank_lat,
        },
    }
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)
    print(f"\nSaved detailed benchmark report to: {OUTPUT_PATH}")
if __name__ == "__main__":
    run_benchmark()

        
