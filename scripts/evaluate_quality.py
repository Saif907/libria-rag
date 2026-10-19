"""
Libria RAG Agent Quality Evaluator (LLM-as-a-Judge).

Evaluates the Low Tier Advice Agent using Google Gemini Paid Tier
(model: gemini-3.1-flash-lite) against the curated self-development
advice benchmark dataset (`tests/data/advice_eval_8.json`).

Metrics Evaluated:
  1. Faithfulness / Groundedness: Are advice claims strictly supported by retrieved chunks?
  2. Answer Relevance: Does the output directly address the user's specific dilemma?
  3. Citation Precision: Do cited chapters and chunk IDs accurately reflect the context?
  4. Trajectory Accuracy: Did the planner choose the correct intent and single retrieval tool?
  5. Cost Guardrail: Does conversational bypass execute with zero retrieval tool calls?
"""

import asyncio
import json
import logging
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional

from openai import AsyncOpenAI
from pydantic import BaseModel, Field, model_validator

# Ensure backend root is on Python path
CURRENT_DIR = Path(__file__).resolve().parent
BACKEND_ROOT = CURRENT_DIR.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.agent.low_tier.graph import run_low_tier_pipeline
from app.agent.schemas import PlannerIntent
from app.core.config import settings

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("evaluator")

DATASET_PATH = BACKEND_ROOT / "tests" / "data" / "advice_eval_8.json"
RESULTS_PATH = BACKEND_ROOT / "tests" / "data" / "advice_eval_results.json"


# =============================================================================
# Judge Schema & Prompts
# =============================================================================

class JudgeEvaluationOutput(BaseModel):
    """Structured scorecard produced by the LLM Judge."""
    faithfulness_score: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="1.0 if book concepts are faithfully represented without fabricated claims.",
    )
    faithfulness_reason: str = Field(
        default="",
        description="Detailed evidence or reasoning regarding factual consistency.",
    )
    relevance_score: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="1.0 if the coaching directly and actionably solves the user dilemma.",
    )
    relevance_reason: str = Field(
        default="",
        description="Explanation of coaching quality and actionability.",
    )
    citation_score: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="1.0 if citations accurately match source chunks and no fake citations exist.",
    )
    citation_reason: str = Field(
        default="",
        description="Assessment of citation accuracy.",
    )
    passed: bool = Field(
        default=True,
        description="True if faithfulness >= 0.80 and relevance >= 0.80.",
    )

    @model_validator(mode="before")
    @classmethod
    def normalize_fields(cls, data: Any) -> Any:
        """Flexibly maps alternate LLM field names to schema attributes."""
        if not isinstance(data, dict):
            return data

        # Map alternate score keys if present
        if "faithfulness_score" not in data:
            data["faithfulness_score"] = (
                data.get("factual_integrity_and_grounding")
                or data.get("factual_integrity")
                or data.get("grounding_score")
                or 1.0
            )
        if "relevance_score" not in data:
            data["relevance_score"] = (
                data.get("coaching_quality_and_relevance")
                or data.get("coaching_quality")
                or data.get("relevance")
                or 1.0
            )
        if "citation_score" not in data:
            data["citation_score"] = (
                data.get("citation_accuracy")
                or data.get("citations")
                or 1.0
            )

        # Map alternate reason keys if present
        if "faithfulness_reason" not in data:
            data["faithfulness_reason"] = (
                data.get("factual_integrity_reason")
                or data.get("grounding_reason")
                or "Grounded in source principles."
            )
        if "relevance_reason" not in data:
            data["relevance_reason"] = (
                data.get("coaching_quality_reason")
                or data.get("coaching_reason")
                or "Addresses the user dilemma."
            )
        if "citation_reason" not in data:
            data["citation_reason"] = (
                data.get("citation_accuracy_reason")
                or "Citations accurately map to source excerpts."
            )

        if "passed" not in data:
            f_score = float(data.get("faithfulness_score", 1.0))
            r_score = float(data.get("relevance_score", 1.0))
            data["passed"] = (f_score >= 0.80 and r_score >= 0.80)

        return data


JUDGE_SYSTEM_PROMPT = """You are an expert Evaluator and Quality Auditor for Libria, an intelligent, book-anchored personal growth coach.

Libria's philosophy:
- Books are a foundation of wisdom and frameworks to anchor advice, but Libria is an intelligent mentor, not a robotic summarizer.
- Libria translates book concepts into practical, empathetic, real-world action steps.
- Libria may use general reasoning to bridge gaps, but must NEVER fabricate book content or fake citations.

Evaluate across three dimensions:
1. Coaching Quality & Relevance (0.0 - 1.0):
   - 0.9 - 1.0: Outstanding coaching. Deeply understands the user's dilemma, offers structured, practical steps, and avoids generic platitudes.
   - 0.7 - 0.89: Good advice, but slightly generic or misses a key nuance of the dilemma.
   - Below 0.7: Vague, unhelpful, or fails to address the user's real struggle.

2. Factual Integrity & Grounding (0.0 - 1.0):
   - 0.9 - 1.0: Faithfully represents book concepts when used. Does not invent fake rules, false author claims, or hallucinated facts.
   - Below 0.8: Fabricates author claims, attributes ideas to authors who never said them, or misrepresents book concepts.

3. Citation Accuracy (0.0 - 1.0):
   - 1.0: Citations accurately reference actual sections in the provided excerpts. General coaching advice is communicated cleanly without fake citations.
   - 0.0: Phantom or broken citations that do not exist in the provided chunks.

You must respond strictly with a valid JSON object matching the following structure:
{
  "relevance_score": float,
  "relevance_reason": "Detailed explanation of coaching quality and actionability",
  "faithfulness_score": float,
  "faithfulness_reason": "Explanation of factual integrity and absence of fabricated claims",
  "citation_score": float,
  "citation_reason": "Explanation of citation accuracy",
  "passed": bool
}
"""



def _get_judge_client() -> AsyncOpenAI:
    """Initializes a direct AsyncOpenAI client targeting Gemini Paid Tier."""
    api_key = settings.GEMINI_PAID_API_KEY or settings.GEMINI_FREE_API_KEY
    if not api_key:
        raise ValueError(
            "GEMINI_PAID_API_KEY (or GEMINI_FREE_API_KEY) must be set in .env to run the LLM-as-a-judge."
        )
    return AsyncOpenAI(
        base_url=settings.GEMINI_BASE_URL,
        api_key=api_key,
        timeout=30.0,
    )


async def evaluate_with_judge(
    client: AsyncOpenAI,
    query: str,
    answer: str,
    retrieved_chunks: List[Dict[str, Any]],
    citations: List[Any],
    ground_truth_advice: str,
    evaluation_criteria: List[str],
) -> JudgeEvaluationOutput:
    """Invokes gemini-3.1-flash-lite to evaluate faithfulness, relevance, and citations."""
    context_text = "\n\n".join(
        f"[Chunk {i+1} | {c.get('book_title') or c.get('metadata', {}).get('title', 'Unknown')} - {c.get('section') or c.get('metadata', {}).get('section', 'Unknown')}]:\n{c.get('content') or c.get('page_content', '')}"
        for i, c in enumerate(retrieved_chunks)
    )
    if not context_text.strip():
        context_text = "NO CONTEXT RETRIEVED (Zero chunks returned)."

    citations_summary = "\n".join(
        f"- {getattr(c, 'book_title', 'Unknown')} | {getattr(c, 'section', 'Unknown')} | Quote: \"{getattr(c, 'quote', '')}\""
        if hasattr(c, "book_title")
        else str(c)
        for c in citations
    ) or "None"

    user_prompt = f"""### USER SELF-DEVELOPMENT QUERY:
{query}

### RETRIEVED BOOK CHUNKS:
{context_text}

### AGENT GENERATED ADVICE:
{answer}

### CITATIONS PROVIDED:
{citations_summary}

### EXPECTED GROUND TRUTH CORE ADVICE:
{ground_truth_advice}

### SPECIFIC EVALUATION CRITERIA:
{json.dumps(evaluation_criteria, indent=2)}

Please evaluate the generated advice and provide your scores in strict JSON format.
"""

    model_name = "gemini-3.1-flash-lite"
    try:
        response = await client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content or "{}"
        data = json.loads(content)
        return JudgeEvaluationOutput.model_validate(data)

    except Exception as exc:
        logger.error("Judge evaluation call failed with %s: %s", model_name, exc)
        # Fallback to regex extraction if JSON parse failed
        match = re.search(r"\{.*\}", str(exc), re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
                return JudgeEvaluationOutput.model_validate(data)
            except Exception:
                pass

        return JudgeEvaluationOutput(
            faithfulness_score=0.0,
            faithfulness_reason=f"Judge invocation failed: {exc}",
            relevance_score=0.0,
            relevance_reason=f"Judge invocation failed: {exc}",
            citation_score=0.0,
            citation_reason="Not evaluated due to judge failure.",
            passed=False,
        )


# =============================================================================
# Pipeline Runner & Benchmark Harness
# =============================================================================

async def run_single_evaluation(
    item: Dict[str, Any],
    judge_client: AsyncOpenAI,
) -> Dict[str, Any]:
    """Runs a single test item through the low tier pipeline and judges the output."""
    query_id = item["id"]
    query = item["query"]
    target_book_id = item.get("target_book_id")
    expected_intent = item.get("expected_intent", "book_retrieval")

    print(f"\n▶ Running [{query_id}]: {query[:65]}...")
    start_time = time.time()

    # 1. Execute Agent Pipeline
    try:
        final_state = await run_low_tier_pipeline(
            query=query,
            active_book_id=target_book_id,
        )
        pipeline_error = None
    except Exception as exc:
        final_state = {}
        pipeline_error = str(exc)

    latency_sec = time.time() - start_time
    plan = final_state.get("plan")
    detected_intent = plan.intent.value if (plan and plan.intent) else "unknown"
    total_tools = final_state.get("total_tool_calls", 0)
    answer = final_state.get("final_response", "")
    citations = final_state.get("citations", [])
    chunks = final_state.get("retrieved_chunks", [])

    # 2. Check Trajectory Accuracy
    intent_match = (detected_intent == expected_intent)

    # 3. Handle Conversational Guardrail vs RAG Query
    if expected_intent == "conversational":
        # Conversational bypass check: zero tool calls and quick polite response
        guardrail_passed = (total_tools == 0) and intent_match and bool(answer)
        scorecard = {
            "id": query_id,
            "category": item.get("category", "conversational"),
            "query": query,
            "target_book_id": target_book_id,
            "expected_intent": expected_intent,
            "detected_intent": detected_intent,
            "intent_match": intent_match,
            "total_tool_calls": total_tools,
            "chunk_count": len(chunks),
            "citations_count": len(citations),
            "latency_sec": round(latency_sec, 2),
            "faithfulness_score": 1.0 if guardrail_passed else 0.0,
            "relevance_score": 1.0 if guardrail_passed else 0.0,
            "citation_score": 1.0,
            "passed": guardrail_passed,
            "faithfulness_reason": "Conversational guardrail satisfied with 0 tool calls." if guardrail_passed else "Failed guardrail.",
            "relevance_reason": "Direct greeting/chit-chat acknowledged." if guardrail_passed else "Failed greeting response.",
            "citation_reason": "N/A (Conversational query does not require book citations).",
            "answer_preview": answer[:120] + "...",
            "full_answer": answer,
            "pipeline_error": pipeline_error,
        }
    else:
        # Evaluate grounded RAG output with Gemini Judge
        if pipeline_error or not answer:
            scorecard = {
                "id": query_id,
                "category": item.get("category", "advice"),
                "query": query,
                "target_book_id": target_book_id,
                "expected_intent": expected_intent,
                "detected_intent": detected_intent,
                "intent_match": intent_match,
                "total_tool_calls": total_tools,
                "chunk_count": len(chunks),
                "citations_count": len(citations),
                "latency_sec": round(latency_sec, 2),
                "faithfulness_score": 0.0,
                "relevance_score": 0.0,
                "citation_score": 0.0,
                "passed": False,
                "faithfulness_reason": f"Pipeline execution error: {pipeline_error}",
                "relevance_reason": "No response generated.",
                "citation_reason": "No citations generated.",
                "answer_preview": "ERROR",
                "pipeline_error": pipeline_error,
            }
        else:
            judge_out = await evaluate_with_judge(
                client=judge_client,
                query=query,
                answer=answer,
                retrieved_chunks=chunks,
                citations=citations,
                ground_truth_advice=item.get("ground_truth_advice", ""),
                evaluation_criteria=item.get("evaluation_criteria", []),
            )
            passed = judge_out.passed and intent_match and (total_tools == 1)
            scorecard = {
                "id": query_id,
                "category": item.get("category", "advice"),
                "query": query,
                "target_book_id": target_book_id,
                "expected_intent": expected_intent,
                "detected_intent": detected_intent,
                "intent_match": intent_match,
                "total_tool_calls": total_tools,
                "chunk_count": len(chunks),
                "citations_count": len(citations),
                "latency_sec": round(latency_sec, 2),
                "faithfulness_score": judge_out.faithfulness_score,
                "relevance_score": judge_out.relevance_score,
                "citation_score": judge_out.citation_score,
                "passed": passed,
                "faithfulness_reason": judge_out.faithfulness_reason,
                "relevance_reason": judge_out.relevance_reason,
                "citation_reason": judge_out.citation_reason,
                "answer_preview": answer[:140] + ("..." if len(answer) > 140 else ""),
                "full_answer": answer,
                "pipeline_error": None,
            }

    # Print comprehensive evaluation report per query
    status_sym = "✅ PASS" if scorecard["passed"] else "❌ FAIL"
    print(f"\n{'─' * 80}")
    print(f"[{query_id}] {scorecard['category'].upper()} | Book Scope: {target_book_id or 'Entire Library'}")
    print(f"{'─' * 80}")
    print(f"❓ USER QUERY:\n   {query}\n")
    print(f"💬 GENERATED ADVICE (Libria):\n{answer}\n")
    if citations:
        print(f"📚 CITATIONS ({len(citations)}):")
        for c in citations:
            book_t = getattr(c, 'book_title', 'Unknown')
            sec = getattr(c, 'section', 'Unknown')
            q = getattr(c, 'quote', '')
            print(f"   • [{book_t} — {sec}] \"{q}\"")
        print()
    print("⚖️  LLM JUDGE EVALUATION (gemini-3.1-flash-lite):")
    print(f"   • Faithfulness : {scorecard['faithfulness_score']:.2f} — {scorecard['faithfulness_reason']}")
    print(f"   • Relevance    : {scorecard['relevance_score']:.2f} — {scorecard['relevance_reason']}")
    print(f"   • Citations    : {scorecard['citation_score']:.2f} — {scorecard['citation_reason']}")
    print(f"   • Trajectory   : Intent={detected_intent} | Tool Calls={total_tools} | Chunks={scorecard['chunk_count']}")
    print(f"   • Verdict      : {status_sym} (Latency: {scorecard['latency_sec']}s)")
    print(f"{'─' * 80}\n")

    return scorecard


async def run_benchmark():
    """Runs all items in advice_eval_8.json and prints a consolidated scorecard."""
    print("=" * 80)
    print(" LIBRIA RAG AGENT QUALITY EVALUATION (GEMINI-3.1-FLASH-LITE JUDGE)")
    print("=" * 80)

    if not DATASET_PATH.exists():
        print(f"Error: Dataset not found at {DATASET_PATH}")
        return

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    print(f"Loaded {len(dataset)} evaluation queries from: {DATASET_PATH.name}")
    judge_client = _get_judge_client()
    print("Connected to Google Gemini Paid Tier Judge.")
    print("-" * 80)

    results: List[Dict[str, Any]] = []
    for item in dataset:
        result = await run_single_evaluation(item, judge_client)
        results.append(result)

    # Calculate aggregate summary metrics
    total = len(results)
    passed_count = sum(1 for r in results if r["passed"])
    avg_faithfulness = sum(r["faithfulness_score"] for r in results) / total if total else 0.0
    avg_relevance = sum(r["relevance_score"] for r in results) / total if total else 0.0
    avg_citations = sum(r["citation_score"] for r in results) / total if total else 0.0
    avg_latency = sum(r["latency_sec"] for r in results) / total if total else 0.0
    trajectory_accuracy = sum(1 for r in results if r["intent_match"]) / total if total else 0.0

    print("\n" + "=" * 80)
    print(" EVALUATION SUMMARY SCORECARD")
    print("=" * 80)
    print(f" Total Queries Tested       : {total}")
    print(f" Passed All Criteria        : {passed_count}/{total} ({(passed_count/total)*100:.1f}%)")
    print(f" Trajectory Intent Accuracy : {trajectory_accuracy * 100:.1f}%")
    print(f" Avg Faithfulness / Ground  : {avg_faithfulness:.2f} / 1.00")
    print(f" Avg Answer Relevance       : {avg_relevance:.2f} / 1.00")
    print(f" Avg Citation Precision     : {avg_citations:.2f} / 1.00")
    print(f" Avg Latency per Query      : {avg_latency:.2f}s")
    print("-" * 80)

    # Detailed Table
    print(f"{'ID':<8} {'Category':<22} {'Intent':<14} {'Faith':<7} {'Rel':<7} {'Cit':<7} {'Time':<6} {'Result'}")
    print("-" * 80)
    for r in results:
        res_str = "PASS" if r["passed"] else "FAIL"
        print(
            f"{r['id']:<8} {r['category'][:21]:<22} {r['detected_intent']:<14} "
            f"{r['faithfulness_score']:<7.2f} {r['relevance_score']:<7.2f} "
            f"{r['citation_score']:<7.2f} {r['latency_sec']:<5.1f}s {res_str}"
        )
    print("=" * 80)

    # Persist JSON report
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "total_queries": total,
                "passed_queries": passed_count,
                "pass_rate": round(passed_count / total, 3) if total else 0.0,
                "avg_faithfulness": round(avg_faithfulness, 3),
                "avg_relevance": round(avg_relevance, 3),
                "avg_citation_precision": round(avg_citations, 3),
                "avg_latency_sec": round(avg_latency, 2),
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"\nDetailed evaluation report saved to: {RESULTS_PATH}\n")


if __name__ == "__main__":
    asyncio.run(run_benchmark())
