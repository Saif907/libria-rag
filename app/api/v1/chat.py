"""
Chat and Agent Advice API router for Libria RAG.
"""


import logging
import time
from typing import List, Optional
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from app.agent.low_tier.graph import run_low_tier_pipeline
from app.agent.schemas import Citation, EffortTier, PlannerIntent


logger = logging.getLogger(__name__)

router = APIRouter()

class MessageTurn(BaseModel):
    """A single turn in the conversation history."""
    role: str = Field(..., description="Role of the speaker: 'user' or 'assistant'.")
    content: str = Field(..., description="Text content of the message.")


class ChatRequest(BaseModel):
    """User query payload for the advice agent."""

    query: str = Field(..., min_length=1, description="The user's self-development question or greeting.")

    effort_tier: Optional[EffortTier] = Field(
        default=EffortTier.LOW,
        description="Target effort tier (defaults to 'low').",
    )
    active_book_id: Optional[str] = Field(
        default=None,
        description="Currently active book in the reader (e.g. 'atomic_habits').",
    )
    tagged_books: Optional[List[str]] = Field(
        default=None,
        description="Specific book IDs tagged by the user with @ syntax.",
    )
    tagged_categories: Optional[List[str]] = Field(
        default=None,
        description="Specific categories tagged by the user with # syntax.",
    )
    images: Optional[List[str]] = Field(
        default=None,
        description="Base64 data URIs of attached page snapshots or diagrams for multimodal analysis.",
    )
    history: Optional[List[MessageTurn]] = Field(
        default=None,
        description="Prior conversation turns for multi-turn coreference resolution and continuity.",
    )


class ChatResponse(BaseModel):
  
    """Grounded advice response with structured citations and audit telemetry."""
 
    execution_id: str
    effort_tier: str
    answer: str
    citations: List[Citation] = Field(default_factory=list)
    books_referenced: List[str] = Field(default_factory=list)
    is_conversational: bool = False
    plan_thought: Optional[str] = None
    total_tool_calls: int = 0
    total_latency_ms: float = 0.0


@router.post(
    "/",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    summary="Ask Libria for book grounded self-development advice",
)
async def ask_libria(payload: ChatRequest) -> ChatResponse:

    """
    Executes the decoupled Low Tier agent pipeline:
      1. LowPlanner: Classifies intent (conversational vs book retrieval).
      2. ToolAccessPolicy: Enforces tier boundaries.
      3. ToolExecutor: Fetches grounded chunks from Qdrant/Voyage.
      4. LowSynthesizer: Produces grounded response with atomic citations.
    """
    start_time = time.time()
    try:
        raw_history = [turn.model_dump() for turn in payload.history] if payload.history else None
        final_state = await run_low_tier_pipeline(
            query=payload.query,
            active_book_id=payload.active_book_id,
            tagged_books=payload.tagged_books,
            tagged_categories=payload.tagged_categories,
            images=payload.images,
            history=raw_history,
        )

    except Exception as exc:
        logger.error("Chat endpoint failure: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while processing your request: {exc}",
        )

    latency_ms = (time.time() - start_time) * 1000
    plan = final_state.get("plan")
    is_conv = bool(plan and plan.intent == PlannerIntent.CONVERSATIONAL)
    citations = final_state.get("citations") or []
    books = list({c.book_title for c in citations if c.book_title})
    
    return ChatResponse(
        execution_id=final_state.get("execution_id", ""),
        effort_tier=EffortTier.LOW.value,
        answer=final_state.get("final_response") or "No response could be generated.",
        citations=citations,
        books_referenced=books,
        is_conversational=is_conv,
        plan_thought=plan.thought if plan else None,
        total_tool_calls=final_state.get("total_tool_calls", 0),
        total_latency_ms=latency_ms,
    )
