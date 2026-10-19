"""
Reading and Passage Explanation API router for Libria RAG.

Provides a low-latency, single-pass fast path for explaining highlighted passages
and page snapshots directly from the reader without agentic retrieval overhead.
"""

import logging
import time
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from app.core.model_gateway import gateway, ModelRole

logger = logging.getLogger(__name__)

router = APIRouter()

SYSTEM_EXPLAIN_PROMPT = """You are Libria's reading mentor — a world-class self-development guide inspired by the clarity, pedagogical structure, and scannability of ChatGPT and Readwise Ghostreader.

When a reader asks you to explain a passage, diagram, or page, format your output using Markdown with DOUBLE NEWLINES (\\n\\n) between every section, heading, and block to ensure optimal spacing.

Structure your response using this exact framework:

### 💡 The Big Picture

Provide a punchy 1–2 sentence summary of what the author is saying in plain, direct English. No filler or jargon.

- After that start explaining sections properly 
- Make sure u explain it well don't miss important information properly structure the 
response as needed to make it readable and understandable 
- don't half-ass explain the response 

Formatting Rules:
- CRITICAL: Always place a blank line (double newline) before and after EVERY heading (###), blockquote (>), and numbered/bulleted item.
- Never use generic introductory AI filler ("Sure, let's dive into...", "Here is an explanation..."). Start directly with the first heading.
- If a page image/diagram is attached, incorporate visual elements directly into the breakdown and example.
"""


class ExplainRequest(BaseModel):
    """Payload for direct passage or page explanation in the reader."""
    passage: Optional[str] = Field(
        default=None,
        description="The highlighted text passage from the book.",
    )
    page_number: Optional[int] = Field(
        default=None,
        ge=1,
        description="The active page number currently viewed in the reader.",
    )
    page_image: Optional[str] = Field(
        default=None,
        description="Base64 data URI of the page canvas for visual diagram/table analysis.",
    )
    book_id: Optional[str] = Field(
        default=None,
        description="Identifier of the active book.",
    )
    book_title: Optional[str] = Field(
        default=None,
        description="Human-readable title of the active book.",
    )
    query: Optional[str] = Field(
        default=None,
        description="User's custom question (e.g. 'Explain this', 'What does this diagram mean?').",
    )


class ExplainResponse(BaseModel):
    """Structured response containing the grounded explanation and metadata."""
    explanation: str
    book_title: Optional[str] = None
    page_number: Optional[int] = None
    passage_snippet: Optional[str] = None
    latency_ms: float = 0.0


@router.post(
    "/explain",
    response_model=ExplainResponse,
    status_code=status.HTTP_200_OK,
    summary="Directly explain a highlighted passage or page without agent overhead",
)
async def explain_passage(payload: ExplainRequest) -> ExplainResponse:
    """
    Executes a direct single-pass LLM call via the Model Gateway (ModelRole.FAST).
    Accepts text passages and/or page image snapshots (diagrams, illustrations, tables).
    """
    if not payload.passage and not payload.page_image and not payload.query:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one of 'passage', 'page_image', or 'query' must be provided.",
        )

    start_time = time.time()

    # 1. Build contextual prompt body
    prompt_sections: List[str] = []
    if payload.book_title:
        prompt_sections.append(f"**Book**: {payload.book_title}")
    if payload.page_number:
        prompt_sections.append(f"**Page**: {payload.page_number}")
    if payload.passage:
        prompt_sections.append(f"**Selected Excerpt**:\n\"\"\"\n{payload.passage.strip()}\n\"\"\"")

    user_question = (payload.query or "").strip()
    if not user_question:
        user_question = "Explain this excerpt clearly using the structured 5-part framework."
    prompt_sections.append(f"**Question / Directive**: {user_question}")

    text_body = "\n\n".join(prompt_sections)

    # 2. Format multimodal or pure-text message structure
    if payload.page_image:
        user_content: List[Dict[str, Any]] = [
            {"type": "text", "text": text_body},
            {
                "type": "image_url",
                "image_url": {"url": payload.page_image},
            },
        ]
    else:
        user_content = text_body

    messages = [
        {"role": "system", "content": SYSTEM_EXPLAIN_PROMPT},
        {"role": "user", "content": user_content},
    ]

    # 3. Direct Fast-Path LLM Execution
    # When a page image is attached, route directly to Google (Gemini) for native multimodal vision.
    # For text-only highlights, route to Groq (gpt-oss-120b) for maximum inference speed.
    target_provider = "google" if payload.page_image else None

    try:
        explanation = await gateway.achat(
            messages=messages,
            role=ModelRole.FAST,
            provider=target_provider,
            temperature=0.3,  # Lower temperature for disciplined, grounded formatting
            max_tokens=1200,
        )
    except Exception as exc:
        logger.error("Failed to generate passage explanation: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Explanation generation failed: {exc}",
        )

    latency_ms = (time.time() - start_time) * 1000

    snippet = None
    if payload.passage:
        snippet = payload.passage[:120].strip() + ("…" if len(payload.passage) > 120 else "")

    return ExplainResponse(
        explanation=explanation,
        book_title=payload.book_title,
        page_number=payload.page_number,
        passage_snippet=snippet,
        latency_ms=latency_ms,
    )
