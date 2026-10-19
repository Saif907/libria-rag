"""
Decoupled Low-Tier Synthesizer for Libria RAG.
Synthesizes a single grounded, actionable response from retrieved book chunks.
Enforces:
  1. Atomic citation matching (links LLM claims back to Qdrant chunk IDs and source_call_id).
  2. Regex fallback for bracketed [Book, Section] tags if structured citations list is empty.
  3. Actionable self-development persona with zero hedging filler.
  4. Graceful error handling for API timeouts and rate limits.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from app.agent.schemas import Citation, EffortTier, SynthesisOutput
from app.core.model_gateway import ModelGateway, ModelRole, gateway
from app.agent.prompts.synthesis import (
    LOW_TIER_SYNTHESIS_INSTRUCTIONS,
    LOW_TIER_SYNTHESIS_PROMPT_HASH,
    LOW_TIER_SYNTHESIS_PROMPT_NAME,
    LOW_TIER_SYNTHESIS_PROMPT_VERSION,
    build_low_tier_synthesis_user_prompt,
)


logger = logging.getLogger(__name__)


# =============================================================================
# 1. Pydantic LLM Output Schemas
# =============================================================================


class LowTierCitationItem(BaseModel):
    """Pydantic schema for an individual citation item emitted by the LLM."""
    book_title: str = Field(description="Title of the source book")
    section: str = Field(default="", description="Chapter, section, or rule name")
    quote: str = Field(default="", description="Exact or paraphrased supporting excerpt")
    chunk_id: str = Field(default="", description="ID of the matching context chunk")


class LowTierSynthesisResponse(BaseModel):
    """Structured output envelope from the fast synthesis LLM."""
    answer: str = Field(
        description="The complete pedagogical answer with inline [Book, Section] citations",
    )
    citations: List[LowTierCitationItem] = Field(
        default_factory=list,
        description="Structured citations matching the provided chunk IDs",
    )
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Model confidence score from 0.0 (no relevant info) to 1.0 (fully grounded)",
    )
    books_referenced: List[str] = Field(
        default_factory=list,
        description="List of distinct book titles referenced in the answer",
    )


class LowTierSynthesizer:
    """
    Tier 1 (Low) Synthesizer.
    Single-pass grounded synthesis with dual citation resolution (ID-match + regex fallback).
    """

    def __init__(self, model_gateway: Optional[ModelGateway] = None) -> None:
        self.model_gateway = model_gateway or gateway

    
    def _build_messages(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        history: Optional[List[Dict[str, str]]] = None,
    ) -> List[Dict[str, str]]:

        """Formats instructions, conversational history, and retrieved book chunks into system and user prompts."""
     
        user_prompt = build_low_tier_synthesis_user_prompt(query, chunks, history=history)
    
        return [
            {"role": "system", "content": LOW_TIER_SYNTHESIS_INSTRUCTIONS},
            {"role": "user", "content": user_prompt},
        ]


    def _resolve_citations(
        self,
        raw_citations: List[LowTierCitationItem],
        answer: str,
        chunks: List[Dict[str, Any]],
    ) -> List[Citation]:
        """
        Resolves verified Citation models with deterministic traceability:
        1. Attempts direct matching by chunk_id against retrieved chunks.
        2. Falls back to matching by book_title.
        3. If raw_citations is empty, applies regex parsing on bracketed [Book, Section] tags.
        """
        final_citations: List[Citation] = []
        chunk_map: Dict[str, Dict[str, Any]] = {
            str(c.get("chunk_id", "")): c for c in chunks if c.get("chunk_id")
        }
        # Step 1: Match structured citations emitted by the LLM
        if raw_citations:
            for item in raw_citations:
                matched_chunk = chunk_map.get(item.chunk_id)
                # If chunk_id wasn't an exact match, try matching by book title
                if not matched_chunk:
                    for c in chunks:
                        c_title = str(c.get("book_title", "")).lower()
                        if c_title and (c_title in item.book_title.lower() or item.book_title.lower() in c_title):
                            matched_chunk = c
                            break
                if matched_chunk:
                    final_citations.append(
                        Citation(
                            book_title=matched_chunk.get("book_title") or item.book_title,
                            author=matched_chunk.get("author", ""),
                            section=item.section or matched_chunk.get("section", ""),
                            chunk_id=str(matched_chunk.get("chunk_id", item.chunk_id)),
                            quote=item.quote or matched_chunk.get("content", "")[:200].strip(),
                            source_call_id=matched_chunk.get("source_call_id", ""),
                            relevance_score=float(matched_chunk.get("score", 0.0)),
                        )
                    )
                else:
                    final_citations.append(
                        Citation(
                            book_title=item.book_title,
                            section=item.section,
                            chunk_id=item.chunk_id,
                            quote=item.quote,
                        )
                    )
        # Step 2: Regex fallback if the model wrote [Book, Section] inline but returned citations=[]
        if not final_citations and answer and chunks:
            matches = re.findall(r"\[([^,\]]+)(?:,\s*([^\]]+))?\]", answer)
            seen_chunks = set()
            for book_match, section_match in matches:
                book_clean = book_match.strip()
                sec_clean = section_match.strip() if section_match else ""
                matched_chunk = None
                for c in chunks:
                    c_title = str(c.get("book_title", "")).strip().lower()
                    if c_title and (c_title in book_clean.lower() or book_clean.lower() in c_title):
                        c_id = str(c.get("chunk_id", ""))
                        if c_id not in seen_chunks:
                            matched_chunk = c
                            break
                if matched_chunk:
                    c_id = str(matched_chunk.get("chunk_id", ""))
                    seen_chunks.add(c_id)
                    final_citations.append(
                        Citation(
                            book_title=matched_chunk.get("book_title") or book_clean,
                            author=matched_chunk.get("author", ""),
                            section=sec_clean or matched_chunk.get("section", ""),
                            chunk_id=c_id,
                            quote=matched_chunk.get("content", "")[:200].strip(),
                            source_call_id=matched_chunk.get("source_call_id", ""),
                            relevance_score=float(matched_chunk.get("score", 0.0)),
                        )
                    )
        return final_citations 

    
    def synthesize(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        execution_id: str = "",
        history: Optional[List[Dict[str, str]]] = None,
    ) -> SynthesisOutput:

        """
        Synchronously synthesizes a grounded response from retrieved book excerpts.
        Gracefully handles LLM failures by returning an error synthesis output.
        """

        messages = self._build_messages(query=query, chunks=chunks, history=history)

        try:
            raw_response: LowTierSynthesisResponse = self.model_gateway.chat_structured(
                messages=messages,
                response_model=LowTierSynthesisResponse,
                role=ModelRole.SYNTHESIS,
                temperature=0.7,
            )

            final_citations = self._resolve_citations(
                raw_citations=raw_response.citations,
                answer=raw_response.answer,
                chunks=chunks
            )

            books_ref = raw_response.books_referenced or list({c.book_title for c in final_citations})

            return SynthesisOutput(
                answer=raw_response.answer,
                citations=final_citations,
                confidence=raw_response.confidence,
                books_referenced=books_ref,
                execution_id=execution_id,
                effort_tier=EffortTier.LOW,
                prompt_name=LOW_TIER_SYNTHESIS_PROMPT_NAME,
                prompt_version=LOW_TIER_SYNTHESIS_PROMPT_VERSION,
                prompt_hash=LOW_TIER_SYNTHESIS_PROMPT_HASH,
            )

        except Exception as exc:
            logger.error("LowTierSynthesizer sync failed: %s", exc)
            return SynthesisOutput(
                answer=f"I encountered an error while synthesizing advice from the books: {exc}",
                citations=[],
                confidence=0.0,
                books_referenced=[],
                execution_id=execution_id,
                effort_tier=EffortTier.LOW,
                prompt_name=LOW_TIER_SYNTHESIS_PROMPT_NAME,
                prompt_version=LOW_TIER_SYNTHESIS_PROMPT_VERSION,
                prompt_hash=LOW_TIER_SYNTHESIS_PROMPT_HASH,
            )


    async def asynthesize(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        execution_id: str = "",
        history: Optional[List[Dict[str, str]]] = None,
    ) -> SynthesisOutput: 
        """
        Asynchronously synthesizes a grounded response from retrieved book excerpts.
        Gracefully handles LLM failures by returning an error synthesis output.
        """
        messages = self._build_messages(query=query, chunks=chunks, history=history)
        try:
            raw_response: LowTierSynthesisResponse = await self.model_gateway.achat_structured(
                messages=messages,
                response_model=LowTierSynthesisResponse,
                role=ModelRole.SYNTHESIS,
                temperature=0.7,
            )
            final_citations = self._resolve_citations(
                raw_citations=raw_response.citations,
                answer=raw_response.answer,
                chunks=chunks,
            )
            books_ref = raw_response.books_referenced or list({c.book_title for c in final_citations})
            return SynthesisOutput(
                answer=raw_response.answer,
                citations=final_citations,
                confidence=raw_response.confidence,
                books_referenced=books_ref,
                execution_id=execution_id,
                effort_tier=EffortTier.LOW,
                prompt_name=LOW_TIER_SYNTHESIS_PROMPT_NAME,
                prompt_version=LOW_TIER_SYNTHESIS_PROMPT_VERSION,
                prompt_hash=LOW_TIER_SYNTHESIS_PROMPT_HASH,
            )
        except Exception as exc:
            logger.error("LowTierSynthesizer async failed: %s", exc)
            return SynthesisOutput(
                answer=f"I encountered an error while synthesizing advice from the books: {exc}",
                citations=[],
                confidence=0.0,
                books_referenced=[],
                execution_id=execution_id,
                effort_tier=EffortTier.LOW,
                prompt_name=LOW_TIER_SYNTHESIS_PROMPT_NAME,
                prompt_version=LOW_TIER_SYNTHESIS_PROMPT_VERSION,
                prompt_hash=LOW_TIER_SYNTHESIS_PROMPT_HASH,
            )

# Singleton instance for dependency injection across nodes & endpoints
low_synthesizer = LowTierSynthesizer()