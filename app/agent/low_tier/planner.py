"""
Decoupled Low-Tier Planner for Libria RAG.
Classifies incoming user queries into either:
  1. CONVERSATIONAL: Instant direct response (no retrieval, 0 vector tool cost).
  2. BOOK_RETRIEVAL: Dispatches a single targeted tool call (search_books / keyword_search_books).

Filter Invariant:
  In Low Tier, filters are mutually exclusive. A query can target either:
    - Specific book(s) (via UI tags, reader view, or LLM extraction)
    - Specific category/categories (via UI tags or LLM extraction)
    - The entire library (unscoped)
  A low-tier query never filters by both a book AND a category simultaneously.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Union
from uuid import uuid4
from pydantic import BaseModel, Field

from app.agent.schemas import (
    EffortTier,
    PlannerIntent,
    RequestPlan,
    ToolCallRequest,
)
from app.core.model_gateway import ModelGateway, ModelRole, gateway
from app.agent.prompts.low_tier_planner_prompt import (
    LOW_PLANNER_SYSTEM_PROMPT,
    PLANNER_PROMPT_NAME,
    PLANNER_PROMPT_VERSION,
    PLANNER_PROMPT_HASH
)

logger = logging.getLogger(__name__)


class LowTierPlanResponse(BaseModel):
    """Pydantic schema for structured output from the fast LLM planner."""

    intent: str = Field(
        ...,
        description="Must be either 'conversational' (greetings, identity) or 'book_retrieval' (advice, questions).",
    )
    direct_response: Optional[str] = Field(
        default=None,
        description="Direct friendly response if intent is 'conversational'. None otherwise.",
    )
    tool: str = Field(
        default="search_books",
        description="Tool to use if intent is 'book_retrieval'. E.g. 'search_books' or 'keyword_search_books'.",
    )
    query: str = Field(
        default="",
        description="The refined search query for the tool. Empty if conversational.",
    )
    book_filter: Optional[Union[str, List[str]]] = Field(
        default=None,
        description="Specific book ID/title or list of book IDs/titles if scoped to books, otherwise null.",
    )
    category_filter: Optional[Union[str, List[str]]] = Field(
        default=None,
        description="Specific category or list of categories (e.g. 'productivity', 'habits') if domain-scoped, otherwise null.",
    )
    thought: str = Field(
        default="",
        description="Brief 1-sentence reasoning for the routing decision.",
    )


class LowTierPlanner:
    """
    Tier 1 (Low) Planner.
    Single-pass intent classification and single-tool dispatch with mutually exclusive filtering.
    """

    def __init__(self, model_gateway: Optional[ModelGateway] = None) -> None:
        self.model_gateway = model_gateway or gateway

    def _build_messages(
        self,
        query: str,
        active_book_id: Optional[str] = None,
        tagged_books: Optional[List[str]] = None,
        tagged_categories: Optional[List[str]] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> List[Dict[str, str]]:
        """Constructs prompt messages injecting manual constraints and prior conversation context."""
        context_notes: List[str] = []

        if tagged_books:
            context_notes.append(f"User Tagged Books (@): {', '.join(tagged_books)}")
        elif tagged_categories:
            context_notes.append(f"User Tagged Categories (#): {', '.join(tagged_categories)}")
        elif active_book_id:
            context_notes.append(f"Active Reader Book: {active_book_id}")

        history_section = ""
        if history:
            formatted_turns: List[str] = []
            for turn in history:
                speaker = "User" if turn.get("role") == "user" else "Assistant"
                text = (turn.get("content") or "").strip()
                if text:
                    # Truncate turn if long to preserve planner token budget
                    snippet = text if len(text) <= 400 else text[:400] + "..."
                    formatted_turns.append(f"{speaker}: {snippet}")
            if formatted_turns:
                history_section = "Prior Conversation Context:\n" + "\n".join(formatted_turns) + "\n\n"

        user_content = f"{history_section}User Query: {query}"
        if context_notes:
            user_content = f"Context Constraints (Mandatory): {'; '.join(context_notes)}\n\n{user_content}"

        return [
            {"role": "system", "content": LOW_PLANNER_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

    def _resolve_filters(
        self,
        raw_plan: LowTierPlanResponse,
        active_book_id: Optional[str] = None,
        tagged_books: Optional[List[str]] = None,
        tagged_categories: Optional[List[str]] = None,
    ) -> tuple[Optional[Union[str, List[str]]], Optional[Union[str, List[str]]]]:
        """
        Resolves effective filters enforcing strict mutual exclusivity:
        1. Manual book tags (@books) take absolute priority -> Category is None.
        2. Manual category tags (#categories) take second priority -> Book is None.
        3. Active reader book takes third priority -> Category is None.
        4. No manual filter: LLM is permitted to extract from natural language.
           If LLM provides both, book_filter takes precedence -> Category is None.
        """
        # Case 1: Manual book tags selected by user
        if tagged_books:
            effective_book = tagged_books if len(tagged_books) > 1 else tagged_books[0]
            return effective_book, None

        # Case 2: Manual category tags selected by user
        if tagged_categories:
            effective_category = tagged_categories if len(tagged_categories) > 1 else tagged_categories[0]
            return None, effective_category

        # Case 3: Active reader book context
        if active_book_id:
            return active_book_id, None

        # Case 4: Open query — LLM natural language extraction (mutually exclusive)
        if raw_plan.book_filter:
            return raw_plan.book_filter, None
        if raw_plan.category_filter:
            return None, raw_plan.category_filter

        return None, None

    def _build_plan(
        self,
        raw_plan: LowTierPlanResponse,
        query: str,
        active_book_id: Optional[str] = None,
        tagged_books: Optional[List[str]] = None,
        tagged_categories: Optional[List[str]] = None,
    ) -> RequestPlan:
        """Converts raw LLM plan response into the formal RequestPlan object."""
        is_conv = raw_plan.intent.lower().strip() == "conversational"
        intent = PlannerIntent.CONVERSATIONAL if is_conv else PlannerIntent.BOOK_RETRIEVAL

        effective_book, effective_category = self._resolve_filters(
            raw_plan=raw_plan,
            active_book_id=active_book_id,
            tagged_books=tagged_books,
            tagged_categories=tagged_categories,
        )

        tool_calls: List[ToolCallRequest] = []

        if not is_conv:
            tool_name = (
                raw_plan.tool
                if raw_plan.tool in {"search_books", "keyword_search_books"}
                else "search_books"
            )
            search_query = raw_plan.query.strip() or query

            tool_input: Dict[str, Any] = {"query": search_query}
            if effective_book:
                tool_input["book_filter"] = effective_book
            if effective_category:
                tool_input["category_filter"] = effective_category

            tool_calls.append(
                ToolCallRequest(
                    tool_name=tool_name,
                    tool_input=tool_input,
                    purpose=f"Low-tier single-pass retrieval for: {search_query[:60]}",
                    reasoning=raw_plan.thought or f"Query requires book grounding via {tool_name}.",
                    priority=0,
                )
            )

        return RequestPlan(
            effort_tier=EffortTier.LOW,
            intent=intent,
            direct_response=raw_plan.direct_response if is_conv else None,
            tool_calls=tool_calls,
            book_filter=effective_book,
            thought=raw_plan.thought or (
                "Direct conversational response." if is_conv else f"Single retrieval via {tool_calls[0].tool_name}."
            ),
            prompt_name=PLANNER_PROMPT_NAME,
            prompt_version=PLANNER_PROMPT_VERSION,
            prompt_hash=PLANNER_PROMPT_HASH,
        )


    def _build_fallback_plan(
        self,
        query: str,
        active_book_id: Optional[str] = None,
        tagged_books: Optional[List[str]] = None,
        tagged_categories: Optional[List[str]] = None,
        error_msg: str = "",
    ) -> RequestPlan:
    
        """Constructs a deterministic fallback retrieval plan when LLM structured call fails."""
    
        dummy_raw = LowTierPlanResponse(intent="book_retrieval")
        effective_book, effective_category = self._resolve_filters(
            raw_plan=dummy_raw,
            active_book_id=active_book_id,
            tagged_books=tagged_books,
            tagged_categories=tagged_categories,
        )

        tool_input: Dict[str, Any] = {"query": query}
        if effective_book:
            tool_input["book_filter"] = effective_book
        if effective_category:
            tool_input["category_filter"] = effective_category

        return RequestPlan(
            effort_tier=EffortTier.LOW,
            intent=PlannerIntent.BOOK_RETRIEVAL,
            direct_response=None,
            tool_calls=[
                ToolCallRequest(
                    tool_name="search_books",
                    tool_input=tool_input,
                    purpose=f"Fallback retrieval for: {query[:60]}",
                    reasoning=f"Fallback single-retrieval plan due to planner error: {error_msg}",
                    priority=0,
                )
            ],

            book_filter=effective_book,
            thought=f"Fallback single-retrieval plan due to planner error: {error_msg}",
            prompt_name=PLANNER_PROMPT_NAME,
            prompt_version=PLANNER_PROMPT_VERSION,
            prompt_hash=PLANNER_PROMPT_HASH,
        )


    def plan(
        self,
        query: str,
        active_book_id: Optional[str] = None,
        tagged_books: Optional[List[str]] = None,
        tagged_categories: Optional[List[str]] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> RequestPlan:

        """
        Synchronously classifies the query and builds the RequestPlan.
        Falls back to a safe search_books retrieval if any exception occurs.
        """

        messages = self._build_messages(
            query=query,
            active_book_id=active_book_id,
            tagged_books=tagged_books,
            tagged_categories=tagged_categories,
            history=history,
        )

        try:
            raw_plan: LowTierPlanResponse = self.model_gateway.chat_structured(
                messages=messages,
                response_model=LowTierPlanResponse,
                role=ModelRole.FAST,
                temperature=0.0,
            )

            return self._build_plan(
                raw_plan=raw_plan,
                query=query,
                active_book_id=active_book_id,
                tagged_books=tagged_books,
                tagged_categories=tagged_categories,
            )

        except Exception as exc:
            logger.warning("LowTierPlanner sync failed: %s. Using fallback plan.", exc)
            return self._build_fallback_plan(
                query=query,
                active_book_id=active_book_id,
                tagged_books=tagged_books,
                tagged_categories=tagged_categories,
                error_msg=str(exc),
            )


    async def aplan(
        self,
        query: str,
        active_book_id: Optional[str] = None,
        tagged_books: Optional[List[str]] = None,
        tagged_categories: Optional[List[str]] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> RequestPlan:

        """
        Asynchronously classifies the query and builds the RequestPlan.
        Falls back to a safe search_books retrieval if any exception occurs.
        """

        messages = self._build_messages(
            query=query,
            active_book_id=active_book_id,
            tagged_books=tagged_books,
            tagged_categories=tagged_categories,
            history=history,
        )

        try:
            raw_plan: LowTierPlanResponse = await self.model_gateway.achat_structured(
                messages=messages,
                response_model=LowTierPlanResponse,
                role=ModelRole.FAST,
                temperature=0.0,
            )

            return self._build_plan(
                raw_plan=raw_plan,
                query=query,
                active_book_id=active_book_id,
                tagged_books=tagged_books,
                tagged_categories=tagged_categories,
            )

        except Exception as exc:
            logger.warning("LowTierPlanner async failed: %s. Using fallback plan.", exc)
        
            return self._build_fallback_plan(
                query=query,
                active_book_id=active_book_id,
                tagged_books=tagged_books,
                tagged_categories=tagged_categories,
                error_msg=str(exc),
            )


# Singleton instance for dependency injection across nodes & endpoints
low_planner = LowTierPlanner()
