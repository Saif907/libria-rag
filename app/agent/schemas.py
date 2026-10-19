"""
Agent-layer schemas for the Libria 3-Tier Execution Engine.

All type contracts for tools, state, planning, reasoning, and synthesis
live in this single module — the agent's schema registry.

Sections:
  1. EffortTier       — Execution tier enum (LOW / MEDIUM / HIGH)
  2. EffortConfig     — Frozen limits, access control, and model routing per tier
  3. Tool Schemas     — ToolCallRequest / ToolCallResult with call_id tracing
  4. Access Control   — ToolAccessViolation / ToolAccessPolicy enforcement
  5. Sufficiency      — SufficiencyVerdict / SufficiencyCheckResult
  6. Planner Output   — PlannerIntent / RequestPlan (multi-tool dispatch)
  7. Reasoning        — ReasoningStep (HIGH tier ReAct observe-think-act)
  8. Citation         — Citation / SynthesisOutput with source traceability
  9. Agent State      — AgentState TypedDict (LangGraph shared memory)

Design Principles:
  - Every tool call gets a unique call_id for end-to-end tracing.
  - EffortConfig is frozen (immutable) — resolved once, threaded through state.
  - Tool access is enforced via ToolAccessPolicy before execution, never inside tools.
  - Violations are logged, not raised — the agent degrades gracefully.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from enum import StrEnum
from typing import (
    Annotated,
    Any,
    Dict,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    TypedDict,
    Union,
)
from uuid import uuid4

from langchain_core.messages import BaseMessage
# pyrefly: ignore [missing-import]
from langgraph.graph.message import add_messages
from pydantic import BaseModel, ConfigDict, Field

from app.core.model_gateway import ModelRole

logger = logging.getLogger(__name__)


# =============================================================================
# Section 1: Effort Tier Enum
# =============================================================================

class EffortTier(StrEnum):
    """Defines the three execution tiers for the Libria agent.

    Each tier represents a distinct trade-off between latency, cost,
    and answer depth. The tier is resolved once at request entry
    and never changes during execution.
    """

    LOW = "low"         # Quick Answer — 1 step, 1 tool call, no verification
    MEDIUM = "medium"   # Verified Answer — up to 3 steps, sufficiency checks
    HIGH = "high"       # Deep Exploration — up to 5 steps, full ReAct, thinking model


# =============================================================================
# Section 2: Effort Configuration (Limits + Access Control + Model Routing)
# =============================================================================

class EffortConfig(BaseModel):
    """Immutable execution contract bound to an effort tier.

    Resolved once at request entry and threaded through the entire
    LangGraph pipeline via AgentState. No node should ever re-resolve
    or mutate this — it is the single source of truth for what the
    current execution is allowed to do.

    This is the Strategy Pattern: the config IS the strategy.
    """

    model_config = ConfigDict(frozen=True)

    tier: EffortTier

    # ── Execution Limits ──
    max_steps: int = Field(
        description="Total ReAct loop iterations allowed",
    )
    max_tool_calls_per_step: int = Field(
        description="Maximum parallel tool calls permitted in a single step",
    )
    max_total_tool_calls: int = Field(
        description="Hard ceiling on tool calls across all steps combined",
    )
    max_retries_per_tool: int = Field(
        description="How many times a failed tool call can be retried",
    )

    # ── Tool Access Control ──
    allowed_tools: frozenset[str] = Field(
        description="Whitelist of registered tool names this tier can invoke. "
        "O(1) membership checks via frozenset.",
    )
    allow_same_tool_reuse: bool = Field(
        description="Whether the same tool can be called multiple times "
        "with different arguments within a single step",
    )
    allow_cross_book_search: bool = Field(
        description="Whether searches can deliberately span multiple books",
    )

    # ── Model Routing ──
    planner_role: ModelRole = Field(
        description="ModelRole used for the planning LLM call (FAST or THINKING)",
    )
    synthesis_role: ModelRole = Field(
        description="ModelRole used for the final synthesis LLM call",
    )
    requires_thinking: bool = Field(
        description="Whether chain-of-thought reasoning is enabled for this tier",
    )

    # ── Capability Flags ──
    enable_sufficiency_check: bool = Field(
        description="Post-retrieval quality evaluation gate (MEDIUM + HIGH)",
    )
    enable_query_reformulation: bool = Field(
        description="Permission to rewrite the query and search again (MEDIUM + HIGH)",
    )
    enable_query_decomposition: bool = Field(
        description="Permission to split a complex query into sub-queries (HIGH only)",
    )
    enable_context_expansion: bool = Field(
        description="Permission to call get_chunk_neighbors for surrounding context",
    )

    # ── Cost Controls ──
    max_input_tokens: int = Field(
        description="Token budget cap for LLM input per individual call",
    )
    max_output_tokens: int = Field(
        description="Token budget cap for LLM output per individual call",
    )

    # ── Metadata ──
    description: str = Field(
        description="Human-readable description of this tier's behavior",
    )


# ---------------------------------------------------------------------------
# Frozen Configuration Registry
# ---------------------------------------------------------------------------
# These are value objects — created once at import time, never mutated.
# When adding a new tool, add its name to the relevant allowed_tools sets.
# ---------------------------------------------------------------------------

EFFORT_CONFIGS: Dict[EffortTier, EffortConfig] = {
    EffortTier.LOW: EffortConfig(
        tier=EffortTier.LOW,
        # Limits
        max_steps=1,
        max_tool_calls_per_step=1,
        max_total_tool_calls=1,
        max_retries_per_tool=0,
        # Access Control
        allowed_tools=frozenset({"search_books", "keyword_search_books"}),
        allow_same_tool_reuse=False,
        allow_cross_book_search=False,
        # Model Routing
        planner_role=ModelRole.FAST,
        synthesis_role=ModelRole.SYNTHESIS,
        requires_thinking=False,
        # Capabilities
        enable_sufficiency_check=False,
        enable_query_reformulation=False,
        enable_query_decomposition=False,
        enable_context_expansion=False,
        # Cost
        max_input_tokens=2048,
        max_output_tokens=512,
        # Metadata
        description="Quick Answer — single retrieval, immediate synthesis",
    ),
    EffortTier.MEDIUM: EffortConfig(
        tier=EffortTier.MEDIUM,
        # Limits
        max_steps=3,
        max_tool_calls_per_step=2,
        max_total_tool_calls=4,
        max_retries_per_tool=1,
        # Access Control
        allowed_tools=frozenset({
            "search_books",
            "keyword_search_books",
            "get_chunk_neighbors",
        }),
        allow_same_tool_reuse=True,
        allow_cross_book_search=False,
        # Model Routing
        planner_role=ModelRole.FAST,
        synthesis_role=ModelRole.SYNTHESIS,
        requires_thinking=False,
        # Capabilities
        enable_sufficiency_check=True,
        enable_query_reformulation=True,
        enable_query_decomposition=False,
        enable_context_expansion=True,
        # Cost
        max_input_tokens=4096,
        max_output_tokens=1024,
        # Metadata
        description="Verified Answer — retrieval + sufficiency check + optional expansion",
    ),
    EffortTier.HIGH: EffortConfig(
        tier=EffortTier.HIGH,
        # Limits
        max_steps=5,
        max_tool_calls_per_step=4,
        max_total_tool_calls=10,
        max_retries_per_tool=1,
        # Access Control
        allowed_tools=frozenset({
            "search_books",
            "keyword_search_books",
            "get_chunk_neighbors",
            # Future tools — uncomment as they are built:
            # "search_personal_notes",
            # "search_web",
            # "traverse_knowledge_graph",
        }),
        allow_same_tool_reuse=True,
        allow_cross_book_search=True,
        # Model Routing
        planner_role=ModelRole.THINKING,
        synthesis_role=ModelRole.THINKING,
        requires_thinking=True,
        # Capabilities
        enable_sufficiency_check=True,
        enable_query_reformulation=True,
        enable_query_decomposition=True,
        enable_context_expansion=True,
        # Cost
        max_input_tokens=8192,
        max_output_tokens=2048,
        # Metadata
        description="Deep Exploration — multi-step ReAct with thinking model",
    ),
}


# =============================================================================
# Section 3: Tool Schemas (Request + Result + Traceability)
# =============================================================================

class ToolCallRequest(BaseModel):
    """A planned tool invocation emitted by the planner or reasoning node.

    Every request gets a unique call_id at creation time. This ID flows
    through execution (ToolCallResult), citations (Citation.source_call_id),
    and telemetry spans for end-to-end traceability.
    """

    call_id: str = Field(
        default_factory=lambda: uuid4().hex[:12],
        description="Unique identifier for tracing this specific tool call",
    )
    tool_name: str = Field(
        description="Registered tool name — must exist in ToolRegistry "
        "and be whitelisted in EffortConfig.allowed_tools",
    )
    tool_input: Dict[str, Any] = Field(
        default_factory=dict,
        description="Keyword arguments passed to the tool's _run / _arun method",
    )
    purpose: str = Field(
        default="",
        description="Semantic purpose of this call within a multi-tool batch "
        "(e.g. 'productivity angle', 'burnout recovery angle'). "
        "Ties to query decomposition.",
    )
    reasoning: str = Field(
        default="",
        description="Agent's rationale for choosing this tool and these arguments",
    )
    priority: int = Field(
        default=0,
        description="Execution priority within a parallel batch "
        "(lower = higher priority). Used for ordered synthesis.",
    )


class ToolCallResult(BaseModel):
    """Captured output from a single executed tool call.

    This is the evidence record — what actually happened when the tool ran.
    The call_id links back to the ToolCallRequest that planned this execution.
    """

    call_id: str = Field(
        description="Matches the ToolCallRequest.call_id that produced this result",
    )
    tool_name: str
    tool_input: Dict[str, Any]
    purpose: str = Field(
        default="",
        description="Propagated from the originating ToolCallRequest",
    )
    output: str = Field(
        description="Formatted string output returned by the tool",
    )

    # ── Execution Metadata ──
    step_index: int = Field(
        description="Which ReAct step produced this result (0-indexed)",
    )
    batch_id: str = Field(
        default="",
        description="Groups parallel calls dispatched in the same step "
        "(e.g. 'step_0_batch_0'). All results sharing a batch_id "
        "were executed concurrently via asyncio.gather.",
    )

    # ── Performance & Status ──
    latency_ms: float = Field(
        default=0.0,
        description="Wall-clock execution time in milliseconds",
    )
    success: bool = Field(default=True)
    error: Optional[str] = Field(
        default=None,
        description="Error message if the tool call failed",
    )
    retry_count: int = Field(
        default=0,
        description="Number of retry attempts before this result",
    )

    # ── Result Quality Indicators ──
    chunk_count: int = Field(
        default=0,
        description="Number of retrieval chunks returned by this call",
    )
    top_score: float = Field(
        default=0.0,
        description="Highest relevance/similarity score in the results",
    )

    # ── Timestamps ──
    started_at: Optional[datetime] = Field(default=None)
    completed_at: Optional[datetime] = Field(default=None)


# =============================================================================
# Section 4: Tool Access Enforcement
# =============================================================================

class ToolAccessViolation(BaseModel):
    """Records a blocked tool call attempt — for audit and debugging.

    Violations are logged and stored in AgentState.violations but never
    crash the agent. They provide a complete audit trail of what the
    planner attempted vs. what was actually permitted.
    """

    call_id: str = Field(description="The call_id of the blocked request")
    tool_name: str = Field(description="Tool that was requested")
    violation_type: str = Field(
        description="Category: 'tool_not_allowed' | 'step_limit' | "
        "'batch_limit' | 'total_call_limit' | 'reuse_denied' | 'capability_denied'",
    )
    tier: EffortTier = Field(description="The tier that was active when the violation occurred")
    message: str = Field(description="Human-readable explanation of the violation")
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
    )


class ToolAccessPolicy:
    """Stateless enforcer — validates tool calls against EffortConfig constraints.

    Sits between the planner/reasoning node and the tool executor node
    in the LangGraph pipeline. Every batch of planned tool calls passes
    through this layer before execution.

    Design: returns (approved, violations) — never raises exceptions.
    The agent continues with whatever was approved and logs what was blocked.
    """

    @staticmethod
    def validate_tool_calls(
        requests: List[ToolCallRequest],
        config: EffortConfig,
        current_step: int,
        total_calls_so_far: int,
        tools_used_this_step: Optional[Set[str]] = None,
    ) -> Tuple[List[ToolCallRequest], List[ToolAccessViolation]]:
        """Validates a batch of tool call requests against tier constraints.

        Checks are applied in priority order (most critical first):
          1. Step limit — has the agent exceeded max_steps?
          2. Batch limit — too many calls in this single step?
          3. Total call ceiling — would this exceed max_total_tool_calls?
          4. Tool whitelist — is the tool in allowed_tools?
          5. Reuse policy — is same-tool reuse permitted?
          6. Capability gates — does the tool require a disabled capability?

        Args:
            requests: Batch of tool calls to validate.
            config: The frozen EffortConfig for the active tier.
            current_step: Current ReAct step index (0-indexed).
            total_calls_so_far: Running count of tool calls already executed.
            tools_used_this_step: Tools already invoked in the current step.

        Returns:
            Tuple of (approved_calls, violations).
        """
        approved: List[ToolCallRequest] = []
        violations: List[ToolAccessViolation] = []
        used_this_step: Set[str] = tools_used_this_step.copy() if tools_used_this_step else set()

        # ── Check 1: Step limit ──
        if current_step >= config.max_steps:
            for req in requests:
                violations.append(
                    ToolAccessViolation(
                        call_id=req.call_id,
                        tool_name=req.tool_name,
                        violation_type="step_limit",
                        tier=config.tier,
                        message=(
                            f"Step {current_step} exceeds max_steps={config.max_steps} "
                            f"for tier {config.tier.value}"
                        ),
                    )
                )
            return approved, violations

        # ── Check 2: Per-step batch limit ──
        within_limit = requests[: config.max_tool_calls_per_step]
        over_limit = requests[config.max_tool_calls_per_step :]

        for req in over_limit:
            violations.append(
                ToolAccessViolation(
                    call_id=req.call_id,
                    tool_name=req.tool_name,
                    violation_type="batch_limit",
                    tier=config.tier,
                    message=(
                        f"Batch size {len(requests)} exceeds "
                        f"max_tool_calls_per_step={config.max_tool_calls_per_step}"
                    ),
                )
            )

        # ── Check 3-6: Per-request validation ──
        for req in within_limit:
            # Check 3: Total call ceiling
            if (total_calls_so_far + len(approved)) >= config.max_total_tool_calls:
                violations.append(
                    ToolAccessViolation(
                        call_id=req.call_id,
                        tool_name=req.tool_name,
                        violation_type="total_call_limit",
                        tier=config.tier,
                        message=(
                            f"Approving this call would exceed "
                            f"max_total_tool_calls={config.max_total_tool_calls} "
                            f"(already executed: {total_calls_so_far})"
                        ),
                    )
                )
                continue

            # Check 4: Tool whitelist
            if req.tool_name not in config.allowed_tools:
                violations.append(
                    ToolAccessViolation(
                        call_id=req.call_id,
                        tool_name=req.tool_name,
                        violation_type="tool_not_allowed",
                        tier=config.tier,
                        message=(
                            f"Tool '{req.tool_name}' is not in allowed_tools "
                            f"for tier {config.tier.value}: {sorted(config.allowed_tools)}"
                        ),
                    )
                )
                continue

            # Check 5: Reuse policy
            if not config.allow_same_tool_reuse and req.tool_name in used_this_step:
                violations.append(
                    ToolAccessViolation(
                        call_id=req.call_id,
                        tool_name=req.tool_name,
                        violation_type="reuse_denied",
                        tier=config.tier,
                        message=(
                            f"Tool '{req.tool_name}' already used this step "
                            f"and allow_same_tool_reuse=False for tier {config.tier.value}"
                        ),
                    )
                )
                continue

            # Check 6: Capability gates
            capability_violation = _check_capability_gate(req, config)
            if capability_violation:
                violations.append(capability_violation)
                continue

            # All checks passed
            approved.append(req)
            used_this_step.add(req.tool_name)

        if violations:
            logger.warning(
                "ToolAccessPolicy blocked %d of %d tool calls | tier=%s | step=%d",
                len(violations),
                len(requests),
                config.tier.value,
                current_step,
            )

        return approved, violations

    # Backward-compatible alias
    validate_calls = validate_tool_calls


def _check_capability_gate(
    req: ToolCallRequest,
    config: EffortConfig,
) -> Optional[ToolAccessViolation]:
    """Checks if a tool call requires a capability that the tier doesn't have.

    Maps tool names to the capability flags they depend on.
    Returns a ToolAccessViolation if the gate blocks, otherwise None.
    """
    # Tool name → required capability flag mapping
    capability_requirements: Dict[str, str] = {
        "get_chunk_neighbors": "enable_context_expansion",
        # Future capability gates:
        # "search_web": "enable_web_search",
        # "search_personal_notes": "enable_personal_notes",
    }

    required_capability = capability_requirements.get(req.tool_name)
    if required_capability is None:
        return None  # No capability gate for this tool

    if not getattr(config, required_capability, False):
        return ToolAccessViolation(
            call_id=req.call_id,
            tool_name=req.tool_name,
            violation_type="capability_denied",
            tier=config.tier,
            message=(
                f"Tool '{req.tool_name}' requires {required_capability}=True, "
                f"but tier {config.tier.value} has it disabled"
            ),
        )

    return None


# =============================================================================
# Section 5: Sufficiency Check (Medium + High tiers)
# =============================================================================

class SufficiencyVerdict(StrEnum):
    """Outcome of the context sufficiency evaluation.

    Drives the conditional edge in the LangGraph pipeline:
    - SUFFICIENT → proceed to synthesis
    - EXPAND → call get_chunk_neighbors on target chunks
    - REFORMULATE → rewrite query and search again
    - FALLBACK_TOOL → switch to the other search tool
    - DECOMPOSE → split query into sub-queries (HIGH tier only)
    """

    SUFFICIENT = "sufficient"
    EXPAND = "expand"
    REFORMULATE = "reformulate"
    FALLBACK_TOOL = "fallback_tool"
    DECOMPOSE = "decompose"


class SufficiencyCheckResult(BaseModel):
    """Structured output from the sufficiency evaluator LLM call.

    The sufficiency checker is a lightweight LLM call (ModelRole.FAST)
    that evaluates whether the retrieved chunks contain enough signal
    to produce a high-quality answer. It produces one of the five
    SufficiencyVerdict values along with action directives.
    """

    verdict: SufficiencyVerdict
    reasoning: str = Field(
        description="Explanation of why the chunks are or aren't sufficient",
    )
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Evaluator's confidence in the sufficiency verdict",
    )

    # ── Action Directives (populated based on verdict) ──
    suggested_query: Optional[str] = Field(
        default=None,
        description="Reformulated search query (when verdict=REFORMULATE)",
    )
    suggested_tool: Optional[str] = Field(
        default=None,
        description="Alternative tool to try (when verdict=FALLBACK_TOOL)",
    )
    target_chunk_ids: List[str] = Field(
        default_factory=list,
        description="Chunk IDs to expand with neighbors (when verdict=EXPAND)",
    )
    sub_queries: List[str] = Field(
        default_factory=list,
        description="Decomposed sub-queries (when verdict=DECOMPOSE, HIGH tier only)",
    )

    # ── Traceability ──
    evaluated_call_ids: List[str] = Field(
        default_factory=list,
        description="Which ToolCallResult.call_ids were evaluated in this check",
    )


# =============================================================================
# Section 6: Planner Output (tier-aware, multi-tool)
# =============================================================================

class PlannerIntent(StrEnum):
    """Classified user intent — determines the execution path."""

    CONVERSATIONAL = "conversational"  # Greetings, thanks, chit-chat → direct response
    BOOK_RETRIEVAL = "book_retrieval"  # Needs book context → tool dispatch


class RequestPlan(BaseModel):
    """Unified planning output — adapts based on effort tier.

    The planner emits one of these per planning step. The key design:
    tool_calls is a LIST — the planner can emit 1 call (LOW), 2 calls
    (MEDIUM with query + fallback), or up to 4 parallel decomposed calls (HIGH).

    The ToolAccessPolicy validates tool_calls before the executor touches them.
    """

    # ── Identity & Tracing ──
    plan_id: str = Field(
        default_factory=lambda: uuid4().hex[:12],
        description="Unique plan ID — ties to execution_id in AgentState",
    )
    effort_tier: EffortTier = Field(
        description="Which tier this plan executes under",
    )
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
    )

    # ── Core Decision ──
    intent: PlannerIntent = Field(
        description="Classified user intent: conversational or book_retrieval",
    )
    direct_response: Optional[str] = Field(
        default=None,
        description="Immediate response when intent=conversational "
        "(bypasses tool dispatch entirely)",
    )

    # ── Multi-Tool Dispatch ──
    tool_calls: List[ToolCallRequest] = Field(
        default_factory=list,
        description="Ordered list of tool calls to dispatch. "
        "LOW=1, MEDIUM=1-2, HIGH=1-4. "
        "Calls within a plan step execute in parallel via asyncio.gather.",
    )

    # ── Book Scoping ──
    book_filter: Optional[Union[str, List[str]]] = Field(
        default=None,
        description="Scoped book ID(s) from active_book or @tags, or null for all books",
    )

    # ── Reasoning ──
    thought: str = Field(
        default="",
        description="1-2 sentence rationale for the overall plan",
    )
    query_decomposition: Optional[List[str]] = Field(
        default=None,
        description="Sub-queries if the planner decomposed a complex query. "
        "Maps 1:1 to tool_calls by index.",
    )

    # ── Prompt Versioning (observability) ──
    prompt_name: str = Field(default="")
    prompt_version: str = Field(default="")
    prompt_hash: str = Field(default="")


# =============================================================================
# Section 7: Reasoning Step (HIGH tier ReAct loop)
# =============================================================================

class ReasoningStep(BaseModel):
    """A single observe → think → act cycle in the HIGH tier ReAct loop.

    The reasoning node (powered by ModelRole.THINKING) evaluates
    accumulated tool results, decides whether more evidence is needed,
    and either emits new tool calls or signals readiness to synthesize.
    """

    step_index: int = Field(
        description="Position in the ReAct sequence (0-indexed)",
    )
    step_id: str = Field(
        default_factory=lambda: uuid4().hex[:12],
        description="Unique ID for this reasoning step",
    )

    # ── Observe ──
    observation: str = Field(
        description="Summary of what the agent observed from previous tool results",
    )
    observed_call_ids: List[str] = Field(
        default_factory=list,
        description="Which ToolCallResult.call_ids the observation is based on "
        "(for traceability)",
    )

    # ── Think ──
    thought: str = Field(
        description="Chain-of-thought reasoning about what to do next — "
        "what's covered, what's missing, what angle to explore",
    )

    # ── Act ──
    actions: List[ToolCallRequest] = Field(
        default_factory=list,
        description="Next batch of tool calls to execute "
        "(empty list when should_synthesize=True)",
    )
    should_synthesize: bool = Field(
        default=False,
        description="True when the agent has gathered enough context "
        "to produce the final grounded answer",
    )

    # ── Timestamp ──
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
    )


# =============================================================================
# Section 8: Citation & Synthesis Output
# =============================================================================

class Citation(BaseModel):
    """Structured source attribution with end-to-end traceability.

    Every citation traces back to the exact tool call that retrieved
    the supporting evidence via source_call_id → ToolCallResult.call_id
    → ToolCallRequest.call_id.
    """

    book_title: str = Field(description="Title of the source book")
    author: str = Field(default="", description="Author of the book")
    section: str = Field(
        default="",
        description="Chapter, section, or topic within the book",
    )
    chunk_id: str = Field(
        default="",
        description="Exact chunk ID from the vector store",
    )
    quote: str = Field(
        default="",
        description="Brief supporting excerpt from the book",
    )

    # ── Traceability ──
    source_call_id: str = Field(
        default="",
        description="ToolCallResult.call_id that produced this chunk — "
        "the atomic tracing link from citation to tool execution",
    )
    relevance_score: float = Field(
        default=0.0,
        description="Retrieval/reranking relevance score for this chunk",
    )


class SynthesisOutput(BaseModel):
    """Structured output from the final synthesis LLM call.

    Contains both the user-facing answer and the execution metadata
    needed for observability, debugging, and cost tracking.
    """

    answer: str = Field(
        description="Complete grounded response to the user",
    )
    citations: List[Citation] = Field(default_factory=list)
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Model's self-assessed confidence in answer quality",
    )
    books_referenced: List[str] = Field(
        default_factory=list,
        description="Distinct book titles used in the answer",
    )

    # ── Execution Summary (embedded in response metadata) ──
    execution_id: str = Field(default="")
    effort_tier: Optional[EffortTier] = Field(default=None)
    steps_used: int = Field(default=0)
    tools_called: int = Field(default=0)
    total_latency_ms: float = Field(default=0.0)

    # ── Prompt Versioning (observability) ──
    prompt_name: str = Field(default="")
    prompt_version: str = Field(default="")
    prompt_hash: str = Field(default="")


# =============================================================================
# Section 9: Agent State (LangGraph shared memory)
# =============================================================================

class AgentState(TypedDict):
    """Core state flowing through the Libria LangGraph pipeline.

    This is the single shared memory object passed between all graph
    nodes. Every field is explicitly typed for traceability and
    observability. The state is the ONLY way nodes communicate —
    no side channels, no globals.

    Key design decisions:
      - execution_id ties every span, log, and artifact to one request.
      - effort_config is frozen — nodes read limits, never recompute them.
      - tool_history is append-only — full audit trail.
      - violations records blocked calls (audit, not crash).
      - reasoning_trace captures the HIGH tier chain-of-thought.
    """

    # ═══════════════════════════════════════════════════════════════════
    # Identity & Configuration
    # ═══════════════════════════════════════════════════════════════════
    messages: Annotated[Sequence[BaseMessage], add_messages]
    query: str                              # Original user query (immutable after entry)
    execution_id: str                       # Unique ID per user request — ties everything together
    effort_tier: EffortTier                 # Resolved tier for this request
    effort_config: EffortConfig             # Frozen config — the execution contract

    # ═══════════════════════════════════════════════════════════════════
    # Book Scoping
    # ═══════════════════════════════════════════════════════════════════
    active_book_id: Optional[str]           # Currently open book in the reader (if any)
    tagged_books: Optional[List[str]]       # @book tags from the query
    tagged_categories: Optional[List[str]]
    images: Optional[List[str]]  
    # ═══════════════════════════════════════════════════════════════════
    # Planning
    # ═══════════════════════════════════════════════════════════════════
    plan: Optional[RequestPlan]             # Current active plan (updated per planning step)

    # ═══════════════════════════════════════════════════════════════════
    # Execution Loop (ReAct)
    # ═══════════════════════════════════════════════════════════════════
    current_step: int                       # 0-indexed, compared against config.max_steps
    total_tool_calls: int                   # Running count, compared against config.max_total_tool_calls
    tool_history: List[ToolCallResult]      # Append-only log of every tool execution
    violations: List[ToolAccessViolation]   # Blocked calls — audit trail, not crash trigger
    reasoning_trace: List[ReasoningStep]    # HIGH tier only — observe/think/act chain

    # ═══════════════════════════════════════════════════════════════════
    # Retrieval Context
    # ═══════════════════════════════════════════════════════════════════
    retrieved_chunks: List[Dict[str, Any]]  # Accumulated chunks from all tool calls
    sufficiency: Optional[SufficiencyCheckResult]  # Latest sufficiency evaluation

    # ═══════════════════════════════════════════════════════════════════
    # Citations & Response
    # ═══════════════════════════════════════════════════════════════════
    citations: List[Citation]               # Structured citations for the final answer
    direct_response: Optional[str]          # Conversational bypass (no tool dispatch)
    final_response: Optional[str]           # Synthesized grounded answer

    # ═══════════════════════════════════════════════════════════════════
    # Control Flow & Status
    # ═══════════════════════════════════════════════════════════════════
    next_node: Optional[str]                # Explicit routing for LangGraph conditional edges
    is_complete: bool                       # Terminal flag — synthesis done or error occurred
    error: Optional[str]                    # Terminal error message (if any)

    # ═══════════════════════════════════════════════════════════════════
    # Cost & Performance Tracking
    # ═══════════════════════════════════════════════════════════════════
    total_latency_ms: float                 # Accumulated wall-clock time across all steps
    total_llm_calls: int                    # Count of LLM calls (planner + sufficiency + synthesis)
    started_at: Optional[Union[str, float]] # ISO 8601 timestamp or epoch seconds when request entered the graph

    