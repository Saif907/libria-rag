"""
Unit tests for the Effort Policy and Agent Schemas.

Verifies:
  1. EffortTier enum values and completeness.
  2. EffortConfig immutability (frozen model).
  3. EFFORT_CONFIGS registry correctness and tier constraints.
  4. EffortPolicy.resolve() — explicit tier and default fallback.
  5. ToolCallRequest auto-generated call_id uniqueness.
  6. ToolAccessPolicy enforcement (whitelist, limits, reuse, capabilities).
  7. ToolAccessPolicy edge cases (empty batch, full ceiling, step overflow).
  8. Schema serialization round-trips (Pydantic model_dump / model_validate).
"""

import pytest

from app.agent.policy import EffortPolicy
from app.agent.schemas import (
    EFFORT_CONFIGS,
    Citation,
    EffortConfig,
    EffortTier,
    PlannerIntent,
    ReasoningStep,
    RequestPlan,
    SufficiencyCheckResult,
    SufficiencyVerdict,
    SynthesisOutput,
    ToolAccessPolicy,
    ToolAccessViolation,
    ToolCallRequest,
    ToolCallResult,
)
from app.core.model_gateway import ModelRole


# =============================================================================
# 1. EffortTier Enum
# =============================================================================

def test_effort_tier_has_three_values():
    """Verifies the enum contains exactly LOW, MEDIUM, HIGH."""
    assert set(EffortTier) == {EffortTier.LOW, EffortTier.MEDIUM, EffortTier.HIGH}


def test_effort_tier_string_values():
    """Verifies enum .value matches the expected lowercase strings."""
    assert EffortTier.LOW.value == "low"
    assert EffortTier.MEDIUM.value == "medium"
    assert EffortTier.HIGH.value == "high"


def test_effort_tier_from_string():
    """Verifies that tiers can be constructed from plain strings."""
    assert EffortTier("low") == EffortTier.LOW
    assert EffortTier("medium") == EffortTier.MEDIUM
    assert EffortTier("high") == EffortTier.HIGH


# =============================================================================
# 2. EffortConfig Immutability
# =============================================================================

def test_effort_config_is_frozen():
    """Verifies that EffortConfig instances cannot be mutated after creation."""
    config = EFFORT_CONFIGS[EffortTier.LOW]
    with pytest.raises(Exception):
        config.max_steps = 99  # type: ignore[misc]


def test_effort_config_allowed_tools_is_frozenset():
    """Verifies that allowed_tools is a frozenset for O(1) lookups and immutability."""
    for tier, config in EFFORT_CONFIGS.items():
        assert isinstance(config.allowed_tools, frozenset), (
            f"Tier {tier.value}: allowed_tools should be frozenset, "
            f"got {type(config.allowed_tools).__name__}"
        )


# =============================================================================
# 3. EFFORT_CONFIGS Registry
# =============================================================================

def test_effort_configs_has_all_tiers():
    """Verifies every EffortTier has a corresponding EffortConfig entry."""
    for tier in EffortTier:
        assert tier in EFFORT_CONFIGS, f"Missing config for tier: {tier.value}"


def test_effort_config_tier_matches_key():
    """Verifies that each config's .tier field matches its dictionary key."""
    for tier, config in EFFORT_CONFIGS.items():
        assert config.tier == tier


def test_low_tier_constraints():
    """Verifies LOW tier has the most restrictive limits."""
    config = EFFORT_CONFIGS[EffortTier.LOW]
    assert config.max_steps == 1
    assert config.max_tool_calls_per_step == 1
    assert config.max_total_tool_calls == 1
    assert config.max_retries_per_tool == 0
    assert config.allow_same_tool_reuse is False
    assert config.allow_cross_book_search is False
    assert config.requires_thinking is False
    assert config.enable_sufficiency_check is False
    assert config.enable_query_reformulation is False
    assert config.enable_query_decomposition is False
    assert config.enable_context_expansion is False
    assert config.planner_role == ModelRole.FAST
    assert config.synthesis_role == ModelRole.SYNTHESIS


def test_medium_tier_constraints():
    """Verifies MEDIUM tier has intermediate limits and capabilities."""
    config = EFFORT_CONFIGS[EffortTier.MEDIUM]
    assert config.max_steps == 3
    assert config.max_tool_calls_per_step == 2
    assert config.max_total_tool_calls == 4
    assert config.allow_same_tool_reuse is True
    assert config.requires_thinking is False
    assert config.enable_sufficiency_check is True
    assert config.enable_query_reformulation is True
    assert config.enable_query_decomposition is False
    assert config.enable_context_expansion is True
    assert "get_chunk_neighbors" in config.allowed_tools


def test_high_tier_constraints():
    """Verifies HIGH tier has the most permissive limits and all capabilities."""
    config = EFFORT_CONFIGS[EffortTier.HIGH]
    assert config.max_steps == 5
    assert config.max_tool_calls_per_step == 4
    assert config.max_total_tool_calls == 10
    assert config.allow_same_tool_reuse is True
    assert config.allow_cross_book_search is True
    assert config.requires_thinking is True
    assert config.enable_sufficiency_check is True
    assert config.enable_query_reformulation is True
    assert config.enable_query_decomposition is True
    assert config.enable_context_expansion is True
    assert config.planner_role == ModelRole.THINKING
    assert config.synthesis_role == ModelRole.THINKING


def test_tier_limits_are_monotonically_increasing():
    """Verifies that limits increase from LOW → MEDIUM → HIGH."""
    low = EFFORT_CONFIGS[EffortTier.LOW]
    med = EFFORT_CONFIGS[EffortTier.MEDIUM]
    high = EFFORT_CONFIGS[EffortTier.HIGH]

    assert low.max_steps < med.max_steps < high.max_steps
    assert low.max_total_tool_calls < med.max_total_tool_calls < high.max_total_tool_calls
    assert low.max_input_tokens < med.max_input_tokens < high.max_input_tokens
    assert low.max_output_tokens < med.max_output_tokens < high.max_output_tokens


def test_low_tier_tools_are_subset_of_medium():
    """Verifies that LOW tools are a subset of MEDIUM tools."""
    low_tools = EFFORT_CONFIGS[EffortTier.LOW].allowed_tools
    med_tools = EFFORT_CONFIGS[EffortTier.MEDIUM].allowed_tools
    assert low_tools.issubset(med_tools)


def test_medium_tier_tools_are_subset_of_high():
    """Verifies that MEDIUM tools are a subset of HIGH tools."""
    med_tools = EFFORT_CONFIGS[EffortTier.MEDIUM].allowed_tools
    high_tools = EFFORT_CONFIGS[EffortTier.HIGH].allowed_tools
    assert med_tools.issubset(high_tools)


# =============================================================================
# 4. EffortPolicy.resolve()
# =============================================================================

def test_policy_resolve_explicit_low():
    """Verifies explicit LOW tier resolution returns correct config."""
    config = EffortPolicy.resolve("test query", explicit_tier=EffortTier.LOW)
    assert config.tier == EffortTier.LOW
    assert config.max_steps == 1


def test_policy_resolve_explicit_medium():
    """Verifies explicit MEDIUM tier resolution returns correct config."""
    config = EffortPolicy.resolve("test query", explicit_tier=EffortTier.MEDIUM)
    assert config.tier == EffortTier.MEDIUM
    assert config.max_steps == 3


def test_policy_resolve_explicit_high():
    """Verifies explicit HIGH tier resolution returns correct config."""
    config = EffortPolicy.resolve("test query", explicit_tier=EffortTier.HIGH)
    assert config.tier == EffortTier.HIGH
    assert config.max_steps == 5


def test_policy_resolve_defaults_to_low():
    """Verifies that no explicit tier defaults to LOW for cost efficiency."""
    config = EffortPolicy.resolve("some question")
    assert config.tier == EffortTier.LOW


def test_policy_resolve_returns_frozen_config():
    """Verifies the returned config is the same frozen instance from the registry."""
    config = EffortPolicy.resolve("query", explicit_tier=EffortTier.HIGH)
    assert config is EFFORT_CONFIGS[EffortTier.HIGH]


# =============================================================================
# 5. ToolCallRequest — call_id Uniqueness
# =============================================================================

def test_tool_call_request_generates_unique_call_id():
    """Verifies each ToolCallRequest gets a unique auto-generated call_id."""
    req1 = ToolCallRequest(tool_name="search_books", tool_input={"query": "test"})
    req2 = ToolCallRequest(tool_name="search_books", tool_input={"query": "test"})
    assert req1.call_id != req2.call_id
    assert len(req1.call_id) == 12  # hex[:12]


def test_tool_call_request_preserves_explicit_call_id():
    """Verifies that manually set call_id is preserved."""
    req = ToolCallRequest(
        call_id="custom_id_123",
        tool_name="search_books",
        tool_input={"query": "test"},
    )
    assert req.call_id == "custom_id_123"


# =============================================================================
# 6. ToolAccessPolicy — Core Enforcement
# =============================================================================

def test_policy_approves_valid_low_tier_call():
    """Verifies that a valid LOW tier tool call passes all checks."""
    config = EFFORT_CONFIGS[EffortTier.LOW]
    req = ToolCallRequest(tool_name="search_books", tool_input={"query": "habits"})

    approved, violations = ToolAccessPolicy.validate_tool_calls(
        requests=[req], config=config, current_step=0, total_calls_so_far=0,
    )

    assert len(approved) == 1
    assert len(violations) == 0
    assert approved[0].call_id == req.call_id


def test_policy_blocks_disallowed_tool():
    """Verifies that a tool not in allowed_tools is blocked with correct violation type."""
    config = EFFORT_CONFIGS[EffortTier.LOW]
    req = ToolCallRequest(tool_name="get_chunk_neighbors", tool_input={"chunk_id": "abc"})

    approved, violations = ToolAccessPolicy.validate_tool_calls(
        requests=[req], config=config, current_step=0, total_calls_so_far=0,
    )

    assert len(approved) == 0
    assert len(violations) == 1
    assert violations[0].violation_type == "tool_not_allowed"
    assert violations[0].call_id == req.call_id
    assert violations[0].tier == EffortTier.LOW


def test_policy_blocks_step_limit_exceeded():
    """Verifies that calls are blocked when current_step >= max_steps."""
    config = EFFORT_CONFIGS[EffortTier.LOW]  # max_steps=1
    req = ToolCallRequest(tool_name="search_books", tool_input={"query": "test"})

    approved, violations = ToolAccessPolicy.validate_tool_calls(
        requests=[req], config=config, current_step=1, total_calls_so_far=0,
    )

    assert len(approved) == 0
    assert len(violations) == 1
    assert violations[0].violation_type == "step_limit"


def test_policy_blocks_total_call_ceiling():
    """Verifies that calls are blocked when total would exceed max_total_tool_calls."""
    config = EFFORT_CONFIGS[EffortTier.LOW]  # max_total_tool_calls=1
    req = ToolCallRequest(tool_name="search_books", tool_input={"query": "test"})

    approved, violations = ToolAccessPolicy.validate_tool_calls(
        requests=[req], config=config, current_step=0, total_calls_so_far=1,
    )

    assert len(approved) == 0
    assert len(violations) == 1
    assert violations[0].violation_type == "total_call_limit"


def test_policy_blocks_batch_exceeding_per_step_limit():
    """Verifies that excess calls in a batch are truncated with violations."""
    config = EFFORT_CONFIGS[EffortTier.LOW]  # max_tool_calls_per_step=1
    req1 = ToolCallRequest(tool_name="search_books", tool_input={"query": "q1"})
    req2 = ToolCallRequest(tool_name="keyword_search_books", tool_input={"query": "q2"})

    approved, violations = ToolAccessPolicy.validate_tool_calls(
        requests=[req1, req2], config=config, current_step=0, total_calls_so_far=0,
    )

    assert len(approved) == 1
    assert approved[0].call_id == req1.call_id
    assert len(violations) == 1
    assert violations[0].violation_type == "batch_limit"
    assert violations[0].call_id == req2.call_id


def test_policy_blocks_same_tool_reuse_when_disabled():
    """Verifies that LOW tier blocks same-tool reuse within a step."""
    config = EFFORT_CONFIGS[EffortTier.LOW]  # allow_same_tool_reuse=False

    req = ToolCallRequest(tool_name="search_books", tool_input={"query": "q2"})

    approved, violations = ToolAccessPolicy.validate_tool_calls(
        requests=[req],
        config=config,
        current_step=0,
        total_calls_so_far=0,
        tools_used_this_step={"search_books"},
    )

    assert len(approved) == 0
    assert len(violations) == 1
    assert violations[0].violation_type == "reuse_denied"


def test_policy_allows_same_tool_reuse_when_enabled():
    """Verifies that MEDIUM tier allows same-tool reuse with different args."""
    config = EFFORT_CONFIGS[EffortTier.MEDIUM]  # allow_same_tool_reuse=True

    req = ToolCallRequest(tool_name="search_books", tool_input={"query": "burnout"})

    approved, violations = ToolAccessPolicy.validate_tool_calls(
        requests=[req],
        config=config,
        current_step=0,
        total_calls_so_far=0,
        tools_used_this_step={"search_books"},
    )

    assert len(approved) == 1
    assert len(violations) == 0


def test_policy_blocks_capability_denied_context_expansion():
    """Verifies that get_chunk_neighbors is blocked when enable_context_expansion=False."""
    # LOW tier has the tool NOT in allowed_tools, so let's test with a custom config
    # where the tool IS allowed but capability is OFF
    config = EffortConfig(
        tier=EffortTier.LOW,
        max_steps=1,
        max_tool_calls_per_step=1,
        max_total_tool_calls=1,
        max_retries_per_tool=0,
        allowed_tools=frozenset({"get_chunk_neighbors"}),  # allowed in whitelist
        allow_same_tool_reuse=False,
        allow_cross_book_search=False,
        planner_role=ModelRole.FAST,
        synthesis_role=ModelRole.SYNTHESIS,
        requires_thinking=False,
        enable_sufficiency_check=False,
        enable_query_reformulation=False,
        enable_query_decomposition=False,
        enable_context_expansion=False,  # but capability is OFF
        max_input_tokens=2048,
        max_output_tokens=512,
        description="Test config: tool allowed but capability disabled",
    )

    req = ToolCallRequest(tool_name="get_chunk_neighbors", tool_input={"chunk_id": "abc"})

    approved, violations = ToolAccessPolicy.validate_tool_calls(
        requests=[req], config=config, current_step=0, total_calls_so_far=0,
    )

    assert len(approved) == 0
    assert len(violations) == 1
    assert violations[0].violation_type == "capability_denied"


# =============================================================================
# 7. ToolAccessPolicy — Edge Cases
# =============================================================================

def test_policy_handles_empty_request_batch():
    """Verifies that an empty batch of requests produces no approvals or violations."""
    config = EFFORT_CONFIGS[EffortTier.HIGH]

    approved, violations = ToolAccessPolicy.validate_tool_calls(
        requests=[], config=config, current_step=0, total_calls_so_far=0,
    )

    assert len(approved) == 0
    assert len(violations) == 0


def test_policy_high_tier_approves_parallel_batch():
    """Verifies that HIGH tier can approve up to 4 parallel tool calls."""
    config = EFFORT_CONFIGS[EffortTier.HIGH]  # max_tool_calls_per_step=4

    requests = [
        ToolCallRequest(tool_name="search_books", tool_input={"query": f"q{i}"})
        for i in range(4)
    ]

    approved, violations = ToolAccessPolicy.validate_tool_calls(
        requests=requests, config=config, current_step=0, total_calls_so_far=0,
    )

    assert len(approved) == 4
    assert len(violations) == 0


def test_policy_high_tier_truncates_at_five():
    """Verifies that HIGH tier truncates batch at max_tool_calls_per_step=4."""
    config = EFFORT_CONFIGS[EffortTier.HIGH]

    requests = [
        ToolCallRequest(tool_name="search_books", tool_input={"query": f"q{i}"})
        for i in range(5)
    ]

    approved, violations = ToolAccessPolicy.validate_tool_calls(
        requests=requests, config=config, current_step=0, total_calls_so_far=0,
    )

    assert len(approved) == 4
    assert len(violations) == 1
    assert violations[0].violation_type == "batch_limit"


def test_violation_includes_timestamp():
    """Verifies that ToolAccessViolation records include a timestamp."""
    config = EFFORT_CONFIGS[EffortTier.LOW]
    req = ToolCallRequest(tool_name="get_chunk_neighbors", tool_input={})

    _, violations = ToolAccessPolicy.validate_tool_calls(
        requests=[req], config=config, current_step=0, total_calls_so_far=0,
    )

    assert violations[0].timestamp is not None


# =============================================================================
# 8. Schema Serialization Round-Trips
# =============================================================================

def test_tool_call_request_round_trip():
    """Verifies ToolCallRequest serializes and deserializes correctly."""
    req = ToolCallRequest(
        tool_name="search_books",
        tool_input={"query": "habits", "top_k": 5},
        purpose="main retrieval",
        reasoning="User asked about habits",
        priority=0,
    )
    data = req.model_dump()
    restored = ToolCallRequest.model_validate(data)
    assert restored.tool_name == req.tool_name
    assert restored.tool_input == req.tool_input
    assert restored.call_id == req.call_id
    assert restored.purpose == req.purpose


def test_tool_call_result_round_trip():
    """Verifies ToolCallResult serializes and deserializes correctly."""
    result = ToolCallResult(
        call_id="abc123",
        tool_name="search_books",
        tool_input={"query": "focus"},
        output="Book excerpt about focus...",
        step_index=0,
        batch_id="step_0_batch_0",
        latency_ms=145.3,
        success=True,
        chunk_count=5,
        top_score=0.92,
    )
    data = result.model_dump()
    restored = ToolCallResult.model_validate(data)
    assert restored.call_id == "abc123"
    assert restored.latency_ms == 145.3
    assert restored.chunk_count == 5


def test_request_plan_round_trip():
    """Verifies RequestPlan with multi-tool dispatch serializes correctly."""
    plan = RequestPlan(
        effort_tier=EffortTier.HIGH,
        intent=PlannerIntent.BOOK_RETRIEVAL,
        tool_calls=[
            ToolCallRequest(tool_name="search_books", tool_input={"query": "productivity"}),
            ToolCallRequest(tool_name="search_books", tool_input={"query": "burnout"}),
        ],
        thought="Decomposed into productivity and burnout angles",
        query_decomposition=["productivity systems", "burnout recovery"],
    )
    data = plan.model_dump()
    restored = RequestPlan.model_validate(data)
    assert len(restored.tool_calls) == 2
    assert restored.effort_tier == EffortTier.HIGH
    assert restored.query_decomposition == ["productivity systems", "burnout recovery"]


def test_sufficiency_check_result_round_trip():
    """Verifies SufficiencyCheckResult with action directives serializes correctly."""
    result = SufficiencyCheckResult(
        verdict=SufficiencyVerdict.EXPAND,
        reasoning="Top chunk cuts off mid-sentence",
        confidence=0.7,
        target_chunk_ids=["ah_42", "ah_43"],
        evaluated_call_ids=["call_abc"],
    )
    data = result.model_dump()
    restored = SufficiencyCheckResult.model_validate(data)
    assert restored.verdict == SufficiencyVerdict.EXPAND
    assert restored.target_chunk_ids == ["ah_42", "ah_43"]


def test_citation_with_source_call_id():
    """Verifies Citation carries source_call_id for traceability."""
    citation = Citation(
        book_title="Atomic Habits",
        author="James Clear",
        section="Chapter 2: Identity-Based Habits",
        chunk_id="ah_chunk_15",
        quote="Every action is a vote for the person you want to become.",
        source_call_id="abc123",
        relevance_score=0.95,
    )
    data = citation.model_dump()
    assert data["source_call_id"] == "abc123"
    assert data["relevance_score"] == 0.95


def test_synthesis_output_round_trip():
    """Verifies SynthesisOutput with execution summary serializes correctly."""
    output = SynthesisOutput(
        answer="Here's what the books say about productivity...",
        citations=[
            Citation(book_title="Deep Work", source_call_id="call_1"),
            Citation(book_title="Atomic Habits", source_call_id="call_2"),
        ],
        confidence=0.88,
        books_referenced=["Deep Work", "Atomic Habits"],
        execution_id="exec_abc",
        effort_tier=EffortTier.HIGH,
        steps_used=3,
        tools_called=5,
        total_latency_ms=2100.5,
    )
    data = output.model_dump()
    restored = SynthesisOutput.model_validate(data)
    assert len(restored.citations) == 2
    assert restored.effort_tier == EffortTier.HIGH
    assert restored.steps_used == 3


def test_reasoning_step_round_trip():
    """Verifies ReasoningStep with multi-tool actions serializes correctly."""
    step = ReasoningStep(
        step_index=1,
        observation="Good productivity coverage but missing burnout angle",
        observed_call_ids=["call_1", "call_2"],
        thought="Need to search for recovery and rest strategies",
        actions=[
            ToolCallRequest(tool_name="search_books", tool_input={"query": "burnout recovery"}),
            ToolCallRequest(tool_name="keyword_search_books", tool_input={"query": "energy management"}),
        ],
        should_synthesize=False,
    )
    data = step.model_dump()
    restored = ReasoningStep.model_validate(data)
    assert restored.step_index == 1
    assert len(restored.actions) == 2
    assert restored.should_synthesize is False
    assert "call_1" in restored.observed_call_ids
