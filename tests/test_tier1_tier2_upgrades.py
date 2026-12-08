#!/usr/bin/env python3
"""
Environment: CPU-only (Pre-GPU check per AGENTS.md Section 7.1)
Path:        tests/test_tier1_tier2_upgrades.py
Description: Unit tests for Tier-1 & Tier-2 upgrades:
             1) `tool_soft_gated_v2_reward` (stronger optional over-filling penalty
                and JSON Schema `enum` violation check);
             2) `plugins/schema_sandbox.py` (6 deterministic error classes,
                2nd-turn self-correction reward discount, and zero-regression
                2-turn inference wrapper);
             3) `analyze_pareto_and_ablation.py` (Pareto frontier & SVG rendering).
Usage:       pytest tests/test_tier1_tier2_upgrades.py -v
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "plugins", ROOT / "scripts" / "analysis", ROOT / "scripts" / "data"):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from analyze_pareto_and_ablation import (  # noqa: E402
    RECORDED_MILESTONES,
    compute_pareto_frontier,
    render_pareto_svg,
)
from grpo_tool_reward import (  # noqa: E402
    orms,
    score_tool_soft_gated,
    score_tool_soft_gated_v2,
)
from schema_sandbox import (  # noqa: E402
    ToolMultiturnSandboxORM,
    run_two_turn_sandbox_inference,
    score_multiturn_sandbox,
    validate_completion_in_sandbox,
)

ENUM_AND_OPTIONAL_TOOLS = json.dumps([
    {
        "type": "function",
        "function": {
            "name": "search_events",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "event_type": {"type": "string", "enum": ["Music", "Theater", "Sports"]},
                    "radius_km": {"type": "integer", "default": 10},
                    "sort_by": {"type": "string", "default": "date"},
                    "include_sold_out": {"type": "boolean", "default": False},
                },
                "required": ["city", "event_type"],
            },
        },
    }
])


def test_soft_gated_v2_optional_restraint_and_enum_discipline():
    sol = json.dumps([{"name": "search_events", "arguments": {"city": "New York, NY", "event_type": "Music"}}])

    # 1. Exact required args without over-filling optional defaults -> 1.0
    exact_comp = (
        "<think>Only fill required city and event_type.</think>\n"
        '<tool_call>{"name": "search_events", "arguments": {"city": "New York, NY", "event_type": "Music"}}</tool_call>'
    )
    assert math.isclose(score_tool_soft_gated_v2(exact_comp, sol, ENUM_AND_OPTIONAL_TOOLS), 1.0, abs_tol=1e-6)

    # 2. Over-filling 2 unmentioned optional defaults penalized more strictly in v2 than v1
    overfill_comp = (
        "<think>Fill optional defaults too.</think>\n"
        '<tool_call>{"name": "search_events", "arguments": {"city": "New York, NY", "event_type": "Music", "radius_km": 10, "sort_by": "date"}}</tool_call>'
    )
    s_v1 = score_tool_soft_gated(overfill_comp, sol, ENUM_AND_OPTIONAL_TOOLS)
    s_v2 = score_tool_soft_gated_v2(overfill_comp, sol, ENUM_AND_OPTIONAL_TOOLS)
    assert s_v2 < s_v1

    # 3. Enum violation ("Live Music" not in ["Music", "Theater", "Sports"]) sharply capped in v2
    enum_bad_comp = (
        "<think>Guess enum.</think>\n"
        '<tool_call>{"name": "search_events", "arguments": {"city": "New York, NY", "event_type": "Live Music"}}</tool_call>'
    )
    s_enum_v1 = score_tool_soft_gated(enum_bad_comp, sol, ENUM_AND_OPTIONAL_TOOLS)
    s_enum_v2 = score_tool_soft_gated_v2(enum_bad_comp, sol, ENUM_AND_OPTIONAL_TOOLS)
    assert s_enum_v2 < s_enum_v1


def test_schema_sandbox_detects_all_error_classes():
    # Valid call
    ok_res = validate_completion_in_sandbox(
        '<think>ok</think>\n<tool_call>{"name": "search_events", "arguments": {"city": "Boston", "event_type": "Music"}}</tool_call>',
        ENUM_AND_OPTIONAL_TOOLS,
    )
    assert ok_res.valid is True and ok_res.is_abstention is False

    # Valid abstention
    abst_res = validate_completion_in_sandbox(
        "<think>Missing city.</think>\nCould you tell me which city you want to search events in?",
        ENUM_AND_OPTIONAL_TOOLS,
    )
    assert abst_res.valid is True and abst_res.is_abstention is True

    # 1) Malformed JSON -> FormatParseError
    r_fmt = validate_completion_in_sandbox('<tool_call>{"name": "search_events", bad}</tool_call>', ENUM_AND_OPTIONAL_TOOLS)
    assert not r_fmt.valid and r_fmt.error_type == "FormatParseError"

    # 2) Unknown tool -> UnknownToolError
    r_unk = validate_completion_in_sandbox(
        '<tool_call>{"name": "buy_tickets", "arguments": {}}</tool_call>', ENUM_AND_OPTIONAL_TOOLS
    )
    assert not r_unk.valid and r_unk.error_type == "UnknownToolError"

    # 3) Missing required -> MissingRequiredParameterError
    r_miss = validate_completion_in_sandbox(
        '<tool_call>{"name": "search_events", "arguments": {"city": "Boston"}}</tool_call>', ENUM_AND_OPTIONAL_TOOLS
    )
    assert not r_miss.valid and r_miss.error_type == "MissingRequiredParameterError"

    # 4) Cross-tool unexpected key -> UnexpectedParameterError
    r_extra = validate_completion_in_sandbox(
        '<tool_call>{"name": "search_events", "arguments": {"city": "Boston", "event_type": "Music", "check_in_date": "2026-05-01"}}</tool_call>',
        ENUM_AND_OPTIONAL_TOOLS,
    )
    assert not r_extra.valid and r_extra.error_type == "UnexpectedParameterError"

    # 5) Type mismatch ("10" instead of 10) -> ParameterTypeError
    r_type = validate_completion_in_sandbox(
        '<tool_call>{"name": "search_events", "arguments": {"city": "Boston", "event_type": "Music", "radius_km": "10"}}</tool_call>',
        ENUM_AND_OPTIONAL_TOOLS,
    )
    assert not r_type.valid and r_type.error_type == "ParameterTypeError"

    # 6) Enum mismatch -> EnumValueError
    r_enum = validate_completion_in_sandbox(
        '<tool_call>{"name": "search_events", "arguments": {"city": "Boston", "event_type": "Concert"}}</tool_call>',
        ENUM_AND_OPTIONAL_TOOLS,
    )
    assert not r_enum.valid and r_enum.error_type == "EnumValueError"


def test_two_turn_sandbox_self_correction_and_discounted_reward():
    sol = json.dumps([{"name": "search_events", "arguments": {"city": "Boston", "event_type": "Music", "radius_km": 15}}])

    turn1_bad = (
        "<think>Call search_events.</think>\n"
        '<tool_call>{"name": "search_events", "arguments": {"city": "Boston", "event_type": "Music", "radius_km": "15"}}</tool_call>'
    )
    turn2_fixed = (
        "<think>Fix radius_km from string to integer 15 per sandbox error.</think>\n"
        '<tool_call>{"name": "search_events", "arguments": {"city": "Boston", "event_type": "Music", "radius_km": 15}}</tool_call>'
    )

    calls_seen: List[int] = []

    def mock_model(msgs: List[Dict[str, Any]], _tools: List[Dict[str, Any]]) -> str:
        calls_seen.append(len(msgs))
        if len(msgs) == 1:
            return turn1_bad
        assert msgs[-1]["role"] == "tool"
        assert "ParameterTypeError" in msgs[-1]["content"]
        return turn2_fixed

    out = run_two_turn_sandbox_inference("Find music events within 15km of Boston", json.loads(ENUM_AND_OPTIONAL_TOOLS), generate_fn=mock_model)
    assert out["turns_used"] == 2
    assert out["self_corrected"] is True
    assert out["turn1_error_type"] == "ParameterTypeError"
    assert out["final_valid"] is True

    # Zero-regression check: valid 1st-turn completion returns in 1 turn without invoking Turn 2
    out_fast = run_two_turn_sandbox_inference(
        "Find music events within 15km of Boston",
        json.loads(ENUM_AND_OPTIONAL_TOOLS),
        generate_fn=lambda _m, _t: turn2_fixed,
    )
    assert out_fast["turns_used"] == 1 and out_fast["self_corrected"] is False

    # Reward ordering: 1-shot exact (1.0) > 2nd-turn recovery (0.75) > unrecovered (0.0)
    r_one_shot = score_multiturn_sandbox(turn2_fixed, sol, tools=ENUM_AND_OPTIONAL_TOOLS, messages=[{"role": "user", "content": "q"}])
    r_recovered = score_multiturn_sandbox(turn2_fixed, sol, tools=ENUM_AND_OPTIONAL_TOOLS, messages=out["messages"][:-1])
    assert math.isclose(r_one_shot, 1.0, abs_tol=1e-6)
    assert math.isclose(r_recovered, 0.75, abs_tol=1e-6)

    assert "tool_multiturn_sandbox_reward" in orms
    orm = ToolMultiturnSandboxORM()
    batch_scores = orm([turn2_fixed, turn2_fixed], [sol, sol], tools=[ENUM_AND_OPTIONAL_TOOLS] * 2, messages=[[{"role": "user", "content": "q"}], out["messages"][:-1]])
    assert batch_scores == [1.0, 0.75]


def test_pareto_frontier_and_svg_generation():
    our_pts = [p for p in RECORDED_MILESTONES if p.get("group") != "reference"]
    frontier_macro = compute_pareto_frontier(our_pts, y_key="macro_acc")
    frontier_micro = compute_pareto_frontier(our_pts, y_key="micro_acc")
    # Model Soup strictly dominates all trained models on Macro (93.5 tok, 85.31%),
    # while Micro forms a 3-point Pareto frontier: Soup (81.36%) -> GRPO v5 (81.44%) -> GRPO v6 (81.53%).
    assert len(frontier_macro) >= 1
    assert len(frontier_micro) >= 3
    svg = render_pareto_svg(RECORDED_MILESTONES, y_key="micro_acc")
    assert svg.startswith("<svg") and "</svg>" in svg
    assert "GRPO v6" in svg and "Model Soup" in svg
