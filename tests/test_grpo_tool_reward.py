#!/usr/bin/env python3
"""
Environment: CPU-only (Pre-GPU check per AGENTS.md Section 7.1)
Path:        tests/test_grpo_tool_reward.py
Description: Unit tests covering `tool_linear_reward`, `tool_gated_reward`, and
             `tool_soft_gated_reward` boundary conditions, anti-hacking gates,
             strict type guards, and batch ORM interfaces.
Usage:       pytest tests/test_grpo_tool_reward.py -v
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for candidate in (ROOT / "plugins", Path(__file__).resolve().parent):
    if candidate.exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from grpo_tool_reward import (  # noqa: E402
    ToolGatedORM,
    ToolLinearORM,
    ToolSoftGatedORM,
    _soft_value_similarity,
    orms,
    score_tool_gated,
    score_tool_linear,
    score_tool_soft_gated,
)

SAMPLE_TOOLS = json.dumps([
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                    "metric": {"type": "boolean"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "math.hypot",
            "parameters": {
                "type": "object",
                "properties": {"x": {"type": "number"}, "y": {"type": "number"}},
                "required": ["x", "y"],
            },
        },
    },
])


# ---------------------------------------------------------------------------
# 1. Core `tool_gated_reward` & `tool_linear_reward` tests
# ---------------------------------------------------------------------------

def test_exact_single_call_full_score():
    comp = '<think>Check city and days.</think>\n<tool_call>{"name": "get_weather", "arguments": {"city": "Tokyo", "days": 3}}</tool_call>'
    sol = json.dumps([{"name": "get_weather", "arguments": {"city": "Tokyo", "days": 3}}])
    assert math.isclose(score_tool_gated(comp, sol, SAMPLE_TOOLS), 1.0, abs_tol=1e-6)


def test_underscore_to_dot_normalization():
    comp = '<think>Call math_hypot.</think>\n<tool_call>{"name": "math_hypot", "arguments": {"x": 3, "y": 4}}</tool_call>'
    sol = json.dumps([{"name": "math.hypot", "arguments": {"x": 3, "y": 4}}])
    assert math.isclose(score_tool_gated(comp, sol, SAMPLE_TOOLS), 1.0, abs_tol=1e-6)


def test_parallel_order_independent_match():
    comp = (
        '<think>Two independent weather calls.</think>\n'
        '<tool_call>{"name": "get_weather", "arguments": {"city": "Osaka"}}</tool_call>\n'
        '<tool_call>{"name": "get_weather", "arguments": {"city": "Tokyo"}}</tool_call>'
    )
    sol = json.dumps([
        {"name": "get_weather", "arguments": {"city": "Tokyo"}},
        {"name": "get_weather", "arguments": {"city": "Osaka"}},
    ])
    assert math.isclose(score_tool_gated(comp, sol, SAMPLE_TOOLS), 1.0, abs_tol=1e-6)


def test_strict_type_mismatch_penalized():
    # String "3" vs integer 3, and string "True" vs bool True (observed in BFCL-v3 E4)
    comp = '<think>Check params.</think>\n<tool_call>{"name": "get_weather", "arguments": {"city": "Tokyo", "days": "3", "metric": "True"}}</tool_call>'
    sol = json.dumps([{"name": "get_weather", "arguments": {"city": "Tokyo", "days": 3, "metric": True}}])
    score = score_tool_gated(comp, sol, SAMPLE_TOOLS)
    assert 0.2 < score < 0.6  # Only city matched; no exact bonus


def test_hallucinated_tool_name_penalized():
    comp = '<think>Try fake tool.</think>\n<tool_call>{"name": "fake_tool", "arguments": {"city": "Tokyo"}}</tool_call>'
    sol = json.dumps([{"name": "get_weather", "arguments": {"city": "Tokyo"}}])
    assert score_tool_gated(comp, sol, SAMPLE_TOOLS) == -0.3


def test_hallucinated_param_key_penalized():
    comp = '<think>Add extra key.</think>\n<tool_call>{"name": "get_weather", "arguments": {"city": "Tokyo", "nonexistent_key": 1}}</tool_call>'
    sol = json.dumps([{"name": "get_weather", "arguments": {"city": "Tokyo"}}])
    score = score_tool_gated(comp, sol, SAMPLE_TOOLS)
    assert score < 0.8  # Penalized and loses exact bonus


def test_malformed_json_and_empty_return_zero():
    sol = json.dumps([{"name": "get_weather", "arguments": {"city": "Tokyo"}}])
    assert score_tool_gated("", sol, SAMPLE_TOOLS) == 0.0
    assert score_tool_gated('<tool_call>{"name": "get_weather", broken}</tool_call>', sol, SAMPLE_TOOLS) == 0.0
    assert score_tool_gated('<think>unclosed', sol, SAMPLE_TOOLS) == 0.0
    assert score_tool_gated('<tool_call>{"name": "get_weather", "arguments": {}}</tool_call><tool_call>unclosed', sol, SAMPLE_TOOLS) == 0.0


def test_irrelevance_correct_abstention_vs_overcalling_vs_placeholder():
    sol = "[]"
    good = "<think>No tool can book flights.</think>\nSorry, none of the provided tools can book flights."
    assert math.isclose(score_tool_gated(good, sol, SAMPLE_TOOLS), 1.0, abs_tol=1e-6)

    # Too-short empty body after </think> gets 0.0 to prevent empty-abstention hacking
    empty_refusal = "<think>No tool.</think>\nNo"
    assert score_tool_gated(empty_refusal, sol, SAMPLE_TOOLS) == 0.0

    over = '<think>Call anyway.</think>\n<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>'
    assert score_tool_gated(over, sol, SAMPLE_TOOLS) == -0.5

    placeholder = '<think>Fill placeholder.</think>\n<tool_call>{"name": "get_weather", "arguments": {"city": "City, State"}}</tool_call>'
    assert score_tool_gated(placeholder, sol, SAMPLE_TOOLS) == -0.8


def test_refusal_tax_blocked_zero_pity_score():
    comp = "<think>Maybe I should ask for more details.</think>\nCould you clarify which unit you prefer?"
    sol = json.dumps([{"name": "get_weather", "arguments": {"city": "Tokyo"}}])
    assert score_tool_gated(comp, sol, SAMPLE_TOOLS) == 0.0
    assert math.isclose(score_tool_linear(comp, sol, SAMPLE_TOOLS), 0.30, abs_tol=1e-6)


def test_soft_think_length_decay():
    long_think = "check " * 400  # 2400 chars > 1600 threshold
    comp = f'<think>{long_think}</think>\n<tool_call>{{"name": "get_weather", "arguments": {{"city": "Tokyo"}}}}</tool_call>'
    sol = json.dumps([{"name": "get_weather", "arguments": {"city": "Tokyo"}}])
    score = score_tool_gated(comp, sol, SAMPLE_TOOLS)
    assert 0.85 <= score < 1.0


# ---------------------------------------------------------------------------
# 2. `tool_soft_gated_reward` (Soft-Gradient E4) tests
# ---------------------------------------------------------------------------

def test_soft_gated_exact_match_full_score():
    comp = '<think>Exact match.</think>\n<tool_call>{"name": "get_weather", "arguments": {"city": "San Francisco", "days": 5}}</tool_call>'
    sol = json.dumps([{"name": "get_weather", "arguments": {"city": "San Francisco", "days": 5}}])
    assert math.isclose(score_tool_soft_gated(comp, sol, SAMPLE_TOOLS), 1.0, abs_tol=1e-6)


def test_soft_gated_string_partial_credit_smooths_cliff():
    # Hard gated gives 0 arg credit on "San Francisco, CA" vs "San Francisco";
    # soft gated provides intermediate gradient > hard gated while strictly < 1.0.
    comp_near = '<think>Near string.</think>\n<tool_call>{"name": "get_weather", "arguments": {"city": "San Francisco, CA"}}</tool_call>'
    comp_wrong = '<think>Wrong string.</think>\n<tool_call>{"name": "get_weather", "arguments": {"city": "Berlin"}}</tool_call>'
    sol = json.dumps([{"name": "get_weather", "arguments": {"city": "San Francisco"}}])

    hard_near = score_tool_gated(comp_near, sol, SAMPLE_TOOLS)
    soft_near = score_tool_soft_gated(comp_near, sol, SAMPLE_TOOLS)
    soft_wrong = score_tool_soft_gated(comp_wrong, sol, SAMPLE_TOOLS)

    assert hard_near == 0.20  # tool_f1 * 0.20 only
    assert soft_wrong < soft_near < 0.75  # Smooth gradient without exact bonus


def test_soft_value_similarity_numeric_list_and_type_guards():
    # Numeric within 25% error gets partial credit <= 0.70; >= 25% gets 0.0
    sim_close = _soft_value_similarity(105.0, 100.0)
    sim_far = _soft_value_similarity(130.0, 100.0)
    assert 0.50 < sim_close <= 0.70
    assert sim_far == 0.0

    # List partial overlap gets partial credit <= 0.75
    sim_list = _soft_value_similarity(["rain", "wind"], ["rain", "snow"])
    assert 0.40 < sim_list <= 0.75

    # Cross-type confusion ("18" vs 18, "True" vs True) strictly capped <= 0.25
    assert _soft_value_similarity("18", 18) == 0.25
    assert _soft_value_similarity("True", True) == 0.20
    assert _soft_value_similarity("False", True) == 0.0


def test_soft_gated_gates_and_hallucination_penalties():
    sol_irrel = "[]"
    placeholder = '<think>Guess.</think>\n<tool_call>{"name": "get_weather", "arguments": {"city": "City, State"}}</tool_call>'
    assert score_tool_soft_gated(placeholder, sol_irrel, SAMPLE_TOOLS) == -0.8

    sol_pos = json.dumps([{"name": "get_weather", "arguments": {"city": "Tokyo"}}])
    halluc_tool = '<think>Fake.</think>\n<tool_call>{"name": "unknown_fn", "arguments": {"city": "Tokyo"}}</tool_call>'
    assert score_tool_soft_gated(halluc_tool, sol_pos, SAMPLE_TOOLS) == -0.3

    halluc_key = '<think>Extra key.</think>\n<tool_call>{"name": "get_weather", "arguments": {"city": "Tokyo", "invented_param": 123}}</tool_call>'
    assert score_tool_soft_gated(halluc_key, sol_pos, SAMPLE_TOOLS) < 0.65


def test_orm_registry_and_batch_interface_no_nan():
    assert {"tool_gated_reward", "tool_linear_reward", "tool_soft_gated_reward"}.issubset(orms.keys())

    gated_orm = ToolGatedORM()
    linear_orm = ToolLinearORM()
    soft_orm = ToolSoftGatedORM()

    comps = [
        '<think>ok</think>\n<tool_call>{"name": "get_weather", "arguments": {"city": "Tokyo"}}</tool_call>',
        '<think>near</think>\n<tool_call>{"name": "get_weather", "arguments": {"city": "Tokyo, Japan"}}</tool_call>',
        "Sorry, no matching tool is available.",
        "",
    ]
    sols = [
        json.dumps([{"name": "get_weather", "arguments": {"city": "Tokyo"}}]),
        json.dumps([{"name": "get_weather", "arguments": {"city": "Tokyo"}}]),
        "[]",
        "[]",
    ]
    tools = [SAMPLE_TOOLS] * 4

    g_out = gated_orm(comps, sols, tools=tools)
    l_out = linear_orm(comps, sols, tools=tools)
    s_out = soft_orm(comps, sols, tools=tools)

    assert len(g_out) == 4 and len(l_out) == 4 and len(s_out) == 4
    assert all(isinstance(x, float) and not math.isnan(x) and not math.isinf(x) for x in g_out + l_out + s_out)
    assert s_out[1] > g_out[1]  # Soft reward differentiates near-miss E4 over hard gated
