#!/usr/bin/env python3
"""
Environment: CPU-only (Pre-GPU check per AGENTS.md Section 7.1)
Path:        tests/test_grpo_tool_reward.py
Usage:       pytest tests/test_grpo_tool_reward.py -v
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

# Support running pytest from repo root or directly on output dir
ROOT = Path(__file__).resolve().parents[1]
for candidate in (ROOT / "plugins", Path(__file__).resolve().parent):
    if candidate.exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from grpo_tool_reward import (  # noqa: E402
    ToolGatedORM,
    ToolLinearORM,
    score_tool_gated,
    score_tool_linear,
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
                "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
                "required": ["x", "y"],
            },
        },
    },
])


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


def test_irrelevance_correct_abstention_vs_overcalling_vs_placeholder():
    sol = "[]"
    # Correct refusal
    good = "<think>No tool can book flights.</think>\nSorry, none of the provided tools can book flights."
    assert math.isclose(score_tool_gated(good, sol, SAMPLE_TOOLS), 1.0, abs_tol=1e-6)

    # Normal over-calling -> -0.5
    over = '<think>Call anyway.</think>\n<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>'
    assert score_tool_gated(over, sol, SAMPLE_TOOLS) == -0.5

    # Placeholder hallucination ('City, State') -> -0.8
    placeholder = '<think>Fill placeholder.</think>\n<tool_call>{"name": "get_weather", "arguments": {"city": "City, State"}}</tool_call>'
    assert score_tool_gated(placeholder, sol, SAMPLE_TOOLS) == -0.8


def test_refusal_tax_blocked_zero_pity_score():
    # Tool IS required, but model conservatively abstains -> 0.0 under gated reward
    comp = "<think>Maybe I should ask for more details.</think>\nCould you clarify which unit you prefer?"
    sol = json.dumps([{"name": "get_weather", "arguments": {"city": "Tokyo"}}])
    assert score_tool_gated(comp, sol, SAMPLE_TOOLS) == 0.0
    # Contrast: linear reward still gives 0.30 format pity score (reward dilution!)
    assert math.isclose(score_tool_linear(comp, sol, SAMPLE_TOOLS), 0.30, abs_tol=1e-6)


def test_soft_think_length_decay():
    long_think = "check " * 400  # 2400 chars > 1600 threshold
    comp = f'<think>{long_think}</think>\n<tool_call>{{"name": "get_weather", "arguments": {{"city": "Tokyo"}}}}</tool_call>'
    sol = json.dumps([{"name": "get_weather", "arguments": {"city": "Tokyo"}}])
    score = score_tool_gated(comp, sol, SAMPLE_TOOLS)
    assert 0.85 <= score < 1.0


def test_orm_batch_interface_no_nan():
    gated_orm = ToolGatedORM()
    linear_orm = ToolLinearORM()
    comps = [
        '<think>ok</think>\n<tool_call>{"name": "get_weather", "arguments": {"city": "Tokyo"}}</tool_call>',
        "Sorry, no matching tool is available.",
        "",
    ]
    sols = [
        json.dumps([{"name": "get_weather", "arguments": {"city": "Tokyo"}}]),
        "[]",
        "[]",
    ]
    tools = [SAMPLE_TOOLS] * 3
    g_out = gated_orm(comps, sols, tools=tools)
    l_out = linear_orm(comps, sols, tools=tools)
    assert len(g_out) == 3 and len(l_out) == 3
    assert all(isinstance(x, float) and not math.isnan(x) for x in g_out + l_out)