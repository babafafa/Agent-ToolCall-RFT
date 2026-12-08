#!/usr/bin/env python3
"""
Environment: CPU-only (Pre-GPU check per AGENTS.md Section 7.1)
Path:        tests/test_classify_errors.py
Description: Unit tests for BFCL-v3 waterfall error attribution (`E1_FORMAT_ERROR` ~
             `E6_OVER_CALLING`) in `scripts/analysis/classify_errors.py`.
Usage:       pytest tests/test_classify_errors.py -v
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = ROOT / "scripts" / "analysis"
if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

from classify_errors import (  # noqa: E402
    E1,
    E2,
    E3,
    E4,
    E5,
    E6,
    classify_single_error,
    is_record_passed,
)

WEATHER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "math.hypot",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                    "weights": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["x", "y"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                },
                "required": ["city"],
            },
        },
    },
]


def _make_evalscope_record(
    assistant_content: str = "",
    tool_calls: Optional[List[Dict[str, Any]]] = None,
    ground_truth: Optional[List[Any]] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    acc: float = 0.0,
    error_type: str = "",
    error_message: str = "",
) -> Dict[str, Any]:
    asst_msg: Dict[str, Any] = {"role": "assistant", "content": assistant_content}
    if tool_calls is not None:
        asst_msg["tool_calls"] = tool_calls

    return {
        "messages": [
            {"role": "user", "content": "Test prompt"},
            asst_msg,
        ],
        "sample_score": {
            "score": {
                "value": {"acc": acc},
                "metadata": {
                    "underscore_to_dot": True,
                    "raw_score_result": {
                        "error_type": error_type,
                        "error_message": error_message,
                    },
                },
            },
            "sample_metadata": {
                "id": "test_0",
                "tools": tools if tools is not None else WEATHER_TOOLS,
                "ground_truth": ground_truth if ground_truth is not None else [{"math.hypot": {"x": 3, "y": 4}}],
            },
        },
    }


def test_is_record_passed_parsing():
    assert is_record_passed(_make_evalscope_record(acc=1.0)) is True
    assert is_record_passed(_make_evalscope_record(acc=0.0)) is False


def test_e1_format_error_vs_e2_plain_text_missed_call():
    # Broken JSON inside <tool_call> -> E1_FORMAT_ERROR
    rec_e1 = _make_evalscope_record(
        assistant_content='<think>Try calling.</think>\n<tool_call>{"name": "math_hypot", broken_json}</tool_call>'
    )
    label1, _ = classify_single_error(rec_e1, "simple")
    assert label1 == E1

    # Direct natural-language refusal/answer when tool was required -> E2_TOOL_SELECTION (NOT E1!)
    rec_e2_missed = _make_evalscope_record(
        assistant_content="<think>Not sure.</think>\nThe hypotenuse of 3 and 4 is 5.",
        error_type="ast_decoder:decoder_failed",
    )
    label2, reason2 = classify_single_error(rec_e2_missed, "simple")
    assert label2 == E2
    assert "Missed tool call" in reason2


def test_e6_over_calling_on_irrelevance():
    rec = _make_evalscope_record(
        tool_calls=[{"function": {"name": "get_weather", "arguments": json.dumps({"city": "Tokyo"})}}],
        ground_truth=[],
    )
    label, _ = classify_single_error(rec, "live_irrelevance")
    assert label == E6


def test_e5_parallel_call_count_mismatch():
    rec = _make_evalscope_record(
        tool_calls=[{"function": {"name": "get_weather", "arguments": json.dumps({"city": "Tokyo"})}}],
        ground_truth=[
            {"get_weather": {"city": "Tokyo"}},
            {"get_weather": {"city": "Osaka"}},
        ],
    )
    label, _ = classify_single_error(rec, "parallel")
    assert label == E5


def test_e2_tool_selection_wrong_or_hallucinated_tool():
    # Hallucinated function outside schema
    rec_halluc = _make_evalscope_record(
        tool_calls=[{"function": {"name": "invented_tool", "arguments": json.dumps({"x": 3})}}],
    )
    assert classify_single_error(rec_halluc, "multiple")[0] == E2

    # Valid schema tool, but wrong tool chosen
    rec_wrong = _make_evalscope_record(
        tool_calls=[{"function": {"name": "get_weather", "arguments": json.dumps({"city": "Tokyo"})}}],
        ground_truth=[{"math.hypot": {"x": 3, "y": 4}}],
    )
    assert classify_single_error(rec_wrong, "multiple")[0] == E2


def test_e3_schema_missing_required_extra_key_and_nested_type():
    # Note: math_hypot matches math.hypot via underscore_to_dot normalization, so passes E2 and hits E3!
    rec_missing = _make_evalscope_record(
        tool_calls=[{"function": {"name": "math_hypot", "arguments": json.dumps({"x": 3})}}],
    )
    assert classify_single_error(rec_missing, "simple")[0] == E3

    rec_extra = _make_evalscope_record(
        tool_calls=[{"function": {"name": "math_hypot", "arguments": json.dumps({"x": 3, "y": 4, "z": 5})}}],
    )
    assert classify_single_error(rec_extra, "simple")[0] == E3

    rec_type = _make_evalscope_record(
        tool_calls=[{"function": {"name": "math_hypot", "arguments": json.dumps({"x": "3", "y": 4})}}],
    )
    assert classify_single_error(rec_type, "simple")[0] == E3

    rec_nested_type = _make_evalscope_record(
        tool_calls=[
            {"function": {"name": "math_hypot", "arguments": json.dumps({"x": 3, "y": 4, "weights": [1, "bad"]})}}
        ],
    )
    assert classify_single_error(rec_nested_type, "simple")[0] == E3


def test_e4_argument_value_mismatch():
    # Tool name normalized match (math_hypot == math.hypot), required keys present, types valid, but wrong value
    rec_val = _make_evalscope_record(
        tool_calls=[{"function": {"name": "math_hypot", "arguments": json.dumps({"x": 3, "y": 99})}}],
        ground_truth=[{"math.hypot": {"x": 3, "y": 4}}],
    )
    label, _ = classify_single_error(rec_val, "simple")
    assert label == E4
