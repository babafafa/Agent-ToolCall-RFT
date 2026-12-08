#!/usr/bin/env python3
"""
Environment: CPU-only (Pre-GPU check per AGENTS.md Section 7.1)
Path:        tests/test_data_pipelines.py
Description: Unit & regression tests for core data-engineering logic in
             `scripts/data/build_rft_dataset.py` and
             `scripts/data/build_sft_v2_pipeline.py` (3-layer RFT filter,
             Hermes empty `<tools> </tools>` tag bug regression, and
             missing-required-parameter hard-negative injection).
Usage:       pytest tests/test_data_pipelines.py -v
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_SCRIPTS_DIR = ROOT / "scripts" / "data"
if str(DATA_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_SCRIPTS_DIR))

import build_rft_dataset as rft_v1  # noqa: E402
import build_sft_v2_pipeline as sft_v2  # noqa: E402


def test_rft_layer1_and_layer2_filtering():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "book_flight",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "origin": {"type": "string"},
                        "destination": {"type": "string"},
                        "departure_date": {"type": "string"},
                    },
                    "required": ["origin", "destination", "departure_date"],
                },
            },
        }
    ]
    gt = [{"name": "book_flight", "arguments": {"origin": "Shanghai", "destination": "Beijing", "departure_date": "2026-05-01"}}]

    # Valid trajectory passes L1 + L2
    good_resp = (
        "<think>User wants flight from Shanghai to Beijing on 2026-05-01. All required params present.</think>\n"
        '<tool_call>{"name": "book_flight", "arguments": {"origin": "Shanghai", "destination": "Beijing", "departure_date": "2026-05-01"}}</tool_call>'
    )
    assert rft_v1.layer1_hard_verify(good_resp, tools, gt) == (True, "ok_tool_call")
    assert rft_v1.layer2_process_clean(good_resp, max_think_chars=1800) == (True, "ok")

    # Cross-tool param key hallucination (`check_in_date` instead of `departure_date`) -> rejected by L1 schema_violation
    cross_tool_resp = (
        "<think>Book flight.</think>\n"
        '<tool_call>{"name": "book_flight", "arguments": {"origin": "Shanghai", "destination": "Beijing", "check_in_date": "2026-05-01"}}</tool_call>'
    )
    ok, reason = rft_v1.layer1_hard_verify(cross_tool_resp, tools, gt)
    assert ok is False and reason == "schema_violation"

    # Over-calling on irrelevance (`gt=[]`) -> rejected by L1
    ok_irrel, reason_irrel = rft_v1.layer1_hard_verify(good_resp, tools, [])
    assert ok_irrel is False and reason_irrel == "over_called_on_irrelevance"

    # Repetition loop in <think> (aligned with 20-char stride window) -> rejected by L2
    repeated_chunk = "Wait, should I invent missing arguments?" * 6  # 40 chars * 6
    loop_resp = f"<think>{repeated_chunk}</think>\nI cannot proceed without coordinates."
    ok_l2, reason_l2 = rft_v1.layer2_process_clean(loop_resp, max_think_chars=1800)
    assert ok_l2 is False and reason_l2 == "repetition_loop"


def test_hermes_empty_tools_tag_regression():
    # Regression test for Stage 5.2 / 6.1 bug: Hermes system prompt starts with literal
    # "within <tools> </tools> XML tags" before the actual <tools>[...]</tools> payload.
    hermes_sys = (
        "You are a function calling AI model. You are provided with function signatures "
        "within <tools> </tools> XML tags. You may call one or more functions.\n"
        "Here are the available tools:\n"
        "<tools>\n"
        '[{"name": "get_stock_price", "description": "Fetch stock quote", '
        '"parameters": {"type": "object", "properties": {"ticker": {"type": "string"}}, "required": ["ticker"]}}]\n'
        "</tools>"
    )
    parsed = sft_v2._parse_tools_from_system(hermes_sys)
    assert len(parsed) == 1
    assert parsed[0]["function"]["name"] == "get_stock_price"
    assert "ticker" in parsed[0]["function"]["parameters"]["properties"]


def test_hard_missing_required_param_injection():
    base_tools = [
        {
            "type": "function",
            "function": {
                "name": "send_invoice",
                "description": "Send invoice to client.",
                "parameters": {
                    "type": "object",
                    "properties": {"amount": {"type": "number"}},
                    "required": ["amount"],
                },
            },
        }
    ]
    query = "Please send an invoice for 250.5 without any delay."
    mod_tools = sft_v2._try_inject_missing_req(query, base_tools, "send_invoice", random.Random(42))
    assert mod_tools is not None
    fn_params = mod_tools[0]["function"]["parameters"]
    assert len(fn_params["required"]) == 2
    injected_keys = set(fn_params["required"]) - {"amount"}
    assert len(injected_keys) == 1
