#!/usr/bin/env python3
"""
Environment: CPU-only (Pre-GPU check per AGENTS.md Section 7.1)
Path:        tests/test_verify_dataset.py
Description: Unit tests for `scripts/data/verify_dataset.py` covering SFT/GRPO
             format validation, schema checking, and exact + n-gram Jaccard
             anti-leakage detection.
Usage:       pytest tests/test_verify_dataset.py -v
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_SCRIPTS_DIR = ROOT / "scripts" / "data"
if str(DATA_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_SCRIPTS_DIR))

from verify_dataset import verify_dataset  # noqa: E402

SAMPLE_TOOLS_STR = json.dumps([
    {
        "type": "function",
        "function": {
            "name": "calc_area",
            "parameters": {
                "type": "object",
                "properties": {"base": {"type": "number"}, "height": {"type": "number"}},
                "required": ["base", "height"],
            },
        },
    }
])


def _write_temp_fingerprints(tmp_path: Path) -> Path:
    fp = tmp_path / "locked_fp.json"
    fp.write_text(
        json.dumps([
            {"query": "Calculate the area of a triangle given the base is 10 meters and height is 5 meters."},
            {"query": "Find the current stock price of NVIDIA and AMD in USD."},
        ]),
        encoding="utf-8",
    )
    return fp


def test_valid_sft_and_grpo_datasets_pass(tmp_path: Path):
    fp = _write_temp_fingerprints(tmp_path)

    sft_file = tmp_path / "valid_sft.jsonl"
    sft_records = [
        {
            "tools": SAMPLE_TOOLS_STR,
            "messages": [
                {"role": "user", "content": "Please compute polygon surface with base 12 and height 8."},
                {
                    "role": "assistant",
                    "content": '<think>Use calc_area.</think>\n<tool_call>{"name": "calc_area", "arguments": {"base": 12, "height": 8}}</tool_call>',
                },
            ],
        },
        {
            "tools": SAMPLE_TOOLS_STR,
            "messages": [
                {"role": "user", "content": "Book me a flight to London tomorrow morning."},
                {
                    "role": "assistant",
                    "content": "<think>No flight booking tool available.</think>\nI cannot book flights with the available tools.",
                },
            ],
        },
    ]
    sft_file.write_text("\n".join(json.dumps(r) for r in sft_records) + "\n", encoding="utf-8")
    res_sft = verify_dataset(sft_file, fingerprints_path=fp, expected_mode="sft")
    assert res_sft["passed"] is True
    assert res_sft["total_records"] == 2
    assert res_sft["abstention_records"] == 1

    grpo_file = tmp_path / "valid_grpo.jsonl"
    grpo_records = [
        {
            "tools": SAMPLE_TOOLS_STR,
            "messages": [{"role": "user", "content": "Compute surface with base 4 and height 9."}],
            "solution": json.dumps([{"name": "calc_area", "arguments": {"base": 4, "height": 9}}]),
        }
    ]
    grpo_file.write_text("\n".join(json.dumps(r) for r in grpo_records) + "\n", encoding="utf-8")
    res_grpo = verify_dataset(grpo_file, fingerprints_path=fp, expected_mode="grpo")
    assert res_grpo["passed"] is True


def test_exact_and_ngram_leakage_rejected(tmp_path: Path):
    fp = _write_temp_fingerprints(tmp_path)

    # 1. Exact normalized match
    exact_leak = tmp_path / "exact_leak.jsonl"
    exact_leak.write_text(
        json.dumps({
            "tools": SAMPLE_TOOLS_STR,
            "messages": [
                {"role": "user", "content": "  calculate the area of a triangle given the base is 10 meters and height is 5 meters. "},
            ],
            "solution": "[]",
        }) + "\n",
        encoding="utf-8",
    )
    res_exact = verify_dataset(exact_leak, fingerprints_path=fp)
    assert res_exact["passed"] is False
    assert res_exact["leakage_hit_count"] == 1
    assert res_exact["leakage_hits_preview"][0]["type"] == "exact_match"

    # 2. High 5-gram Jaccard near-duplicate match
    ngram_leak = tmp_path / "ngram_leak.jsonl"
    ngram_leak.write_text(
        json.dumps({
            "tools": SAMPLE_TOOLS_STR,
            "messages": [
                {"role": "user", "content": "Please calculate the area of a triangle given the base is 10 meters and height is 5 meters!"},
            ],
            "solution": "[]",
        }) + "\n",
        encoding="utf-8",
    )
    res_ngram = verify_dataset(ngram_leak, fingerprints_path=fp, max_jaccard=0.75)
    assert res_ngram["passed"] is False
    assert res_ngram["leakage_hit_count"] == 1


def test_broken_sft_format_and_hallucinated_tool_rejected(tmp_path: Path):
    fp = _write_temp_fingerprints(tmp_path)

    bad_sft = tmp_path / "bad_sft.jsonl"
    records = [
        {
            "tools": SAMPLE_TOOLS_STR,
            "messages": [
                {"role": "user", "content": "Compute surface for 3 and 7."},
                {"role": "assistant", "content": '<think>Unclosed tag\n<tool_call>{"name": "calc_area", "arguments": {}}'},
            ],
        },
        {
            "tools": SAMPLE_TOOLS_STR,
            "messages": [
                {"role": "user", "content": "Compute surface for 5 and 6."},
                {
                    "role": "assistant",
                    "content": '<think>Wrong tool.</think>\n<tool_call>{"name": "nonexistent_tool", "arguments": {}}</tool_call>',
                },
            ],
        },
    ]
    bad_sft.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    res = verify_dataset(bad_sft, fingerprints_path=fp)
    assert res["passed"] is False
    assert res["schema_error_count"] == 2
