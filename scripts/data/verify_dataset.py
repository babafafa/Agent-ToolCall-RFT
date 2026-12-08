#!/usr/bin/env python3
"""
Environment: CPU-only (Pre-GPU check per AGENTS.md Sections 6 & 7.1)
Path:        scripts/data/verify_dataset.py
Description: Validate JSONL dataset integrity (schema completeness, tool JSON
             definitions, <think>/<tool_call> tag & JSON syntax, GRPO solution
             validity) AND enforce strict anti-leakage assertions (exact normalized
             match + token n-gram Jaccard similarity) against the sealed BFCL-v3
             fingerprint index (`data/eval_locked/bfcl_v3_fingerprints.json`).

Usage:
    python scripts/data/verify_dataset.py --input data/processed/sft_v2_mixed_hermes_clean.jsonl
    python scripts/data/verify_dataset.py --input data/processed/grpo_hard_boundary_v4.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[2]
PLUGINS_DIR = ROOT / "plugins"
if PLUGINS_DIR.exists() and str(PLUGINS_DIR) not in sys.path:
    sys.path.insert(0, str(PLUGINS_DIR))

from grpo_tool_reward import (  # noqa: E402
    _extract_ground_truth,
    _extract_schema_map,
    parse_completion,
)

DEFAULT_FINGERPRINTS = ROOT / "data" / "eval_locked" / "bfcl_v3_fingerprints.json"


def normalize_query_text(text: str) -> str:
    """Lowercase and collapse whitespace for exact normalized comparison."""
    return re.sub(r"\s+", " ", str(text).strip().lower())


def extract_token_ngrams(text: str, n: int = 5) -> Set[Tuple[str, ...]]:
    """Extract alphanumeric token n-grams for fast Jaccard leakage detection."""
    tokens = re.findall(r"[a-z0-9]+", str(text).lower())
    if not tokens:
        return set()
    if len(tokens) < n:
        return {tuple(tokens)}
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def load_fingerprints(fp_path: Path) -> List[str]:
    """Load sealed BFCL-v3 evaluation queries (read-only)."""
    if not fp_path.exists():
        raise FileNotFoundError(f"Locked fingerprint file not found: {fp_path}")
    raw = json.loads(fp_path.read_text(encoding="utf-8"))
    queries: List[str] = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict) and isinstance(item.get("query"), str) and item["query"].strip():
                queries.append(item["query"].strip())
            elif isinstance(item, str) and item.strip():
                queries.append(item.strip())
    elif isinstance(raw, dict):
        items = raw.get("queries") or raw.get("fingerprints") or []
        for item in items:
            if isinstance(item, dict) and isinstance(item.get("query"), str):
                queries.append(item["query"].strip())
            elif isinstance(item, str):
                queries.append(item.strip())
    if not queries:
        raise ValueError(f"No valid fingerprint queries loaded from: {fp_path}")
    return queries


def detect_record_mode(record: Dict[str, Any]) -> str:
    """Auto-detect record stage: 'sft', 'grpo', or 'prompt' (seed/heldout/rollout)."""
    messages = record.get("messages")
    if isinstance(messages, list) and messages:
        last_role = messages[-1].get("role") if isinstance(messages[-1], dict) else ""
        if "solution" in record and last_role in ("user", "tool"):
            return "grpo"
        roles = [m.get("role") for m in messages if isinstance(m, dict)]
        if "assistant" in roles:
            return "sft"
    if "query" in record and "ground_truth" in record:
        return "prompt"
    return "unknown"


def extract_record_user_query(record: Dict[str, Any]) -> str:
    if isinstance(record.get("query"), str) and record["query"].strip():
        return record["query"].strip()
    messages = record.get("messages")
    if isinstance(messages, list):
        user_parts = [
            str(m.get("content", "")).strip()
            for m in messages
            if isinstance(m, dict) and m.get("role") == "user" and str(m.get("content", "")).strip()
        ]
        if user_parts:
            return "\n".join(user_parts)
    return ""


def validate_record_schema(
    record: Dict[str, Any],
    line_no: int,
    expected_mode: Optional[str] = None,
) -> Tuple[Optional[str], str, bool]:
    """
    Validate a single JSONL record.
    Returns (error_msg_or_None, detected_mode, is_abstention_sample).
    """
    mode = detect_record_mode(record)
    if mode == "unknown":
        return f"Line {line_no}: unrecognized schema keys {sorted(record.keys())}", mode, False
    if expected_mode and expected_mode != "auto" and mode != expected_mode:
        return f"Line {line_no}: expected mode '{expected_mode}', got '{mode}'", mode, False

    user_q = extract_record_user_query(record)
    if not user_q:
        return f"Line {line_no}: empty or missing user query", mode, False

    if "tools" not in record:
        return f"Line {line_no}: missing 'tools' field", mode, False
    schema_map = _extract_schema_map(record["tools"])
    if not schema_map:
        return f"Line {line_no}: 'tools' cannot be parsed into non-empty tool schemas", mode, False

    if mode == "sft":
        messages = record["messages"]
        asst_msgs = [m for m in messages if isinstance(m, dict) and m.get("role") == "assistant"]
        if not asst_msgs:
            return f"Line {line_no}: SFT record has no assistant turn", mode, False
        last_content = asst_msgs[-1].get("content", "")
        calls, format_ok, _, body = parse_completion(last_content)
        if not format_ok:
            return f"Line {line_no}: SFT assistant turn failed <think>/<tool_call>/JSON parse", mode, False
        if not calls and len(body.strip()) < 5:
            return f"Line {line_no}: SFT abstention body too short (<5 chars)", mode, True
        unknown_tools = [c["name"] for c in calls if c["name"] not in schema_map]
        if unknown_tools:
            return f"Line {line_no}: SFT assistant called tool(s) outside schema: {unknown_tools}", mode, False
        return None, mode, (len(calls) == 0)

    if mode == "grpo":
        messages = record["messages"]
        last_role = messages[-1].get("role") if isinstance(messages[-1], dict) else ""
        if last_role not in ("user", "tool"):
            return f"Line {line_no}: GRPO prompt messages must end on 'user' or 'tool', got '{last_role}'", mode, False
        sol_raw = record.get("solution")
        if sol_raw is None:
            return f"Line {line_no}: GRPO record missing 'solution'", mode, False
        if isinstance(sol_raw, str):
            try:
                parsed_sol = json.loads(sol_raw)
            except json.JSONDecodeError as exc:
                return f"Line {line_no}: GRPO 'solution' invalid JSON ({exc})", mode, False
        else:
            parsed_sol = sol_raw
        if not isinstance(parsed_sol, list):
            return f"Line {line_no}: GRPO 'solution' must decode to a list", mode, False
        gt_calls = _extract_ground_truth(parsed_sol)
        if len(parsed_sol) > 0 and len(gt_calls) != len(parsed_sol):
            return f"Line {line_no}: GRPO 'solution' contains malformed tool call entries", mode, False
        return None, mode, (len(gt_calls) == 0)

    # mode == "prompt" (seed / heldout / rollout)
    gt_raw = record.get("ground_truth")
    if isinstance(gt_raw, str):
        try:
            gt_parsed = json.loads(gt_raw)
        except json.JSONDecodeError as exc:
            return f"Line {line_no}: 'ground_truth' invalid JSON ({exc})", mode, False
    else:
        gt_parsed = gt_raw
    if not isinstance(gt_parsed, list):
        return f"Line {line_no}: 'ground_truth' must be a list", mode, False
    if "trajectories" in record and not isinstance(record["trajectories"], list):
        return f"Line {line_no}: 'trajectories' must be a list when present", mode, False
    return None, mode, (len(gt_parsed) == 0)


def verify_dataset(
    input_path: Path,
    fingerprints_path: Path = DEFAULT_FINGERPRINTS,
    max_jaccard: float = 0.75,
    ngram_size: int = 5,
    expected_mode: str = "auto",
) -> Dict[str, Any]:
    """
    Run full format, schema, and anti-leakage verification on `input_path`.
    Returns structured summary dict (`passed: bool`, counts, errors, leakage_hits).
    """
    if not input_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {input_path}")

    fp_queries = load_fingerprints(fingerprints_path)
    fp_exact_map: Dict[str, str] = {}
    fp_ngrams: List[Set[Tuple[str, ...]]] = []
    inverted_index: Dict[Tuple[str, ...], List[int]] = defaultdict(list)

    for idx, q in enumerate(fp_queries):
        norm_q = normalize_query_text(q)
        if norm_q:
            fp_exact_map[norm_q] = q
        ng = extract_token_ngrams(q, n=ngram_size)
        fp_ngrams.append(ng)
        for gram in ng:
            inverted_index[gram].append(idx)

    total_records = 0
    abstention_records = 0
    detected_modes: Set[str] = set()
    schema_errors: List[str] = []
    leakage_hits: List[Dict[str, Any]] = []
    max_observed_jaccard = 0.0

    with input_path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            total_records += 1
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                schema_errors.append(f"Line {line_no}: invalid JSONL syntax ({exc})")
                continue
            if not isinstance(record, dict):
                schema_errors.append(f"Line {line_no}: JSONL entry must be a JSON object")
                continue

            err, mode, is_abst = validate_record_schema(record, line_no, expected_mode=expected_mode)
            if mode != "unknown":
                detected_modes.add(mode)
            if is_abst:
                abstention_records += 1
            if err:
                schema_errors.append(err)
                continue

            # Anti-leakage assertion against sealed BFCL-v3 fingerprints
            user_q = extract_record_user_query(record)
            norm_q = normalize_query_text(user_q)
            if norm_q in fp_exact_map:
                max_observed_jaccard = 1.0
                leakage_hits.append({
                    "line": line_no,
                    "type": "exact_match",
                    "jaccard": 1.0,
                    "dataset_query": user_q[:200],
                    "locked_query": fp_exact_map[norm_q][:200],
                })
                continue

            q_ng = extract_token_ngrams(user_q, n=ngram_size)
            if q_ng:
                candidate_indices: Set[int] = set()
                for gram in q_ng:
                    if gram in inverted_index:
                        candidate_indices.update(inverted_index[gram])

                best_j = 0.0
                best_fp_idx = -1
                for c_idx in candidate_indices:
                    f_ng = fp_ngrams[c_idx]
                    union_len = len(q_ng | f_ng)
                    if union_len == 0:
                        continue
                    j = len(q_ng & f_ng) / union_len
                    if j > best_j:
                        best_j = j
                        best_fp_idx = c_idx

                if best_j > max_observed_jaccard:
                    max_observed_jaccard = best_j
                if best_j >= max_jaccard and best_fp_idx >= 0:
                    leakage_hits.append({
                        "line": line_no,
                        "type": f"{ngram_size}gram_jaccard",
                        "jaccard": round(best_j, 4),
                        "dataset_query": user_q[:200],
                        "locked_query": fp_queries[best_fp_idx][:200],
                    })

    if total_records == 0:
        schema_errors.append("Dataset contains 0 non-empty JSONL records")
    if len(detected_modes) > 1:
        schema_errors.append(f"Mixed record schemas in single file: {sorted(detected_modes)}")

    passed = (len(schema_errors) == 0) and (len(leakage_hits) == 0) and (total_records > 0)
    return {
        "input": str(input_path),
        "fingerprints": str(fingerprints_path),
        "passed": passed,
        "detected_modes": sorted(detected_modes),
        "total_records": total_records,
        "tool_call_records": total_records - abstention_records,
        "abstention_records": abstention_records,
        "max_observed_jaccard": round(max_observed_jaccard, 4),
        "max_jaccard_threshold": max_jaccard,
        "schema_error_count": len(schema_errors),
        "schema_errors_preview": schema_errors[:10],
        "leakage_hit_count": len(leakage_hits),
        "leakage_hits_preview": leakage_hits[:10],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify processed JSONL dataset schema integrity and BFCL-v3 anti-leakage assertions."
    )
    parser.add_argument("--input", type=Path, required=True, help="Path to target JSONL dataset.")
    parser.add_argument(
        "--fingerprints",
        type=Path,
        default=DEFAULT_FINGERPRINTS,
        help="Path to sealed BFCL-v3 fingerprints JSON (default: data/eval_locked/bfcl_v3_fingerprints.json).",
    )
    parser.add_argument(
        "--max-jaccard",
        type=float,
        default=0.75,
        help="Maximum allowed token n-gram Jaccard similarity against locked eval queries (default: 0.75).",
    )
    parser.add_argument("--ngram-size", type=int, default=5, help="Token n-gram size for leakage check (default: 5).")
    parser.add_argument(
        "--mode",
        choices=["auto", "sft", "grpo", "prompt"],
        default="auto",
        help="Expected dataset schema mode (default: auto).",
    )
    args = parser.parse_args()

    report = verify_dataset(
        input_path=args.input,
        fingerprints_path=args.fingerprints,
        max_jaccard=args.max_jaccard,
        ngram_size=args.ngram_size,
        expected_mode=args.mode,
    )

    status = "PASSED" if report["passed"] else "FAILED"
    print(f"[{status}] Dataset verification: {report['input']}")
    print(
        f"  Modes: {report['detected_modes']} | Total: {report['total_records']} "
        f"(Tool-Call: {report['tool_call_records']}, Abstention: {report['abstention_records']})"
    )
    print(
        f"  Anti-Leakage: max_{args.ngram_size}gram_jaccard={report['max_observed_jaccard']:.4f} "
        f"(threshold < {report['max_jaccard_threshold']:.2f}), hits={report['leakage_hit_count']}"
    )

    if report["schema_error_count"] > 0:
        print(f"  Schema Errors ({report['schema_error_count']}):")
        for err in report["schema_errors_preview"]:
            print(f"    - {err}")

    if report["leakage_hit_count"] > 0:
        print(f"  LEAKAGE VIOLATIONS ({report['leakage_hit_count']}):")
        for hit in report["leakage_hits_preview"]:
            print(
                f"    - Line {hit['line']} [{hit['type']}={hit['jaccard']}]: "
                f"{hit['dataset_query']!r} <-> {hit['locked_query']!r}"
            )

    if not report["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
