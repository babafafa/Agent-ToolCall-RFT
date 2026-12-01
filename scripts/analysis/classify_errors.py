#!/usr/bin/env python3
"""
Environment: CPU-only (Local or ModelScope free CPU Notebook)
Path:        scripts/analysis/classify_errors.py
Description: Read EvalScope BFCL-v3 review JSONL logs under outputs/eval/<EXP_ID>/,
             classify every failed sample into a unique primary defect label
             (E1_FORMAT_ERROR ~ E6_OVER_CALLING) via waterfall priority, print &
             save summary tables, and export stratified Bad Cases for manual review.

             Adapted to EvalScope v1.x BFCL-v3 review schema:
             - sample_score.score.value.acc
             - sample_score.score.metadata.raw_score_result (error_type, error, error_message)
             - sample_score.sample_metadata (id, subset, tools, functions, ground_truth)
             - messages (user prompt, assistant tool_calls & content blocks)
             - underscore_to_dot function name normalization (e.g., math_hypot == math.hypot)
             - Distinguishes "direct plain-text answer (missed tool)" from "broken JSON/tag (E1)"

Usage:
    python scripts/analysis/classify_errors.py \
        --eval-dir outputs/eval/ref_qwen3_4b_nothink_20261128 \
        --output-dir outputs/analysis/ref_qwen3_4b_nothink_20261128 \
        --sample-per-type 25 \
        --seed 42
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Fixed error attribution enums per AGENTS.md Section 4 (DO NOT RENAME)
E1 = "E1_FORMAT_ERROR"
E2 = "E2_TOOL_SELECTION"
E3 = "E3_SCHEMA_TYPE"
E4 = "E4_ARG_VALUE"
E5 = "E5_PARALLEL_CALL"
E6 = "E6_OVER_CALLING"

ALL_ERROR_LABELS = [E1, E2, E3, E4, E5, E6]

KNOWN_SUBSETS = [
    "live_parallel_multiple",
    "parallel_multiple",
    "live_irrelevance",
    "live_relevance",
    "live_multiple",
    "live_parallel",
    "live_simple",
    "irrelevance",
    "multiple",
    "parallel",
    "simple",
    "multi_turn_long_context",
    "multi_turn_miss_func",
    "multi_turn_miss_param",
    "multi_turn_base",
]

TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def _get_sample_metadata(record: Dict[str, Any]) -> Dict[str, Any]:
    sample_score = record.get("sample_score")
    if isinstance(sample_score, dict):
        sm = sample_score.get("sample_metadata")
        if isinstance(sm, dict):
            return sm
    meta = record.get("metadata")
    return meta if isinstance(meta, dict) else {}


def _get_score_metadata(record: Dict[str, Any]) -> Dict[str, Any]:
    sample_score = record.get("sample_score")
    if isinstance(sample_score, dict):
        score_obj = sample_score.get("score")
        if isinstance(score_obj, dict):
            sm = score_obj.get("metadata")
            if isinstance(sm, dict):
                return sm
    return {}


def normalize_func_name(name: str, underscore_to_dot: bool = True) -> str:
    """Normalize function name so 'math_hypot' matches 'math.hypot' when underscore_to_dot=True."""
    n = str(name).strip()
    if underscore_to_dot:
        return n.replace(".", "_")
    return n


def infer_subset_name(file_path: Path, record: Dict[str, Any]) -> str:
    """Infer BFCL-v3 subset name from sample_metadata, record fields, or filename."""
    sample_meta = _get_sample_metadata(record)
    for key in ("subset", "test_category", "subset_name", "category"):
        val = sample_meta.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()

    for key in ("subset", "subset_name", "category", "task_name"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()

    stem = file_path.stem.lower()
    for subset in KNOWN_SUBSETS:
        if subset in stem:
            return subset
    return file_path.stem


def extract_sample_id(record: Dict[str, Any], fallback: str) -> str:
    sample_meta = _get_sample_metadata(record)
    if isinstance(sample_meta.get("id"), str) and sample_meta["id"].strip():
        return sample_meta["id"].strip()
    if record.get("id") is not None:
        return str(record["id"])
    if record.get("index") is not None:
        return str(record["index"])
    return fallback


def extract_user_prompt(record: Dict[str, Any]) -> str:
    messages = record.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "user":
                content = msg.get("content")
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    parts = [str(b.get("text", "")) for b in content if isinstance(b, dict)]
                    return "\n".join(p for p in parts if p)
    for key in ("input", "question", "prompt"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def is_record_passed(record: Dict[str, Any]) -> Optional[bool]:
    """Extract pass/fail boolean from EvalScope review record across versions."""
    sample_score = record.get("sample_score")
    if isinstance(sample_score, dict):
        score_obj = sample_score.get("score")
        if isinstance(score_obj, dict):
            val = score_obj.get("value")
            if isinstance(val, dict):
                numeric = [v for v in val.values() if isinstance(v, (int, float, bool))]
                if numeric:
                    return all(float(v) >= 1.0 for v in numeric)
            elif isinstance(val, (int, float, bool)):
                return float(val) >= 1.0
        val = sample_score.get("value")
        if isinstance(val, (int, float, bool)):
            return float(val) >= 1.0

    for key in ("passed", "is_correct", "valid", "correct"):
        if key in record and isinstance(record[key], bool):
            return record[key]

    score = record.get("score")
    if isinstance(score, (int, float, bool)):
        return float(score) >= 1.0
    if isinstance(score, dict):
        val = score.get("value", score.get("acc"))
        if isinstance(val, (int, float, bool)):
            return float(val) >= 1.0

    return None


def extract_bfcl_error_info(record: Dict[str, Any]) -> Tuple[str, str]:
    """Extract bfcl-eval diagnostic error_type and error_message from raw_score_result."""
    err_type = ""
    err_msg = ""

    def _collect(obj: Any) -> None:
        nonlocal err_type, err_msg
        if not isinstance(obj, dict):
            return
        if not err_type and isinstance(obj.get("error_type"), str):
            err_type = obj["error_type"].strip()
        if not err_msg:
            for k in ("error_message", "error", "reason"):
                v = obj.get(k)
                if isinstance(v, str) and v.strip():
                    err_msg = v.strip()
                    break
                if isinstance(v, list) and v:
                    err_msg = "; ".join(str(x) for x in v)
                    break

    score_meta = _get_score_metadata(record)
    # Priority 1: EvalScope v1.x raw_score_result
    _collect(score_meta.get("raw_score_result"))
    _collect(score_meta)
    if isinstance(record.get("sample_score"), dict):
        _collect(record["sample_score"].get("score"))
        _collect(record["sample_score"])
    _collect(record)
    return err_type.lower(), err_msg


def _parse_python_call_str(call_str: str) -> Optional[Dict[str, Any]]:
    """Parse a BFCL-style python call string like 'get_weather(city=\"Tokyo\")'."""
    try:
        tree = ast.parse(call_str.strip(), mode="eval")
        if not isinstance(tree.body, ast.Call):
            return None
        func_node = tree.body.func
        if isinstance(func_node, ast.Name):
            name = func_node.id
        elif isinstance(func_node, ast.Attribute):
            parts: List[str] = []
            cur: Any = func_node
            while isinstance(cur, ast.Attribute):
                parts.append(cur.attr)
                cur = cur.value
            if isinstance(cur, ast.Name):
                parts.append(cur.id)
            name = ".".join(reversed(parts))
        else:
            return None
        args: Dict[str, Any] = {}
        for kw in tree.body.keywords:
            if kw.arg is None:
                continue
            try:
                args[kw.arg] = ast.literal_eval(kw.value)
            except Exception:
                args[kw.arg] = ast.unparse(kw.value) if hasattr(ast, "unparse") else str(kw.value)
        return {"name": name, "arguments": args}
    except Exception:
        return None


def parse_tool_calls_from_text(text: str) -> Tuple[List[Dict[str, Any]], bool]:
    """
    Parse tool calls from raw assistant text.
    Returns (calls, parse_error).
    - Plain natural-language text with no tool_call/JSON attempt -> ([], False).
    - Attempted <tool_call> or JSON/function syntax that is malformed -> ([], True).
    """
    if not isinstance(text, str) or not text.strip():
        return [], False

    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if "<think>" in cleaned and "</think>" not in cleaned:
        return [], True

    if "<tool_call>" in cleaned or "</tool_call>" in cleaned:
        matches = TOOL_CALL_TAG_RE.findall(cleaned)
        if not matches:
            return [], True
        calls: List[Dict[str, Any]] = []
        for m in matches:
            try:
                obj = json.loads(m)
            except json.JSONDecodeError:
                return [], True
            if isinstance(obj, dict) and "name" in obj:
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        return [], True
                if not isinstance(args, dict):
                    return [], True
                calls.append({"name": str(obj["name"]), "arguments": args})
            else:
                return [], True
        return calls, False

    stripped = cleaned.strip()
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            obj = json.loads(stripped)
            calls = _normalize_call_objects(obj)
            if calls:
                return calls, False
        except Exception:
            return [], True

    return [], False


def _normalize_call_objects(obj: Any) -> List[Dict[str, Any]]:
    """Flatten 1D or 2D (multi-turn) EvalScope/BFCL tool call lists into [{name, arguments}]."""
    calls: List[Dict[str, Any]] = []
    if isinstance(obj, dict):
        if "name" in obj:
            args = obj.get("arguments", obj.get("parameters", {}))
            if isinstance(args, str):
                args = json.loads(args)
            if isinstance(args, dict):
                calls.append({"name": str(obj["name"]), "arguments": args})
        elif len(obj) == 1:
            fname, fargs = next(iter(obj.items()))
            if isinstance(fargs, dict):
                calls.append({"name": str(fname), "arguments": fargs})
        return calls

    if isinstance(obj, list):
        for item in obj:
            if isinstance(item, list):
                calls.extend(_normalize_call_objects(item))
            elif isinstance(item, dict):
                calls.extend(_normalize_call_objects(item))
            elif isinstance(item, str):
                p = _parse_python_call_str(item)
                if p:
                    calls.append(p)
    return calls


def _extract_assistant_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for blk in content:
            if isinstance(blk, dict):
                if blk.get("type") == "text" and blk.get("text"):
                    parts.append(str(blk["text"]))
                elif blk.get("type") == "reasoning" and blk.get("reasoning"):
                    parts.append(f"<think>{blk['reasoning']}</think>")
        return "\n".join(parts)
    return ""


def extract_prediction(record: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], bool, str]:
    """
    Extract predicted tool calls, parse_error flag, and raw assistant text preview.
    Supports EvalScope v1.x `messages`, OpenAI `choices`, and `extracted_prediction`.
    """
    # 1. EvalScope v1.x `messages` format (primary)
    messages = record.get("messages")
    if isinstance(messages, list):
        assistant_msgs = [m for m in messages if isinstance(m, dict) and m.get("role") == "assistant"]
        if assistant_msgs:
            last_msg = assistant_msgs[-1]
            raw_text = _extract_assistant_text(last_msg.get("content"))
            tool_calls = last_msg.get("tool_calls")
            if isinstance(tool_calls, list) and tool_calls:
                calls: List[Dict[str, Any]] = []
                for tc in tool_calls:
                    if not isinstance(tc, dict):
                        return [], True, raw_text
                    if tc.get("parse_error"):
                        return [], True, raw_text
                    fn = tc.get("function", tc)
                    name = fn.get("name")
                    raw_args = fn.get("arguments", {})
                    if not name:
                        return [], True, raw_text
                    if isinstance(raw_args, str):
                        try:
                            args = json.loads(raw_args)
                        except json.JSONDecodeError:
                            return [], True, raw_text
                    elif isinstance(raw_args, dict):
                        args = raw_args
                    else:
                        return [], True, raw_text
                    calls.append({"name": str(name), "arguments": args})
                return calls, False, raw_text or json.dumps(calls, ensure_ascii=False)

            # No structured tool_calls -> inspect raw assistant text
            calls, parse_err = parse_tool_calls_from_text(raw_text)
            return calls, parse_err, raw_text

    # 2. OpenAI `choices` fallback
    choices = record.get("choices")
    if isinstance(choices, list) and choices:
        msg = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
        tool_calls = msg.get("tool_calls")
        if isinstance(tool_calls, list) and tool_calls:
            calls = []
            for tc in tool_calls:
                fn = tc.get("function", tc) if isinstance(tc, dict) else {}
                name = fn.get("name")
                raw_args = fn.get("arguments", {})
                if not name:
                    return [], True, json.dumps(tool_calls, ensure_ascii=False)
                if isinstance(raw_args, str):
                    try:
                        args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        return [], True, json.dumps(tool_calls, ensure_ascii=False)
                elif isinstance(raw_args, dict):
                    args = raw_args
                else:
                    return [], True, json.dumps(tool_calls, ensure_ascii=False)
                calls.append({"name": str(name), "arguments": args})
            return calls, False, json.dumps(calls, ensure_ascii=False)
        content = str(msg.get("content") or "")
        calls, err = parse_tool_calls_from_text(content)
        return calls, err, content

    # 3. `extracted_prediction` / `prediction` fallback
    sample_score = record.get("sample_score") or {}
    score_obj = sample_score.get("score") if isinstance(sample_score, dict) else {}
    for candidate in (
        score_obj.get("extracted_prediction") if isinstance(score_obj, dict) else None,
        score_obj.get("prediction") if isinstance(score_obj, dict) else None,
        record.get("model_prediction"),
        record.get("prediction"),
    ):
        if candidate is None:
            continue
        if isinstance(candidate, str):
            try:
                parsed = json.loads(candidate)
                calls = _normalize_call_objects(parsed)
                if calls:
                    return calls, False, candidate
            except Exception:
                pass
            calls, err = parse_tool_calls_from_text(candidate)
            return calls, err, candidate
        if isinstance(candidate, list):
            calls = _normalize_call_objects(candidate)
            return calls, False, json.dumps(candidate, ensure_ascii=False)

    return [], True, ""


def extract_ground_truth(record: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract normalized ground-truth tool calls list (empty list = irrelevance/abstention)."""
    sample_meta = _get_sample_metadata(record)
    raw_gt = sample_meta.get("ground_truth")
    if raw_gt is None:
        for key in ("target", "ground_truth", "answers", "answer"):
            if key in record and record[key] is not None:
                raw_gt = record[key]
                break

    if raw_gt in (None, "", [], {}):
        return []

    if isinstance(raw_gt, str):
        try:
            raw_gt = json.loads(raw_gt)
        except Exception:
            calls, _ = parse_tool_calls_from_text(raw_gt)
            return calls

    return _normalize_call_objects(raw_gt)


def extract_tool_schemas(record: Dict[str, Any], underscore_to_dot: bool = True) -> Dict[str, Dict[str, Any]]:
    """Extract available tool schemas keyed by normalized function name."""
    sample_meta = _get_sample_metadata(record)
    tools = (
        sample_meta.get("tools")
        or sample_meta.get("functions")
        or record.get("tools")
        or record.get("functions")
    )
    if isinstance(tools, str):
        try:
            tools = json.loads(tools)
        except Exception:
            tools = []
    if not isinstance(tools, list):
        return {}

    schema_map: Dict[str, Dict[str, Any]] = {}
    for t in tools:
        if not isinstance(t, dict):
            continue
        fn = t.get("function", t)
        if isinstance(fn, dict) and "name" in fn:
            key = normalize_func_name(fn["name"], underscore_to_dot)
            schema_map[key] = fn
    return schema_map


def _python_type_matches_json_type(val: Any, expected: str) -> bool:
    expected = expected.lower()
    if expected in ("string", "str"):
        return isinstance(val, str)
    if expected in ("integer", "int"):
        return isinstance(val, int) and not isinstance(val, bool)
    if expected in ("float", "double"):
        return isinstance(val, float) and not isinstance(val, bool)
    if expected in ("number",):
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if expected in ("boolean", "bool"):
        return isinstance(val, bool)
    if expected in ("array", "list", "tuple"):
        return isinstance(val, list)
    if expected in ("object", "dict"):
        return isinstance(val, dict)
    return True


def _looks_like_format_attempt(raw_pred: str) -> bool:
    """Return True if raw_pred looks like a broken tool call / JSON rather than plain prose."""
    if not raw_pred.strip():
        return True
    lower = raw_pred.lower()
    return any(tok in lower for tok in ("<tool_call>", "</tool_call>", '{"name"', "'name':", "```json"))


def classify_single_error(record: Dict[str, Any], subset: str) -> Tuple[str, str]:
    """
    Waterfall priority classifier returning (E1~E6 label, brief_reason).
    Priority: E1 -> E6 -> E5 -> E2 -> E3 -> E4.
    """
    score_meta = _get_score_metadata(record)
    underscore_to_dot = bool(score_meta.get("underscore_to_dot", True))
    err_type, err_msg = extract_bfcl_error_info(record)
    err_msg_lower = err_msg.lower()

    pred_calls, parse_err, raw_pred = extract_prediction(record)
    gt_calls = extract_ground_truth(record)
    schemas = extract_tool_schemas(record, underscore_to_dot=underscore_to_dot)
    is_irrel_subset = "irrelevance" in subset.lower()

    # 1. Distinguish true format corruption (E1) vs direct plain-text answer when tool was needed (E2)
    if parse_err:
        return E1, f"Format/parse failure ({err_type or 'malformed tool_call/JSON'})"

    if not is_irrel_subset and len(gt_calls) > 0 and len(pred_calls) == 0:
        if _looks_like_format_attempt(raw_pred):
            return E1, f"Malformed or empty tool_call output ({err_type or 'parse failed'})"
        return E2, "Missed tool call: answered directly in plain text without invoking any tool"

    if any(k in err_type or k in err_msg_lower for k in (
        "ast_decoder", "parse_error", "jsondecode", "invalid json", "decode_error", "format_error"
    )):
        if len(pred_calls) == 0 and raw_pred.strip() and not _looks_like_format_attempt(raw_pred):
            return E2, "Missed tool call: answered directly in plain text without invoking any tool"
        return E1, f"BFCL AST/format decode failure ({err_type})"

    # 2. E6_OVER_CALLING: irrelevance subset or empty ground truth, yet model called a tool
    if (is_irrel_subset or len(gt_calls) == 0) and len(pred_calls) > 0:
        return E6, f"Called {len(pred_calls)} tool(s) when abstention was required"
    if "irrelevance" in err_type and len(pred_calls) > 0:
        return E6, f"BFCL irrelevance failure ({err_type})"

    # 3. E5_PARALLEL_CALL: call count mismatch on parallel tasks or multi-call GT
    if "parallel" in subset.lower() or len(gt_calls) > 1 or len(pred_calls) > 1:
        if len(pred_calls) != len(gt_calls) or "wrong_count" in err_type or "invalid_entry_count" in err_type:
            return E5, f"Call count mismatch: predicted {len(pred_calls)} vs expected {len(gt_calls)}"

    # 4. E2_TOOL_SELECTION: hallucinated tool or wrong function name (with underscore_to_dot normalization)
    pred_names = Counter(normalize_func_name(c["name"], underscore_to_dot) for c in pred_calls)
    gt_names = Counter(normalize_func_name(c["name"], underscore_to_dot) for c in gt_calls)
    if schemas:
        hallucinated = [
            c["name"] for c in pred_calls
            if normalize_func_name(c["name"], underscore_to_dot) not in schemas
        ]
        if hallucinated:
            return E2, f"Hallucinated tool(s) not in schema: {hallucinated}"
    if (gt_calls and pred_names != gt_names) or any(
        k in err_type for k in ("wrong_func_name", "func_name", "missing_func")
    ):
        return E2, f"Tool name mismatch: predicted {dict(pred_names)} vs expected {dict(gt_names)}"

    # 5. E3_SCHEMA_TYPE: missing required param, unexpected param, or type/nested-type mismatch
    if any(k in err_type for k in (
        "missing_required", "unexpected_param", "type_error", "invalid_param", "schema"
    )):
        detail = f" — {err_msg[:180]}" if err_msg else ""
        return E3, f"Schema/type error ({err_type}){detail}"

    for call in pred_calls:
        norm_name = normalize_func_name(call["name"], underscore_to_dot)
        schema = schemas.get(norm_name)
        if not schema:
            continue
        params_obj = schema.get("parameters", {})
        props = params_obj.get("properties", {}) if isinstance(params_obj, dict) else {}
        required = params_obj.get("required", []) if isinstance(params_obj, dict) else []
        args = call.get("arguments", {})
        if not isinstance(args, dict):
            return E3, f"Arguments for {call['name']} is not a JSON object"
        missing = [r for r in required if r not in args]
        if missing:
            return E3, f"Missing required param(s) for {call['name']}: {missing}"
        if props:
            extra = [k for k in args if k not in props]
            if extra:
                return E3, f"Hallucinated param key(s) for {call['name']}: {extra}"
            for k, v in args.items():
                prop_spec = props.get(k, {})
                expected_type = prop_spec.get("type")
                if isinstance(expected_type, str) and not _python_type_matches_json_type(v, expected_type):
                    return E3, f"Type mismatch on {call['name']}.{k}: expected {expected_type}, got {type(v).__name__}"
                # Check nested array item type (e.g., array of float vs int)
                if expected_type == "array" and isinstance(v, list):
                    item_type = (prop_spec.get("items") or {}).get("type")
                    if isinstance(item_type, str) and any(
                        not _python_type_matches_json_type(elem, item_type) for elem in v
                    ):
                        return E3, f"Nested item type mismatch on {call['name']}.{k}: expected {item_type}, got {v}"

    # 6. E4_ARG_VALUE: schema/tool names match, value extraction or normalization differs
    detail = f" — {err_msg[:180]}" if err_msg else ""
    return E4, f"Argument value mismatch ({err_type or 'AST value comparison failed'}){detail}"


def discover_jsonl_files(eval_dir: Path) -> List[Path]:
    """Find EvalScope review JSONL files (preferred) or prediction JSONL files."""
    review_files = sorted(eval_dir.rglob("reviews/**/*.jsonl"))
    if review_files:
        return review_files
    direct_jsonl = sorted(eval_dir.glob("*.jsonl"))
    if direct_jsonl:
        return direct_jsonl
    pred_files = sorted(eval_dir.rglob("predictions/**/*.jsonl"))
    return pred_files


def render_markdown_report(
    eval_dir: Path,
    total_samples: int,
    total_passed: int,
    error_counts: Counter,
    subset_stats: Dict[str, Dict[str, Any]],
) -> str:
    total_failed = total_samples - total_passed
    acc = (total_passed / total_samples * 100.0) if total_samples else 0.0

    lines = [
        f"# BFCL-v3 错误归因报告（`{eval_dir.name}`）",
        "",
        f"- **总样本数**：{total_samples}",
        f"- **通过数 / 准确率**：{total_passed} / {total_samples} ({acc:.2f}%)",
        f"- **失败数**：{total_failed}",
        "",
        "## 1. 总体错误分布（E1–E6）",
        "",
        "| 缺陷标签 | 错题数 | 占总错题比例 | 占总样本比例 |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for label in ALL_ERROR_LABELS:
        cnt = error_counts[label]
        pct_err = (cnt / total_failed * 100.0) if total_failed else 0.0
        pct_all = (cnt / total_samples * 100.0) if total_samples else 0.0
        lines.append(f"| `{label}` | {cnt} | {pct_err:.1f}% | {pct_all:.1f}% |")

    lines.extend([
        "",
        "## 2. 分 Subsets 交叉统计",
        "",
        "| Subset | Total | Acc | Fail | E1 | E2 | E3 | E4 | E5 | E6 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for subset in sorted(subset_stats.keys()):
        st = subset_stats[subset]
        s_tot = st["total"]
        s_pass = st["passed"]
        s_fail = s_tot - s_pass
        s_acc = (s_pass / s_tot * 100.0) if s_tot else 0.0
        ec = st["errors"]
        lines.append(
            f"| `{subset}` | {s_tot} | {s_acc:.1f}% | {s_fail} | "
            f"{ec[E1]} | {ec[E2]} | {ec[E3]} | {ec[E4]} | {ec[E5]} | {ec[E6]} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Classify EvalScope BFCL-v3 failed samples into E1-E6 defect labels."
    )
    parser.add_argument("--eval-dir", type=Path, required=True, help="EvalScope work_dir path.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to save summary and sampled bad cases (default: <eval-dir>/error_analysis).",
    )
    parser.add_argument(
        "--sample-per-type",
        type=int,
        default=25,
        help="Max number of bad cases sampled per error label for manual review.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic sampling.")
    args = parser.parse_args()

    eval_dir: Path = args.eval_dir
    out_dir: Path = args.output_dir or (eval_dir / "error_analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    jsonl_files = discover_jsonl_files(eval_dir)
    if not jsonl_files:
        raise FileNotFoundError(
            f"No JSONL review/prediction files found under: {eval_dir}. "
            "Check that EvalScope finished and generated reviews/*.jsonl."
        )

    total_samples = 0
    total_passed = 0
    error_counts: Counter = Counter()
    subset_stats: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"total": 0, "passed": 0, "errors": Counter()}
    )
    bad_cases_by_label: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for jf in jsonl_files:
        with jf.open("r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                subset = infer_subset_name(jf, record)
                passed = is_record_passed(record)
                if passed is None:
                    continue

                total_samples += 1
                subset_stats[subset]["total"] += 1
                if passed:
                    total_passed += 1
                    subset_stats[subset]["passed"] += 1
                    continue

                label, reason = classify_single_error(record, subset)
                error_counts[label] += 1
                subset_stats[subset]["errors"][label] += 1

                _, _, raw_pred = extract_prediction(record)
                bad_cases_by_label[label].append({
                    "id": extract_sample_id(record, f"{jf.stem}:{line_idx}"),
                    "subset": subset,
                    "error_label": label,
                    "reason": reason,
                    "user_prompt": extract_user_prompt(record),
                    "ground_truth": extract_ground_truth(record),
                    "prediction_preview": raw_pred[:1000],
                    "source_file": str(jf),
                })

    md_report = render_markdown_report(
        eval_dir, total_samples, total_passed, error_counts, subset_stats
    )
    (out_dir / "error_summary.md").write_text(md_report, encoding="utf-8")

    json_summary = {
        "eval_dir": str(eval_dir),
        "total_samples": total_samples,
        "total_passed": total_passed,
        "total_failed": total_samples - total_passed,
        "accuracy": (total_passed / total_samples) if total_samples else 0.0,
        "error_counts": {k: error_counts[k] for k in ALL_ERROR_LABELS},
        "subsets": {
            s: {
                "total": st["total"],
                "passed": st["passed"],
                "failed": st["total"] - st["passed"],
                "errors": {k: st["errors"][k] for k in ALL_ERROR_LABELS},
            }
            for s, st in sorted(subset_stats.items())
        },
    }
    (out_dir / "error_summary.json").write_text(
        json.dumps(json_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    rng = random.Random(args.seed)
    sampled_all: List[Dict[str, Any]] = []
    review_md_lines = [f"# 抽样 Bad Case 人工核查清单（每类最多 {args.sample_per_type} 条）", ""]

    for label in ALL_ERROR_LABELS:
        cases = bad_cases_by_label.get(label, [])
        if not cases:
            continue
        k = min(len(cases), args.sample_per_type)
        picked = rng.sample(cases, k)
        sampled_all.extend(picked)

        review_md_lines.append(f"## {label}（抽样 {k} / 总计 {len(cases)} 条）")
        review_md_lines.append("")
        for idx, item in enumerate(picked, start=1):
            review_md_lines.append(f"### {idx}. `{item['id']}` (`{item['subset']}`)")
            review_md_lines.append(f"- **用户提问**：{item['user_prompt']}")
            review_md_lines.append(f"- **判定原因**：{item['reason']}")
            review_md_lines.append(f"- **真值**：`{json.dumps(item['ground_truth'], ensure_ascii=False)}`")
            review_md_lines.append(f"- **模型输出**：`{item['prediction_preview']}`")
            review_md_lines.append("")

    with (out_dir / "bad_cases_sample.jsonl").open("w", encoding="utf-8") as f:
        for item in sampled_all:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    (out_dir / "bad_cases_review.md").write_text("\n".join(review_md_lines), encoding="utf-8")

    print(md_report)
    print(f"Saved reports and {len(sampled_all)} sampled bad cases to: {out_dir}")


if __name__ == "__main__":
    main()