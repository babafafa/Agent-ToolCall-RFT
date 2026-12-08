#!/usr/bin/env python3
"""
Environment: MI300X / AutoDL 32GB GPU (loaded by ms-swift GRPO via --external_plugins)
             and CPU-only (unit tested via pytest tests/test_grpo_tool_reward.py)
Path:        plugins/grpo_tool_reward.py
Description: Custom ms-swift GRPO reward plugin for BFCL-v3 tool calling.
             Registers two ablation reward functions in `orms`:
             1) `tool_linear_reward` (Control arm: naive linear weighted sum, used to
                observe reward dilution in GRPO ablation).
             2) `tool_gated_reward`  (Main arm: hierarchical gated reward directly
                targeting the 4 real Bad Case failure modes:
                - SFT refusal tax (0.0 on conservative abstention when tool is needed)
                - E6 placeholder hallucination ('City, State', 'HH:MM', 'example.com')
                - E4 strict type/value accuracy + exact-match bonus
                - E3 schema param-key hallucination + soft <think> length guard)

Dataset columns expected by ms-swift GRPO (remove_unused_columns=False by default):
  - `messages`: [{"role": "user", "content": "..."}] (no assistant turn)
  - `tools`:    JSON string of OpenAI-format tool list
  - `solution`: JSON string of ground_truth calls list (e.g. "[]" for irrelevance,
                or '[{"name": "func", "arguments": {...}}]')
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

# Compatible with ms-swift 4.x (swift.rewards), 3.x (swift.plugin), and local pytest
try:
    from swift.rewards import ORM, orms  # ms-swift >= 4.x
except ImportError:
    try:
        from swift.plugin import ORM, orms  # ms-swift 3.x
    except ImportError:
        class ORM:  # type: ignore[no-redef]
            pass

        orms: Dict[str, Any] = {}

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)

# Placeholder patterns directly observed in BFCL-v3 live_irrelevance Bad Cases
PLACEHOLDER_PATTERNS = [
    re.compile(r"\bcity\s*,\s*state\b", re.IGNORECASE),
    re.compile(r"\bhh\s*:\s*mm\b", re.IGNORECASE),
    re.compile(r"\byyyy[-/]mm[-/]dd\b", re.IGNORECASE),
    re.compile(r"@example\.com\b", re.IGNORECASE),
    re.compile(r"https?://[a-z0-9.-]*example\.com", re.IGNORECASE),
    re.compile(r"\b(placeholder|your_api_key|your_email|tbd|n/a)\b", re.IGNORECASE),
]


def _safe_json_loads(val: Any, default: Any) -> Any:
    if isinstance(val, (list, dict)):
        return val
    if isinstance(val, str) and val.strip():
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return default
    return default


def _norm_name(name: str) -> str:
    return str(name).strip().replace(".", "_")


def _extract_schema_map(tools_raw: Any) -> Dict[str, Dict[str, Any]]:
    tools = _safe_json_loads(tools_raw, [])
    if not isinstance(tools, list):
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for t in tools:
        if not isinstance(t, dict):
            continue
        fn = t.get("function", t)
        if isinstance(fn, dict) and fn.get("name"):
            out[_norm_name(fn["name"])] = fn
    return out


def _extract_ground_truth(sol_raw: Any) -> List[Dict[str, Any]]:
    gt = _safe_json_loads(sol_raw, [])
    if not isinstance(gt, list):
        return []
    calls: List[Dict[str, Any]] = []
    for item in gt:
        if isinstance(item, dict) and "name" in item:
            args = _safe_json_loads(item.get("arguments", {}), {})
            if isinstance(args, dict):
                calls.append({"name": _norm_name(item["name"]), "arguments": args})
        elif isinstance(item, dict) and len(item) == 1:
            fname, fargs = next(iter(item.items()))
            if isinstance(fargs, dict):
                calls.append({"name": _norm_name(fname), "arguments": fargs})
    return calls


def parse_completion(text: str) -> Tuple[List[Dict[str, Any]], bool, int, str]:
    """
    Parse model completion into:
      (calls, format_ok, think_chars, non_think_text)
    - Unclosed <think> or <tool_call> or invalid JSON -> format_ok=False.
    - Clean natural-language abstention (no <tool_call> tags) -> calls=[], format_ok=True.
    """
    if not isinstance(text, str) or not text.strip():
        return [], False, 0, ""

    think_chars = 0
    think_match = THINK_RE.search(text)
    if think_match:
        think_chars = len(think_match.group(1).strip())
        body = THINK_RE.sub("", text).strip()
    else:
        if "<think>" in text or "</think>" in text:
            return [], False, len(text), ""
        body = text.strip()

    if "<tool_call>" in body or "</tool_call>" in body:
        matches = TOOL_CALL_RE.findall(body)
        # Ensure balanced tags: count of open/close tags must match extracted blocks
        if (
            not matches
            or body.count("<tool_call>") != len(matches)
            or body.count("</tool_call>") != len(matches)
        ):
            return [], False, think_chars, body

        calls: List[Dict[str, Any]] = []
        for m in matches:
            try:
                obj = json.loads(m)
            except json.JSONDecodeError:
                return [], False, think_chars, body
            if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
                return [], False, think_chars, body
            args = obj.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    return [], False, think_chars, body
            if not isinstance(args, dict):
                return [], False, think_chars, body
            calls.append({"name": _norm_name(obj["name"]), "arguments": args})
        return calls, True, think_chars, body

    return [], True, think_chars, body


def _has_placeholder_hallucination(calls: List[Dict[str, Any]]) -> bool:
    """Detect fabricated placeholders like 'City, State', 'HH:MM', 'mom@example.com'."""
    for call in calls:
        serialized = json.dumps(call.get("arguments", {}), ensure_ascii=False)
        for pat in PLACEHOLDER_PATTERNS:
            if pat.search(serialized):
                return True
    return False


def _strict_value_equal(pred_val: Any, gt_val: Any) -> bool:
    """
    Strict type-preserving value comparison (prevents '18' == 18 or 'True' == True
    type-confusion bugs found in BFCL-v3 E4 analysis).
    """
    if isinstance(pred_val, bool) or isinstance(gt_val, bool):
        return type(pred_val) is type(gt_val) and pred_val == gt_val
    if isinstance(pred_val, (int, float)) and isinstance(gt_val, (int, float)):
        return math.isclose(float(pred_val), float(gt_val), rel_tol=1e-4, abs_tol=1e-6)
    if isinstance(pred_val, str) and isinstance(gt_val, str):
        return pred_val.strip().lower() == gt_val.strip().lower()
    if isinstance(pred_val, list) and isinstance(gt_val, list):
        return len(pred_val) == len(gt_val) and all(
            _strict_value_equal(a, b) for a, b in zip(pred_val, gt_val)
        )
    if isinstance(pred_val, dict) and isinstance(gt_val, dict):
        return pred_val.keys() == gt_val.keys() and all(
            _strict_value_equal(pred_val[k], gt_val[k]) for k in pred_val
        )
    return False


def _compute_tool_f1(pred_calls: List[Dict[str, Any]], gt_calls: List[Dict[str, Any]]) -> float:
    pred_c = Counter(c["name"] for c in pred_calls)
    gt_c = Counter(c["name"] for c in gt_calls)
    overlap = sum((pred_c & gt_c).values())
    if overlap == 0:
        return 0.0
    prec = overlap / max(1, sum(pred_c.values()))
    rec = overlap / max(1, sum(gt_c.values()))
    return 2.0 * prec * rec / (prec + rec)


def _score_single_call_args(
    pred_args: Dict[str, Any],
    gt_args: Dict[str, Any],
    schema_fn: Optional[Dict[str, Any]],
) -> Tuple[float, bool]:
    """
    Score argument match for a single tool call in [0.0, 1.0] plus exact_match bool.
    Penalizes hallucinated parameter keys outside the tool schema.
    """
    if not gt_args and not pred_args:
        return 1.0, True

    # Determine valid schema keys if schema is available
    valid_keys: Optional[set] = None
    if isinstance(schema_fn, dict):
        params = schema_fn.get("parameters", {})
        if isinstance(params, dict):
            props = params.get("properties")
            if isinstance(props, dict) and props:
                valid_keys = set(props.keys())
            elif params and "type" not in params:
                # xLAM flat parameter dict format
                valid_keys = set(params.keys())

    hallucinated_keys = 0
    if valid_keys is not None:
        hallucinated_keys = sum(1 for k in pred_args if k not in valid_keys)

    if not gt_args:
        # Expected empty args, but model passed extra args
        return max(0.0, 1.0 - 0.25 * len(pred_args)), False

    matched = 0
    for k, gt_v in gt_args.items():
        if k in pred_args and _strict_value_equal(pred_args[k], gt_v):
            matched += 1

    # Penalize extra unexpected arguments (prevents over-filling optional params with wrong values)
    extra_keys = sum(1 for k in pred_args if k not in gt_args)
    base = matched / len(gt_args)
    penalty = 0.15 * hallucinated_keys + 0.08 * max(0, extra_keys - hallucinated_keys)
    score = max(0.0, base - penalty)
    exact = (matched == len(gt_args)) and (extra_keys == 0) and (hallucinated_keys == 0)
    return score, exact


def _compute_arg_match(
    pred_calls: List[Dict[str, Any]],
    gt_calls: List[Dict[str, Any]],
    schema_map: Dict[str, Dict[str, Any]],
) -> Tuple[float, bool]:
    """Greedy order-independent matching of predicted calls to ground-truth calls."""
    if not gt_calls:
        return (1.0, True) if not pred_calls else (0.0, False)
    if not pred_calls:
        return 0.0, False

    used_pred = set()
    total_score = 0.0
    all_exact = len(pred_calls) == len(gt_calls)

    for gt in gt_calls:
        best_idx = -1
        best_score = -1.0
        best_exact = False
        for idx, pred in enumerate(pred_calls):
            if idx in used_pred or pred["name"] != gt["name"]:
                continue
            sc, ex = _score_single_call_args(
                pred["arguments"], gt["arguments"], schema_map.get(gt["name"])
            )
            if sc > best_score:
                best_score = sc
                best_idx = idx
                best_exact = ex
        if best_idx >= 0:
            used_pred.add(best_idx)
            total_score += best_score
            all_exact = all_exact and best_exact
        else:
            all_exact = False

    denom = max(len(gt_calls), len(pred_calls))
    return total_score / denom, all_exact


def _sanitize_float(val: float) -> float:
    if not isinstance(val, (int, float)) or math.isnan(val) or math.isinf(val):
        return 0.0
    return float(val)


def score_tool_gated(
    completion: str,
    solution: Any,
    tools: Any = None,
    max_think_chars: int = 1600,
) -> float:
    """
    Main GRPO reward: Hierarchical Gated + Asymmetric Abstention + Placeholder Penalty.
    Range: [-0.8, 1.0].
    """
    pred_calls, format_ok, think_chars, body = parse_completion(completion)
    gt_calls = _extract_ground_truth(solution)
    schema_map = _extract_schema_map(tools)

    # Gate 1: Hard format gate (zero reward on broken JSON / unclosed tags)
    if not format_ok:
        return 0.0

    # Soft length guard to prevent GRPO <think> length explosion
    len_penalty = 0.0
    if think_chars > max_think_chars:
        overflow_ratio = min(1.0, (think_chars - max_think_chars) / max_think_chars)
        len_penalty = 0.15 * overflow_ratio

    # Branch A: Irrelevance / Abstention required (ground_truth == [])
    if len(gt_calls) == 0:
        if len(pred_calls) == 0:
            if len(body.strip()) < 5:
                return 0.0
            return _sanitize_float(max(0.0, 1.0 - len_penalty))
        # Asymmetric heavy penalty for E6 over-calling; extra penalty for placeholder hallucination
        if _has_placeholder_hallucination(pred_calls):
            return -0.8
        return -0.5

    # Branch B: Tool call(s) required (ground_truth non-empty)
    if len(pred_calls) == 0:
        # Zero pity score for conservative abstention (directly breaks SFT refusal tax)
        return 0.0

    # Penalize hallucinated tool names outside candidate schema
    if schema_map and any(c["name"] not in schema_map for c in pred_calls):
        return -0.3

    tool_f1 = _compute_tool_f1(pred_calls, gt_calls)
    if tool_f1 <= 0.0:
        return 0.0

    arg_score, all_exact = _compute_arg_match(pred_calls, gt_calls, schema_map)
    exact_bonus = 0.20 if all_exact else 0.0
    reward = 0.20 * tool_f1 + 0.60 * arg_score + exact_bonus - len_penalty
    return _sanitize_float(max(-0.8, min(1.0, reward)))


def score_tool_linear(
    completion: str,
    solution: Any,
    tools: Any = None,
) -> float:
    """
    Control-arm GRPO reward: Naive linear weighted sum (0.30 format + 0.30 tool + 0.40 arg).
    Used strictly as an ablation baseline to contrast against `tool_gated_reward`.
    """
    pred_calls, format_ok, _, body = parse_completion(completion)
    gt_calls = _extract_ground_truth(solution)
    schema_map = _extract_schema_map(tools)

    r_format = 1.0 if format_ok else 0.0
    if len(gt_calls) == 0:
        r_task = 1.0 if (format_ok and len(pred_calls) == 0 and len(body.strip()) >= 5) else 0.0
        return _sanitize_float(0.30 * r_format + 0.70 * r_task)

    r_tool = _compute_tool_f1(pred_calls, gt_calls) if format_ok else 0.0
    r_arg, _ = _compute_arg_match(pred_calls, gt_calls, schema_map) if format_ok else (0.0, False)
    return _sanitize_float(0.30 * r_format + 0.30 * r_tool + 0.40 * r_arg)


class ToolGatedORM(ORM):
    """ms-swift GRPO external reward plugin: Gated main reward."""

    def __call__(
        self,
        completions: List[str],
        solution: List[Any],
        tools: Optional[List[Any]] = None,
        **kwargs: Any,
    ) -> List[float]:
        tools_list = tools if tools is not None else [None] * len(completions)
        return [
            score_tool_gated(comp, sol, t)
            for comp, sol, t in zip(completions, solution, tools_list)
        ]


class ToolLinearORM(ORM):
    """ms-swift GRPO external reward plugin: Linear-weighted ablation control."""

    def __call__(
        self,
        completions: List[str],
        solution: List[Any],
        tools: Optional[List[Any]] = None,
        **kwargs: Any,
    ) -> List[float]:
        tools_list = tools if tools is not None else [None] * len(completions)
        return [
            score_tool_linear(comp, sol, t)
            for comp, sol, t in zip(completions, solution, tools_list)
        ]


orms["tool_gated_reward"] = ToolGatedORM
orms["tool_linear_reward"] = ToolLinearORM


# ---------------------------------------------------------------------------
# Fine-grained Soft-Gradient E4 Reward (`tool_soft_gated_reward`)
# Replaces binary 0/1 argument-value cliffs with smooth partial credit for
# string/list/number proximity while preserving strict type & exact-match bonus.
# ---------------------------------------------------------------------------

def _soft_value_similarity(pred_val: Any, gt_val: Any) -> float:
    """
    Continuous similarity in [0.0, 1.0]:
      - 1.0 ONLY on exact strict-type match (`_strict_value_equal`).
      - Type mismatch (e.g. '18' vs 18, 'True' vs True): capped at 0.25 if stringified equal, else 0.0.
      - String partial match: 0.70 * token Jaccard + 0.30 * SequenceMatcher ratio, capped at 0.75.
      - List partial match: element overlap F1, capped at 0.75.
      - Numeric proximity: linear decay within 25% relative error, capped at 0.70.
    """
    if _strict_value_equal(pred_val, gt_val):
        return 1.0

    # Strict bool/type guard (prevent E3 type confusion from getting high credit)
    if isinstance(pred_val, bool) or isinstance(gt_val, bool):
        return 0.20 if str(pred_val).strip().lower() == str(gt_val).strip().lower() else 0.0

    if isinstance(pred_val, (int, float)) and isinstance(gt_val, (int, float)):
        denom = max(abs(float(gt_val)), 1e-6)
        rel_err = abs(float(pred_val) - float(gt_val)) / denom
        if rel_err >= 0.25:
            return 0.0
        return float(0.70 * (1.0 - rel_err / 0.25))

    if isinstance(pred_val, str) and isinstance(gt_val, str):
        p_norm = pred_val.strip().lower()
        g_norm = gt_val.strip().lower()
        if not p_norm or not g_norm:
            return 0.0
        p_toks = set(re.findall(r"[a-z0-9]+", p_norm))
        g_toks = set(re.findall(r"[a-z0-9]+", g_norm))
        tok_jacc = (len(p_toks & g_toks) / len(p_toks | g_toks)) if (p_toks or g_toks) else 0.0
        from difflib import SequenceMatcher
        char_sim = SequenceMatcher(None, p_norm, g_norm).ratio()
        return min(0.75, 0.70 * tok_jacc + 0.30 * char_sim)

    if isinstance(pred_val, list) and isinstance(gt_val, list):
        if not pred_val or not gt_val:
            return 0.0
        matched = 0
        used_g = set()
        for pv in pred_val:
            for gi, gv in enumerate(gt_val):
                if gi not in used_g and _strict_value_equal(pv, gv):
                    used_g.add(gi)
                    matched += 1
                    break
        prec = matched / len(pred_val)
        rec = matched / len(gt_val)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return min(0.75, f1)

    if isinstance(pred_val, dict) and isinstance(gt_val, dict):
        if not gt_val:
            return 1.0 if not pred_val else 0.5
        sims = [_soft_value_similarity(pred_val.get(k), v) if k in pred_val else 0.0 for k, v in gt_val.items()]
        return min(0.75, sum(sims) / len(gt_val))

    # Cross-type fallback (e.g. "18" vs 18): small signal only, strictly penalized
    if str(pred_val).strip().lower() == str(gt_val).strip().lower():
        return 0.25
    return 0.0


def _score_single_call_args_soft(
    pred_args: Dict[str, Any],
    gt_args: Dict[str, Any],
    tool_schema: Optional[Dict[str, Any]],
) -> Tuple[float, bool]:
    if not gt_args:
        if not pred_args:
            return 1.0, True
        return max(0.0, 1.0 - 0.20 * len(pred_args)), False

    schema_props: set = set()
    if tool_schema:
        params = tool_schema.get("parameters", {})
        if isinstance(params, dict):
            props = params.get("properties", params)
            if isinstance(props, dict):
                schema_props = set(props.keys())

    sim_sum = 0.0
    exact_count = 0
    for k, gt_v in gt_args.items():
        if k in pred_args:
            sim = _soft_value_similarity(pred_args[k], gt_v)
            sim_sum += sim
            if sim >= 0.999:
                exact_count += 1

    base = sim_sum / len(gt_args)
    extra_keys = 0
    hallucinated_keys = 0
    for k in pred_args:
        if k not in gt_args:
            if schema_props and k not in schema_props:
                hallucinated_keys += 1
            else:
                extra_keys += 1

    penalty = 0.15 * extra_keys + 0.30 * hallucinated_keys
    score = max(0.0, base - penalty)
    exact = (exact_count == len(gt_args)) and (extra_keys == 0) and (hallucinated_keys == 0)
    return score, exact


def _compute_arg_match_soft(
    pred_calls: List[Dict[str, Any]],
    gt_calls: List[Dict[str, Any]],
    schema_map: Dict[str, Dict[str, Any]],
) -> Tuple[float, bool]:
    if not gt_calls:
        return (1.0, True) if not pred_calls else (0.0, False)
    if not pred_calls:
        return 0.0, False

    used_pred = set()
    total_score = 0.0
    all_exact = len(pred_calls) == len(gt_calls)

    for gt in gt_calls:
        best_idx = -1
        best_score = -1.0
        best_exact = False
        for idx, pred in enumerate(pred_calls):
            if idx in used_pred or pred["name"] != gt["name"]:
                continue
            sc, ex = _score_single_call_args_soft(
                pred["arguments"], gt["arguments"], schema_map.get(gt["name"])
            )
            if sc > best_score:
                best_score = sc
                best_idx = idx
                best_exact = ex
        if best_idx >= 0:
            used_pred.add(best_idx)
            total_score += best_score
            all_exact = all_exact and best_exact
        else:
            all_exact = False

    denom = max(len(gt_calls), len(pred_calls))
    return total_score / denom, all_exact


def score_tool_soft_gated(
    completion: str,
    solution: Any,
    tools: Any = None,
    max_think_chars: int = 1600,
) -> float:
    """
    Fine-grained Soft-Gradient E4 Gated Reward (`tool_soft_gated_reward`).
    Range: [-0.8, 1.0]. Gives smooth partial credit on near-miss E4 argument
    values while preserving a strict 0.25 exact-match bonus and hard format/schema gates.
    """
    pred_calls, format_ok, think_chars, body = parse_completion(completion)
    gt_calls = _extract_ground_truth(solution)
    schema_map = _extract_schema_map(tools)

    if not format_ok:
        return 0.0

    len_penalty = 0.0
    if think_chars > max_think_chars:
        overflow_ratio = min(1.0, (think_chars - max_think_chars) / max_think_chars)
        len_penalty = 0.15 * overflow_ratio

    if len(gt_calls) == 0:
        if len(pred_calls) == 0:
            if len(body.strip()) < 5:
                return 0.0
            return _sanitize_float(max(0.0, 1.0 - len_penalty))
        if _has_placeholder_hallucination(pred_calls):
            return -0.8
        return -0.5

    if len(pred_calls) == 0:
        return 0.0

    if schema_map and any(c["name"] not in schema_map for c in pred_calls):
        return -0.3

    tool_f1 = _compute_tool_f1(pred_calls, gt_calls)
    if tool_f1 <= 0.0:
        return 0.0

    arg_score, all_exact = _compute_arg_match_soft(pred_calls, gt_calls, schema_map)
    exact_bonus = 0.25 if all_exact else 0.0
    reward = 0.15 * tool_f1 + 0.60 * arg_score + exact_bonus - len_penalty
    return _sanitize_float(max(-0.8, min(1.0, reward)))


class ToolSoftGatedORM(ORM):
    """ms-swift GRPO external reward plugin: Soft-gradient E4 gated reward."""

    def __call__(
        self,
        completions: List[str],
        solution: List[Any],
        tools: Optional[List[Any]] = None,
        **kwargs: Any,
    ) -> List[float]:
        tools_list = tools if tools is not None else [None] * len(completions)
        return [
            score_tool_soft_gated(comp, sol, t)
            for comp, sol, t in zip(completions, solution, tools_list)
        ]


orms["tool_soft_gated_reward"] = ToolSoftGatedORM


# ---------------------------------------------------------------------------
# E4-Disciplined Soft-Gated v2 Reward (`tool_soft_gated_v2_reward`)
# Targets the #1 remaining error bucket in GRPO v5 (E4_ARG_VALUE = 331):
#   1) Heavy restraint penalty (-0.25/key) on unmentioned optional parameters;
#   2) Explicit JSON Schema `enum` violation check (caps similarity at 0.10
#      if predicted value violates declared enum choices);
#   3) Preserves smooth string/numeric/list partial credit + 0.25 exact bonus.
# ---------------------------------------------------------------------------

def _check_enum_violation(pred_val: Any, prop_spec: Optional[Dict[str, Any]]) -> bool:
    """Return True if schema property declares `enum` and pred_val is not in it."""
    if not isinstance(prop_spec, dict):
        return False
    enum_vals = prop_spec.get("enum")
    if not isinstance(enum_vals, list) or not enum_vals:
        return False
    return not any(_strict_value_equal(pred_val, ev) for ev in enum_vals)


def _score_single_call_args_soft_v2(
    pred_args: Dict[str, Any],
    gt_args: Dict[str, Any],
    tool_schema: Optional[Dict[str, Any]],
) -> Tuple[float, bool]:
    if not gt_args:
        if not pred_args:
            return 1.0, True
        return max(0.0, 1.0 - 0.30 * len(pred_args)), False

    props_map: Dict[str, Dict[str, Any]] = {}
    if isinstance(tool_schema, dict):
        params = tool_schema.get("parameters", {})
        if isinstance(params, dict):
            raw_props = params.get("properties")
            if isinstance(raw_props, dict) and raw_props:
                props_map = {k: (v if isinstance(v, dict) else {}) for k, v in raw_props.items()}
            elif params and "type" not in params:
                props_map = {k: (v if isinstance(v, dict) else {}) for k, v in params.items()}

    schema_props = set(props_map.keys())
    sim_sum = 0.0
    exact_count = 0
    for k, gt_v in gt_args.items():
        if k in pred_args:
            pv = pred_args[k]
            if _check_enum_violation(pv, props_map.get(k)):
                sim = 0.10
            else:
                sim = _soft_value_similarity(pv, gt_v)
            sim_sum += sim
            if sim >= 0.999:
                exact_count += 1

    base = sim_sum / len(gt_args)
    extra_optional_keys = 0
    hallucinated_keys = 0
    for k in pred_args:
        if k not in gt_args:
            if schema_props and k not in schema_props:
                hallucinated_keys += 1
            else:
                extra_optional_keys += 1

    # Stronger restraint against over-filling unmentioned optional defaults (-0.25 vs -0.15)
    penalty = 0.25 * extra_optional_keys + 0.35 * hallucinated_keys
    score = max(0.0, base - penalty)
    exact = (exact_count == len(gt_args)) and (extra_optional_keys == 0) and (hallucinated_keys == 0)
    return score, exact


def _compute_arg_match_soft_v2(
    pred_calls: List[Dict[str, Any]],
    gt_calls: List[Dict[str, Any]],
    schema_map: Dict[str, Dict[str, Any]],
) -> Tuple[float, bool]:
    if not gt_calls:
        return (1.0, True) if not pred_calls else (0.0, False)
    if not pred_calls:
        return 0.0, False

    used_pred = set()
    total_score = 0.0
    all_exact = len(pred_calls) == len(gt_calls)

    for gt in gt_calls:
        best_idx = -1
        best_score = -1.0
        best_exact = False
        for idx, pred in enumerate(pred_calls):
            if idx in used_pred or pred["name"] != gt["name"]:
                continue
            sc, ex = _score_single_call_args_soft_v2(
                pred["arguments"], gt["arguments"], schema_map.get(gt["name"])
            )
            if sc > best_score:
                best_score = sc
                best_idx = idx
                best_exact = ex
        if best_idx >= 0:
            used_pred.add(best_idx)
            total_score += best_score
            all_exact = all_exact and best_exact
        else:
            all_exact = False

    denom = max(len(gt_calls), len(pred_calls))
    return total_score / denom, all_exact


def score_tool_soft_gated_v2(
    completion: str,
    solution: Any,
    tools: Any = None,
    max_think_chars: int = 1600,
) -> float:
    """
    E4-Disciplined Soft-Gated v2 Reward (`tool_soft_gated_v2_reward`).
    Range: [-0.8, 1.0]. Combines smooth partial credit with strict enum checks
    and stronger penalty against over-filling unmentioned optional arguments.
    """
    pred_calls, format_ok, think_chars, body = parse_completion(completion)
    gt_calls = _extract_ground_truth(solution)
    schema_map = _extract_schema_map(tools)

    if not format_ok:
        return 0.0

    len_penalty = 0.0
    if think_chars > max_think_chars:
        overflow_ratio = min(1.0, (think_chars - max_think_chars) / max_think_chars)
        len_penalty = 0.15 * overflow_ratio

    if len(gt_calls) == 0:
        if len(pred_calls) == 0:
            if len(body.strip()) < 5:
                return 0.0
            return _sanitize_float(max(0.0, 1.0 - len_penalty))
        if _has_placeholder_hallucination(pred_calls):
            return -0.8
        return -0.5

    if len(pred_calls) == 0:
        return 0.0

    if schema_map and any(c["name"] not in schema_map for c in pred_calls):
        return -0.3

    tool_f1 = _compute_tool_f1(pred_calls, gt_calls)
    if tool_f1 <= 0.0:
        return 0.0

    arg_score, all_exact = _compute_arg_match_soft_v2(pred_calls, gt_calls, schema_map)
    exact_bonus = 0.25 if all_exact else 0.0
    reward = 0.15 * tool_f1 + 0.60 * arg_score + exact_bonus - len_penalty
    return _sanitize_float(max(-0.8, min(1.0, reward)))


class ToolSoftGatedV2ORM(ORM):
    """ms-swift GRPO external reward plugin: E4-disciplined soft-gated v2 reward."""

    def __call__(
        self,
        completions: List[str],
        solution: List[Any],
        tools: Optional[List[Any]] = None,
        **kwargs: Any,
    ) -> List[float]:
        tools_list = tools if tools is not None else [None] * len(completions)
        return [
            score_tool_soft_gated_v2(comp, sol, t)
            for comp, sol, t in zip(completions, solution, tools_list)
        ]


orms["tool_soft_gated_v2_reward"] = ToolSoftGatedV2ORM