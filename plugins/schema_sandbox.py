#!/usr/bin/env python3
"""
Environment: CPU-only & GPU (ms-swift GRPO external plugin + local inference sandbox)
Path:        plugins/schema_sandbox.py
Description: Deterministic JSON-Schema Execution Validator Sandbox for Multi-Turn
             Tool-Calling Self-Correction (zero external API dependency):
             1) `validate_completion_in_sandbox`: Simulates API gateway validation
                against candidate OpenAI/xLAM tool schemas, catching 6 concrete
                error classes (broken JSON/tags, hallucinated tool, missing required
                params, cross-tool hallucinated param keys, strict type/nested-array
                /enum violations, and fabricated placeholder values) and returning
                actionable `role: "tool"` diagnostic JSON payloads.
             2) `ToolMultiturnSandboxORM` (`orms["tool_multiturn_sandbox_reward"]`):
                Multi-turn RL reward giving 1.0 for 1st-turn exact call, discounted
                credit (up to 0.75) for 2nd-turn self-correction after a sandbox
                validation error, and 0.0 / negative penalty for unrecovered errors.
             3) `run_two_turn_sandbox_inference`: Zero-regression inference wrapper
                around local vLLM (`/v1/chat/completions`) that passes valid 1st-turn
                responses immediately and triggers a 2nd self-correction turn ONLY
                when the sandbox catches a deterministic schema/format violation.
"""

from __future__ import annotations

import json
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from grpo_tool_reward import (  # noqa: E402
    ORM,
    _check_enum_violation,
    _extract_schema_map,
    _has_placeholder_hallucination,
    _sanitize_float,
    orms,
    parse_completion,
    score_tool_soft_gated_v2,
)


@dataclass
class SandboxResult:
    valid: bool
    is_abstention: bool
    error_type: str  # "" when valid
    tool_feedback_json: str  # JSON string suitable for {"role": "tool", "content": ...}
    parsed_calls: List[Dict[str, Any]]


def _matches_json_type(val: Any, expected_type: str) -> bool:
    t = expected_type.strip().lower()
    if "," in t:
        t = t.split(",", 1)[0].strip()
    if t in ("string", "str"):
        return isinstance(val, str)
    if t in ("integer", "int"):
        return isinstance(val, int) and not isinstance(val, bool)
    if t in ("float", "double"):
        return isinstance(val, float) and not isinstance(val, bool)
    if t in ("number",):
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if t in ("boolean", "bool"):
        return isinstance(val, bool)
    if t in ("array", "list", "tuple"):
        return isinstance(val, list)
    if t in ("object", "dict"):
        return isinstance(val, dict)
    return True


def _format_error_payload(error_type: str, message: str, hint: str) -> str:
    return json.dumps(
        {
            "status": "error",
            "error_type": error_type,
            "message": message,
            "recovery_hint": hint,
        },
        ensure_ascii=False,
    )


def validate_completion_in_sandbox(completion: str, tools: Any) -> SandboxResult:
    """
    Deterministically validate an assistant completion against candidate tool schemas.
    Clean plain-text abstention returns `valid=True, is_abstention=True`.
    """
    calls, format_ok, _, body = parse_completion(completion)
    if not format_ok:
        feedback = _format_error_payload(
            "FormatParseError",
            "Failed to parse <think> or <tool_call> JSON block (unclosed tag or malformed JSON object).",
            'Close <think>...</think> properly and emit valid JSON inside <tool_call>{"name": "...", "arguments": {...}}</tool_call>.',
        )
        return SandboxResult(False, False, "FormatParseError", feedback, [])

    if not calls:
        if len(body.strip()) < 5:
            feedback = _format_error_payload(
                "EmptyResponseError",
                "Assistant response body is empty.",
                "Either invoke a matching tool or explain concisely in plain text why no tool can be called.",
            )
            return SandboxResult(False, True, "EmptyResponseError", feedback, [])
        return SandboxResult(True, True, "", json.dumps({"status": "ok", "mode": "abstention"}), [])

    if _has_placeholder_hallucination(calls):
        feedback = _format_error_payload(
            "PlaceholderValueError",
            "Detected fabricated placeholder argument value (e.g. 'City, State', 'HH:MM', 'example.com', 'TBD').",
            "Never invent placeholder values. If a required parameter was not given by the user, abstain from <tool_call> and ask the user in plain text.",
        )
        return SandboxResult(False, False, "PlaceholderValueError", feedback, calls)

    schema_map = _extract_schema_map(tools)
    if not schema_map:
        return SandboxResult(True, False, "", json.dumps({"status": "ok", "validated_calls": len(calls)}), calls)

    available_names = sorted(schema_map.keys())

    for call in calls:
        cname = call["name"]
        args = call["arguments"]
        if cname not in schema_map:
            feedback = _format_error_payload(
                "UnknownToolError",
                f"Tool '{cname}' does not exist in the provided schema.",
                f"Choose only from available tools: {available_names}, or abstain if none applies.",
            )
            return SandboxResult(False, False, "UnknownToolError", feedback, calls)

        fn_spec = schema_map[cname]
        params_obj = fn_spec.get("parameters", {}) if isinstance(fn_spec, dict) else {}
        props: Dict[str, Any] = {}
        required: List[str] = []
        if isinstance(params_obj, dict):
            if isinstance(params_obj.get("properties"), dict):
                props = params_obj["properties"]
                required = list(params_obj.get("required") or [])
            elif params_obj and "type" not in params_obj:
                props = params_obj

        missing_req = [r for r in required if r not in args]
        if missing_req:
            feedback = _format_error_payload(
                "MissingRequiredParameterError",
                f"Tool '{cname}' is missing required parameter(s): {missing_req}.",
                "Extract the missing value if present in the user request; if the user never provided it, do NOT guess—abstain and ask the user.",
            )
            return SandboxResult(False, False, "MissingRequiredParameterError", feedback, calls)

        if props:
            allowed_keys = sorted(props.keys())
            extra_keys = [k for k in args if k not in props]
            if extra_keys:
                feedback = _format_error_payload(
                    "UnexpectedParameterError",
                    f"Tool '{cname}' received unexpected parameter key(s) not in its schema: {extra_keys}.",
                    f"Valid parameter keys for '{cname}' are strictly: {allowed_keys}.",
                )
                return SandboxResult(False, False, "UnexpectedParameterError", feedback, calls)

            for k, v in args.items():
                pspec = props.get(k)
                if not isinstance(pspec, dict):
                    continue
                exp_type = pspec.get("type")
                if isinstance(exp_type, str) and not _matches_json_type(v, exp_type):
                    feedback = _format_error_payload(
                        "ParameterTypeError",
                        f"Parameter '{k}' in '{cname}' expected JSON type '{exp_type}', but got {type(v).__name__} ({v!r}).",
                        f"Convert '{k}' to native JSON {exp_type} (do not wrap numbers or booleans in quotes).",
                    )
                    return SandboxResult(False, False, "ParameterTypeError", feedback, calls)

                if isinstance(exp_type, str) and exp_type.lower() in ("array", "list") and isinstance(v, list):
                    item_type = (pspec.get("items") or {}).get("type")
                    if isinstance(item_type, str):
                        bad_elems = [el for el in v if not _matches_json_type(el, item_type)]
                        if bad_elems:
                            feedback = _format_error_payload(
                                "NestedArrayTypeError",
                                f"Array parameter '{k}' in '{cname}' expected item type '{item_type}', got invalid element {bad_elems[0]!r}.",
                                f"Ensure every element inside '{k}' has type '{item_type}'.",
                            )
                            return SandboxResult(False, False, "NestedArrayTypeError", feedback, calls)

                if _check_enum_violation(v, pspec):
                    feedback = _format_error_payload(
                        "EnumValueError",
                        f"Parameter '{k}' in '{cname}' got value {v!r}, which is outside allowed enum {pspec.get('enum')}.",
                        f"Select an exact value from {pspec.get('enum')}.",
                    )
                    return SandboxResult(False, False, "EnumValueError", feedback, calls)

    return SandboxResult(True, False, "", json.dumps({"status": "ok", "validated_calls": len(calls)}), calls)


def _has_prior_sandbox_error(messages: Optional[List[Dict[str, Any]]]) -> bool:
    if not isinstance(messages, list):
        return False
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "tool":
            content = str(m.get("content") or "")
            if '"status": "error"' in content or "Error" in content:
                return True
    return False


def score_multiturn_sandbox(
    completion: str,
    solution: Any,
    tools: Any = None,
    messages: Optional[List[Dict[str, Any]]] = None,
    self_correct_discount: float = 0.75,
) -> float:
    """
    Score single-turn or 2nd-turn self-corrected completion:
      - Direct 1st-turn completion: full `score_tool_soft_gated_v2` in [-0.8, 1.0].
      - 2nd-turn self-correction after a sandbox error: positive reward scaled by
        `self_correct_discount` (0.75) so 1-shot accuracy > 2-turn recovery > failure.
    """
    sb = validate_completion_in_sandbox(completion, tools)
    if not sb.valid and sb.error_type == "FormatParseError":
        return 0.0

    raw_score = score_tool_soft_gated_v2(completion, solution, tools=tools)
    if raw_score > 0.0 and _has_prior_sandbox_error(messages):
        return _sanitize_float(raw_score * self_correct_discount)
    return _sanitize_float(raw_score)


class ToolMultiturnSandboxORM(ORM):
    """ms-swift GRPO external reward plugin for multi-turn sandbox self-correction."""

    def __call__(
        self,
        completions: List[str],
        solution: List[Any],
        tools: Optional[List[Any]] = None,
        messages: Optional[List[List[Dict[str, Any]]]] = None,
        **kwargs: Any,
    ) -> List[float]:
        n = len(completions)
        tools_list = tools if tools is not None else [None] * n
        msgs_list = messages if messages is not None else [None] * n
        return [
            score_multiturn_sandbox(comp, sol, tools=t, messages=m)
            for comp, sol, t, m in zip(completions, solution, tools_list, msgs_list)
        ]


orms["tool_multiturn_sandbox_reward"] = ToolMultiturnSandboxORM


def run_two_turn_sandbox_inference(
    user_query: str,
    tools: List[Dict[str, Any]],
    generate_fn: Optional[Callable[[List[Dict[str, Any]], List[Dict[str, Any]]], str]] = None,
    api_url: str = "http://127.0.0.1:8000/v1",
    model: str = "qwen3-4b-grpo-v5",
    max_tokens: int = 1024,
) -> Dict[str, Any]:
    """
    Execute zero-regression 2-turn sandbox-guarded inference:
      - Turn 1: Run model normally. If sandbox validation passes, return immediately
        with `self_corrected=False` (zero extra latency on valid responses).
      - Turn 2: Triggered ONLY when Turn 1 fails deterministic schema/format validation;
        appends `role: "tool"` diagnostic JSON and lets the model self-correct once.
    """
    if generate_fn is None:

        def _default_vllm_call(msgs: List[Dict[str, Any]], tool_defs: List[Dict[str, Any]]) -> str:
            url = api_url.rstrip("/") + "/chat/completions"
            payload = {
                "model": model,
                "messages": msgs,
                "tools": tool_defs,
                "temperature": 0.0,
                "max_tokens": max_tokens,
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            msg = body["choices"][0]["message"]
            parts: List[str] = []
            if msg.get("reasoning_content"):
                parts.append(f"<think>\n{msg['reasoning_content'].strip()}\n</think>")
            if msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    fn = tc.get("function", {})
                    args = fn.get("arguments", "{}")
                    args_obj = json.loads(args) if isinstance(args, str) else args
                    parts.append(
                        f"<tool_call>{json.dumps({'name': fn.get('name', ''), 'arguments': args_obj}, ensure_ascii=False)}</tool_call>"
                    )
            elif msg.get("content"):
                parts.append(str(msg["content"]).strip())
            return "\n".join(parts)

        generate_fn = _default_vllm_call

    messages: List[Dict[str, Any]] = [{"role": "user", "content": user_query}]
    turn1_output = generate_fn(messages, tools)
    sb1 = validate_completion_in_sandbox(turn1_output, tools)
    if sb1.valid:
        return {
            "final_completion": turn1_output,
            "turns_used": 1,
            "self_corrected": False,
            "turn1_error_type": "",
            "final_valid": True,
            "messages": messages + [{"role": "assistant", "content": turn1_output}],
        }

    # Turn 1 hit deterministic schema/format error -> feed sandbox error via `role: tool`
    messages.append({"role": "assistant", "content": turn1_output})
    messages.append({"role": "tool", "content": sb1.tool_feedback_json})
    turn2_output = generate_fn(messages, tools)
    sb2 = validate_completion_in_sandbox(turn2_output, tools)
    messages.append({"role": "assistant", "content": turn2_output})

    return {
        "final_completion": turn2_output,
        "turns_used": 2,
        "self_corrected": True,
        "turn1_error_type": sb1.error_type,
        "final_valid": sb2.valid,
        "messages": messages,
    }
