#!/usr/bin/env python3
"""
Environment: CPU-only (Zero external API cost — deterministic synthesis + Hermes parser)
Path:        scripts/data/build_multiturn_dataset.py
Description: Build anti-leakage Multi-Turn Tool-Use & Schema Self-Correction datasets:
             1) `sft_v3_multiturn_optimal.jsonl` (for standard `--loss_scale default`):
                Every assistant turn is 100% optimal policy:
                - `hermes_multiturn_chain`: 2-4 turn `<tool_response>` (`role: tool`)
                  execution & follow-up trajectories from `hermes-function-calling-v1`
                  augmented with 3-5 distractor tools (when `--hermes-dir` exists);
                - `multiturn_clarify_then_call`: 2-turn missing-required-param
                  clarification -> user supplies value -> exact tool call (directly
                  targets BFCL-v3 `multi_turn_miss_param`), plus replay anchor from
                  `sft_v2_mixed_hermes_clean.jsonl` to prevent single-turn forgetting.
             2) `sft_v3_sandbox_self_correct.jsonl` (strictly for `--loss_scale last_round`):
                `[user, assistant(err_turn1), tool(SchemaValidationSandbox JSON), assistant(fixed_turn2)]`
                Physically separated so standard SFT never computes positive loss on
                Turn-1 simulated errors!
             3) `grpo_v6_sandbox_self_correct.jsonl` (for Multi-Turn Sandbox GRPO):
                Prompt ends at `role: "tool"` with real `SchemaValidationSandbox` error
                feedback + `solution` ground truth for `tool_multiturn_sandbox_reward`.

Usage:
    python scripts/data/build_multiturn_dataset.py \
        --sft-clean data/processed/sft_v2_mixed_hermes_clean.jsonl \
        --hermes-dir data/raw/hermes_fc_v1 \
        --fingerprints data/eval_locked/bfcl_v3_fingerprints.json \
        --output-dir data/processed
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "plugins", ROOT / "scripts" / "data"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_sft_v2_pipeline import (  # noqa: E402
    AntiLeakageFilter,
    _augment_with_distractors,
    _load_json_or_jsonl,
    _parse_calls_from_gpt,
    _parse_tools_from_system,
)
from grpo_tool_reward import parse_completion  # noqa: E402
from schema_sandbox import validate_completion_in_sandbox  # noqa: E402

TOOL_RESP_TAG_RE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.DOTALL)

CLARIFY_PARAM_SPECS: List[Dict[str, Any]] = [
    {
        "name": "account_id",
        "schema": {"type": "string", "description": "Caller's unique account ID (required for authorization)."},
        "avoid_re": re.compile(r"\b(account|acct|uid|user_id)\b", re.IGNORECASE),
        "sample_values": ["ACCT-84920", "USR-30914", "ACC-77219"],
        "user_templates": [
            "My account_id is '{val}'. Please go ahead with the request.",
            "Sure, use account_id '{val}'.",
        ],
    },
    {
        "name": "recipient_email",
        "schema": {"type": "string", "description": "Verified destination email address required for delivery."},
        "avoid_re": re.compile(r"(@|\bemail\b|\be-mail\b)", re.IGNORECASE),
        "sample_values": ["alex.chen@company.org", "ops_team@enterprise.io", "lin.wei@studio.net"],
        "user_templates": [
            "Please send it to recipient_email '{val}'.",
            "The recipient_email is {val}.",
        ],
    },
    {
        "name": "timezone",
        "schema": {"type": "string", "description": "IANA timezone identifier (e.g., Asia/Tokyo, America/New_York)."},
        "avoid_re": re.compile(r"\b(utc|gmt|est|pst|timezone|time zone)\b", re.IGNORECASE),
        "sample_values": ["America/New_York", "Asia/Shanghai", "Europe/London"],
        "user_templates": [
            "Use timezone '{val}'.",
            "The timezone should be {val}.",
        ],
    },
    {
        "name": "workspace_key",
        "schema": {"type": "string", "description": "Project workspace identifier required to scope this query."},
        "avoid_re": re.compile(r"\b(workspace|project_id|tenant)\b", re.IGNORECASE),
        "sample_values": ["ws_prod_09", "ws_analytics_42", "ws_core_17"],
        "user_templates": [
            "The workspace_key is '{val}'.",
            "Here is the workspace_key: {val}.",
        ],
    },
]


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _extract_hermes_multiturn_chains(
    hermes_dir: Path,
    leak_filter: AntiLeakageFilter,
    max_samples: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Parse genuine multi-turn `[user, assistant, tool, assistant, ...]` from Hermes/Glaive."""
    if not hermes_dir.exists():
        return []

    files = sorted(
        set(
            p
            for name in ("func-calling.json", "glaive-function-calling-5k.json")
            for p in hermes_dir.rglob(name)
        )
    )
    if not files:
        return []

    raw_rows: List[Dict[str, Any]] = []
    tool_pool: Dict[str, Dict[str, Any]] = {}
    for fp in files:
        for r in _load_json_or_jsonl(fp):
            convs = r.get("conversations")
            if not isinstance(convs, list) or len(convs) < 4:
                continue
            sys_t = next((c for c in convs if c.get("from") == "system"), None)
            if not sys_t:
                continue
            tools = _parse_tools_from_system(str(sys_t.get("value") or ""))
            for t in tools:
                tool_pool.setdefault(t["function"]["name"], t)
            if tools:
                raw_rows.append((convs, tools))

    rng.shuffle(raw_rows)
    distractors = list(tool_pool.values())
    results: List[Dict[str, Any]] = []

    for convs, base_tools in raw_rows:
        if len(results) >= max_samples:
            break
        messages: List[Dict[str, str]] = []
        has_tool_turn = False
        valid_chain = True
        allowed_names = {t["function"]["name"] for t in base_tools}

        for turn in convs:
            role_raw = turn.get("from", "")
            val = str(turn.get("value") or "").strip()
            if role_raw == "system" or not val:
                continue
            if role_raw in ("human", "user"):
                if not messages and leak_filter.is_leaked(val):
                    valid_chain = False
                    break
                messages.append({"role": "user", "content": val})
            elif role_raw in ("tool", "observation", "function_response"):
                m = TOOL_RESP_TAG_RE.search(val)
                obs = m.group(1).strip() if m else val
                messages.append({"role": "tool", "content": obs})
                has_tool_turn = True
            elif role_raw in ("gpt", "assistant"):
                if "<tool_call>" in val:
                    calls, ok = _parse_calls_from_gpt(val)
                    if not ok or not calls or not all(c["name"] in allowed_names for c in calls):
                        valid_chain = False
                        break
                    tc_blocks = "\n".join(
                        f"<tool_call>{json.dumps(c, ensure_ascii=False)}</tool_call>" for c in calls
                    )
                    think_text = (
                        f"<think>\nSelect {', '.join(c['name'] for c in calls)} and pass verified parameters.\n</think>\n"
                        if "<think>" not in val
                        else ""
                    )
                    messages.append({"role": "assistant", "content": f"{think_text}{tc_blocks}"})
                else:
                    if "<think>" not in val:
                        val = f"<think>\nSynthesize the tool execution results to answer the user accurately.\n</think>\n{val}"
                    messages.append({"role": "assistant", "content": val})

        if (
            valid_chain
            and has_tool_turn
            and len(messages) >= 4
            and messages[0]["role"] == "user"
            and messages[-1]["role"] == "assistant"
        ):
            aug_tools = _augment_with_distractors(base_tools, distractors, rng, 3, 5)
            results.append({
                "tools": json.dumps(aug_tools, ensure_ascii=False),
                "messages": messages,
                "category": "hermes_multiturn_chain",
            })

    return results


def _build_clarify_then_call_sample(
    clean_row: Dict[str, Any],
    rng: random.Random,
) -> Optional[Dict[str, Any]]:
    """
    Construct a 2-turn optimal trajectory `[user, assistant(clarify), user(supply), assistant(call)]`
    from a verified single-turn positive sample. Both assistant turns are 100% optimal policy.
    """
    tools = json.loads(clean_row["tools"]) if isinstance(clean_row["tools"], str) else clean_row["tools"]
    msgs = clean_row["messages"]
    user_q = msgs[0]["content"]
    asst_raw = msgs[-1]["content"]
    calls, ok, _, _ = parse_completion(asst_raw)
    if not ok or len(calls) != 1:
        return None

    target_call = calls[0]
    target_name = target_call["name"]

    # Match tool definition in schema list
    target_tool_idx = -1
    for idx, t in enumerate(tools):
        fn = t.get("function", t)
        if fn.get("name", "").replace(".", "_") == target_name:
            target_tool_idx = idx
            break
    if target_tool_idx < 0:
        return None

    eligible_specs = [s for s in CLARIFY_PARAM_SPECS if not s["avoid_re"].search(user_q)]
    if not eligible_specs:
        return None
    spec = rng.choice(eligible_specs)
    pname = spec["name"]

    mod_tools = copy.deepcopy(tools)
    fn_obj = mod_tools[target_tool_idx].get("function", mod_tools[target_tool_idx])
    params_obj = fn_obj.setdefault("parameters", {"type": "object", "properties": {}, "required": []})
    props = params_obj.setdefault("properties", {})
    if pname in props:
        return None
    props[pname] = copy.deepcopy(spec["schema"])
    req_list = params_obj.setdefault("required", [])
    if pname not in req_list:
        req_list.append(pname)

    supplied_val = rng.choice(spec["sample_values"])
    followup_user = rng.choice(spec["user_templates"]).format(val=supplied_val)
    raw_fn_name = fn_obj["name"]

    turn1_asst = (
        f"<think>\nThe user request maps to `{raw_fn_name}`, which requires `{pname}`. "
        f"However, `{pname}` is not provided in the user's message. I must not fabricate a placeholder; "
        f"I should ask the user for `{pname}` first.\n</think>\n"
        f"To run `{raw_fn_name}`, could you please provide your `{pname}`?"
    )

    updated_args = copy.deepcopy(target_call["arguments"])
    updated_args[pname] = supplied_val
    turn2_call_json = json.dumps({"name": raw_fn_name, "arguments": updated_args}, ensure_ascii=False)
    turn2_asst = (
        f"<think>\nThe user has now provided `{pname}` = `{supplied_val}`, and all required parameters "
        f"for `{raw_fn_name}` are complete and type-checked.\n</think>\n"
        f"<tool_call>{turn2_call_json}</tool_call>"
    )

    return {
        "tools": json.dumps(mod_tools, ensure_ascii=False),
        "messages": [
            {"role": "user", "content": user_q},
            {"role": "assistant", "content": turn1_asst},
            {"role": "user", "content": followup_user},
            {"role": "assistant", "content": turn2_asst},
        ],
        "category": "multiturn_clarify_then_call",
    }


def _corrupt_call_for_sandbox(
    raw_fn_name: str,
    clean_args: Dict[str, Any],
    all_tools: List[Dict[str, Any]],
    rng: random.Random,
) -> Optional[Tuple[str, str]]:
    """
    Create a realistic Turn-1 E1/E3 mistake (`corrupted_completion, perturbation_kind`)
    guaranteed to be caught by `validate_completion_in_sandbox`.
    """
    # Option 1: Type confusion (wrap int/float/bool in string quotes, e.g. 5 -> "5")
    typed_keys = [k for k, v in clean_args.items() if isinstance(v, (int, float, bool))]
    if typed_keys and rng.random() < 0.45:
        k = rng.choice(typed_keys)
        bad_args = copy.deepcopy(clean_args)
        bad_args[k] = str(bad_args[k])
        comp = (
            f"<think>\nCall `{raw_fn_name}` for the user request.\n</think>\n"
            f"<tool_call>{json.dumps({'name': raw_fn_name, 'arguments': bad_args}, ensure_ascii=False)}</tool_call>"
        )
        return comp, f"type_confusion_on_{k}"

    # Option 2: Cross-tool hallucinated key borrowed from a sibling distractor tool
    sibling_keys: List[str] = []
    target_props: set = set()
    for t in all_tools:
        fn = t.get("function", t)
        p_keys = set((fn.get("parameters", {}).get("properties") or {}).keys())
        if fn.get("name") == raw_fn_name:
            target_props = p_keys
        else:
            sibling_keys.extend(p_keys)
    cross_cands = [k for k in sibling_keys if k not in target_props and k not in clean_args]
    if cross_cands and rng.random() < 0.65:
        bad_k = rng.choice(cross_cands)
        bad_args = copy.deepcopy(clean_args)
        bad_args[bad_k] = "default"
        comp = (
            f"<think>\nInvoke `{raw_fn_name}` with extracted parameters.\n</think>\n"
            f"<tool_call>{json.dumps({'name': raw_fn_name, 'arguments': bad_args}, ensure_ascii=False)}</tool_call>"
        )
        return comp, f"cross_tool_key_{bad_k}"

    # Option 3: Missing required key (when clean_args is non-empty)
    if clean_args and rng.random() < 0.70:
        drop_k = rng.choice(list(clean_args.keys()))
        bad_args = {k: v for k, v in clean_args.items() if k != drop_k}
        comp = (
            f"<think>\nCall `{raw_fn_name}`.\n</think>\n"
            f"<tool_call>{json.dumps({'name': raw_fn_name, 'arguments': bad_args}, ensure_ascii=False)}</tool_call>"
        )
        return comp, f"missing_req_{drop_k}"

    # Option 4: Malformed trailing-comma JSON syntax (E1)
    raw_json = json.dumps({"name": raw_fn_name, "arguments": clean_args}, ensure_ascii=False)
    broken_json = raw_json[:-1] + ",}"
    comp = f"<think>\nCall `{raw_fn_name}`.\n</think>\n<tool_call>{broken_json}</tool_call>"
    return comp, "malformed_json"


def _build_sandbox_self_correct_pair(
    clean_row: Dict[str, Any],
    rng: random.Random,
) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """
    Build:
      - `sft_last_round_row`: `[user, assistant(err), tool(sandbox_json), assistant(recovery)]`
      - `grpo_prompt_row`:    `messages=[user, assistant(err), tool(sandbox_json)]` + `solution`
    """
    tools_str = clean_row["tools"] if isinstance(clean_row["tools"], str) else json.dumps(clean_row["tools"], ensure_ascii=False)
    tools_list = json.loads(tools_str)
    user_q = clean_row["messages"][0]["content"]
    clean_asst = clean_row["messages"][-1]["content"]

    calls, ok, _, _ = parse_completion(clean_asst)
    if not ok or len(calls) != 1:
        return None

    # Resolve original schema function name (preserving dots if any)
    norm_target = calls[0]["name"]
    raw_fn_name = norm_target
    for t in tools_list:
        fn = t.get("function", t)
        if fn.get("name", "").replace(".", "_") == norm_target:
            raw_fn_name = fn["name"]
            break

    corrupted = _corrupt_call_for_sandbox(raw_fn_name, calls[0]["arguments"], tools_list, rng)
    if not corrupted:
        return None
    bad_comp, kind = corrupted

    sb = validate_completion_in_sandbox(bad_comp, tools_str)
    if sb.valid:
        # Only keep perturbations that deterministically trigger a sandbox validation error
        return None

    # Verify the clean recovery passes sandbox 100%
    fixed_call_str = json.dumps({"name": raw_fn_name, "arguments": calls[0]["arguments"]}, ensure_ascii=False)
    err_obj = json.loads(sb.tool_feedback_json)
    recovery_asst = (
        f"<think>\nThe sandbox reported `{err_obj['error_type']}`: {err_obj['message']} "
        f"Let me fix the call strictly according to `{raw_fn_name}` schema and user parameters.\n</think>\n"
        f"<tool_call>{fixed_call_str}</tool_call>"
    )
    if not validate_completion_in_sandbox(recovery_asst, tools_str).valid:
        return None

    context_msgs = [
        {"role": "user", "content": user_q},
        {"role": "assistant", "content": bad_comp},
        {"role": "tool", "content": sb.tool_feedback_json},
    ]

    sft_row = {
        "tools": tools_str,
        "messages": context_msgs + [{"role": "assistant", "content": recovery_asst}],
        "category": f"sandbox_self_correct:{sb.error_type}",
    }
    grpo_row = {
        "messages": context_msgs,
        "tools": tools_str,
        "solution": json.dumps([{"name": raw_fn_name, "arguments": calls[0]["arguments"]}], ensure_ascii=False),
        "bucket": f"sandbox_recovery:{sb.error_type}:{kind}",
    }
    return sft_row, grpo_row


def build_all_multiturn_datasets(
    sft_clean_path: Path,
    hermes_dir: Path,
    fp_path: Path,
    output_dir: Path,
    n_hermes_chains: int = 500,
    n_clarify: int = 500,
    n_replay_single: int = 800,
    n_self_correct: int = 450,
    seed: int = 20261208,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    leak_filter = AntiLeakageFilter(fp_path, threshold=0.5)
    clean_rows = _read_jsonl(sft_clean_path)
    rng.shuffle(clean_rows)

    # Filter clean_rows against BFCL fingerprints as an extra safety belt
    safe_clean = [
        r for r in clean_rows
        if r.get("messages") and not leak_filter.is_leaked(r["messages"][0].get("content", ""))
    ]

    # 1) Native Hermes `<tool_response>` multi-turn chains (when raw dir exists)
    hermes_chains = _extract_hermes_multiturn_chains(hermes_dir, leak_filter, n_hermes_chains, rng)

    # 2) 2-turn `clarify_then_call` trajectories (100% optimal on both turns)
    clarify_rows: List[Dict[str, Any]] = []
    for r in safe_clean:
        if len(clarify_rows) >= n_clarify:
            break
        item = _build_clarify_then_call_sample(r, rng)
        if item:
            clarify_rows.append(item)

    # 3) Single-turn replay anchor (prevents catastrophic forgetting of 1-turn BFCL accuracy)
    replay_rows: List[Dict[str, Any]] = []
    for r in safe_clean[:n_replay_single]:
        replay_rows.append({
            "tools": r["tools"] if isinstance(r["tools"], str) else json.dumps(r["tools"], ensure_ascii=False),
            "messages": r["messages"],
            "category": "single_turn_replay_anchor",
        })

    optimal_multiturn = hermes_chains + clarify_rows + replay_rows
    rng.shuffle(optimal_multiturn)

    # 4) Sandbox Self-Correction trajectories (separated for `--loss_scale last_round` SFT & Multi-Turn GRPO)
    sft_sc_rows: List[Dict[str, Any]] = []
    grpo_sc_rows: List[Dict[str, Any]] = []
    for r in safe_clean[n_clarify:]:
        if len(sft_sc_rows) >= n_self_correct:
            break
        pair = _build_sandbox_self_correct_pair(r, rng)
        if pair:
            sft_sc_rows.append(pair[0])
            grpo_sc_rows.append(pair[1])

    out_optimal = output_dir / "sft_v3_multiturn_optimal.jsonl"
    out_sc_sft = output_dir / "sft_v3_sandbox_self_correct.jsonl"
    out_sc_grpo = output_dir / "grpo_v6_sandbox_self_correct.jsonl"

    _write_jsonl(out_optimal, optimal_multiturn)
    _write_jsonl(out_sc_sft, sft_sc_rows)
    _write_jsonl(out_sc_grpo, grpo_sc_rows)

    err_dist = Counter(r["category"] for r in sft_sc_rows)
    return {
        "sft_v3_multiturn_optimal": {
            "path": str(out_optimal),
            "total": len(optimal_multiturn),
            "hermes_multiturn_chain": len(hermes_chains),
            "multiturn_clarify_then_call": len(clarify_rows),
            "single_turn_replay_anchor": len(replay_rows),
        },
        "sft_v3_sandbox_self_correct_last_round": {
            "path": str(out_sc_sft),
            "total": len(sft_sc_rows),
            "error_types": dict(err_dist),
        },
        "grpo_v6_sandbox_self_correct": {
            "path": str(out_sc_grpo),
            "total": len(grpo_sc_rows),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Multi-Turn & Schema-Sandbox Self-Correction datasets.")
    parser.add_argument("--sft-clean", type=Path, default=Path("data/processed/sft_v2_mixed_hermes_clean.jsonl"))
    parser.add_argument("--hermes-dir", type=Path, default=Path("data/raw/hermes_fc_v1"))
    parser.add_argument("--fingerprints", type=Path, default=Path("data/eval_locked/bfcl_v3_fingerprints.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--n-hermes-chains", type=int, default=500)
    parser.add_argument("--n-clarify", type=int, default=500)
    parser.add_argument("--n-replay-single", type=int, default=800)
    parser.add_argument("--n-self-correct", type=int, default=450)
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()

    summary = build_all_multiturn_datasets(
        sft_clean_path=args.sft_clean,
        hermes_dir=args.hermes_dir,
        fp_path=args.fingerprints,
        output_dir=args.output_dir,
        n_hermes_chains=args.n_hermes_chains,
        n_clarify=args.n_clarify,
        n_replay_single=args.n_replay_single,
        n_self_correct=args.n_self_correct,
        seed=args.seed,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
