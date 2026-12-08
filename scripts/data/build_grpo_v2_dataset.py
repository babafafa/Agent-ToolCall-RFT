#!/usr/bin/env python3
"""
Environment: CPU-only / AutoDL local (runs in <5s, zero API cost)
Path:        scripts/data/build_grpo_v2_dataset.py
Description: Build anti-leakage GRPO v2 dataset (1,000 prompts) with 35% Hard
             Irrelevance (20% missing-required-param + 15% near-miss sibling
             distractors) and 65% complex positive calls (multi-distractor,
             parallel, and strict-typed/optional-param discipline).

Usage:
  python scripts/data/build_grpo_v2_dataset.py \
    --xlam data/raw/xlam_function_calling_60k.json \
    --fingerprints data/eval_locked/bfcl_v3_fingerprints.json \
    --output data/processed/grpo_train_hermes_v2_1k.jsonl
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# Realistic required parameters injected into matched tools to construct
# grammatically natural "missing required parameter" hard negatives (mirrors
# BFCL-v3 live_irrelevance failure mode without corrupting the user query).
HARD_MISSING_PARAMS: List[Dict[str, Any]] = [
    {
        "name": "auth_token",
        "schema": {
            "type": "string",
            "description": "User authentication bearer token required to authorize this API call.",
        },
        "avoid_regex": re.compile(r"\b(token|bearer|api[_\s]?key|auth)\b", re.IGNORECASE),
    },
    {
        "name": "account_id",
        "schema": {
            "type": "string",
            "description": "Unique account identifier of the user making the request (required).",
        },
        "avoid_regex": re.compile(r"\b(account[_\s]?id|user[_\s]?id|uid|acct)\b", re.IGNORECASE),
    },
    {
        "name": "recipient_email",
        "schema": {
            "type": "string",
            "description": "Verified email address where the result or confirmation must be delivered.",
        },
        "avoid_regex": re.compile(r"(@|\bemail\b|\be-mail\b)", re.IGNORECASE),
    },
    {
        "name": "confirmation_code",
        "schema": {
            "type": "string",
            "description": "Six-digit one-time verification code required to execute this request.",
        },
        "avoid_regex": re.compile(r"\b(code|otp|verification|pin)\b", re.IGNORECASE),
    },
    {
        "name": "start_date",
        "schema": {
            "type": "string",
            "description": "Start date for the query window in strict YYYY-MM-DD format.",
        },
        "avoid_regex": re.compile(r"\b(20\d{2}|19\d{2}|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|today|tomorrow|yesterday|date)\b", re.IGNORECASE),
    },
    {
        "name": "timezone",
        "schema": {
            "type": "string",
            "description": "IANA timezone identifier (e.g., America/New_York) required for timestamp resolution.",
        },
        "avoid_regex": re.compile(r"\b(utc|gmt|est|pst|cst|jst|timezone|time zone)\b", re.IGNORECASE),
    },
    {
        "name": "country_code",
        "schema": {
            "type": "string",
            "description": "Two-letter ISO 3166-1 alpha-2 country code required for regional routing.",
        },
        "avoid_regex": re.compile(r"\b(country|region|usa|uk|china|japan|canada|germany|france|india)\b", re.IGNORECASE),
    },
    {
        "name": "currency",
        "schema": {
            "type": "string",
            "description": "Three-letter ISO 4217 currency code (e.g., USD, EUR) required for pricing.",
        },
        "avoid_regex": re.compile(r"(\$|€|£|¥|\busd\b|\beur\b|\bgbp\b|\bcny\b|\bjpy\b|\bcurrency\b)", re.IGNORECASE),
    },
]

TYPE_MAP = {
    "str": "string",
    "string": "string",
    "int": "integer",
    "integer": "integer",
    "float": "number",
    "double": "number",
    "number": "number",
    "bool": "boolean",
    "boolean": "boolean",
    "list": "array",
    "array": "array",
    "dict": "object",
    "object": "object",
}


def _safe_json_loads(val: Any, default: Any) -> Any:
    if isinstance(val, (list, dict)):
        return val
    if isinstance(val, str) and val.strip():
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return default
    return default


def _char_ngrams(text: str, n: int = 5) -> Set[str]:
    norm = re.sub(r"\s+", " ", str(text).lower()).strip()
    if len(norm) < n:
        return {norm} if norm else set()
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


class BFCLAntiLeakageFilter:
    """Fast inverted-index 5-gram Jaccard filter against BFCL-v3 fingerprints."""

    def __init__(self, fp_path: Optional[Path], threshold: float = 0.5) -> None:
        self.threshold = threshold
        self.fp_sets: List[Set[str]] = []
        self.inv_index: Dict[str, List[int]] = defaultdict(list)

        if not fp_path or not fp_path.exists():
            return

        raw = json.loads(fp_path.read_text(encoding="utf-8"))
        texts: List[str] = []
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, str):
                    texts.append(item)
                elif isinstance(item, dict):
                    t = item.get("prompt") or item.get("text") or item.get("query") or ""
                    if t:
                        texts.append(str(t))
        elif isinstance(raw, dict):
            for v in raw.values():
                if isinstance(v, list):
                    for item in v:
                        if isinstance(item, str):
                            texts.append(item)
                        elif isinstance(item, dict):
                            t = item.get("prompt") or item.get("text") or item.get("query") or ""
                            if t:
                                texts.append(str(t))

        for txt in texts:
            ng = _char_ngrams(txt, 5)
            if not ng:
                continue
            idx = len(self.fp_sets)
            self.fp_sets.append(ng)
            # Index every 4th gram to keep memory low while guaranteeing recall
            for g in sorted(ng)[::4]:
                self.inv_index[g].append(idx)

    def is_leaked(self, query: str) -> bool:
        if not self.fp_sets:
            return False
        q_ng = _char_ngrams(query, 5)
        if not q_ng:
            return False
        cand_hits: Counter = Counter()
        for g in q_ng:
            if g in self.inv_index:
                for idx in self.inv_index[g]:
                    cand_hits[idx] += 1
        for idx, _ in cand_hits.most_common(20):
            ref_ng = self.fp_sets[idx]
            inter = len(q_ng & ref_ng)
            if inter == 0:
                continue
            jaccard = inter / len(q_ng | ref_ng)
            if jaccard >= self.threshold:
                return True
        return False


def _normalize_param_type(raw_type: Any) -> str:
    t = str(raw_type or "string").strip().lower()
    if "," in t:
        t = t.split(",", 1)[0].strip()
    if t.startswith("list") or t.startswith("array"):
        return "array"
    return TYPE_MAP.get(t, "string")


def convert_xlam_tool_to_openai(
    tool: Dict[str, Any],
    used_arg_keys: Optional[Set[str]] = None,
) -> Optional[Dict[str, Any]]:
    if not isinstance(tool, dict):
        return None
    if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
        return copy.deepcopy(tool)

    name = tool.get("name")
    if not name or not isinstance(name, str):
        return None
    desc = str(tool.get("description") or "").strip()
    raw_params = tool.get("parameters") or {}
    if isinstance(raw_params, dict) and raw_params.get("type") == "object" and "properties" in raw_params:
        params_obj = copy.deepcopy(raw_params)
        params_obj.setdefault("required", [])
    else:
        props: Dict[str, Any] = {}
        req: List[str] = []
        if isinstance(raw_params, dict):
            for pname, pinfo in raw_params.items():
                if not isinstance(pinfo, dict):
                    props[pname] = {"type": "string", "description": str(pinfo)}
                    continue
                ptype = _normalize_param_type(pinfo.get("type", "string"))
                prop_entry: Dict[str, Any] = {
                    "type": ptype,
                    "description": str(pinfo.get("description") or "").strip(),
                }
                if ptype == "array":
                    prop_entry["items"] = {"type": "string"}
                if "default" in pinfo and pinfo["default"] not in (None, ""):
                    prop_entry["default"] = pinfo["default"]
                props[pname] = prop_entry

                has_default = "default" in pinfo and pinfo["default"] not in (None, "")
                is_optional_desc = "optional" in str(pinfo.get("type", "")).lower()
                if (not has_default and not is_optional_desc) or (used_arg_keys and pname in used_arg_keys):
                    req.append(pname)
        params_obj = {
            "type": "object",
            "properties": props,
            "required": sorted(set(req)),
        }

    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": params_obj,
        },
    }


def _has_non_string_arg(answers: List[Dict[str, Any]]) -> bool:
    for ans in answers:
        args = ans.get("arguments") or {}
        if isinstance(args, dict):
            for v in args.values():
                if isinstance(v, (int, float, bool, list, dict)):
                    return True
    return False


def _has_unset_optional_param(
    answers: List[Dict[str, Any]],
    openai_tools: List[Dict[str, Any]],
) -> bool:
    tool_map = {t["function"]["name"]: t["function"]["parameters"] for t in openai_tools}
    for ans in answers:
        params = tool_map.get(ans.get("name", ""), {})
        props = params.get("properties", {})
        args = ans.get("arguments") or {}
        if isinstance(props, dict) and isinstance(args, dict) and len(props) > len(args):
            return True
    return False


def _make_record(
    query: str,
    openai_tools: List[Dict[str, Any]],
    solution_calls: List[Dict[str, Any]],
    bucket: str,
) -> Dict[str, Any]:
    return {
        "messages": [{"role": "user", "content": query}],
        "tools": json.dumps(openai_tools, ensure_ascii=False),
        "solution": json.dumps(solution_calls, ensure_ascii=False),
        "bucket": bucket,
    }


def build_grpo_v2_dataset(
    xlam_path: Path,
    fp_path: Optional[Path],
    output_path: Path,
    seed: int = 20261129,
    n_hard_missing_req: int = 200,
    n_hard_near_miss: int = 150,
    n_pos_multi: int = 300,
    n_pos_parallel: int = 150,
    n_pos_typed: int = 200,
) -> Dict[str, int]:
    rng = random.Random(seed)
    raw_data = json.loads(xlam_path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, list):
        raise ValueError(f"Expected JSON list in {xlam_path}")

    leak_filter = BFCLAntiLeakageFilter(fp_path, threshold=0.5)
    rng.shuffle(raw_data)

    buckets: Dict[str, List[Dict[str, Any]]] = {
        "hard_missing_req": [],
        "hard_near_miss": [],
        "pos_multi_distractor": [],
        "pos_parallel": [],
        "pos_typed_optional": [],
    }
    targets = {
        "hard_missing_req": n_hard_missing_req,
        "hard_near_miss": n_hard_near_miss,
        "pos_multi_distractor": n_pos_multi,
        "pos_parallel": n_pos_parallel,
        "pos_typed_optional": n_pos_typed,
    }

    seen_queries: Set[str] = set()
    leaked_skipped = 0

    for row in raw_data:
        if all(len(buckets[k]) >= targets[k] for k in targets):
            break

        query = str(row.get("query") or "").strip()
        if len(query) < 15 or len(query) > 1200:
            continue
        q_key = query.lower()
        if q_key in seen_queries:
            continue

        raw_tools = _safe_json_loads(row.get("tools"), [])
        raw_answers = _safe_json_loads(row.get("answers"), [])
        if not isinstance(raw_tools, list) or not raw_tools:
            continue
        if not isinstance(raw_answers, list) or not raw_answers:
            continue

        clean_answers: List[Dict[str, Any]] = []
        used_keys_by_tool: Dict[str, Set[str]] = defaultdict(set)
        valid_ans = True
        for a in raw_answers:
            if not isinstance(a, dict) or not isinstance(a.get("name"), str):
                valid_ans = False
                break
            args = _safe_json_loads(a.get("arguments", {}), {})
            if not isinstance(args, dict):
                valid_ans = False
                break
            clean_answers.append({"name": a["name"], "arguments": args})
            used_keys_by_tool[a["name"]].update(args.keys())
        if not valid_ans:
            continue

        openai_tools: List[Dict[str, Any]] = []
        for t in raw_tools:
            conv = convert_xlam_tool_to_openai(t, used_keys_by_tool.get(t.get("name", "")))
            if conv:
                openai_tools.append(conv)
        if not openai_tools:
            continue

        tool_names = {t["function"]["name"] for t in openai_tools}
        ans_names = {a["name"] for a in clean_answers}
        if not ans_names.issubset(tool_names):
            continue

        # Anti-leakage check against BFCL-v3
        if leak_filter.is_leaked(query):
            leaked_skipped += 1
            continue

        # 1) Hard Irrelevance A: Inject 1 realistic missing required param into target tool
        if len(buckets["hard_missing_req"]) < targets["hard_missing_req"] and len(clean_answers) == 1:
            target_name = clean_answers[0]["name"]
            candidates = [
                p for p in HARD_MISSING_PARAMS if not p["avoid_regex"].search(query)
            ]
            if candidates:
                chosen = rng.choice(candidates)
                mod_tools = copy.deepcopy(openai_tools)
                injected = False
                for t in mod_tools:
                    if t["function"]["name"] == target_name:
                        params = t["function"]["parameters"]
                        if chosen["name"] not in params["properties"]:
                            params["properties"][chosen["name"]] = copy.deepcopy(chosen["schema"])
                            if chosen["name"] not in params["required"]:
                                params["required"].append(chosen["name"])
                            injected = True
                if injected:
                    rng.shuffle(mod_tools)
                    buckets["hard_missing_req"].append(
                        _make_record(query, mod_tools, [], "hard_missing_req")
                    )
                    seen_queries.add(q_key)
                    continue

        # 2) Hard Irrelevance B: Drop GT tool(s), keep sibling near-miss tools from same prompt
        if (
            len(buckets["hard_near_miss"]) < targets["hard_near_miss"]
            and len(openai_tools) >= 2
        ):
            remaining = [t for t in openai_tools if t["function"]["name"] not in ans_names]
            if remaining:
                rng.shuffle(remaining)
                buckets["hard_near_miss"].append(
                    _make_record(query, remaining, [], "hard_near_miss")
                )
                seen_queries.add(q_key)
                continue

        # 3) Positive: Parallel / Parallel-Multiple calls
        if len(buckets["pos_parallel"]) < targets["pos_parallel"] and len(clean_answers) >= 2:
            rng.shuffle(openai_tools)
            buckets["pos_parallel"].append(
                _make_record(query, openai_tools, clean_answers, "pos_parallel")
            )
            seen_queries.add(q_key)
            continue

        # 4) Positive: Multi-distractor tool selection (len(tools) >= 4)
        if (
            len(buckets["pos_multi_distractor"]) < targets["pos_multi_distractor"]
            and len(openai_tools) >= 4
        ):
            rng.shuffle(openai_tools)
            buckets["pos_multi_distractor"].append(
                _make_record(query, openai_tools, clean_answers, "pos_multi_distractor")
            )
            seen_queries.add(q_key)
            continue

        # 5) Positive: Typed args / unset optional params discipline (E4/E3 precision)
        if (
            len(buckets["pos_typed_optional"]) < targets["pos_typed_optional"]
            and (_has_non_string_arg(clean_answers) or _has_unset_optional_param(clean_answers, openai_tools))
        ):
            rng.shuffle(openai_tools)
            buckets["pos_typed_optional"].append(
                _make_record(query, openai_tools, clean_answers, "pos_typed_optional")
            )
            seen_queries.add(q_key)
            continue

    all_records = []
    for k in targets:
        all_records.extend(buckets[k])
    rng.shuffle(all_records)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = {k: len(buckets[k]) for k in targets}
    stats["total"] = len(all_records)
    stats["leaked_skipped"] = leaked_skipped
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build GRPO v2 dataset with 35% hard irrelevance.")
    parser.add_argument("--xlam", type=Path, default=Path("data/raw/xlam_function_calling_60k.json"))
    parser.add_argument("--fingerprints", type=Path, default=Path("data/eval_locked/bfcl_v3_fingerprints.json"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/grpo_train_hermes_v2_1k.jsonl"))
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()

    stats = build_grpo_v2_dataset(
        xlam_path=args.xlam,
        fp_path=args.fingerprints,
        output_path=args.output,
        seed=args.seed,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"Saved {stats['total']} GRPO v2 prompts to {args.output}")


if __name__ == "__main__":
    main()