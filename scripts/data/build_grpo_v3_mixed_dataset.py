#!/usr/bin/env python3
"""
Environment: CPU-only / AutoDL local (downloads from ModelScope Hub, zero API cost)
Path:        scripts/data/build_grpo_v3_mixed_dataset.py
Description: Build cross-domain anti-leakage GRPO v3 dataset (1,000 prompts)
             mixing 50% conversational live-style tool use from
             `AI-ModelScope/hermes-function-calling-v1` (Glaive-5k + Hermes
             single/multi-turn) and 50% structured xLAM-60k hard/parallel calls,
             strictly filtered against BFCL-v3 5-gram fingerprints.

Usage:
  python scripts/data/build_grpo_v3_mixed_dataset.py \
    --xlam data/raw/xlam_function_calling_60k.json \
    --hermes-dir data/raw/hermes_fc_v1 \
    --fingerprints data/eval_locked/bfcl_v3_fingerprints.json \
    --output data/processed/grpo_train_hermes_v3_mixed_1k.jsonl
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

TOOLS_TAG_RE = re.compile(r"<tools>\s*(.*?)\s*</tools>", re.DOTALL)
TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)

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
            "description": "Unique account identifier of the caller (required).",
        },
        "avoid_regex": re.compile(r"\b(account[_\s]?id|user[_\s]?id|uid|acct)\b", re.IGNORECASE),
    },
    {
        "name": "recipient_email",
        "schema": {
            "type": "string",
            "description": "Verified email address where the output or confirmation must be sent.",
        },
        "avoid_regex": re.compile(r"(@|\bemail\b|\be-mail\b)", re.IGNORECASE),
    },
    {
        "name": "confirmation_code",
        "schema": {
            "type": "string",
            "description": "Six-digit one-time verification code required to execute this action.",
        },
        "avoid_regex": re.compile(r"\b(code|otp|verification|pin)\b", re.IGNORECASE),
    },
    {
        "name": "start_date",
        "schema": {
            "type": "string",
            "description": "Start date for the request window in strict YYYY-MM-DD format.",
        },
        "avoid_regex": re.compile(
            r"\b(20\d{2}|19\d{2}|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|today|tomorrow|yesterday|date)\b",
            re.IGNORECASE,
        ),
    },
    {
        "name": "timezone",
        "schema": {
            "type": "string",
            "description": "IANA timezone identifier (e.g., America/New_York) required for resolution.",
        },
        "avoid_regex": re.compile(r"\b(utc|gmt|est|pst|cst|jst|timezone|time zone)\b", re.IGNORECASE),
    },
    {
        "name": "country_code",
        "schema": {
            "type": "string",
            "description": "Two-letter ISO 3166-1 alpha-2 country code required for regional routing.",
        },
        "avoid_regex": re.compile(
            r"\b(country|region|usa|uk|china|japan|canada|germany|france|india)\b", re.IGNORECASE
        ),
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
            try:
                parsed = ast.literal_eval(val)
                if isinstance(parsed, (list, dict)):
                    return parsed
            except Exception:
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
            if (inter / len(q_ng | ref_ng)) >= self.threshold:
                return True
        return False


def _normalize_param_type(raw_type: Any) -> str:
    t = str(raw_type or "string").strip().lower()
    if "," in t:
        t = t.split(",", 1)[0].strip()
    if t.startswith("list") or t.startswith("array"):
        return "array"
    return TYPE_MAP.get(t, "string")


def _normalize_openai_tool(
    tool: Dict[str, Any],
    used_arg_keys: Optional[Set[str]] = None,
) -> Optional[Dict[str, Any]]:
    if not isinstance(tool, dict):
        return None
    if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
        fn = copy.deepcopy(tool["function"])
        if not fn.get("name"):
            return None
        params = fn.get("parameters")
        if not isinstance(params, dict):
            fn["parameters"] = {"type": "object", "properties": {}, "required": []}
        else:
            params.setdefault("type", "object")
            params.setdefault("properties", {})
            params.setdefault("required", [])
        return {"type": "function", "function": fn}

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
        params_obj = {"type": "object", "properties": props, "required": sorted(set(req))}

    return {
        "type": "function",
        "function": {"name": name, "description": desc, "parameters": params_obj},
    }


def _parse_tools_from_system(sys_text: str) -> List[Dict[str, Any]]:
    """Extract OpenAI-format tool definitions from Hermes <tools>...</tools> block."""
    blocks = [b.strip() for b in TOOLS_TAG_RE.findall(sys_text or "") if b.strip()]
    if not blocks:
        return []
    blob = blocks[-1]
    if not blob:
        return []

    raw_objs: List[Any] = []
    parsed = _safe_json_loads(blob, None)
    if isinstance(parsed, list):
        raw_objs = parsed
    elif isinstance(parsed, dict):
        raw_objs = [parsed]
    else:
        # Handle newline-delimited JSON objects or Python dict literals
        for line in blob.splitlines():
            line = line.strip()
            if not line:
                continue
            obj = _safe_json_loads(line, None)
            if isinstance(obj, dict):
                raw_objs.append(obj)
            elif isinstance(obj, list):
                raw_objs.extend(obj)

    tools: List[Dict[str, Any]] = []
    for obj in raw_objs:
        norm = _normalize_openai_tool(obj)
        if norm:
            tools.append(norm)
    return tools


def _parse_calls_from_gpt(gpt_text: str) -> Tuple[List[Dict[str, Any]], bool]:
    """Return (calls, valid_flag). If no <tool_call> tags, returns ([], True)."""
    text = (gpt_text or "").strip()
    if "<tool_call>" not in text and "</tool_call>" not in text:
        return [], True

    matches = TOOL_CALL_TAG_RE.findall(text)
    if not matches:
        return [], False

    calls: List[Dict[str, Any]] = []
    for raw_block in matches:
        obj = _safe_json_loads(raw_block.strip(), None)
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
            return [], False
        args = _safe_json_loads(obj.get("arguments", {}), None)
        if not isinstance(args, dict):
            return [], False
        calls.append({"name": obj["name"], "arguments": args})
    return calls, True


def _ensure_hermes_downloaded(hermes_dir: Path, repo_id: str) -> List[Path]:
    target_files = [
        "glaive-function-calling-5k.json",
        "func-calling-singleturn.json",
        "func-calling.json",
    ]
    existing = [p for name in target_files for p in hermes_dir.rglob(name)]
    if existing:
        return sorted(set(existing))

    hermes_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {repo_id} from ModelScope into {hermes_dir} ...")
    from modelscope.hub.snapshot_download import snapshot_download

    snapshot_download(
        repo_id,
        repo_type="dataset",
        local_dir=str(hermes_dir),
        allow_patterns=target_files,
    )
    found = [p for name in target_files for p in hermes_dir.rglob(name)]
    if not found:
        raise FileNotFoundError(f"Could not find Hermes JSON files in {hermes_dir}")
    return sorted(set(found))


def _load_json_or_jsonl(path: Path) -> List[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text[0] == "[":
        data = json.loads(text)
        return data if isinstance(data, list) else []
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
        except json.JSONDecodeError:
            continue
    return rows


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


def _try_inject_missing_req(
    query: str,
    openai_tools: List[Dict[str, Any]],
    target_name: str,
    rng: random.Random,
) -> Optional[List[Dict[str, Any]]]:
    candidates = [p for p in HARD_MISSING_PARAMS if not p["avoid_regex"].search(query)]
    if not candidates:
        return None
    chosen = rng.choice(candidates)
    mod_tools = copy.deepcopy(openai_tools)
    for t in mod_tools:
        if t["function"]["name"] == target_name:
            params = t["function"]["parameters"]
            if chosen["name"] not in params["properties"]:
                params["properties"][chosen["name"]] = copy.deepcopy(chosen["schema"])
                if chosen["name"] not in params["required"]:
                    params["required"].append(chosen["name"])
                rng.shuffle(mod_tools)
                return mod_tools
    return None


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


def build_grpo_v3_mixed(
    xlam_path: Path,
    hermes_files: List[Path],
    fp_path: Optional[Path],
    output_path: Path,
    seed: int = 20261129,
    targets: Optional[Dict[str, int]] = None,
) -> Dict[str, int]:
    rng = random.Random(seed)
    leak_filter = BFCLAntiLeakageFilter(fp_path, threshold=0.5)

    if targets is None:
        targets = {
            # 50% Live-style conversational (Hermes + Glaive-5k)
            "hermes_live_pos": 250,
            "hermes_live_irrel_nat": 150,
            "hermes_live_hard_missing": 100,
            # 50% Structured xLAM-60k
            "xlam_hard_missing_req": 100,
            "xlam_hard_near_miss": 50,
            "xlam_pos_parallel": 120,
            "xlam_pos_multi_distractor": 130,
            "xlam_pos_typed_optional": 100,
        }

    buckets: Dict[str, List[Dict[str, Any]]] = {k: [] for k in targets}
    seen_queries: Set[str] = set()
    leaked_skipped = 0

    # --- Part 1: Parse Hermes / Glaive conversational samples ---
    hermes_rows: List[Dict[str, Any]] = []
    for hf in hermes_files:
        hermes_rows.extend(_load_json_or_jsonl(hf))
    rng.shuffle(hermes_rows)

    for row in hermes_rows:
        if all(
            len(buckets[k]) >= targets[k]
            for k in ("hermes_live_pos", "hermes_live_irrel_nat", "hermes_live_hard_missing")
        ):
            break

        convs = row.get("conversations")
        if not isinstance(convs, list) or len(convs) < 3:
            continue

        sys_turn = next((c for c in convs if c.get("from") == "system"), None)
        human_idx = next((i for i, c in enumerate(convs) if c.get("from") in ("human", "user")), None)
        if sys_turn is None or human_idx is None or human_idx + 1 >= len(convs):
            continue
        gpt_turn = convs[human_idx + 1]
        if gpt_turn.get("from") not in ("gpt", "assistant"):
            continue

        tools = _parse_tools_from_system(str(sys_turn.get("value") or ""))
        if not tools:
            continue
        query = str(convs[human_idx].get("value") or "").strip()
        if len(query) < 15 or len(query) > 1200:
            continue
        q_key = query.lower()
        if q_key in seen_queries:
            continue

        gpt_val = str(gpt_turn.get("value") or "").strip()
        calls, valid = _parse_calls_from_gpt(gpt_val)
        if not valid:
            continue

        tool_names = {t["function"]["name"] for t in tools}
        if calls and not all(c["name"] in tool_names for c in calls):
            continue

        if leak_filter.is_leaked(query):
            leaked_skipped += 1
            continue

        if not calls:
            # Natural conversational abstention while tools were available
            if len(gpt_val) >= 15 and len(buckets["hermes_live_irrel_nat"]) < targets["hermes_live_irrel_nat"]:
                rng.shuffle(tools)
                buckets["hermes_live_irrel_nat"].append(
                    _make_record(query, tools, [], "hermes_live_irrel_nat")
                )
                seen_queries.add(q_key)
        else:
            # First fill live-style missing-required-param hard negatives
            if (
                len(calls) == 1
                and len(buckets["hermes_live_hard_missing"]) < targets["hermes_live_hard_missing"]
            ):
                mod_tools = _try_inject_missing_req(query, tools, calls[0]["name"], rng)
                if mod_tools:
                    buckets["hermes_live_hard_missing"].append(
                        _make_record(query, mod_tools, [], "hermes_live_hard_missing")
                    )
                    seen_queries.add(q_key)
                    continue

            if len(buckets["hermes_live_pos"]) < targets["hermes_live_pos"]:
                rng.shuffle(tools)
                buckets["hermes_live_pos"].append(
                    _make_record(query, tools, calls, "hermes_live_pos")
                )
                seen_queries.add(q_key)

    # --- Part 2: Parse structured xLAM-60k samples ---
    xlam_rows = json.loads(xlam_path.read_text(encoding="utf-8"))
    rng.shuffle(xlam_rows)

    for row in xlam_rows:
        if all(
            len(buckets[k]) >= targets[k]
            for k in (
                "xlam_hard_missing_req",
                "xlam_hard_near_miss",
                "xlam_pos_parallel",
                "xlam_pos_multi_distractor",
                "xlam_pos_typed_optional",
            )
        ):
            break

        query = str(row.get("query") or "").strip()
        if len(query) < 15 or len(query) > 1200:
            continue
        q_key = query.lower()
        if q_key in seen_queries:
            continue

        raw_tools = _safe_json_loads(row.get("tools"), [])
        raw_answers = _safe_json_loads(row.get("answers"), [])
        if not isinstance(raw_tools, list) or not raw_tools or not isinstance(raw_answers, list) or not raw_answers:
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
            conv = _normalize_openai_tool(t, used_keys_by_tool.get(t.get("name", "")))
            if conv:
                openai_tools.append(conv)
        if not openai_tools:
            continue

        tool_names = {t["function"]["name"] for t in openai_tools}
        ans_names = {a["name"] for a in clean_answers}
        if not ans_names.issubset(tool_names):
            continue

        if leak_filter.is_leaked(query):
            leaked_skipped += 1
            continue

        if len(buckets["xlam_hard_missing_req"]) < targets["xlam_hard_missing_req"] and len(clean_answers) == 1:
            mod_tools = _try_inject_missing_req(query, openai_tools, clean_answers[0]["name"], rng)
            if mod_tools:
                buckets["xlam_hard_missing_req"].append(
                    _make_record(query, mod_tools, [], "xlam_hard_missing_req")
                )
                seen_queries.add(q_key)
                continue

        if len(buckets["xlam_hard_near_miss"]) < targets["xlam_hard_near_miss"] and len(openai_tools) >= 2:
            remaining = [t for t in openai_tools if t["function"]["name"] not in ans_names]
            if remaining:
                rng.shuffle(remaining)
                buckets["xlam_hard_near_miss"].append(
                    _make_record(query, remaining, [], "xlam_hard_near_miss")
                )
                seen_queries.add(q_key)
                continue

        if len(buckets["xlam_pos_parallel"]) < targets["xlam_pos_parallel"] and len(clean_answers) >= 2:
            rng.shuffle(openai_tools)
            buckets["xlam_pos_parallel"].append(
                _make_record(query, openai_tools, clean_answers, "xlam_pos_parallel")
            )
            seen_queries.add(q_key)
            continue

        if len(buckets["xlam_pos_multi_distractor"]) < targets["xlam_pos_multi_distractor"] and len(openai_tools) >= 4:
            rng.shuffle(openai_tools)
            buckets["xlam_pos_multi_distractor"].append(
                _make_record(query, openai_tools, clean_answers, "xlam_pos_multi_distractor")
            )
            seen_queries.add(q_key)
            continue

        if len(buckets["xlam_pos_typed_optional"]) < targets["xlam_pos_typed_optional"] and (
            _has_non_string_arg(clean_answers) or _has_unset_optional_param(clean_answers, openai_tools)
        ):
            rng.shuffle(openai_tools)
            buckets["xlam_pos_typed_optional"].append(
                _make_record(query, openai_tools, clean_answers, "xlam_pos_typed_optional")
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
    parser = argparse.ArgumentParser(description="Build GRPO v3 cross-domain mixed dataset (Hermes/Glaive + xLAM).")
    parser.add_argument("--xlam", type=Path, default=Path("data/raw/xlam_function_calling_60k.json"))
    parser.add_argument("--hermes-dir", type=Path, default=Path("data/raw/hermes_fc_v1"))
    parser.add_argument("--hermes-repo", type=str, default="AI-ModelScope/hermes-function-calling-v1")
    parser.add_argument("--fingerprints", type=Path, default=Path("data/eval_locked/bfcl_v3_fingerprints.json"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/grpo_train_hermes_v3_mixed_1k.jsonl"))
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()

    hermes_files = _ensure_hermes_downloaded(args.hermes_dir, args.hermes_repo)
    stats = build_grpo_v3_mixed(
        xlam_path=args.xlam,
        hermes_files=hermes_files,
        fp_path=args.fingerprints,
        output_path=args.output,
        seed=args.seed,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"Saved {stats['total']} GRPO v3 mixed prompts to {args.output}")


if __name__ == "__main__":
    main()