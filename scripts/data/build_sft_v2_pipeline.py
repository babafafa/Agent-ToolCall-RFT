#!/usr/bin/env python3
"""
Environment: CPU-only / AutoDL (no GPU needed for prepare/rollout/filter-merge)
Path:        scripts/data/build_sft_v2_pipeline.py
Description: End-to-end incremental SFT v2 data pipeline:
             1) `prepare`: Build 2,500 cross-domain prompts (1,600 Hermes/Glaive
                with 3-6 injected distractor tools + 900 complex xLAM), strictly
                deduped against BFCL-v3 fingerprints and old 1,595 SFT set.
             2) `rollout`: Resumable OpenAI-compatible Teacher API rollout
                (default: Aliyun Bailian `deepseek-r1`, supports reasoning_content
                and 429 exponential backoff).
             3) `filter-merge`: Strict L1 (JSON/Schema/AST) + L2 (CoT clean)
                RFT filtering, direct `ms-swift` native `hermes` export, and
                merge with existing `data/processed/xlam_rft_hermes.jsonl`.
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import math
import os
import random
import re
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

TOOLS_TAG_RE = re.compile(r"<tools>\s*(.*?)\s*</tools>", re.DOTALL)
TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)

SYSTEM_PROMPT_TEACHER = (
    "You are an expert tool-calling assistant. Carefully inspect the user request and "
    "the provided tool schemas (including every required parameter and its exact type).\n"
    "Rules:\n"
    "1. Only call a tool if the available tools can genuinely fulfill the request AND all "
    "required parameters are explicitly provided or unambiguously implied by the user.\n"
    "2. NEVER fabricate placeholder values (e.g., 'your_api_key', 'user@example.com', "
    "'YYYY-MM-DD', 'City, State') for missing required parameters. If a required parameter "
    "is missing or no tool matches, do NOT emit <tool_call>; reply concisely in plain text "
    "explaining what is missing or answering directly.\n"
    "3. Do NOT fill unmentioned optional parameters unless explicitly requested.\n"
    "4. When calling tool(s), output ONLY one or more valid JSON blocks wrapped in "
    "<tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call>."
)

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


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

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


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _load_json_or_jsonl(path: Path) -> List[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text[0] == "[":
        data = json.loads(text)
        return data if isinstance(data, list) else []
    return _read_jsonl(path)


def _char_ngrams(text: str, n: int = 5) -> Set[str]:
    norm = re.sub(r"\s+", " ", str(text).lower()).strip()
    if len(norm) < n:
        return {norm} if norm else set()
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


class AntiLeakageFilter:
    """Inverted-index 5-gram Jaccard filter against BFCL-v3 fingerprints."""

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
            if inter and (inter / len(q_ng | ref_ng)) >= self.threshold:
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
    # Use findall + last non-empty block to skip empty "<tools> </tools>" in instructions
    blocks = [b.strip() for b in TOOLS_TAG_RE.findall(sys_text or "") if b.strip()]
    if not blocks:
        return []
    blob = blocks[-1]

    raw_objs: List[Any] = []
    parsed = _safe_json_loads(blob, None)
    if isinstance(parsed, list):
        raw_objs = parsed
    elif isinstance(parsed, dict):
        raw_objs = [parsed]
    else:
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
                return mod_tools
    return None


def _augment_with_distractors(
    base_tools: List[Dict[str, Any]],
    distractor_pool: List[Dict[str, Any]],
    rng: random.Random,
    min_extra: int = 3,
    max_extra: int = 6,
) -> List[Dict[str, Any]]:
    """Inject 3-6 distinct distractor tools to match BFCL live_multiple tool counts."""
    out = copy.deepcopy(base_tools)
    existing_names = {t["function"]["name"] for t in out}
    if not distractor_pool:
        rng.shuffle(out)
        return out
    n_add = rng.randint(min_extra, max_extra)
    tries = 0
    while len(out) < len(base_tools) + n_add and tries < n_add * 6:
        tries += 1
        cand = rng.choice(distractor_pool)
        cname = cand["function"]["name"]
        if cname not in existing_names:
            out.append(copy.deepcopy(cand))
            existing_names.add(cname)
    rng.shuffle(out)
    return out


def _extract_existing_queries(old_sft_path: Optional[Path]) -> Set[str]:
    seen: Set[str] = set()
    if not old_sft_path or not old_sft_path.exists():
        return seen
    for row in _read_jsonl(old_sft_path):
        msgs = row.get("messages") or []
        for m in msgs:
            if m.get("role") == "user":
                seen.add(str(m.get("content") or "").strip().lower())
                break
        if row.get("query"):
            seen.add(str(row["query"]).strip().lower())
    return seen


# ---------------------------------------------------------------------------
# Stage 1: prepare (2,500 cross-domain incremental prompt pool)
# ---------------------------------------------------------------------------

def run_prepare(
    xlam_path: Path,
    hermes_dir: Path,
    fp_path: Optional[Path],
    old_sft_path: Optional[Path],
    output_path: Path,
    seed: int = 20261129,
    targets: Optional[Dict[str, int]] = None,
) -> Dict[str, int]:
    rng = random.Random(seed)
    leak_filter = AntiLeakageFilter(fp_path, threshold=0.5)
    seen_queries = _extract_existing_queries(old_sft_path)

    if targets is None:
        targets = {
            "hermes_live_multi_pos": 1000,
            "hermes_live_irrel_nat": 300,
            "hermes_live_hard_missing": 300,
            "xlam_pos_multi_distractor": 350,
            "xlam_pos_typed_optional": 350,
            "xlam_pos_parallel": 200,
        }

    buckets: Dict[str, List[Dict[str, Any]]] = {k: [] for k in targets}
    leaked_skipped = 0
    old_dup_skipped = 0

    # --- Load Hermes / Glaive files & build global distractor tool pool ---
    hermes_files = sorted(
        set(
            p
            for name in ("glaive-function-calling-5k.json", "func-calling-singleturn.json", "func-calling.json")
            for p in hermes_dir.rglob(name)
        )
    )
    hermes_parsed: List[Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]], str]] = []
    tool_pool_by_name: Dict[str, Dict[str, Any]] = {}

    for hf in hermes_files:
        for row in _load_json_or_jsonl(hf):
            convs = row.get("conversations")
            if not isinstance(convs, list) or len(convs) < 3:
                continue
            sys_turn = next((c for c in convs if c.get("from") == "system"), None)
            h_idx = next((i for i, c in enumerate(convs) if c.get("from") in ("human", "user")), None)
            if sys_turn is None or h_idx is None or h_idx + 1 >= len(convs):
                continue
            gpt_turn = convs[h_idx + 1]
            if gpt_turn.get("from") not in ("gpt", "assistant"):
                continue

            tools = _parse_tools_from_system(str(sys_turn.get("value") or ""))
            if not tools:
                continue
            for t in tools:
                tool_pool_by_name.setdefault(t["function"]["name"], t)

            query = str(convs[h_idx].get("value") or "").strip()
            if len(query) < 15 or len(query) > 1200:
                continue
            gpt_val = str(gpt_turn.get("value") or "").strip()
            calls, valid = _parse_calls_from_gpt(gpt_val)
            if not valid:
                continue
            tool_names = {t["function"]["name"] for t in tools}
            if calls and not all(c["name"] in tool_names for c in calls):
                continue
            hermes_parsed.append((query, tools, calls, gpt_val))

    distractor_pool = list(tool_pool_by_name.values())
    rng.shuffle(hermes_parsed)

    for query, tools, calls, gpt_val in hermes_parsed:
        if all(
            len(buckets[k]) >= targets[k]
            for k in ("hermes_live_multi_pos", "hermes_live_irrel_nat", "hermes_live_hard_missing")
        ):
            break
        q_key = query.lower()
        if q_key in seen_queries:
            old_dup_skipped += 1
            continue
        if leak_filter.is_leaked(query):
            leaked_skipped += 1
            continue

        if not calls:
            if len(gpt_val) >= 15 and len(buckets["hermes_live_irrel_nat"]) < targets["hermes_live_irrel_nat"]:
                aug_tools = _augment_with_distractors(tools, distractor_pool, rng, 3, 5)
                buckets["hermes_live_irrel_nat"].append(
                    {"category": "hermes_live_irrel_nat", "query": query, "tools": aug_tools, "ground_truth": []}
                )
                seen_queries.add(q_key)
        else:
            if (
                len(calls) == 1
                and len(buckets["hermes_live_hard_missing"]) < targets["hermes_live_hard_missing"]
            ):
                mod_tools = _try_inject_missing_req(query, tools, calls[0]["name"], rng)
                if mod_tools:
                    aug_tools = _augment_with_distractors(mod_tools, distractor_pool, rng, 3, 5)
                    buckets["hermes_live_hard_missing"].append(
                        {"category": "hermes_live_hard_missing", "query": query, "tools": aug_tools, "ground_truth": []}
                    )
                    seen_queries.add(q_key)
                    continue

            if len(buckets["hermes_live_multi_pos"]) < targets["hermes_live_multi_pos"]:
                aug_tools = _augment_with_distractors(tools, distractor_pool, rng, 3, 6)
                buckets["hermes_live_multi_pos"].append(
                    {"category": "hermes_live_multi_pos", "query": query, "tools": aug_tools, "ground_truth": calls}
                )
                seen_queries.add(q_key)

    # --- Load xLAM-60k incremental high-difficulty positives ---
    xlam_rows = json.loads(xlam_path.read_text(encoding="utf-8"))
    rng.shuffle(xlam_rows)

    for row in xlam_rows:
        if all(
            len(buckets[k]) >= targets[k]
            for k in ("xlam_pos_multi_distractor", "xlam_pos_typed_optional", "xlam_pos_parallel")
        ):
            break
        query = str(row.get("query") or "").strip()
        if len(query) < 15 or len(query) > 1200:
            continue
        q_key = query.lower()
        if q_key in seen_queries:
            old_dup_skipped += 1
            continue

        raw_tools = _safe_json_loads(row.get("tools"), [])
        raw_answers = _safe_json_loads(row.get("answers"), [])
        if not isinstance(raw_tools, list) or not raw_tools or not isinstance(raw_answers, list) or not raw_answers:
            continue

        clean_answers: List[Dict[str, Any]] = []
        used_keys: Dict[str, Set[str]] = defaultdict(set)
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
            used_keys[a["name"]].update(args.keys())
        if not valid_ans:
            continue

        openai_tools = [
            conv
            for t in raw_tools
            if (conv := _normalize_openai_tool(t, used_keys.get(t.get("name", "")))) is not None
        ]
        if not openai_tools:
            continue
        t_names = {t["function"]["name"] for t in openai_tools}
        if not all(a["name"] in t_names for a in clean_answers):
            continue

        if leak_filter.is_leaked(query):
            leaked_skipped += 1
            continue

        if len(buckets["xlam_pos_parallel"]) < targets["xlam_pos_parallel"] and len(clean_answers) >= 2:
            rng.shuffle(openai_tools)
            buckets["xlam_pos_parallel"].append(
                {"category": "xlam_pos_parallel", "query": query, "tools": openai_tools, "ground_truth": clean_answers}
            )
            seen_queries.add(q_key)
            continue

        if len(buckets["xlam_pos_multi_distractor"]) < targets["xlam_pos_multi_distractor"] and len(openai_tools) >= 4:
            rng.shuffle(openai_tools)
            buckets["xlam_pos_multi_distractor"].append(
                {
                    "category": "xlam_pos_multi_distractor",
                    "query": query,
                    "tools": openai_tools,
                    "ground_truth": clean_answers,
                }
            )
            seen_queries.add(q_key)
            continue

        has_non_str = any(
            isinstance(v, (int, float, bool, list, dict))
            for a in clean_answers
            for v in a["arguments"].values()
        )
        tool_map = {t["function"]["name"]: t["function"]["parameters"].get("properties", {}) for t in openai_tools}
        has_unset_opt = any(
            len(tool_map.get(a["name"], {})) > len(a["arguments"]) for a in clean_answers
        )
        if len(buckets["xlam_pos_typed_optional"]) < targets["xlam_pos_typed_optional"] and (has_non_str or has_unset_opt):
            rng.shuffle(openai_tools)
            buckets["xlam_pos_typed_optional"].append(
                {
                    "category": "xlam_pos_typed_optional",
                    "query": query,
                    "tools": openai_tools,
                    "ground_truth": clean_answers,
                }
            )
            seen_queries.add(q_key)
            continue

    all_prompts: List[Dict[str, Any]] = []
    for k in targets:
        all_prompts.extend(buckets[k])
    rng.shuffle(all_prompts)
    for idx, item in enumerate(all_prompts, start=1):
        item["sample_id"] = f"sftv2_{idx:05d}"

    _write_jsonl(output_path, all_prompts)
    stats = {k: len(buckets[k]) for k in targets}
    stats["total"] = len(all_prompts)
    stats["leaked_skipped"] = leaked_skipped
    stats["old_dup_skipped"] = old_dup_skipped
    return stats


# ---------------------------------------------------------------------------
# Stage 2: rollout (Resumable Aliyun Bailian / OpenAI-compatible API)
# ---------------------------------------------------------------------------

def _build_teacher_prompt(query: str, tools: List[Dict[str, Any]]) -> str:
    tools_str = json.dumps(tools, ensure_ascii=False, indent=2)
    return f"Available tools:\n```json\n{tools_str}\n```\n\nUser request:\n{query}"


def _call_openai_compat(
    api_key: str,
    base_url: str,
    model: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
    max_retries: int = 5,
) -> str:
    base = base_url.rstrip("/")
    url = f"{base}/chat/completions" if base.endswith("/v1") else f"{base}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_TEACHER},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}

    for attempt in range(max_retries):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            msg = body["choices"][0]["message"]
            reasoning = (msg.get("reasoning_content") or "").strip()
            content = (msg.get("content") or "").strip()
            if reasoning and "<think>" not in content:
                return f"<think>\n{reasoning}\n</think>\n{content}"
            return content
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
            if attempt == max_retries - 1:
                print(f"[warn] API failed after {max_retries} retries: {exc}")
                return ""
            wait_s = min(30.0, 2.5 * (2**attempt))
            time.sleep(wait_s)
    return ""


def run_rollout(
    in_path: Path,
    out_path: Path,
    base_url: str,
    model: str,
    n_samples: int = 2,
    temperature: float = 0.6,
    max_tokens: int = 2048,
    workers: int = 8,
) -> None:
    api_key = (
        os.environ.get("DASHSCOPE_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("DEEPSEEK_API_KEY")
        or ""
    ).strip()
    if not api_key:
        raise EnvironmentError("Please export DASHSCOPE_API_KEY (or OPENAI_API_KEY / DEEPSEEK_API_KEY) first.")

    prompts = _read_jsonl(in_path)
    done_ids = {str(r["sample_id"]) for r in _read_jsonl(out_path)}
    pending = [p for p in prompts if str(p["sample_id"]) not in done_ids]
    print(f"[rollout] Total: {len(prompts)} | Cached: {len(done_ids)} | Pending: {len(pending)}")
    if not pending:
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _work(item: Dict[str, Any]) -> Dict[str, Any]:
        up = _build_teacher_prompt(item["query"], item["tools"])
        trajs = [
            _call_openai_compat(api_key, base_url, model, up, temperature, max_tokens)
            for _ in range(n_samples)
        ]
        return {**item, "trajectories": [t for t in trajs if t]}

    completed = 0
    with out_path.open("a", encoding="utf-8") as fout:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_work, p) for p in pending]
            for fut in as_completed(futs):
                res = fut.result()
                fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                fout.flush()
                completed += 1
                if completed % 25 == 0 or completed == len(pending):
                    print(f"[rollout] Progress: {completed}/{len(pending)}")


# ---------------------------------------------------------------------------
# Stage 3: filter-merge (Strict RFT filter + native hermes export + merge)
# ---------------------------------------------------------------------------

def _strict_val_eq(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=1e-4, abs_tol=1e-6)
    if isinstance(a, str) and isinstance(b, str):
        return a.strip().lower() == b.strip().lower()
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_strict_val_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_strict_val_eq(a[k], b[k]) for k in a)
    return a == b


def _norm_name(n: str) -> str:
    return str(n).strip().replace(".", "_")


def _calls_exact_match(pred: List[Dict[str, Any]], gt: List[Dict[str, Any]]) -> bool:
    if len(pred) != len(gt):
        return False
    used: Set[int] = set()
    for g in gt:
        g_name = _norm_name(g["name"])
        g_args = g.get("arguments") or {}
        found = False
        for i, p in enumerate(pred):
            if i in used or _norm_name(p["name"]) != g_name:
                continue
            p_args = p.get("arguments") or {}
            if p_args.keys() == g_args.keys() and all(_strict_val_eq(p_args[k], g_args[k]) for k in g_args):
                used.add(i)
                found = True
                break
        if not found:
            return False
    return True


def _verify_trajectory(traj: str, tools: List[Dict[str, Any]], gt: List[Dict[str, Any]], max_think_chars: int) -> Tuple[bool, str]:
    if not traj or not traj.strip():
        return False, "empty"
    m_think = THINK_TAG_RE.search(traj)
    if m_think:
        if len(m_think.group(1).strip()) > max_think_chars:
            return False, "think_too_long"
        body = THINK_TAG_RE.sub("", traj).strip()
    else:
        if "<think>" in traj or "</think>" in traj:
            return False, "unclosed_think"
        body = traj.strip()

    if len(gt) == 0:
        if "<tool_call>" in body or "</tool_call>" in body:
            return False, "over_call_on_irrel"
        if len(body) < 10:
            return False, "empty_refusal"
        return True, "ok_irrel"

    calls, valid = _parse_calls_from_gpt(body)
    if not valid or not calls:
        return False, "invalid_or_missing_call"

    schema_names = {_norm_name(t["function"]["name"]) for t in tools}
    if any(_norm_name(c["name"]) not in schema_names for c in calls):
        return False, "hallucinated_tool"

    if not _calls_exact_match(calls, gt):
        return False, "ast_mismatch"

    return True, "ok_call"


def run_filter_merge(
    rollout_path: Path,
    old_sft_path: Optional[Path],
    output_path: Path,
    max_think_chars: int = 2400,
    seed: int = 20261129,
) -> Dict[str, Any]:
    rows = _read_jsonl(rollout_path)
    kept_new: List[Dict[str, Any]] = []
    kept_by_cat: Counter = Counter()
    rejects: Counter = Counter()

    for row in rows:
        valid_trajs: List[str] = []
        for traj in row.get("trajectories", []):
            ok, reason = _verify_trajectory(traj, row["tools"], row["ground_truth"], max_think_chars)
            if ok:
                valid_trajs.append(traj)
            else:
                rejects[reason] += 1
        if not valid_trajs:
            rejects["ALL_REJECTED"] += 1
            continue
        best = min(valid_trajs, key=len)
        kept_new.append(
            {
                "tools": json.dumps(row["tools"], ensure_ascii=False),
                "messages": [
                    {"role": "user", "content": row["query"]},
                    {"role": "assistant", "content": best},
                ],
            }
        )
        kept_by_cat[row.get("category", "unknown")] += 1

    old_rows: List[Dict[str, Any]] = []
    if old_sft_path and old_sft_path.exists():
        for r in _read_jsonl(old_sft_path):
            tools_val = r.get("tools", "[]")
            if not isinstance(tools_val, str):
                tools_val = json.dumps(tools_val, ensure_ascii=False)
            msgs = [m for m in r.get("messages", []) if m.get("role") in ("user", "assistant")]
            if len(msgs) >= 2:
                old_rows.append({"tools": tools_val, "messages": msgs[:2]})

    merged = old_rows + kept_new
    random.Random(seed).shuffle(merged)
    _write_jsonl(output_path, merged)

    summary = {
        "rollout_input": len(rows),
        "new_kept": len(kept_new),
        "retention_pct": round(100.0 * len(kept_new) / len(rows), 1) if rows else 0.0,
        "new_by_category": dict(kept_by_cat),
        "old_sft_kept": len(old_rows),
        "merged_total": len(merged),
        "top_rejects": dict(rejects.most_common(8)),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Incremental SFT v2 cross-domain RFT pipeline.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("prepare")
    p1.add_argument("--xlam", type=Path, default=Path("data/raw/xlam_function_calling_60k.json"))
    p1.add_argument("--hermes-dir", type=Path, default=Path("data/raw/hermes_fc_v1"))
    p1.add_argument("--fingerprints", type=Path, default=Path("data/eval_locked/bfcl_v3_fingerprints.json"))
    p1.add_argument("--old-sft", type=Path, default=Path("data/processed/xlam_rft_hermes.jsonl"))
    p1.add_argument("--output", type=Path, default=Path("data/processed/sft_v2_prompts_2500.jsonl"))
    p1.add_argument("--seed", type=int, default=20261129)

    p2 = sub.add_parser("rollout")
    p2.add_argument("--input", type=Path, default=Path("data/processed/sft_v2_prompts_2500.jsonl"))
    p2.add_argument("--output", type=Path, default=Path("data/processed/sft_v2_rollouts_2500.jsonl"))
    p2.add_argument("--base-url", type=str, default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    p2.add_argument("--model", type=str, default="deepseek-r1")
    p2.add_argument("--n-samples", type=int, default=2)
    p2.add_argument("--temperature", type=float, default=0.6)
    p2.add_argument("--max-tokens", type=int, default=2048)
    p2.add_argument("--workers", type=int, default=8)

    p3 = sub.add_parser("filter-merge")
    p3.add_argument("--rollouts", type=Path, default=Path("data/processed/sft_v2_rollouts_2500.jsonl"))
    p3.add_argument("--old-sft", type=Path, default=Path("data/processed/xlam_rft_hermes.jsonl"))
    p3.add_argument("--output", type=Path, default=Path("data/processed/sft_v2_mixed_hermes.jsonl"))
    p3.add_argument("--max-think-chars", type=int, default=2400)

    args = parser.parse_args()
    if args.cmd == "prepare":
        stats = run_prepare(args.xlam, args.hermes_dir, args.fingerprints, args.old_sft, args.output, args.seed)
        print(json.dumps(stats, ensure_ascii=False, indent=2))
    elif args.cmd == "rollout":
        run_rollout(args.input, args.output, args.base_url, args.model, args.n_samples, args.temperature, args.max_tokens, args.workers)
    elif args.cmd == "filter-merge":
        summary = run_filter_merge(args.rollouts, args.old_sft, args.output, args.max_think_chars)
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()