#!/usr/bin/env python3
"""
Environment: AutoDL 48GB GPU (calls local vLLM serving merged_sft_v2_clean_20261129)
Path:        scripts/data/mine_grpo_hard_boundary.py
Description: DAPO-style Offline Hard-Boundary Mining for GRPO v4:
             1) Builds a fresh 3,200-prompt multi-distractor candidate pool
                (Hermes/Glaive with 4-8 injected distractor tools + xLAM
                parallel/typed/multi-distractor), strictly deduped against
                BFCL-v3 fingerprints and SFT v2 training prompts.
             2) Runs local vLLM (`n=4, temperature=0.8, max_tokens=1024`) on
                every candidate prompt and scores all 4 rollouts with
                `ToolGatedORM` (`score_tool_gated`).
             3) Keeps ONLY high-variance boundary prompts (`std >= 0.15`,
                `max_score >= 0.75`, `min_score <= 0.65`), balanced to 80%
                positive calls / 20% hard irrelevance, eliminating GRPO
                zero-variance saturation (`frac_reward_zero_std = 1.0`).
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import random
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# Ensure plugins/grpo_tool_reward.py is importable from repo root or output dir
_THIS_DIR = Path(__file__).resolve().parent
for _cand in (_THIS_DIR, _THIS_DIR.parent.parent / "plugins", Path.cwd() / "plugins"):
    if (_cand / "grpo_tool_reward.py").exists():
        sys.path.insert(0, str(_cand))
        break

from grpo_tool_reward import score_tool_gated  # noqa: E402

TOOLS_TAG_RE = re.compile(r"<tools>\s*(.*?)\s*</tools>", re.DOTALL)
TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)

HARD_MISSING_PARAMS: List[Dict[str, Any]] = [
    {
        "name": "auth_token",
        "schema": {"type": "string", "description": "User authentication bearer token required to authorize this call."},
        "avoid_regex": re.compile(r"\b(token|bearer|api[_\s]?key|auth)\b", re.IGNORECASE),
    },
    {
        "name": "account_id",
        "schema": {"type": "string", "description": "Unique account identifier of the caller (required)."},
        "avoid_regex": re.compile(r"\b(account[_\s]?id|user[_\s]?id|uid|acct)\b", re.IGNORECASE),
    },
    {
        "name": "recipient_email",
        "schema": {"type": "string", "description": "Verified email address where the output must be sent."},
        "avoid_regex": re.compile(r"(@|\bemail\b|\be-mail\b)", re.IGNORECASE),
    },
    {
        "name": "confirmation_code",
        "schema": {"type": "string", "description": "Six-digit one-time verification code required for this action."},
        "avoid_regex": re.compile(r"\b(code|otp|verification|pin)\b", re.IGNORECASE),
    },
    {
        "name": "start_date",
        "schema": {"type": "string", "description": "Start date for the query window in strict YYYY-MM-DD format."},
        "avoid_regex": re.compile(
            r"\b(20\d{2}|19\d{2}|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|today|tomorrow|yesterday|date)\b",
            re.IGNORECASE,
        ),
    },
    {
        "name": "timezone",
        "schema": {"type": "string", "description": "IANA timezone identifier (e.g., America/New_York)."},
        "avoid_regex": re.compile(r"\b(utc|gmt|est|pst|cst|jst|timezone|time zone)\b", re.IGNORECASE),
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


def _load_json_or_jsonl(path: Path) -> List[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text[0] == "[":
        data = json.loads(text)
        return data if isinstance(data, list) else []
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _char_ngrams(text: str, n: int = 5) -> Set[str]:
    norm = re.sub(r"\s+", " ", str(text).lower()).strip()
    if len(norm) < n:
        return {norm} if norm else set()
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


class AntiLeakageFilter:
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
        hits: Counter = Counter()
        for g in q_ng:
            if g in self.inv_index:
                for idx in self.inv_index[g]:
                    hits[idx] += 1
        for idx, _ in hits.most_common(20):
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
    tool: Dict[str, Any], used_arg_keys: Optional[Set[str]] = None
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
                is_opt = "optional" in str(pinfo.get("type", "")).lower()
                if (not has_default and not is_opt) or (used_arg_keys and pname in used_arg_keys):
                    req.append(pname)
        params_obj = {"type": "object", "properties": props, "required": sorted(set(req))}
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": params_obj}}


def _parse_tools_from_system(sys_text: str) -> List[Dict[str, Any]]:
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
            obj = _safe_json_loads(line.strip(), None)
            if isinstance(obj, dict):
                raw_objs.append(obj)
            elif isinstance(obj, list):
                raw_objs.extend(obj)
    return [n for obj in raw_objs if (n := _normalize_openai_tool(obj)) is not None]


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


def _augment_distractors(
    base_tools: List[Dict[str, Any]],
    pool: List[Dict[str, Any]],
    rng: random.Random,
    min_extra: int = 4,
    max_extra: int = 8,
) -> List[Dict[str, Any]]:
    out = copy.deepcopy(base_tools)
    names = {t["function"]["name"] for t in out}
    if not pool:
        rng.shuffle(out)
        return out
    n_add = rng.randint(min_extra, max_extra)
    tries = 0
    while len(out) < len(base_tools) + n_add and tries < n_add * 6:
        tries += 1
        cand = rng.choice(pool)
        cname = cand["function"]["name"]
        if cname not in names:
            out.append(copy.deepcopy(cand))
            names.add(cname)
    rng.shuffle(out)
    return out


def _try_inject_missing_req(
    query: str, tools: List[Dict[str, Any]], target_name: str, rng: random.Random
) -> Optional[List[Dict[str, Any]]]:
    cands = [p for p in HARD_MISSING_PARAMS if not p["avoid_regex"].search(query)]
    if not cands:
        return None
    chosen = rng.choice(cands)
    mod = copy.deepcopy(tools)
    for t in mod:
        if t["function"]["name"] == target_name:
            params = t["function"]["parameters"]
            if chosen["name"] not in params["properties"]:
                params["properties"][chosen["name"]] = copy.deepcopy(chosen["schema"])
                if chosen["name"] not in params["required"]:
                    params["required"].append(chosen["name"])
                return mod
    return None


def _load_seen_queries(exclude_files: List[Path]) -> Set[str]:
    seen: Set[str] = set()
    for p in exclude_files:
        if not p.exists():
            continue
        for row in _load_json_or_jsonl(p):
            for m in row.get("messages") or []:
                if m.get("role") == "user":
                    seen.add(str(m.get("content") or "").strip().lower())
                    break
            if row.get("query"):
                seen.add(str(row["query"]).strip().lower())
    return seen


def build_candidate_pool(
    xlam_path: Path,
    hermes_dir: Path,
    fp_path: Optional[Path],
    exclude_files: List[Path],
    seed: int = 20261130,
    n_hermes_pos: int = 1200,
    n_hermes_irrel: int = 400,
    n_xlam_pos: int = 1200,
    n_xlam_irrel: int = 400,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    leak_filter = AntiLeakageFilter(fp_path, threshold=0.5)
    seen = _load_seen_queries(exclude_files)

    # 1) Hermes/Glaive multi-distractor pool
    hermes_files = sorted(
        set(
            p
            for name in ("glaive-function-calling-5k.json", "func-calling-singleturn.json", "func-calling.json")
            for p in hermes_dir.rglob(name)
        )
    )
    hermes_parsed: List[Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]], str]] = []
    tool_pool: Dict[str, Dict[str, Any]] = {}

    for hf in hermes_files:
        for row in _load_json_or_jsonl(hf):
            convs = row.get("conversations")
            if not isinstance(convs, list) or len(convs) < 3:
                continue
            sys_t = next((c for c in convs if c.get("from") == "system"), None)
            h_idx = next((i for i, c in enumerate(convs) if c.get("from") in ("human", "user")), None)
            if sys_t is None or h_idx is None or h_idx + 1 >= len(convs):
                continue
            gpt_t = convs[h_idx + 1]
            if gpt_t.get("from") not in ("gpt", "assistant"):
                continue
            tools = _parse_tools_from_system(str(sys_t.get("value") or ""))
            if not tools:
                continue
            for t in tools:
                tool_pool.setdefault(t["function"]["name"], t)
            q = str(convs[h_idx].get("value") or "").strip()
            if len(q) < 15 or len(q) > 1200:
                continue
            gval = str(gpt_t.get("value") or "").strip()
            calls, valid = _parse_calls_from_gpt(gval)
            if not valid:
                continue
            tnames = {t["function"]["name"] for t in tools}
            if calls and not all(c["name"] in tnames for c in calls):
                continue
            hermes_parsed.append((q, tools, calls, gval))

    dpool = list(tool_pool.values())
    rng.shuffle(hermes_parsed)

    candidates: List[Dict[str, Any]] = []
    c_hpos = c_hirrel = 0

    for q, tools, calls, gval in hermes_parsed:
        if c_hpos >= n_hermes_pos and c_hirrel >= n_hermes_irrel:
            break
        qk = q.lower()
        if qk in seen or leak_filter.is_leaked(q):
            continue
        if calls:
            if c_hirrel < n_hermes_irrel and len(calls) == 1 and (c_hirrel % 2 == 0 or c_hpos >= n_hermes_pos):
                mod = _try_inject_missing_req(q, tools, calls[0]["name"], rng)
                if mod:
                    aug = _augment_distractors(mod, dpool, rng, 4, 8)
                    candidates.append({"bucket": "hermes_hard_irrel", "query": q, "tools": aug, "solution": []})
                    seen.add(qk)
                    c_hirrel += 1
                    continue
            if c_hpos < n_hermes_pos:
                aug = _augment_distractors(tools, dpool, rng, 4, 8)
                candidates.append({"bucket": "hermes_multi_pos", "query": q, "tools": aug, "solution": calls})
                seen.add(qk)
                c_hpos += 1
        else:
            if c_hirrel < n_hermes_irrel and len(gval) >= 15:
                aug = _augment_distractors(tools, dpool, rng, 4, 7)
                candidates.append({"bucket": "hermes_nat_irrel", "query": q, "tools": aug, "solution": []})
                seen.add(qk)
                c_hirrel += 1

    # 2) xLAM complex positive (parallel + multi-distractor + typed) & hard irrelevance
    xlam_rows = json.loads(xlam_path.read_text(encoding="utf-8"))
    rng.shuffle(xlam_rows)
    c_xpos = c_xirrel = 0

    for row in xlam_rows:
        if c_xpos >= n_xlam_pos and c_xirrel >= n_xlam_irrel:
            break
        q = str(row.get("query") or "").strip()
        if len(q) < 15 or len(q) > 1200:
            continue
        qk = q.lower()
        if qk in seen:
            continue
        raw_tools = _safe_json_loads(row.get("tools"), [])
        raw_ans = _safe_json_loads(row.get("answers"), [])
        if not isinstance(raw_tools, list) or not raw_tools or not isinstance(raw_ans, list) or not raw_ans:
            continue

        clean_ans: List[Dict[str, Any]] = []
        used_k: Dict[str, Set[str]] = defaultdict(set)
        ok_a = True
        for a in raw_ans:
            if not isinstance(a, dict) or not isinstance(a.get("name"), str):
                ok_a = False
                break
            args = _safe_json_loads(a.get("arguments", {}), {})
            if not isinstance(args, dict):
                ok_a = False
                break
            clean_ans.append({"name": a["name"], "arguments": args})
            used_k[a["name"]].update(args.keys())
        if not ok_a:
            continue
        otools = [c for t in raw_tools if (c := _normalize_openai_tool(t, used_k.get(t.get("name", "")))) is not None]
        if not otools:
            continue
        tnames = {t["function"]["name"] for t in otools}
        anames = {a["name"] for a in clean_ans}
        if not anames.issubset(tnames) or leak_filter.is_leaked(q):
            continue

        if c_xirrel < n_xlam_irrel and len(clean_ans) == 1:
            mod = _try_inject_missing_req(q, otools, clean_ans[0]["name"], rng)
            if mod:
                rng.shuffle(mod)
                candidates.append({"bucket": "xlam_hard_irrel", "query": q, "tools": mod, "solution": []})
                seen.add(qk)
                c_xirrel += 1
                continue

        # High-temptation E4 optional-restraint candidates: tool defines >= 5 params,
        # but ground truth only fills <= 2 required args (catches optional over-filling).
        t_prop_counts = {
            t["function"]["name"]: len(t["function"]["parameters"].get("properties", {}))
            for t in otools
        }
        is_optional_trap = any(
            t_prop_counts.get(a["name"], 0) >= 5 and len(a["arguments"]) <= 2
            for a in clean_ans
        )

        if c_xpos < n_xlam_pos and (len(clean_ans) >= 2 or len(otools) >= 4 or is_optional_trap):
            rng.shuffle(otools)
            if len(clean_ans) >= 2:
                bname = "xlam_parallel_pos"
            elif is_optional_trap:
                bname = "xlam_optional_restraint_pos"
            else:
                bname = "xlam_multi_pos"
            candidates.append({"bucket": bname, "query": q, "tools": otools, "solution": clean_ans})
            seen.add(qk)
            c_xpos += 1

    rng.shuffle(candidates)
    print(
        f"[pool] Built {len(candidates)} fresh anti-leakage candidates "
        f"(hermes_pos={c_hpos}, hermes_irrel={c_hirrel}, xlam_pos={c_xpos}, xlam_irrel={c_xirrel})"
    )
    return candidates


def reconstruct_completion(msg: Dict[str, Any]) -> str:
    """Reconstruct Hermes <think> + <tool_call> string from OpenAI-compat vLLM response."""
    parts: List[str] = []
    reasoning = (msg.get("reasoning_content") or "").strip()
    if reasoning:
        parts.append(f"<think>\n{reasoning}\n</think>")
    tcs = msg.get("tool_calls") or []
    if tcs:
        for tc in tcs:
            fn = tc.get("function") or {}
            name = fn.get("name") or ""
            raw_args = fn.get("arguments", "{}")
            try:
                args_obj = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except Exception:
                return ""
            parts.append(f"<tool_call>{json.dumps({'name': name, 'arguments': args_obj}, ensure_ascii=False)}</tool_call>")
    else:
        content = (msg.get("content") or "").strip()
        if content:
            parts.append(content)
    return "\n".join(parts)


def query_vllm_n(
    api_url: str,
    model: str,
    query: str,
    tools: List[Dict[str, Any]],
    n_samples: int = 4,
    temperature: float = 0.8,
    max_tokens: int = 1024,
) -> List[str]:
    url = api_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": query}],
        "tools": tools,
        "n": n_samples,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            return [reconstruct_completion(ch.get("message") or {}) for ch in body.get("choices", [])]
        except Exception:
            if attempt == 2:
                return []
            time.sleep(1.5)
    return []


def mine_boundary_dataset(
    candidates: List[Dict[str, Any]],
    api_url: str,
    model: str,
    output_path: Path,
    n_samples: int = 4,
    temperature: float = 0.8,
    max_tokens: int = 1024,
    workers: int = 32,
    max_pos: int = 800,
    max_irrel: int = 200,
    min_std: float = 0.15,
    seed: int = 20261130,
) -> Dict[str, Any]:
    pos_mined: List[Dict[str, Any]] = []
    irrel_mined: List[Dict[str, Any]] = []
    stats = Counter()

    def _eval_one(item: Dict[str, Any]) -> Tuple[Dict[str, Any], List[float]]:
        comps = query_vllm_n(api_url, model, item["query"], item["tools"], n_samples, temperature, max_tokens)
        if not comps:
            return item, []
        sol_str = json.dumps(item["solution"], ensure_ascii=False)
        tools_str = json.dumps(item["tools"], ensure_ascii=False)
        scores = [score_tool_gated(c, sol_str, tools_str) for c in comps]
        return item, scores

    done = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_eval_one, c) for c in candidates]
        for fut in as_completed(futs):
            item, scores = fut.result()
            done += 1
            if not scores:
                stats["api_err"] += 1
                continue

            std = statistics.pstdev(scores) if len(scores) > 1 else 0.0
            s_max, s_min = max(scores), min(scores)
            if s_min >= 0.99:
                stats["all_perfect_skipped"] += 1
            elif s_max <= 0.1:
                stats["all_zero_skipped"] += 1
            elif std >= min_std and s_max >= 0.70 and s_min <= 0.65:
                rec = {
                    "messages": [{"role": "user", "content": item["query"]}],
                    "tools": json.dumps(item["tools"], ensure_ascii=False),
                    "solution": json.dumps(item["solution"], ensure_ascii=False),
                    "bucket": item["bucket"],
                    "mine_scores": [round(x, 3) for x in scores],
                }
                if item["solution"]:
                    pos_mined.append(rec)
                else:
                    irrel_mined.append(rec)
                stats[f"kept:{item['bucket']}"] += 1
            else:
                stats["low_var_skipped"] += 1

            if done % 100 == 0 or done == len(candidates):
                elapsed = time.time() - t0
                print(
                    f"[mine] {done}/{len(candidates)} ({elapsed:.0f}s) | "
                    f"mined_pos={len(pos_mined)} mined_irrel={len(irrel_mined)} | "
                    f"all_perfect={stats['all_perfect_skipped']} all_zero={stats['all_zero_skipped']}"
                )

    rng = random.Random(seed)
    rng.shuffle(pos_mined)
    rng.shuffle(irrel_mined)
    final = pos_mined[:max_pos] + irrel_mined[:max_irrel]
    rng.shuffle(final)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for r in final:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "candidates_scanned": len(candidates),
        "raw_pos_mined": len(pos_mined),
        "raw_irrel_mined": len(irrel_mined),
        "final_pos": min(len(pos_mined), max_pos),
        "final_irrel": min(len(irrel_mined), max_irrel),
        "final_total": len(final),
        "stats": dict(stats),
        "output": str(output_path),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="DAPO-style hard-boundary mining for GRPO v4.")
    parser.add_argument("--xlam", type=Path, default=Path("data/raw/xlam_function_calling_60k.json"))
    parser.add_argument("--hermes-dir", type=Path, default=Path("data/raw/hermes_fc_v1"))
    parser.add_argument("--fingerprints", type=Path, default=Path("data/eval_locked/bfcl_v3_fingerprints.json"))
    parser.add_argument("--exclude-sft", type=Path, default=Path("data/processed/sft_v2_mixed_hermes_clean.jsonl"))
    parser.add_argument("--api-url", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", type=str, default="sft-rft-v2-clean")
    parser.add_argument("--output", type=Path, default=Path("data/processed/grpo_hard_boundary_v4.jsonl"))
    parser.add_argument("--n-samples", type=int, default=4)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--max-pos", type=int, default=800)
    parser.add_argument("--max-irrel", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()

    cands = build_candidate_pool(
        xlam_path=args.xlam,
        hermes_dir=args.hermes_dir,
        fp_path=args.fingerprints,
        exclude_files=[args.exclude_sft],
        seed=args.seed,
    )
    summary = mine_boundary_dataset(
        candidates=cands,
        api_url=args.api_url,
        model=args.model,
        output_path=args.output,
        n_samples=args.n_samples,
        workers=args.workers,
        max_pos=args.max_pos,
        max_irrel=args.max_irrel,
        seed=args.seed,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()