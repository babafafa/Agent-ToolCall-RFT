#!/usr/bin/env python3
"""
Environment: CPU-only (Local or ModelScope free CPU Notebook — 0 GPU cost)
Path:        scripts/data/build_rft_dataset.py
Description: End-to-end local CPU pipeline for Step 3:
             1) `prepare`: Load seed pool (xLAM-60k), deduplicate strictly against
                BFCL-v3 (data/eval_locked/), split balanced Held-out val set, and
                build matched-size Raw Distillation vs Targeted RFT prompt pools
                (45% multi-distractor E4+E2 / 25% pseudo-relevant irrelevance E6 /
                 20% complex single-tool E4 / 10% parallel E5).
             2) `rollout`: Call DeepSeek API (OpenAI-compatible) concurrently with
                append-only resume cache to sample N trajectories per prompt.
             3) `filter`: Apply 3-layer RFT filtering (JSON/Schema/AST hard check ->
                process length/repetition cleaning -> ratio balancing) and export
                ms-swift-ready JSONL datasets.

Usage:
    # Stage 1: Anti-leakage dedup + Held-out split + Targeted prompt pools
    python scripts/data/build_rft_dataset.py prepare \
        --seed-file data/raw/xlam_function_calling_60k.json \
        --bfcl-fingerprints data/eval_locked/bfcl_v3_fingerprints.json \
        --train-size 3000 --heldout-size 600

    # Stage 2: DeepSeek API rollout (resumable, N=4 for RFT, N=1 for raw baseline)
    python scripts/data/build_rft_dataset.py rollout \
        --input data/processed/prompts_rft_targeted_3000.jsonl \
        --output data/processed/rollouts_rft_targeted_3000.jsonl \
        --model deepseek-reasoner --n-samples 4 --workers 8

    # Stage 3: Three-layer RFT filtering & ms-swift JSONL export
    python scripts/data/build_rft_dataset.py filter \
        --input data/processed/rollouts_rft_targeted_3000.jsonl \
        --output data/processed/xlam_rft_dedup_balanced_3k.jsonl \
        --max-think-chars 1800
"""

from __future__ import annotations

import argparse
import hashlib
import json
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

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)

# Target RFT mix derived from real ref_qwen3_4b_nothink BFCL-v3 attribution
DEFAULT_RFT_RATIOS = {
    "e4_e2_multi_distractor": 0.45,
    "e6_pseudo_irrelevance": 0.25,
    "e4_single_complex": 0.20,
    "e5_parallel_guard": 0.10,
}

SYSTEM_PROMPT_RFT = (
    "You are a precise function-calling assistant. Given a user request and a list "
    "of available tools (JSON schemas), follow these rules strictly:\n"
    "1. First write a concise reasoning trace inside <think>...</think> (under 200 words) "
    "checking: (a) whether any provided tool truly satisfies the request, (b) which exact "
    "tool(s) to call, and (c) every required parameter name, type, enum, unit, and default value.\n"
    "2. If one or more tools apply, output each call in its own block:\n"
    "<tool_call>\n{\"name\": \"tool_name\", \"arguments\": {...}}\n</tool_call>\n"
    "3. If NO provided tool can satisfy the request (or critical required parameters are missing), "
    "do NOT invent arguments or call any irrelevant tool; briefly explain why in plain text "
    "without any <tool_call> tag."
)


# ---------------------------------------------------------------------------
# Text normalization & anti-leakage deduplication
# ---------------------------------------------------------------------------

def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def char_ngrams(text: str, n: int = 5) -> Set[str]:
    norm = normalize_text(text)
    if len(norm) < n:
        return {norm} if norm else set()
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


def token_set(text: str) -> Set[str]:
    return set(normalize_text(text).split())


def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def load_bfcl_fingerprints(fp_path: Path) -> Tuple[Set[str], Dict[str, Any]]:
    """Load locked BFCL-v3 query hashes + inverted index for fast exact Jaccard dedup."""
    if not fp_path.exists():
        raise FileNotFoundError(
            f"BFCL fingerprint file not found: {fp_path}\n"
            "Create it first from AI-ModelScope/bfcl_v3 (list of {'query': ...}) "
            "and store it under data/eval_locked/bfcl_v3_fingerprints.json."
        )
    raw = json.loads(fp_path.read_text(encoding="utf-8"))
    queries: List[str] = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, str):
                queries.append(item)
            elif isinstance(item, dict) and item.get("query"):
                queries.append(str(item["query"]))
    elif isinstance(raw, dict) and isinstance(raw.get("queries"), list):
        queries = [str(q) for q in raw["queries"]]

    exact_hashes: Set[str] = set()
    ngram_sets: List[Set[str]] = []
    # Build inverted index over rare words (len >= 4) & 5-grams for O(1)-like candidate lookup
    inv_index: Dict[str, List[int]] = defaultdict(list)
    for q in queries:
        norm = normalize_text(q)
        if not norm:
            continue
        exact_hashes.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
        idx = len(ngram_sets)
        ngs = char_ngrams(norm, n=5)
        ngram_sets.append(ngs)
        for tok in set(norm.split()):
            if len(tok) >= 4:
                inv_index[tok].append(idx)

    # Drop ultra-frequent stopword postings (>20% of BFCL) to keep candidate lookup blazing fast
    max_postings = max(200, len(ngram_sets) // 5)
    inv_index = {k: v for k, v in inv_index.items() if len(v) <= max_postings}
    return exact_hashes, {"ngram_sets": ngram_sets, "inv_index": inv_index}


def is_leaked(query: str, bfcl_hashes: Set[str], bfcl_index: Dict[str, Any], threshold: float = 0.65) -> bool:
    norm = normalize_text(query)
    if not norm:
        return True
    h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
    if h in bfcl_hashes:
        return True

    inv_index: Dict[str, List[int]] = bfcl_index["inv_index"]
    ngram_sets: List[Set[str]] = bfcl_index["ngram_sets"]

    # Retrieve only BFCL items sharing >= 2 non-stopword tokens with the query
    hit_counts: Dict[int, int] = defaultdict(int)
    for tok in set(norm.split()):
        if len(tok) >= 4:
            postings = inv_index.get(tok)
            if postings:
                for b_idx in postings:
                    hit_counts[b_idx] += 1

    if not hit_counts:
        return False

    q_ng = char_ngrams(norm, n=5)
    min_hits = 2 if len(norm.split()) >= 4 else 1
    for b_idx, hits in hit_counts.items():
        if hits < min_hits:
            continue
        if jaccard(q_ng, ngram_sets[b_idx]) >= threshold:
            return True
    return False


# ---------------------------------------------------------------------------
# Seed loading & targeted augmentation (Stage 1: prepare)
# ---------------------------------------------------------------------------

def _parse_json_field(val: Any) -> Any:
    if isinstance(val, str):
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return val
    return val


def load_seed_records(seed_file: Path) -> List[Dict[str, Any]]:
    """Load xLAM-60k style JSON or JSONL into normalized records."""
    if seed_file.suffix == ".jsonl":
        raw_items = [json.loads(line) for line in seed_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        raw_items = json.loads(seed_file.read_text(encoding="utf-8"))

    records: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_items):
        query = str(item.get("query") or item.get("question") or "").strip()
        tools = _parse_json_field(item.get("tools", []))
        answers = _parse_json_field(item.get("answers", item.get("ground_truth", [])))
        if not query or not isinstance(tools, list) or not isinstance(answers, list):
            continue
        norm_answers = []
        for ans in answers:
            if isinstance(ans, dict) and "name" in ans:
                args = _parse_json_field(ans.get("arguments", {}))
                if isinstance(args, dict):
                    norm_answers.append({"name": str(ans["name"]), "arguments": args})
        if not norm_answers:
            continue
        records.append({
            "seed_id": str(item.get("id", f"seed_{idx}")),
            "query": query,
            "tools": tools,
            "ground_truth": norm_answers,
        })
    return records


def build_global_tool_pool(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen: Dict[str, Dict[str, Any]] = {}
    for rec in records:
        for t in rec["tools"]:
            fn = t.get("function", t) if isinstance(t, dict) else {}
            name = fn.get("name")
            if isinstance(name, str) and name not in seen:
                seen[name] = t
    return list(seen.values())


def pick_similar_distractors(
    query: str,
    exclude_names: Set[str],
    tool_pool: List[Dict[str, Any]],
    k: int,
    rng: random.Random,
    prefer_similar: bool = True,
) -> List[Dict[str, Any]]:
    """Pick k distractor tools not in exclude_names, optionally ranked by token overlap."""
    candidates = [
        t for t in tool_pool
        if (t.get("function", t).get("name") if isinstance(t, dict) else None) not in exclude_names
    ]
    if not candidates or k <= 0:
        return []
    sample_pool = rng.sample(candidates, min(len(candidates), max(k * 12, 60)))
    if not prefer_similar:
        return sample_pool[:k]

    q_toks = token_set(query)
    scored = []
    for t in sample_pool:
        fn = t.get("function", t)
        desc = f"{fn.get('name', '')} {fn.get('description', '')}"
        score = jaccard(q_toks, token_set(desc))
        scored.append((score, rng.random(), t))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [x[2] for x in scored[:k]]


def _tool_name(t: Dict[str, Any]) -> str:
    return str(t.get("function", t).get("name", ""))


def make_multi_distractor_sample(
    rec: Dict[str, Any], tool_pool: List[Dict[str, Any]], rng: random.Random, idx: int
) -> Dict[str, Any]:
    existing_names = {_tool_name(t) for t in rec["tools"]}
    distractors = pick_similar_distractors(
        rec["query"], existing_names, tool_pool, k=rng.randint(3, 5), rng=rng, prefer_similar=True
    )
    tools = list(rec["tools"]) + distractors
    rng.shuffle(tools)
    return {
        "sample_id": f"rft_multi_{idx}",
        "category": "e4_e2_multi_distractor",
        "query": rec["query"],
        "tools": tools,
        "ground_truth": rec["ground_truth"],
    }


def make_pseudo_irrelevance_sample(
    rec: Dict[str, Any], tool_pool: List[Dict[str, Any]], rng: random.Random, idx: int
) -> Dict[str, Any]:
    gt_names = {c["name"] for c in rec["ground_truth"]}
    remaining = [t for t in rec["tools"] if _tool_name(t) not in gt_names]
    exclude = gt_names | {_tool_name(t) for t in remaining}
    needed = max(2, 4 - len(remaining))
    distractors = pick_similar_distractors(
        rec["query"], exclude, tool_pool, k=needed, rng=rng, prefer_similar=True
    )
    tools = remaining + distractors
    rng.shuffle(tools)
    return {
        "sample_id": f"rft_irrel_{idx}",
        "category": "e6_pseudo_irrelevance",
        "query": rec["query"],
        "tools": tools,
        "ground_truth": [],
    }


def make_parallel_sample(
    rec_a: Dict[str, Any], rec_b: Dict[str, Any], rng: random.Random, idx: int
) -> Dict[str, Any]:
    if len(rec_a["ground_truth"]) >= 2:
        return {
            "sample_id": f"rft_par_{idx}",
            "category": "e5_parallel_guard",
            "query": rec_a["query"],
            "tools": rec_a["tools"],
            "ground_truth": rec_a["ground_truth"],
        }
    merged_tools_map: Dict[str, Dict[str, Any]] = {}
    for t in list(rec_a["tools"]) + list(rec_b["tools"]):
        merged_tools_map[_tool_name(t)] = t
    merged_tools = list(merged_tools_map.values())
    rng.shuffle(merged_tools)
    return {
        "sample_id": f"rft_par_{idx}",
        "category": "e5_parallel_guard",
        "query": f"{rec_a['query']} Also, {rec_b['query'][0].lower() + rec_b['query'][1:]}",
        "tools": merged_tools,
        "ground_truth": list(rec_a["ground_truth"]) + list(rec_b["ground_truth"]),
    }


def run_prepare(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    out_dir = Path(args.output_dir)
    heldout_dir = Path(args.heldout_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    heldout_dir.mkdir(parents=True, exist_ok=True)

    print(f"[prepare] Loading BFCL-v3 fingerprints from {args.bfcl_fingerprints}...")
    bfcl_hashes, bfcl_ngrams = load_bfcl_fingerprints(Path(args.bfcl_fingerprints))

    print(f"[prepare] Loading seed pool from {args.seed_file}...")
    raw_records = load_seed_records(Path(args.seed_file))

    clean_records: List[Dict[str, Any]] = []
    leaked_count = 0
    seen_queries: Set[str] = set()
    for rec in raw_records:
        q_hash = hashlib.sha256(normalize_text(rec["query"]).encode("utf-8")).hexdigest()
        if q_hash in seen_queries:
            continue
        if is_leaked(rec["query"], bfcl_hashes, bfcl_ngrams, threshold=args.leak_threshold):
            leaked_count += 1
            continue
        seen_queries.add(q_hash)
        clean_records.append(rec)

    print(
        f"[prepare] Loaded {len(raw_records)} raw seeds -> removed {leaked_count} BFCL-leaked "
        f"-> {len(clean_records)} clean unique seeds."
    )
    if len(clean_records) < args.heldout_size + 20:
        raise ValueError("Not enough clean seed records after deduplication.")

    rng.shuffle(clean_records)
    tool_pool = build_global_tool_pool(clean_records)

    # Split Held-out pool first so it is strictly disjoint from all training sets
    heldout_raw = clean_records[: args.heldout_size]
    train_pool = clean_records[args.heldout_size :]

    # Build balanced Held-out validation set (25% each category)
    q = args.heldout_size // 4
    heldout_items: List[Dict[str, Any]] = []
    for i, r in enumerate(heldout_raw[:q]):
        heldout_items.append({
            "sample_id": f"heldout_single_{i}",
            "category": "e4_single_complex",
            "query": r["query"],
            "tools": r["tools"],
            "ground_truth": r["ground_truth"],
        })
    for i, r in enumerate(heldout_raw[q : 2 * q]):
        item = make_multi_distractor_sample(r, tool_pool, rng, i)
        item["sample_id"] = f"heldout_multi_{i}"
        heldout_items.append(item)
    for i, r in enumerate(heldout_raw[2 * q : 3 * q]):
        item = make_pseudo_irrelevance_sample(r, tool_pool, rng, i)
        item["sample_id"] = f"heldout_irrel_{i}"
        heldout_items.append(item)
    par_slice = heldout_raw[3 * q :]
    for i in range(q):
        a = par_slice[i % len(par_slice)]
        b = par_slice[(i + 1) % len(par_slice)]
        item = make_parallel_sample(a, b, rng, i)
        item["sample_id"] = f"heldout_par_{i}"
        heldout_items.append(item)

    heldout_path = heldout_dir / f"heldout_balanced_{len(heldout_items)}.jsonl"
    _write_jsonl(heldout_path, heldout_items)

    # 1) Raw Distillation Control Prompt Pool (un-augmented xLAM, matched size)
    raw_train_sample = [
        {
            "sample_id": f"raw_distill_{i}",
            "category": "raw_distill",
            "query": r["query"],
            "tools": r["tools"],
            "ground_truth": r["ground_truth"],
        }
        for i, r in enumerate(train_pool[: args.train_size])
    ]
    raw_prompts_path = out_dir / f"prompts_distill_raw_{len(raw_train_sample)}.jsonl"
    _write_jsonl(raw_prompts_path, raw_train_sample)

    # 2) Targeted RFT Prompt Pool (45% multi-distractor / 25% pseudo-irrel / 20% single / 10% parallel)
    n_multi = int(args.train_size * DEFAULT_RFT_RATIOS["e4_e2_multi_distractor"])
    n_irrel = int(args.train_size * DEFAULT_RFT_RATIOS["e6_pseudo_irrelevance"])
    n_single = int(args.train_size * DEFAULT_RFT_RATIOS["e4_single_complex"])
    n_par = args.train_size - n_multi - n_irrel - n_single

    # Prefer richer multi-argument samples for single-tool E4 pool
    rich_sorted = sorted(
        train_pool,
        key=lambda r: sum(len(c.get("arguments", {})) for c in r["ground_truth"]),
        reverse=True,
    )
    rft_items: List[Dict[str, Any]] = []
    for i in range(n_single):
        r = rich_sorted[i % len(rich_sorted)]
        rft_items.append({
            "sample_id": f"rft_single_{i}",
            "category": "e4_single_complex",
            "query": r["query"],
            "tools": r["tools"],
            "ground_truth": r["ground_truth"],
        })

    cursor = n_single
    for i in range(n_multi):
        r = train_pool[(cursor + i) % len(train_pool)]
        rft_items.append(make_multi_distractor_sample(r, tool_pool, rng, i))
    cursor += n_multi
    for i in range(n_irrel):
        r = train_pool[(cursor + i) % len(train_pool)]
        rft_items.append(make_pseudo_irrelevance_sample(r, tool_pool, rng, i))
    cursor += n_irrel
    for i in range(n_par):
        a = train_pool[(cursor + 2 * i) % len(train_pool)]
        b = train_pool[(cursor + 2 * i + 1) % len(train_pool)]
        rft_items.append(make_parallel_sample(a, b, rng, i))

    # Final anti-leakage assertion on every generated training prompt
    for item in raw_train_sample + rft_items:
        assert not is_leaked(item["query"], bfcl_hashes, bfcl_ngrams, threshold=args.leak_threshold), (
            f"Leakage assertion failed on {item['sample_id']}"
        )

    rng.shuffle(rft_items)
    rft_prompts_path = out_dir / f"prompts_rft_targeted_{len(rft_items)}.jsonl"
    _write_jsonl(rft_prompts_path, rft_items)

    print(f"[prepare] Saved Held-out val set : {heldout_path} ({len(heldout_items)} rows)")
    print(f"[prepare] Saved Raw Distill pool : {raw_prompts_path} ({len(raw_train_sample)} rows)")
    print(f"[prepare] Saved Targeted RFT pool: {rft_prompts_path} ({len(rft_items)} rows)")
    print(f"[prepare] Targeted category mix  : {dict(Counter(x['category'] for x in rft_items))}")


# ---------------------------------------------------------------------------
# Teacher API rollout with resumable cache (Stage 2: rollout)
# ---------------------------------------------------------------------------

def _load_dotenv_if_present(env_path: Path = Path(".env")) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def build_user_prompt(query: str, tools: List[Dict[str, Any]]) -> str:
    tools_str = json.dumps(tools, ensure_ascii=False, indent=2)
    return f"Available tools:\n```json\n{tools_str}\n```\n\nUser request:\n{query}"


def call_deepseek_once(
    api_key: str,
    base_url: str,
    model: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
    max_retries: int = 4,
) -> str:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_RFT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    data = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    for attempt in range(max_retries):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            msg = body["choices"][0]["message"]
            reasoning = msg.get("reasoning_content") or ""
            content = msg.get("content") or ""
            if reasoning and "<think>" not in content:
                return f"<think>\n{reasoning.strip()}\n</think>\n{content.strip()}"
            return content.strip()
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
            if attempt == max_retries - 1:
                raise RuntimeError(f"DeepSeek API failed after {max_retries} attempts: {exc}") from exc
            time.sleep(2.0 * (attempt + 1))
    return ""


def run_rollout(args: argparse.Namespace) -> None:
    _load_dotenv_if_present()
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
    if not api_key:
        raise EnvironmentError("DEEPSEEK_API_KEY is not set. Fill it in .env or export it first.")

    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prompts = _read_jsonl(in_path)
    done_ids: Set[str] = set()
    if out_path.exists():
        for row in _read_jsonl(out_path):
            done_ids.add(str(row["sample_id"]))
    pending = [p for p in prompts if str(p["sample_id"]) not in done_ids]
    print(f"[rollout] Total: {len(prompts)} | Already cached: {len(done_ids)} | Pending: {len(pending)}")

    def _process_one(item: Dict[str, Any]) -> Dict[str, Any]:
        user_prompt = build_user_prompt(item["query"], item["tools"])
        trajectories: List[str] = []
        for _ in range(args.n_samples):
            resp = call_deepseek_once(
                api_key=api_key,
                base_url=base_url,
                model=args.model,
                user_prompt=user_prompt,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
            )
            trajectories.append(resp)
        return {**item, "trajectories": trajectories}

    completed = 0
    with out_path.open("a", encoding="utf-8") as fout:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_process_one, p) for p in pending]
            for fut in as_completed(futs):
                result = fut.result()
                fout.write(json.dumps(result, ensure_ascii=False) + "\n")
                fout.flush()
                completed += 1
                if completed % 25 == 0 or completed == len(pending):
                    print(f"[rollout] Progress: {completed}/{len(pending)}")


# ---------------------------------------------------------------------------
# 3-Layer RFT Filtering & ms-swift Export (Stage 3: filter)
# ---------------------------------------------------------------------------

def _normalize_value(val: Any) -> Any:
    if isinstance(val, str):
        return val.strip().lower()
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, list):
        return [_normalize_value(v) for v in val]
    if isinstance(val, dict):
        return {k: _normalize_value(v) for k, v in sorted(val.items())}
    return val


def _canonical_call(call: Dict[str, Any]) -> str:
    norm = {
        "name": str(call["name"]).replace(".", "_").strip(),
        "arguments": _normalize_value(call.get("arguments", {})),
    }
    return json.dumps(norm, sort_keys=True, ensure_ascii=False)


def _check_schema_strict(call: Dict[str, Any], schema_map: Dict[str, Dict[str, Any]]) -> bool:
    name = str(call["name"]).replace(".", "_")
    if name not in schema_map:
        return False
    params = schema_map[name].get("parameters", {})
    if not isinstance(params, dict):
        return True
    props = params.get("properties", params) if isinstance(params.get("properties"), dict) else {}
    required = params.get("required", [])
    args = call.get("arguments", {})
    if not isinstance(args, dict):
        return False
    if isinstance(required, list) and any(r not in args for r in required):
        return False
    if props and any(k not in props for k in args):
        return False
    return True


def _has_repetition_loop(text: str, window: int = 40, repeat_threshold: int = 3) -> bool:
    if len(text) < window * repeat_threshold:
        return False
    chunks = [text[i : i + window] for i in range(0, len(text) - window, window // 2)]
    counts = Counter(chunks)
    return any(c >= repeat_threshold for c in counts.values())


def layer1_hard_verify(
    response: str, tools: List[Dict[str, Any]], ground_truth: List[Dict[str, Any]]
) -> Tuple[bool, str]:
    """Layer 1: Strict JSON / Schema / AST verification."""
    if not response or not response.strip():
        return False, "empty"

    stripped = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).strip()
    if "<think>" in stripped or "</think>" in stripped:
        return False, "unclosed_think"

    # Abstention / irrelevance case
    if len(ground_truth) == 0:
        if "<tool_call>" in stripped or "</tool_call>" in stripped:
            return False, "over_called_on_irrelevance"
        if len(stripped) < 8:
            return False, "empty_refusal"
        return True, "ok_abstention"

    # Tool-calling case
    matches = TOOL_CALL_RE.findall(stripped)
    if not matches:
        return False, "missing_tool_call"

    pred_calls: List[Dict[str, Any]] = []
    for m in matches:
        try:
            obj = json.loads(m)
        except json.JSONDecodeError:
            return False, "invalid_json"
        if not isinstance(obj, dict) or "name" not in obj or not isinstance(obj.get("arguments"), dict):
            return False, "malformed_call_obj"
        pred_calls.append(obj)

    schema_map = {_tool_name(t).replace(".", "_"): t.get("function", t) for t in tools}
    for c in pred_calls:
        if not _check_schema_strict(c, schema_map):
            return False, "schema_violation"

    if Counter(_canonical_call(c) for c in pred_calls) != Counter(_canonical_call(c) for c in ground_truth):
        return False, "ast_mismatch"

    return True, "ok_tool_call"


def layer2_process_clean(response: str, max_think_chars: int) -> Tuple[bool, str]:
    """Layer 2: Reasoning length, repetition loop, and leakage hygiene."""
    think_match = THINK_RE.search(response)
    if not think_match:
        return False, "missing_think"
    think_body = think_match.group(1).strip()
    if len(think_body) < 10:
        return False, "think_too_short"
    if len(think_body) > max_think_chars:
        return False, "think_too_long"
    if _has_repetition_loop(think_body):
        return False, "repetition_loop"
    lower = think_body.lower()
    if any(bad in lower for bad in ("teacher model", "as deepseek", "ground truth")):
        return False, "meta_leakage"
    return True, "ok"


def run_filter(args: argparse.Namespace) -> None:
    rollouts = _read_jsonl(Path(args.input))
    reject_reasons: Counter = Counter()
    kept_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for row in rollouts:
        valid_candidates: List[str] = []
        for traj in row.get("trajectories", []):
            ok1, r1 = layer1_hard_verify(traj, row["tools"], row["ground_truth"])
            if not ok1:
                reject_reasons[f"L1:{r1}"] += 1
                continue
            ok2, r2 = layer2_process_clean(traj, max_think_chars=args.max_think_chars)
            if not ok2:
                reject_reasons[f"L2:{r2}"] += 1
                continue
            valid_candidates.append(traj)

        if not valid_candidates:
            reject_reasons["ALL_REJECTED"] += 1
            continue

        # Pick the shortest, cleanest verified trajectory for small-model SFT digestibility
        best_traj = min(valid_candidates, key=len)
        swift_record = {
            "sample_id": row["sample_id"],
            "category": row.get("category", "unknown"),
            "tools": row["tools"],
            "ground_truth": row["ground_truth"],
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_RFT},
                {"role": "user", "content": build_user_prompt(row["query"], row["tools"])},
                {"role": "assistant", "content": best_traj},
            ],
        }
        kept_by_cat[swift_record["category"]].append(swift_record)

    final_rows: List[Dict[str, Any]] = []
    for cat_rows in kept_by_cat.values():
        final_rows.extend(cat_rows)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_path, final_rows)

    retention = (len(final_rows) / len(rollouts) * 100.0) if rollouts else 0.0
    print(f"[filter] Input questions : {len(rollouts)}")
    print(f"[filter] Retained (RFT)  : {len(final_rows)} ({retention:.1f}%)")
    print(f"[filter] By category     : { {k: len(v) for k, v in kept_by_cat.items()} }")
    print(f"[filter] Reject breakdown: {dict(reject_reasons.most_common(10))}")
    print(f"[filter] Exported ms-swift dataset to: {out_path}")


# ---------------------------------------------------------------------------
# IO helpers & CLI
# ---------------------------------------------------------------------------

def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU-only RFT dataset builder & 3-layer filter.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="Anti-leakage dedup + Held-out split + prompt pools.")
    p_prep.add_argument("--seed-file", required=True, help="Path to raw xLAM/ToolACE JSON/JSONL.")
    p_prep.add_argument("--bfcl-fingerprints", required=True, help="Path to BFCL-v3 fingerprint JSON.")
    p_prep.add_argument("--output-dir", default="data/processed")
    p_prep.add_argument("--heldout-dir", default="data/heldout")
    p_prep.add_argument("--train-size", type=int, default=3000)
    p_prep.add_argument("--heldout-size", type=int, default=600)
    p_prep.add_argument("--leak-threshold", type=float, default=0.65)
    p_prep.add_argument("--seed", type=int, default=42)

    p_roll = sub.add_parser("rollout", help="Resumable DeepSeek API trajectory sampling.")
    p_roll.add_argument("--input", required=True)
    p_roll.add_argument("--output", required=True)
    p_roll.add_argument("--model", default="deepseek-reasoner")
    p_roll.add_argument("--n-samples", type=int, default=4)
    p_roll.add_argument("--temperature", type=float, default=0.7)
    p_roll.add_argument("--max-tokens", type=int, default=1024)
    p_roll.add_argument("--workers", type=int, default=8)

    p_flt = sub.add_parser("filter", help="3-layer RFT filtering & ms-swift JSONL export.")
    p_flt.add_argument("--input", required=True)
    p_flt.add_argument("--output", required=True)
    p_flt.add_argument("--max-think-chars", type=int, default=1800)

    args = parser.parse_args()
    if args.cmd == "prepare":
        run_prepare(args)
    elif args.cmd == "rollout":
        run_rollout(args)
    elif args.cmd == "filter":
        run_filter(args)


if __name__ == "__main__":
    main()