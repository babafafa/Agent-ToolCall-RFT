#!/usr/bin/env python3
"""
Environment: CPU-only or GPU host (zero training cost, shard-by-shard streaming)
Path:        scripts/analysis/merge_model_soup.py
Description: Linear weight-space interpolation (Model Soup) between two merged
             HuggingFace/ModelScope `safetensors` checkpoints sharing the same
             base initialization (`W_soup = alpha * W_a + (1 - alpha) * W_b`).
             Used in Stage 8 to fuse complementary SFT v1 (decisive tool calling)
             and GRPO v4/v5 (strict abstention & schema discipline) into the
             85.33% Macro final checkpoint.

Usage:
    python scripts/analysis/merge_model_soup.py \
        --model-a outputs/checkpoints/merged_sft_v1_20261128 \
        --model-b outputs/checkpoints/merged_grpo_v4_20261129 \
        --alpha 0.5 \
        --output outputs/checkpoints/soup_qwen3_4b_sftv1_grpov4_20261130
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Dict


def merge_safetensors_soup(model_a: Path, model_b: Path, output_dir: Path, alpha: float = 0.5) -> None:
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")
    if not model_a.exists() or not model_b.exists():
        raise FileNotFoundError(f"Both model dirs must exist: {model_a} , {model_b}")

    import torch
    from safetensors.torch import load_file, save_file

    output_dir.mkdir(parents=True, exist_ok=True)

    # Copy tokenizer, config, generation_config, and index metadata from model_b
    for item in model_b.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors"):
            shutil.copy2(item, output_dir / item.name)

    shards_b = sorted(model_b.glob("*.safetensors"))
    if not shards_b:
        raise FileNotFoundError(f"No .safetensors shards found in {model_b}")

    # Build key -> shard map for model_a in case shard partitioning differs
    shards_a = sorted(model_a.glob("*.safetensors"))
    if not shards_a:
        raise FileNotFoundError(f"No .safetensors shards found in {model_a}")

    same_shard_names = [s.name for s in shards_a] == [s.name for s in shards_b]
    cache_a: Dict[str, torch.Tensor] = {}
    if not same_shard_names:
        for sa in shards_a:
            cache_a.update(load_file(str(sa), device="cpu"))

    for sb in shards_b:
        tensors_b = load_file(str(sb), device="cpu")
        tensors_a = load_file(str(model_a / sb.name), device="cpu") if same_shard_names else cache_a
        merged_shard: Dict[str, torch.Tensor] = {}

        for key, tb in tensors_b.items():
            if key not in tensors_a:
                raise KeyError(f"Parameter key '{key}' missing from model_a ({model_a})")
            ta = tensors_a[key]
            if ta.shape != tb.shape:
                raise ValueError(f"Shape mismatch on '{key}': {ta.shape} vs {tb.shape}")
            if tb.is_floating_point():
                blended = alpha * ta.to(torch.float32) + (1.0 - alpha) * tb.to(torch.float32)
                merged_shard[key] = blended.to(tb.dtype)
            else:
                merged_shard[key] = tb

        save_file(merged_shard, str(output_dir / sb.name), metadata={"format": "pt"})
        print(f"[soup] Merged shard: {sb.name} ({len(merged_shard)} tensors, alpha={alpha:.2f})")

    print(f"[soup] Successfully wrote Model Soup checkpoint to: {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Linear safetensors Model Soup merger.")
    parser.add_argument("--model-a", type=Path, required=True, help="First merged model directory (weight = alpha).")
    parser.add_argument("--model-b", type=Path, required=True, help="Second merged model directory (weight = 1-alpha).")
    parser.add_argument("--alpha", type=float, default=0.5, help="Interpolation weight for model-a (default: 0.5).")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for fused checkpoint.")
    args = parser.parse_args()

    merge_safetensors_soup(args.model_a, args.model_b, args.output, alpha=args.alpha)


if __name__ == "__main__":
    main()
