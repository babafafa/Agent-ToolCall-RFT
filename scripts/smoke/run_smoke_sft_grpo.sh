#!/usr/bin/env bash
# ==============================================================================
# Environment: AutoDL 32GB/48GB GPU or MI300X-GPU (Pre-full-run smoke check)
# Path:        scripts/smoke/run_smoke_sft_grpo.sh
# Description: Minimal GPU smoke test required by AGENTS.md Section 7.2 before
#              starting full SFT or GRPO runs:
#                1) Slice 50 verified samples into temporary smoke datasets;
#                2) Run 10-step SFT smoke (verifies embed_tokens/lm_head LoRA,
#                   Hermes template, VRAM headroom, and save_total_limit=2);
#                3) Run 5-step GRPO smoke (verifies external reward plugin
#                   `tool_soft_gated_reward` produces valid non-NaN rewards and
#                   vLLM Colocate runs without OOM).
#
# Usage:
#   STAGE=sft  bash scripts/smoke/run_smoke_sft_grpo.sh
#   STAGE=grpo SFT_MERGED_DIR=outputs/checkpoints/merged_sft_v2_clean_20261129 bash scripts/smoke/run_smoke_sft_grpo.sh
# ==============================================================================

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$PROJECT_ROOT"

STAGE="${STAGE:-sft}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-4B-Base}"
SFT_MERGED_DIR="${SFT_MERGED_DIR:-$BASE_MODEL}"
SMOKE_DIR="outputs/logs/smoke_data"
mkdir -p "$SMOKE_DIR" "outputs/checkpoints"

if [[ "$STAGE" == "sft" ]]; then
  head -n 50 data/processed/sft_v2_mixed_hermes_clean.jsonl > "${SMOKE_DIR}/sft_50.jsonl"
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" swift sft \
    --model "$BASE_MODEL" \
    --tuner_type lora \
    --lora_rank 32 \
    --lora_alpha 64 \
    --target_modules all-linear \
    --modules_to_save embed_tokens lm_head \
    --agent_template hermes \
    --dataset "${SMOKE_DIR}/sft_50.jsonl" \
    --torch_dtype bfloat16 \
    --max_steps 10 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 2 \
    --learning_rate 1e-4 \
    --max_length 4096 \
    --gradient_checkpointing true \
    --save_steps 5 \
    --save_total_limit 2 \
    --logging_steps 1 \
    --output_dir "outputs/checkpoints/smoke_sft_qwen3_4b"

elif [[ "$STAGE" == "grpo" ]]; then
  head -n 50 data/processed/grpo_hard_boundary_v4.jsonl > "${SMOKE_DIR}/grpo_50.jsonl"
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" swift rlhf \
    --rlhf_type grpo \
    --model "$SFT_MERGED_DIR" \
    --dataset "${SMOKE_DIR}/grpo_50.jsonl" \
    --external_plugins plugins/grpo_tool_reward.py \
    --reward_funcs tool_soft_gated_reward \
    --tuner_type lora \
    --lora_rank 32 \
    --lora_alpha 64 \
    --target_modules all-linear \
    --agent_template hermes \
    --enable_thinking true \
    --torch_dtype bfloat16 \
    --gradient_checkpointing true \
    --num_generations 4 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 2 \
    --max_completion_length 512 \
    --max_length 4096 \
    --max_steps 5 \
    --save_steps 5 \
    --save_total_limit 2 \
    --logging_steps 1 \
    --log_completions true \
    --use_vllm true \
    --vllm_mode colocate \
    --vllm_gpu_memory_utilization 0.35 \
    --vllm_max_model_len 4096 \
    --output_dir "outputs/checkpoints/smoke_grpo_qwen3_4b"
else
  echo "[ERROR] Unknown STAGE='$STAGE' (expected 'sft' or 'grpo')." >&2
  exit 1
fi
