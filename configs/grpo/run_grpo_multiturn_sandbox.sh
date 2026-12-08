#!/usr/bin/env bash
# ==============================================================================
# Environment: AutoDL 48GB GPU or MI300X-GPU (ms-swift + vLLM Colocate)
# Path:        configs/grpo/run_grpo_multiturn_sandbox.sh
# Description: Multi-Turn Schema-Sandbox Self-Correction GRPO (`GRPO v6`).
#              Mixes single-turn hard-boundary prompts (`grpo_hard_boundary_v4.jsonl`)
#              with 2nd-turn sandbox error-recovery prompts (`grpo_v6_sandbox_self_correct.jsonl`)
#              and scores rollouts via `tool_multiturn_sandbox_reward` (1.0 for 1-shot
#              exact call, 0.75 for 2nd-turn sandbox error recovery, E4 enum/optional
#              discipline enforced).
#
# Usage:
#   SFT_MERGED_DIR=outputs/checkpoints/merged_sft_v3_multiturn \
#   bash configs/grpo/run_grpo_multiturn_sandbox.sh
# ==============================================================================

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$PROJECT_ROOT"

SFT_MERGED_DIR="${SFT_MERGED_DIR:-outputs/checkpoints/merged_sft_v3_multiturn}"
DATE_TAG="${DATE_TAG:-20261208}"
EXP_ID="${EXP_ID:-grpo_qwen3_4b_v6_multiturn_sandbox_${DATE_TAG}}"
OUTPUT_DIR="outputs/checkpoints/${EXP_ID}"
mkdir -p "$OUTPUT_DIR" "outputs/logs"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "[GRPO v6 Multi-Turn Sandbox] EXP_ID=${EXP_ID} | MODEL=${SFT_MERGED_DIR}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" swift rlhf \
  --rlhf_type grpo \
  --model "$SFT_MERGED_DIR" \
  --dataset data/processed/grpo_hard_boundary_v4.jsonl data/processed/grpo_v6_sandbox_self_correct.jsonl \
  --external_plugins plugins/grpo_tool_reward.py plugins/schema_sandbox.py \
  --reward_funcs tool_multiturn_sandbox_reward \
  --tuner_type lora \
  --lora_rank 32 \
  --lora_alpha 64 \
  --target_modules all-linear \
  --agent_template hermes \
  --enable_thinking true \
  --torch_dtype bfloat16 \
  --gradient_checkpointing true \
  --num_generations 8 \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 16 \
  --max_completion_length 1024 \
  --max_length 4096 \
  --temperature 0.9 \
  --beta 0.005 \
  --learning_rate 1e-5 \
  --warmup_ratio 0.05 \
  --max_steps 150 \
  --save_steps 50 \
  --save_total_limit 2 \
  --logging_steps 1 \
  --log_completions true \
  --split_dataset_ratio 0 \
  --use_vllm true \
  --vllm_mode colocate \
  --vllm_gpu_memory_utilization 0.35 \
  --vllm_max_model_len 4096 \
  --output_dir "$OUTPUT_DIR"
