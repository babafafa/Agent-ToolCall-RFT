#!/usr/bin/env bash
# ==============================================================================
# Environment: AutoDL 48GB GPU or MI300X-GPU (ms-swift + vLLM Colocate)
# Path:        configs/grpo/run_grpo_ablation.sh
# Description: Single-variable GRPO reward ablation on the 373 DAPO `pass@4`
#              hard-boundary dataset (`data/processed/grpo_hard_boundary_v4.jsonl`)
#              starting from merged SFT v2 Clean checkpoint:
#                - REWARD_FUNC=tool_soft_gated_reward (GRPO v5 main: 81.44% Micro)
#                - REWARD_FUNC=tool_gated_reward      (GRPO v4 hard-E4: 80.75% Micro)
#                - REWARD_FUNC=tool_linear_reward     (Linear sum ablation control)
#
# Usage:
#   SFT_MERGED_DIR=outputs/checkpoints/merged_sft_v2_clean_20261129 \
#   REWARD_FUNC=tool_soft_gated_reward \
#   bash configs/grpo/run_grpo_ablation.sh
# ==============================================================================

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$PROJECT_ROOT"

SFT_MERGED_DIR="${SFT_MERGED_DIR:-outputs/checkpoints/merged_sft_v2_clean_20261129}"
DATASET="${DATASET:-data/processed/grpo_hard_boundary_v4.jsonl}"
REWARD_FUNC="${REWARD_FUNC:-tool_soft_gated_reward}"
DATE_TAG="${DATE_TAG:-20261130}"

case "$REWARD_FUNC" in
  tool_soft_gated_v2_reward)
    TAG="v6_e4_disciplined"
    ;;
  tool_soft_gated_reward)
    TAG="v5_soft_gated"
    ;;
  tool_gated_reward)
    TAG="v4_hard_boundary"
    ;;
  tool_linear_reward)
    TAG="ctrl_linear_rm"
    ;;
  *)
    echo "[ERROR] Unsupported REWARD_FUNC='$REWARD_FUNC'." >&2
    exit 1
    ;;
esac

EXP_ID="${EXP_ID:-grpo_qwen3_4b_${TAG}_${DATE_TAG}}"
OUTPUT_DIR="outputs/checkpoints/${EXP_ID}"
mkdir -p "$OUTPUT_DIR" "outputs/logs"

echo "[GRPO] EXP_ID=${EXP_ID} | REWARD=${REWARD_FUNC} | DATASET=${DATASET}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" swift rlhf \
  --rlhf_type grpo \
  --model "$SFT_MERGED_DIR" \
  --dataset "$DATASET" \
  --external_plugins plugins/grpo_tool_reward.py \
  --reward_funcs "$REWARD_FUNC" \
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
  --max_steps 120 \
  --save_steps 40 \
  --save_total_limit 2 \
  --logging_steps 1 \
  --log_completions true \
  --split_dataset_ratio 0 \
  --use_vllm true \
  --vllm_mode colocate \
  --vllm_gpu_memory_utilization 0.35 \
  --vllm_max_model_len 4096 \
  --output_dir "$OUTPUT_DIR"
