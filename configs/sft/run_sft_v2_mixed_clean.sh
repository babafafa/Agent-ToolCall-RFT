#!/usr/bin/env bash
# ==============================================================================
# Environment: AutoDL 32GB/48GB GPU or MI300X-GPU (ms-swift >= 3.x / 4.x)
# Path:        configs/sft/run_sft_v2_mixed_clean.sh
# Description: Train SFT v2 Clean (3,390 cross-domain multi-distractor Hermes +
#              xLAM samples with sanitized <think> traces) from Qwen/Qwen3-4B-Base.
#              Produces the 80.95% Micro / 83.74% Macro base checkpoint used for
#              Phase-2 DAPO hard-boundary mining and GRPO v4/v5.
#
# Usage:
#   bash configs/sft/run_sft_v2_mixed_clean.sh
# ==============================================================================

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$PROJECT_ROOT"

DATE_TAG="${DATE_TAG:-20261129}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-4B-Base}"
DATASET="${DATASET:-data/processed/sft_v2_mixed_hermes_clean.jsonl}"
EXP_ID="${EXP_ID:-sft_qwen3_4b_v2_mixed_clean_${DATE_TAG}}"
OUTPUT_DIR="outputs/checkpoints/${EXP_ID}"
PER_DEVICE_BS="${PER_DEVICE_BS:-2}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"

mkdir -p "$OUTPUT_DIR" "outputs/logs"

echo "[SFT v2 Clean] EXP_ID=${EXP_ID} | DATASET=${DATASET} | MODEL=${BASE_MODEL}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" swift sft \
  --model "$BASE_MODEL" \
  --tuner_type lora \
  --lora_rank 32 \
  --lora_alpha 64 \
  --target_modules all-linear \
  --modules_to_save embed_tokens lm_head \
  --agent_template hermes \
  --dataset "$DATASET" \
  --split_dataset_ratio 0.05 \
  --torch_dtype bfloat16 \
  --num_train_epochs 2 \
  --per_device_train_batch_size "$PER_DEVICE_BS" \
  --gradient_accumulation_steps "$GRAD_ACCUM" \
  --learning_rate 1e-4 \
  --warmup_ratio 0.05 \
  --max_length 4096 \
  --gradient_checkpointing true \
  --eval_steps 50 \
  --save_steps 100 \
  --save_total_limit 2 \
  --logging_steps 10 \
  --seed 42 \
  --output_dir "$OUTPUT_DIR"
