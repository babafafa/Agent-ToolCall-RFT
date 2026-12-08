#!/usr/bin/env bash
# ==============================================================================
# Environment: AutoDL 32GB/48GB GPU or MI300X-GPU (ms-swift >= 3.x / 4.x)
# Path:        configs/sft/run_sft_v1_ablation.sh
# Description: Single-variable SFT v1 data ablation from Qwen/Qwen3-4B-Base:
#                - MODE=raw : Raw distillation control (1,543 rows, 0% abstention)
#                - MODE=rft : Targeted 3-layer RFT set (1,595 rows, 31% abstention)
#              Unlocks `embed_tokens` and `lm_head` to train special control tokens
#              (<think>, </think>, <tool_call>, </tool_call>, <|im_end|>) from Base
#              and aligns 100% with vLLM online inference via `--agent_template hermes`.
#
# Usage:
#   MODE=raw bash configs/sft/run_sft_v1_ablation.sh
#   MODE=rft bash configs/sft/run_sft_v1_ablation.sh
# ==============================================================================

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$PROJECT_ROOT"

MODE="${MODE:-rft}"
DATE_TAG="${DATE_TAG:-20261128}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-4B-Base}"
PER_DEVICE_BS="${PER_DEVICE_BS:-2}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"

if [[ "$MODE" == "raw" ]]; then
  DATASET="data/processed/xlam_raw_hermes.jsonl"
  EXP_ID="sft_qwen3_4b_distill_raw_${DATE_TAG}"
elif [[ "$MODE" == "rft" ]]; then
  DATASET="data/processed/xlam_rft_hermes.jsonl"
  EXP_ID="sft_qwen3_4b_rft_hermes_emb_${DATE_TAG}"
else
  echo "[ERROR] Unknown MODE='$MODE' (expected 'raw' or 'rft')." >&2
  exit 1
fi

OUTPUT_DIR="outputs/checkpoints/${EXP_ID}"
mkdir -p "$OUTPUT_DIR" "outputs/logs"

echo "[SFT v1] EXP_ID=${EXP_ID} | DATASET=${DATASET} | MODEL=${BASE_MODEL}"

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
