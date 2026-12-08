#!/usr/bin/env bash
# ==============================================================================
# Environment: AutoDL 32GB/48GB GPU or MI300X-GPU (ms-swift >= 3.x / 4.x)
# Path:        configs/sft/run_sft_v3_multiturn.sh
# Description: Two-stage Multi-Turn & Schema Self-Correction SFT starting from
#              merged SFT v2 Clean (or Qwen3-4B-Base):
#                - STAGE=optimal : Train on `sft_v3_multiturn_optimal.jsonl`
#                  (Hermes `<tool_response>` chains + 2-turn missing-param
#                  clarification + single-turn replay anchor) with standard
#                  `--loss_scale default` (every assistant turn is optimal).
#                - STAGE=self_correct : Short refinement on
#                  `sft_v3_sandbox_self_correct.jsonl` strictly using
#                  `--loss_scale last_round` so ONLY the 2nd-turn recovery
#                  receives cross-entropy loss (never training Turn-1 mistakes!).
#
# Usage:
#   STAGE=optimal      bash configs/sft/run_sft_v3_multiturn.sh
#   STAGE=self_correct MODEL_PATH=outputs/checkpoints/merged_sft_v3_multiturn bash configs/sft/run_sft_v3_multiturn.sh
# ==============================================================================

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$PROJECT_ROOT"

STAGE="${STAGE:-optimal}"
DATE_TAG="${DATE_TAG:-20261208}"
MODEL_PATH="${MODEL_PATH:-outputs/checkpoints/merged_sft_v2_clean_20261129}"

if [[ "$STAGE" == "optimal" ]]; then
  DATASET="data/processed/sft_v3_multiturn_optimal.jsonl"
  LOSS_SCALE="default"
  EPOCHS="1"
  LR="5e-5"
  EXP_ID="sft_qwen3_4b_v3_multiturn_opt_${DATE_TAG}"
elif [[ "$STAGE" == "self_correct" ]]; then
  DATASET="data/processed/sft_v3_sandbox_self_correct.jsonl"
  LOSS_SCALE="last_round"
  EPOCHS="1"
  LR="2e-5"
  EXP_ID="sft_qwen3_4b_v3_sandbox_sc_${DATE_TAG}"
else
  echo "[ERROR] Unknown STAGE='$STAGE' (expected 'optimal' or 'self_correct')." >&2
  exit 1
fi

OUTPUT_DIR="outputs/checkpoints/${EXP_ID}"
mkdir -p "$OUTPUT_DIR" "outputs/logs"

echo "[SFT v3 Multi-Turn] STAGE=${STAGE} | LOSS_SCALE=${LOSS_SCALE} | EXP_ID=${EXP_ID}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" swift sft \
  --model "$MODEL_PATH" \
  --tuner_type lora \
  --lora_rank 32 \
  --lora_alpha 64 \
  --target_modules all-linear \
  --agent_template hermes \
  --loss_scale "$LOSS_SCALE" \
  --dataset "$DATASET" \
  --split_dataset_ratio 0.05 \
  --torch_dtype bfloat16 \
  --num_train_epochs "$EPOCHS" \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 8 \
  --learning_rate "$LR" \
  --warmup_ratio 0.05 \
  --max_length 4096 \
  --gradient_checkpointing true \
  --save_steps 50 \
  --save_total_limit 2 \
  --logging_steps 10 \
  --seed 42 \
  --output_dir "$OUTPUT_DIR"
