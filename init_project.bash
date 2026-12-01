#!/usr/bin/env bash
# Environment: CPU-only (Local or ModelScope free CPU Notebook)
# Description: Initialize project directory layout, .gitignore, .env.example,
#              and reports/experiments.md according to AGENTS.md.
# Usage: bash init_project.sh [PROJECT_ROOT]

set -euo pipefail

PROJECT_ROOT="${1:-.}"
mkdir -p "$PROJECT_ROOT"
cd "$PROJECT_ROOT"

echo "[1/4] Creating directories defined in AGENTS.md..."
DIRS=(
  "configs/sft"
  "configs/grpo"
  "configs/eval"
  "data/raw"
  "data/processed"
  "data/heldout"
  "data/eval_locked"
  "plugins"
  "scripts/data"
  "scripts/analysis"
  "scripts/smoke"
  "tests"
  "outputs/checkpoints"
  "outputs/eval"
  "outputs/logs"
  "reports"
)

for dir in "${DIRS[@]}"; do
  mkdir -p "$dir"
  # Keep empty tracked directories visible to git where appropriate
  if [[ "$dir" != outputs/* && "$dir" != "data/raw" && "$dir" != "data/eval_locked" ]]; then
    touch "$dir/.gitkeep"
  fi
done

echo "[2/4] Writing .gitignore (if not exists)..."
if [[ ! -f ".gitignore" ]]; then
  cat << 'EOF' > .gitignore
# Secrets & environment variables
.env
.env.*
!.env.example

# Model weights & checkpoints (never commit to git)
outputs/checkpoints/
*.safetensors
*.bin
*.pt
*.pth
*.ckpt
*.gguf

# Large raw / locked datasets & caches
data/raw/
data/eval_locked/*.json
data/eval_locked/*.jsonl
*.parquet
.cache/
wandb/
swanlab/

# Eval logs & temporary artifacts
outputs/eval/
outputs/logs/

# Python & Jupyter
__pycache__/
*.py[cod]
.pytest_cache/
.ipynb_checkpoints/
.venv/
venv/
EOF
else
  echo "  -> .gitignore already exists, skipping."
fi

echo "[3/4] Writing .env.example (if not exists)..."
if [[ ! -f ".env.example" ]]; then
  cat << 'EOF' > .env.example
# Copy this file to .env and fill in your real keys (never commit .env)

# DeepSeek official API (used offline on local/CPU for teacher rollouts)
DEEPSEEK_API_KEY=your_deepseek_api_key_here
DEEPSEEK_BASE_URL=https://api.deepseek.com

# ModelScope token (used to download gated models or push private checkpoints)
MODELSCOPE_API_TOKEN=your_modelscope_token_here

# Optional experiment tracking
WANDB_API_KEY=
EOF
else
  echo "  -> .env.example already exists, skipping."
fi

echo "[4/4] Writing reports/experiments.md template (if not exists)..."
if [[ ! -f "reports/experiments.md" ]]; then
  cat << 'EOF' > reports/experiments.md
# 实验主台账（BFCL-v3 Agent 工具调用后训练）

> 所有实验严格按 `AGENTS.md` 命名：`<stage>_<model>_<tag>_<YYYYMMDD>`，并使用 `configs/eval/bfcl_v3_locked.yaml` 统一评测。

## 1. 核心消融与主指标对比表

| EXP_ID | 阶段 | 数据集 / 奖励配置 | Simple | Multiple | Parallel | Parallel Multi | Live Simple | Live Multi | Irrelevance | Live Irrel | Overall | 关键发现与异常记录 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `base_qwen3_4b_bfcl_YYYYMMDD` | Baseline (Base) | 零样本起点 | - | - | - | - | - | - | - | - | - | 预期 E1 格式错占主导 |
| `ref_qwen3_4b_nothink_YYYYMMDD` | 参照基线 (Instruct) | 官方非思考版 | - | - | - | - | - | - | - | - | - | 4B 同尺寸参照线 |
| `sft_qwen3_4b_distill_raw_YYYYMMDD` | Baseline SFT | 普通蒸馏集 | - | - | - | - | - | - | - | - | - | 过格式关后做 E2–E6 归因 |
| `sft_qwen3_4b_rft_balanced_YYYYMMDD` | RFT SFT | 短板扩题+三层清洗 | - | - | - | - | - | - | - | - | - | 对比普通蒸馏净增益 |
| `grpo_qwen3_4b_linear_rm_YYYYMMDD` | GRPO 对照 | 线性加权奖励 | - | - | - | - | - | - | - | - | - | 观察奖励稀释现象 |
| `grpo_qwen3_4b_gated_rm_YYYYMMDD` | GRPO 主实验 | 门控主奖励+拒答重罚 | - | - | - | - | - | - | - | - | - | 记录 Call Rate 与长度曲线 |

## 2. 错题归因分布（E1–E6）

| EXP_ID | E1_FORMAT | E2_TOOL_SEL | E3_SCHEMA | E4_ARG_VAL | E5_PARALLEL | E6_OVER_CALL | 备注 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `sft_qwen3_4b_distill_raw_YYYYMMDD` | - | - | - | - | - | - | 锁定 Top 2–3 能力短板 |
| `grpo_qwen3_4b_gated_rm_YYYYMMDD` | - | - | - | - | - | - | 验证目标短板显著下降 |

## 3. 可迁移经验结论与踩坑复盘

- **数据与 RFT**：
- **GRPO 奖励设计与 Reward Hacking**：
- **模型缩放（4B vs 8B）**：
EOF
else
  echo "  -> reports/experiments.md already exists, skipping."
fi

echo "Done! Next steps:"
echo "  1. Place AGENTS.md at project root."
echo "  2. Place bfcl_v3_locked.yaml into configs/eval/bfcl_v3_locked.yaml."
echo "  3. Copy .env.example to .env and fill in API keys (never commit .env)."