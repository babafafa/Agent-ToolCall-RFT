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
