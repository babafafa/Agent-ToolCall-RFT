# Agent-ToolCall-RFT：基于 Qwen3-4B-Base 的工具调用后训练闭环（BFCL-v3）

从**零对话与零工具调用能力**的预训练基座 `Qwen/Qwen3-4B-Base` 出发，围绕权威函数调用基准 **BFCL-v3（8 个单轮核心子集，共 3,433 题）**，系统性构建 **“锁死评测 → E1–E6 瀑布归因 → 防泄漏靶向 RFT 数据工程 → SFT 格式/分布对齐 → DAPO 边界难例挖掘 + 软梯度门控 GRPO → 同源互补 Model Soup”** 的完整大模型后训练工程闭环。

- **全过程深度技术复盘文档**：[reports/project_full_review.md](reports/project_full_review.md)
- **实验主台账与 E1–E6 消融矩阵**：[reports/experiments.md](reports/experiments.md)
- **项目工程规范红线**：[agents.md](agents.md)

---

## 1. 核心实验结果速览（BFCL-v3 锁定 3,433 题）

| 模型阶段 | 训练数据与核心方法 | Micro Overall | Macro (8 子集) | 关键突破点 |
| :--- | :--- | :---: | :---: | :--- |
| `Qwen3-4B-Base` | 零样本预训练起点 | *调用子集 0.0%* | - | 无 `<tool_call>` 协议与对话能力 |
| `Qwen3-4B (nothink)` | *官方同尺寸全量后训练参照线* | *82.73%* | *85.48%* | 4B 容量硬标杆（共 593 题失败） |
| **Raw SFT v1** | xLAM 随机蒸馏 1,543 条（0% 拒答） | 58.32% | 68.64% | 拒答子集仅 ~10%，`E6` 高达 1,010 题 |
| **RFT SFT v1** | 防泄漏靶向 RFT 1,595 条 + 解冻 `embed/lm_head` | 79.03% | 82.98% | 同规模同超参较朴素蒸馏 **+20.71%** |
| **SFT v2 (Clean)** | 跨源多干扰 3,390 条 + 清洗 `<think>` 标签泄漏 | 80.95% | 83.74% | 根治 vLLM 解析崩溃（`+6.82%`），`live_irrel` 92.5% |
| **GRPO Linear Ctrl** | 373 边界难例 + 朴素线性加权 `tool_linear` | 81.24% | 84.18% | 暴露思考链膨胀（末步 388 tok）与 `E3/E5` 结构纪律退化 |
| **GRPO v4 (硬 E4)** | DAPO `pass@4` 挖掘 373 边界难例 + `tool_gated` | 80.75% | 83.95% | `E2` 漏调砍 30 题，暴露二值参数 `E2→E4` 断崖 |
| **GRPO v5 (软 E4 v1)** | 373 边界难例 + 连续软梯度 `tool_soft_gated` | 81.44% | 84.62% | 打破 `E2→E4` 断崖（较硬门控 `+0.69%`，`E2` 累计降 50 题） |
| **GRPO v6 (软 E4 v2)** | 373 边界难例 + 可选参克制 & 枚举强约束 `soft_gated_v2` | **81.53%** | **84.65%** | **纯单模型最高纪录**（2,799/3,433，`parallel` **91.0%** 超官方 +2.5%，`E3=16` 全场最低） |
| **Model Soup** | `0.5 SFT v1 + 0.5 GRPO v4/v5` 零训练权重融合 | 81.36% | **85.33%** | **宏平均距官方仅差 0.15%**，5 个子集反超官方，实测输出 93.5 tok、延迟降 **43%** (2.06s) |
| **Multi-Turn SFT v3 + SC** | 1,800 多轮 `<tool_response>`/追问 + 450 `last_round` 沙盒自纠 | *Multi-Turn 2.50%* | *`base` 4.5%* | 确定性 Schema 沙盒自纠验证准确率 **97.76%**，`multi_turn_base` 较单轮底座提升 **4.5×** |

![BFCL-v3 Accuracy vs Output Token Cost Pareto Frontier](reports/figures/accuracy_tokens_pareto.svg)

---

## 2. 仓库目录结构

```text
├── agents.md                                   # 项目强制规范、命名约束与只读红线
├── .env.example                                # API Key 环境变量模板（严禁提交真实 .env）
├── configs/
│   ├── eval/
│   │   ├── bfcl_v3_locked.yaml                 # 锁死的单轮 8 子集评测配置（只读红线）
│   │   └── bfcl_v3_multiturn.yaml              # 多轮 Agent 工具交互与缺参追问评测配置
│   ├── sft/
│   │   ├── run_sft_v1_ablation.sh              # SFT v1 单变量消融启动脚本（Raw vs RFT + 解冻词表层）
│   │   ├── run_sft_v2_mixed_clean.sh           # SFT v2 跨源多干扰 3.4k 干净版训练脚本
│   │   └── run_sft_v3_multiturn.sh             # SFT v3 多轮交互 + last_round 沙盒报错自纠训练脚本
│   └── grpo/
│       ├── run_grpo_ablation.sh                # 单轮 GRPO 奖励函数四档消融脚本（线性 / 硬 E4 / 软 E4 v1-v2）
│       └── run_grpo_multiturn_sandbox.sh       # 多轮 Schema 沙盒报错自纠 GRPO v6 启动脚本
├── data/
│   ├── eval_locked/bfcl_v3_fingerprints.json   # 封存的 BFCL-v3 4,441 条指纹库（严禁参训）
│   ├── heldout/heldout_balanced_600.jsonl      # 600 条四桶均衡本地验证集
│   └── processed/                              # 防泄漏 SFT v1-v3 / GRPO v1-v6 正式训练集
├── plugins/
│   ├── grpo_tool_reward.py                     # GRPO 奖励插件（线性 / 硬门控 / 软梯度 E4 v1 & v2 可选参克制）
│   └── schema_sandbox.py                       # 确定性 JSON-Schema 校验沙盒、两轮在线自纠推理器与多轮自纠奖励
├── scripts/
│   ├── data/
│   │   ├── build_rft_dataset.py                # v1 防泄漏去重、DeepSeek 采样与三层过滤管线
│   │   ├── build_sft_v2_pipeline.py            # v2 跨源多干扰工具注入、增量蒸馏与合并管线
│   │   ├── build_grpo_v2_dataset.py            # GRPO v2 缺失必填参硬拒答构造脚本
│   │   ├── build_grpo_v3_mixed_dataset.py      # GRPO v3 Hermes + xLAM 跨源混合构造脚本
│   │   ├── mine_grpo_hard_boundary.py          # DAPO 风格 pass@4 离线边界挖掘（含可选参克制桶）
│   │   ├── build_multiturn_dataset.py          # 多轮 <tool_response>、缺参追问补参与沙盒报错自纠数据管线
│   │   └── verify_dataset.py                   # 数据集 Schema 校验与 5-gram Jaccard 防泄漏断言脚本
│   ├── analysis/
│   │   ├── classify_errors.py                  # E1–E6 六级瀑布式错题自动归因与 Bad Case 抽样引擎
│   │   ├── analyze_pareto_and_ablation.py      # 奖励消融调用率诊断与 Accuracy-Latency 帕累托矢量图生成器
│   │   └── merge_model_soup.py                 # 同源互补模型 safetensors 零训练线性权重融合脚本
│   └── smoke/
│       └── run_smoke_sft_grpo.sh               # 上卡前 50 样本最小冒烟测试脚本（10 步 SFT / 5 步 GRPO）
├── tests/                                      # 本地 CPU pytest 单元测试（32 项全链路边界测试）
└── reports/
    ├── figures/accuracy_tokens_pareto.svg      # 准确率-生成长度帕累托前沿矢量图
    ├── experiments.md                          # 实验主台账与消融记录表
    └── project_full_review.md                  # 从 0 到 1 全过程技术复盘与排障总文档
```

---

## 3. 快速上手与本地校验（CPU-Only）

在启动任何 GPU 训练或提交代码前，可在本地 CPU 环境一键运行全套完整性与防泄漏检查：

```bash
# 1. 运行全量单元测试（覆盖三套 GRPO 奖励函数、E1-E6 瀑布归因器与防泄漏校验器）
pytest tests/ -v

# 2. 校验 SFT / GRPO / Heldout 数据集格式与 BFCL-v3 5-gram Jaccard 防泄漏断言
python scripts/data/verify_dataset.py --input data/processed/sft_v2_mixed_hermes_clean.jsonl
python scripts/data/verify_dataset.py --input data/processed/grpo_hard_boundary_v4.jsonl
python scripts/data/verify_dataset.py --input data/heldout/heldout_balanced_600.jsonl

# 3. 对 EvalScope BFCL-v3 评测结果目录执行 E1–E6 瀑布归因与 Bad Case 抽样
python scripts/analysis/classify_errors.py \
  --eval-dir outputs/eval/<EXP_ID> \
  --sample-per-type 25 \
  --seed 42
```

完整的双环境隔离搭建（`ms-swift` + `vLLM` 主环境与 `EvalScope` + `bfcl-eval` 独立评测环境）、SFT 与 GRPO 训练启动命令请参见 [reports/project_full_review.md](reports/project_full_review.md#八工程资产地图标准复现命令与面试提纲)。
