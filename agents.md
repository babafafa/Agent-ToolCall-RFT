# AGENTS.md — Agent 工具调用（BFCL）后训练项目规范

本文件是面向 AI 编程助手（Cursor / Claude Code / Codex / Copilot 等）的强制性项目约束文档。在修改代码、生成脚本、调整配置或执行命令前，必须严格遵守以下规则，**禁止擅自更换技术栈、修改评测基准或越权改动只读文件**。

## 1. 项目定位与核心约束

- **项目目标**：以 `Qwen3-4B-Base` 为主力学生模型，围绕 **BFCL-v3 函数调用 / Agent 工具调用** 的能力短板（E1–E6 缺陷标签），完成“Baseline 错误归因 → RFT 定向造数 → 全参 SFT 消融 → 自定义多维奖励 GRPO → 终测与结论沉淀”的完整后训练闭环。
- **算力与执行隔离原则（硬约束）**：
  - 魔搭（ModelScope）Notebook 提供 **100 小时单卡 AMD Instinct MI300X（192GB HBM3，ROCm 环境）**。
  - **严格区分执行环境**：数据下载、去重、DeepSeek API Rollout、三层过滤、错题归因分析、单元测试**一律在本地或免费 CPU 环境执行**；MI300X 仅用于模型推理评测、全参 SFT 和 GRPO 训练。
  - 禁止生成“在 MI300X 上本地部署 DeepSeek-R1 教师模型”的脚本。

## 2. 锁定技术栈与禁止项

| 模块 | 锁定方案 | 说明与版本约束 |
| :--- | :--- | :--- |
| **学生基座模型** | `Qwen/Qwen3-4B-Base`（主力）<br>`Qwen/Qwen3-8B-Base`（后期缩放复现） | 优先走 ModelScope 源下载；统一 `<think>` 与 `<tool_call>` 对话模板 |
| **教师模型** | DeepSeek-R1（官方 API） | 仅用于离线生成解题/调用轨迹，通过 `.env` 读取 API Key |
| **训练框架** | [ms-swift](https://github.com/modelscope/ms-swift) | 覆盖全参 SFT 与 GRPO（通过 `--external_plugins` 挂载自定义奖励） |
| **评测框架** | [EvalScope](https://github.com/modelscope/evalscope) + `bfcl-eval` | 评测数据集锁定 `AI-ModelScope/bfcl_v3` |
| **推理加速** | 镜像内置 ROCm PyTorch / vLLM | 严禁随意覆盖镜像自带的 ROCm PyTorch 版本 |
| **Python / 测试** | Python 3.10+ / `pytest` | 所有奖励函数与数据过滤逻辑必须有独立 CPU 单测 |

**显式禁止（Do NOT）**：
- 禁止引入强绑定 NVIDIA CUDA 的依赖或源码编译（如 `unsloth`、`bitsandbytes` CUDA 轮子、手动重编 `flash-attn`），防止破坏 MI300X ROCm 环境。
- 禁止擅自将训练框架替换为 `LLaMA-Factory`、`TRL`、`verl` 或 `OpenRLHF`（除非用户明确指令）。
- 禁止在未确认镜像环境的情况下执行 `pip install torch --upgrade`。

## 3. 标准目录结构

AI 生成的新文件必须放入对应目录，禁止在项目根目录堆积临时脚本或数据文件。

| 目录 / 文件 | 职责说明 |
| :--- | :--- |
| `AGENTS.md` | 本规范文件（AI 只读） |
| `.env.example` | 环境变量模板（含 `DEEPSEEK_API_KEY`、`MODELSCOPE_API_TOKEN` 等占位） |
| `configs/sft/` | `ms-swift` SFT 训练配置与启动脚本 |
| `configs/grpo/` | `ms-swift` GRPO 训练配置与启动脚本 |
| `configs/eval/` | `EvalScope` 评测配置文件（锁定解码参数与 BFCL 子集） |
| `data/raw/` | 原始公开种子数据（如 xLAM-60k、ToolACE），只读不改 |
| `data/processed/` | 清洗、防泄漏去重、RFT 过滤后的训练数据（`jsonl`） |
| `data/heldout/` | 从干净种子池划出的 500–800 条验证集（用于日常调参） |
| `data/eval_locked/` | 封存的 BFCL-v3 去重索引与评测元信息（**严禁用于训练**） |
| `plugins/` | `ms-swift` 外部扩展插件（如 `grpo_tool_reward.py`、`loss_mask.py`） |
| `scripts/data/` | 本地/CPU 数据去重、短板扩题、DeepSeek Rollout、三层校验脚本 |
| `scripts/analysis/` | Baseline 错题自动归因（E1–E6 统计）与训练曲线分析脚本 |
| `scripts/smoke/` | MI300X 最小冒烟测试脚本（50 条样本，10 步 SFT / 5 步 GRPO） |
| `tests/` | `pytest` 单元测试（覆盖 JSON/AST 校验、Schema 检查、GRPO 奖励边界） |
| `outputs/` | 本地实验日志、评测 JSON 报告、归因统计表（大权重文件不入 Git） |
| `reports/experiments.md` | 实验主台账（记录每次消融的指标、超参、现象与结论） |

## 4. 命名规范

- **代码与脚本**：统一使用 `snake_case`，按职责加动词前缀（如 `build_rft_dataset.py`、`eval_bfcl_baseline.py`、`classify_errors.py`）。禁止出现 `test2.py`、`tmp.py`、`final_v3.py`。
- **实验 ID（`EXP_ID`）**：强制采用 `<stage>_<model>_<tag>_<YYYYMMDD>` 格式：
  - 示例：`base_qwen3_4b_bfcl_20261128`
  - 示例：`sft_qwen3_4b_rft_balanced_20261202`
  - 示例：`grpo_qwen3_4b_gated_rm_v1_20261206`
- **数据集文件**：采用 `<source>_<stage>_<strategy>_<count>.jsonl` 格式（如 `xlam_rft_dedup_balanced_4k.jsonl`、`xlam_distill_raw_4k.jsonl`）。
- **Checkpoint 输出目录**：统一落盘至持久化路径 `outputs/checkpoints/<EXP_ID>/`，并强制配置 `save_total_limit=2` 防止磁盘占满。
- **错误归因标签（固定枚举，不可改名）**：
  - `E1_FORMAT_ERROR`（格式解析失败）
  - `E2_TOOL_SELECTION`（选错工具 / 工具幻觉）
  - `E3_SCHEMA_TYPE`（缺必填参数 / 幻觉键名 / 类型错）
  - `E4_ARG_VALUE`（参数值抽取或规范化偏差）
  - `E5_PARALLEL_CALL`（并行调用漏调 / 冗余）
  - `E6_OVER_CALLING`（无合适工具或缺参时未拒答）

## 5. 不能动的文件（只读红线）

未经用户明确书面授权，AI **严禁修改、删除或覆盖**以下文件与目录：

1. **`data/eval_locked/**`**：BFCL-v3 封存测试集、防泄漏去重指纹库。严禁写入训练配置、严禁作为 Few-shot 示例、严禁用于 Prompt 调优。
2. **`configs/eval/bfcl_v3_locked.yaml`**：统一评测基准配置（含 Prompt、温度、`max_tokens`、子集列表）。所有模型对比必须复用同一份配置，禁止单方面修改解码参数“刷分”。
3. **`data/raw/**`**：原始下载的开源数据集，所有处理必须输出到 `data/processed/`。
4. **`.env` 与 `.gitignore` 中的密钥/大文件忽略规则**：严禁在代码、日志或提交记录中硬编码任何 API Key 或 Token。
5. **`AGENTS.md`**：本规范文件本身。

## 6. 实验与代码防作弊硬规则

- **数据隔离**：任何训练数据生成脚本必须先运行防泄漏校验（与 `data/eval_locked/` 做 n-gram / 语义去重），未通过去重断言禁止写出最终训练集。
- **单一变量消融**：修改 SFT 数据配比或 GRPO 奖励权重时，每次实验只改一个核心变量，并在 `reports/experiments.md` 登记完整对照项。
- **GRPO 奖励函数规范**：
  - 所有奖励函数必须返回合法浮点数列表（严禁返回 `NaN` / `None` / 长度不匹配）。
  - 必须显式处理空输出、非法 JSON、缺失标签、并行多调用、以及 `irrelevance` 拒答场景，防止训练中途崩溃或产生静默 Reward Hacking。
  - 默认开启 `--log_completions true`，以便事后抽查真实生成样例（排查“全员摆烂拒答”或 `<think>` 长度爆炸）。

## 7. 测试与提交前检查（Pre-GPU & Pre-Commit Checklist）

### 7.1 开机 MI300X 前必检（本地 CPU 执行）

在启动任何 MI300X 训练或评测任务前，AI 必须先通过以下本地检查：

```bash
# 1. 运行全量单元测试（校验解析器、三层过滤、GRPO 奖励边界条件）
pytest tests/ -v

# 2. 检查数据格式、字段完整性与防泄漏断言
python scripts/data/verify_dataset.py --input data/processed/<target>.jsonl

# 3. 检查启动脚本语法（无未定义变量、路径均在持久化目录下）
bash -n configs/sft/<script>.sh
bash -n configs/grpo/<script>.sh
```

### 7.2 MI300X 首次运行必做冒烟测试

新脚本或新插件上卡后，**必须先运行 `scripts/smoke/` 下的最小冒烟测试**（50 条样本、10 步 SFT 或 5 步 GRPO），确认以下 4 项正常后再起全量任务：
- `rocm-smi` 显存占用平稳且无 OOM 风险；
- 奖励插件各分项（format / tool / arg / abstention）日志均有非零合理数值，无全 0 或全 NaN；
- Checkpoint 正常写入持久化目录且受 `save_total_limit=2` 约束；
- EvalScope 可正常加载该 Checkpoint 并输出有效 JSON 报告。

### 7.3 Git 提交前检查（Pre-Commit）

每次准备 `git commit` 前必须核对：
- [ ] `pytest tests/ -v` 全部通过；
- [ ] `git status` 中**不包含**模型权重（`.safetensors` / `.bin` / `.pt`）、大体积数据集、Notebook 临时缓存或 `.env` 密钥文件；
- [ ] 新增脚本顶部包含清晰的参数说明与运行环境标注（`CPU-only` 或 `MI300X-GPU`）；
- [ ] 若完成了新实验，已将 `EXP_ID`、核心指标、关键超参与异常现象同步记录到 `reports/experiments.md`。

## 8. AI 协作行为准则（避免自由发挥）

1. **先读后写**：修改任何代码前，先读取相关现有脚本与配置文件，沿用既有的字段名（如 `tools`、`ground_truth`、`messages`）和模板格式，禁止另起炉灶定义新 Schema。
2. **禁止越权重构**：只改动当前任务直接相关的文件；不要顺手格式化、重命名或重构无关模块。
3. **不盲目修复环境**：遇到 ROCm / `ms-swift` / `EvalScope` 报错时，先定位报错堆栈与参数配置，**禁止未经确认直接执行大范围 `pip install` 升级或降级核心包**。
4. **变更前先报备**：涉及修改核心超参（学习率、batch size、KL `--beta`、GRPO 奖励权重）或数据配比时，先给出变更对比摘要与理由，经用户确认后再执行。
