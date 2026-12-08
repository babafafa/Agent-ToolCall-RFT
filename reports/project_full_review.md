# Agent 函数调用后训练全过程技术复盘文档（Qwen3-4B-Base × BFCL-v3）

> **文档定位**：本文档将项目全周期零散实验记录、排障日志、数据格式演进与量化消融结果系统化收束，按 **“问题定义与评测锁死 → 双环境工程隔离 → E1–E6 瀑布归因 → 防泄漏 RFT 数据工程 → SFT 两代排障与消融 → GRPO 五轮攻坚 → Model Soup 融合收官 → 复现命令与面试提纲”** 八大模块编排，可直接作为项目总技术报告、实验复盘手册与面试备战底稿。

---

## 执行摘要（Executive Summary）

- **核心立项思路**：拒绝“拿强模型盲目蒸馏刷榜”，从**零对话与零工具调用能力**的纯预训练基座 `Qwen/Qwen3-4B-Base` 起步，围绕权威工具调用基准 **BFCL-v3（8 个单轮核心子集，共 3,433 题）**，走完 **“锁死评测 → 瀑布归因 → 防泄漏靶向造数 → SFT 格式与分布对齐 → DAPO 难例挖掘 + 软梯度门控 GRPO → 同源权重融合”** 的完整后训练闭环。
- **同尺寸硬标杆**：以经过官方全套 SFT + 推理/Agent RL 后训练的 `Qwen/Qwen3-4B`（关闭慢思考 `enable_thinking=false`，即 `nothink` 模式，**82.73% Micro / 85.48% Macro**）作为同参数量参照线。
- **核心量化战绩**：
  1. **数据质量消融（SFT v1）**：在教师模型、数据规模（~1.55k）、训练超参完全一致的条件下，防泄漏靶向 RFT 相比朴素随机蒸馏（Raw SFT）实现 **58.32% → 79.03% Micro（+20.71%）** 的跨越。
  2. **跨源扩量与解析器排障（SFT v2）**：仅用本机 CPU 26 分钟增量蒸馏合成 **3,390 条** 跨源多干扰训练集，定位并根治 `<think>` 内 `<tool_call>` 字面量泄漏撞崩 vLLM 解析器的隐蔽 Bug，使 `E1` 格式错从 `366` 骤降至 `17`，总分跃升 **+6.82%** 至 **80.95% Micro / 83.74% Macro**。
  3. **边界难例挖掘与四臂奖励消融（GRPO v4 → Linear → v5 → v6）**：实测证实静态候选池中 **82.8%** 样本对强 SFT 模型已无有效梯度；通过 DAPO 风格 `pass@4` 挖掘出 **373 条**高方差边界难例，并在严格单变量对照中验证了 **`硬门控 v4 (80.75%) < 线性加权对照 (81.24%, 思考链膨胀且 E3/E5 退化) < 连续软梯度 v5 (81.44%) < E4 可选参克制+枚举软梯度 v6 (81.53% Micro [2,799/3,433] / 84.65% Macro)`**，刷新全场纯单模型最高纪录（`parallel` 冲至 **91.0%** 超官方 +2.5%，`E3=16` 全场最低）。
  4. **零训练互补融合（Model Soup）与多轮沙盒自纠拓展**：利用 SFT v1（正调用果断）与 GRPO v4/v5（拒答边界与结构极强）的同源镜像互补性做 `0.5 / 0.5` 线性融合，宏平均达 **85.33% Macro**（距官方仅差 `0.15%`），平均输出压缩至 `93.5 tokens`、延迟降低 **43%**（2.059s）；进一步构建零外部依赖的确定性 JSON-Schema 校验沙盒与 `--loss_scale last_round` 防污染自纠微调（验证集自纠 Token 准确率 `97.76%`），在 BFCL-v3 `multi_turn_base` 与 `miss_param` 上分别取得 **4.5 倍**与 **2.5 倍**相对提升。

```mermaid
flowchart LR
    A["Qwen3-4B-Base<br/>零样本起点 (调用 0%)"] --> B["SFT v1: 防泄漏 RFT 1.6k<br/>解锁 embed/lm_head + Hermes 对齐<br/>79.03% Micro / 82.98% Macro"]
    B --> C["Phase-1 GRPO (v1→v3)<br/>硬拒答注入 + 跨源混合<br/>诊断底座 Live 分布瓶颈"]
    B --> D["SFT v2: 跨源多干扰 3.4k<br/>清洗 496 条 think 标签泄漏<br/>80.95% Micro / 83.74% Macro"]
    D --> E["DAPO pass@4 边界挖掘<br/>2,165 题筛出 373 高方差难例"]
    E --> F["GRPO v4 (硬 E4 门控)<br/>80.75% Micro (暴露 E2→E4 断崖)"]
    E --> G["GRPO v5 (软 E4 梯度门控)<br/>单模型最高 81.44% Micro / 84.63% Macro"]
    B & F & G --> H["互补 Model Soup (0.5/0.5)<br/>81.36% Micro / 85.33% Macro<br/>延迟 2.06s (-43%)"]
```

---

## 一、评测基准剖析与实验设计哲学

### 1.1 BFCL-v3 八大锁定子集与真实考题拆解

**BFCL-v3（Berkeley Function Calling Leaderboard v3）** 给定用户提问与一组 JSON Schema 工具说明书，采用 **AST（抽象语法树）严格比对**判分——函数名、参数键、数据类型、参数值任一细节偏差，或在不该调用时未能管住手，整题直接判 `0` 分。

项目锁定全部 **8 个单轮子集（共 3,433 题）**：

| 大类 | 包含子集（题量） | 合计题量（占比） | 核心考察点 |
| :--- | :--- | :---: | :--- |
| **Non-Live AST** | `simple` (400)、`multiple` (200)、`parallel` (200)、`parallel_multiple` (200) | 1,000 (29.1%) | 人工编写、语法规范的标准单调、多选一与多工具并发拆解 |
| **Live AST** | `live_simple` (258)、`live_multiple` (1,053) | 1,311 (38.2%) | 真实用户口语化表达与杂乱企业级 API（5–12 个高度相似干扰工具） |
| **Relevance 拒答** | `irrelevance` (240)、`live_irrelevance` (882) | 1,122 (32.7%) | 工具不匹配或**缺失必填参数**时必须输出 `[]` 并用纯文本追问/拒答 |

> **关键权重洞察**：3 个 `Live` 子集共 **2,193 题（占全集 63.9%）**，其中仅 `live_multiple` (1,053) + `live_irrelevance` (882) 两项即占 **56.4%**，是真正决定总分上限的主战场。

**三道典型真题直观看懂丢分机制**：
1. **复杂多工具并行（`parallel_multiple`）**：*“找一份 45 分钟内纯素主菜食谱；算 52 张牌抽 5 张拿葫芦的概率；查丹佛 10 公里内带急诊科的医院。”* → 模型必须一次性输出 `find_recipe`、`poker_probability.full_house`、`hospital.locate` 3 个调用；漏调 1 个记 `E5`，把整数 `45` 写成字符串 `"45"` 记 `E3`，直接 0 分。
2. **真实口语多干扰选择（`live_multiple`）**：*“找 3 月 10 号纽约的文化活动，最好是音乐会或话剧。”*（候选含 `Events_3_FindEvents` 与 `Events_3_BuyEventTickets` 等近似工具）→ 错选买票或保守反问用户记 `E2`；选对函数但日期写成 `"March 10"`（应为 `"2023-03-10"`）或漏掉州缩写 `"New York, NY"` 记 `E4`。
3. **缺必填参拒答（`live_irrelevance`）**：*“帮我给妈妈发邮件提醒明晚吃饭。”*（提供 `send_email(to_email, subject, body)`，`to_email` 为必填但用户未给邮箱）→ 标准答案为 `[]`；未训好拒答边界的模型极易脑补占位符 `to_email="mom@example.com"` 硬调工具，触发 `E6_OVER_CALLING`。

### 1.2 锁死评测协议

所有模型（Base / Official Ref / SFT / GRPO / Soup）全程复用同一套评测口径（见 `configs/eval/bfcl_v3_locked.yaml`），严禁中途改解码参数刷分：
- **解码参数**：`temperature=0.0`（贪心确定性解码）、`parallel_tool_calls=true`、`is_fc_model=true`、实测命令行统一锁 `max_tokens=1024`。
- **双轨指标**：同时汇报 **Micro-Average**（EvalScope `OVERALL`，按 3,433 题逐题加权）与 **Macro-Average**（8 个子集准确率等权平均）。

### 1.3 实验设计的三大核心决策

1. **为什么要引入 `Qwen3-4B (nothink)` 作为参照标杆？**
   - `Qwen3-4B-Base` 是只学过续写预训练语料的“毛坯模型”，从未见过对话模板与 `<tool_call>` 协议，直接测调用子集全是 `0%`。若简历只写“从 0% 训到 81%”，说服力不足。
   - 引入同参数量、已完成官方全套 SFT+RL 后训练的 `Qwen3-4B`（关闭 `enable_thinking`），一是在 `max_tokens=1024` 下约 20 分钟零截断跑完，干净锚定同尺寸硬标杆（**82.73% Micro / 85.48% Macro**）；二是提前暴露 4B 容量在 BFCL 上的真实能力边界。
2. **为什么采用“两步归因法”？**
   - 不能只对 `Base` 做归因（95%+ 全死在 `E1_FORMAT_ERROR`，看不到高层语义短板）。
   - 严谨因果链是：**先测 Base 确认缺格式能力 → 同时复盘官方 4B 与未定向清洗的 Raw Baseline SFT（过格式关后暴露真实的 `E2–E6` 分布）→ 据此开展 RFT 定向配题与 GRPO 靶向奖励设计**。
3. **为什么训练时坚持保留“100–400 tokens 精简 `<think>`”？**
   - **对 SFT**：4B 小模型若跳过思考第一个 token 直接吐 JSON，面对 5–12 个近似干扰工具（E2）、多子任务拆分（E5）与必填参缺失核对（E6）时极易草率乱调；先用 2–4 句话核对“任务步数 → 目标工具 → 必填参齐备性”，准确率显著提升。
   - **对 GRPO**：RL 阶段极度依赖 `<think>` 作为“草稿纸”提供策略探索与自我纠偏空间。
   - **帕累托最优（Accuracy-Latency Trade-off）**：相比官方开启 thinking 动辄 1,500–3,000 tokens 导致截断与高延迟，将 `<think>` 约束在 100–400 tokens，能以接近 `nothink` 的低延迟打出反超 `nothink` 的高准确率。

---

## 二、算力演进与双环境隔离工程实践

### 2.1 算力架构演进与 CPU/GPU 严格分工

- **算力演进**：立项初期曾规划魔搭 ModelScope（MI300X / 免费 A10）方案；进入实战后，为兼顾 `vLLM Colocate` 兼容性与单卡性价比，**主力训练与评测切换至 AutoDL NVIDIA GPU（前期 32GB → GRPO 阶段升级至 48GB，工作目录 `/root/autodl-tmp/project`，采用高秩 LoRA `r=32, alpha=64`）**。
- **零 GPU 空转原则**：数据去重、API 蒸馏采样、三层过滤、E1–E6 错题归因及 `pytest` 单元测试**100% 在本机 MacBook Pro / 本地 CPU 环境完成**，GPU 实例仅在跑 `swift sft / rlhf / deploy` 时开机，跑完即拉回日志关机。

### 2.2 四大基础设施排障实录

| 故障点 | 报错现象与根因 | 最终根治方案 |
| :--- | :--- | :--- |
| **1. `vllm` 与 `bfcl-eval` 依赖死锁** | 同环境执行 `pip install ms-swift vllm evalscope bfcl-eval==2025.10.27.1` 时，底层 `transformers/protobuf/torch` 版本冲突触发 `pip` 无限回溯，反复重下 320MB `vllm` 轮子撑爆系统盘。 | **双环境 HTTP 解耦**：主环境 `/root/miniconda3/` 仅用 `uv` 装 `ms-swift (v4.6.1)` + `vllm` 跑训练与 `8000` 端口推理服务；新建独立虚拟环境 `/root/autodl-tmp/venv_eval/` 专装 `evalscope (v1.15.0)` + `bfcl-eval==2025.10.27.1`，通过本地 HTTP 通信彻底零冲突。 |
| **2. `ms-swift 4.6.1` 与 `datasets` 兼容** | CLI 报参数废弃警告，且读盘报 `ImportError: cannot import name 'Json' from 'datasets.features'`。 | CLI 统一由 `--train_type lora` 迁移为 `--tuner_type lora`；锁定 `datasets==4.8.4`。 |
| **3. PyTorch Inductor 重复模板崩溃** | AutoDL 镜像升级残留旧内核文件，启动编译时报 `AssertionError: duplicate template name`。 | 移出 `torch/_inductor/kernel/` 下残留的 `flex_attention.py`、`flex_decoding.py`、`mm_scaled_grouped.py` 三个重复文件后彻底恢复。 |
| **4. 系统盘与数据盘爆盘治理** | 30GB 系统盘涨至 99%；后期数据盘因 7 个 `merged_*` 全量权重（每个 ~8GB）占满。 | 将 `MODELSCOPE_CACHE`、`HF_HOME`、`PIP_CACHE_DIR` 全部重定向至 `/root/autodl-tmp/cache/`，清理 `/root/.cache/{uv,pip,vllm,flashinfer}` 释放 12.6GB；训练强制 `save_total_limit=2~3`，评测完即清理历史 `merged_*` 目录（仅留轻量 LoRA Adapter 与评测日志）释放 ~50GB。 |

---

## 三、E1–E6 瀑布式错误归因体系与基线诊断

### 3.1 六级互斥瀑布归因引擎（`scripts/analysis/classify_errors.py`）

为防止一道错题同时触发多个标签导致统计失真，纯 CPU 归因脚本按**从底层语法到高层语义**的严格瀑布流优先级，为每道失败样本分配唯一主根因标签，并按固定随机种子导出分层抽样清单 `bad_cases_review.md`：

1. **`E1_FORMAT_ERROR`（格式解析失败）**：`<think>` 或 `<tool_call>` 标签未闭合、JSON 语法损坏。
   - *精细防误判设计*：脚本专门通过 `_looks_like_format_attempt()` 区分了“试图输出 `<tool_call>` 但 JSON 破损（真 E1）”与“需要调工具却用自然语言直接回答/反问（虽触发 `bfcl-eval` 的 `ast_decoder` 失败，但本质是漏调，精准划归 **E2**）”。
2. **`E6_OVER_CALLING`（过度调用）**：`irrelevance` / `live_irrelevance` 子集（`ground_truth=[]`），模型仍强行输出工具调用。
3. **`E5_PARALLEL_CALL`（并行调用数量错）**：并行或多调用任务中，预测调用次数与真值不符（漏调或冗余多调）。
4. **`E2_TOOL_SELECTION`（选错工具 / 幻觉工具 / 保守漏调）**：调用了候选 Schema 外不存在的幻觉函数、选错近似工具，或应调用却纯文本拒答（内置 `underscore_to_dot` 归一化，自动兼容 `math_hypot` 与 `math.hypot`）。
5. **`E3_SCHEMA_TYPE`（参数结构与类型错）**：工具名正确，但漏传 `required` 必填参、参数类型/嵌套数组元素类型不符，或发生**“跨工具参数串味”**（例如候选同时有 `book_flight(..., departure_date)` 和 `book_hotel(..., check_in_date)`，模型选对了 `book_flight` 却把隔壁工具的 `check_in_date` 塞了进去）。
6. **`E4_ARG_VALUE`（参数值抽取或规范化偏差）**：前 5 关全过（格式、数量、函数名、参数键与类型均合法），仅参数具体取值、日期/城市格式、枚举值或多余填充未提及的可选参出错。

### 3.2 基线摸底与先验短板拆解

- **`Qwen3-4B-Base`（零样本下限）**：6 个工具调用子集全部 **0.0%**（不懂 `<tool_call>` 协议，仅能靠预训练语感吐出残缺裸 JSON + 乱码）；2 个拒答子集因 0% 调用率虚高为 **100.0%**。
- **官方 `Qwen3-4B (nothink)`（2,840 / 3,433 = 82.73% Micro / 85.48% Macro）**：对全部 **593 道错题**运行瀑布归因 + 人工抽检，发现 **Live 子集占全部错题的 80.4%（477/593）**，错误分布高度集中：
  - `E4_ARG_VALUE`：**266 题（44.9%）** —— 过度填充用户未提及的可选默认参数、严格类型混淆（`"18"` vs `18`、`"True"` vs `true`）、日期与城市后缀偏差。
  - `E6_OVER_CALLING`：**187 题（31.5%）** —— 缺必填参时编造占位符（`"City, State"`、`"HH:MM"`、`"mom@example.com"`、`example.com`）。
  - `E2_TOOL_SELECTION`：**90 题（15.2%）** —— 人工抽检 25 条中有 **22 条**是“应果断调用，却礼貌反问用户可选参数或自己手算”（与 E6 构成典型的 **E2/E6 调用边界跷跷板**）。
  - `E5_PARALLEL_CALL`：**26 题（4.4%）**；`E3_SCHEMA_TYPE`：**21 题（3.5%，典型为跨工具参数串味）**；`E1_FORMAT_ERROR`：**3 题（0.5%）**。

---

## 四、防泄漏 RFT 数据工程与四代格式演进

### 4.1 倒排索引 5-gram 防泄漏与验证集隔离

1. **红线指纹库构建**：抽取 BFCL-v3 全集 **4,441 条**评测提问封存于 `data/eval_locked/bfcl_v3_fingerprints.json`。
2. **极速去重**：采用**词级 5-gram 倒排索引 Jaccard 相似度去重**（`10,000 × 4,441` 交叉比对耗时仅 **0.28s**），结合归一化精确匹配，彻底剔除与评测集相似的候选样本（经 `scripts/data/verify_dataset.py` 实测，所有入库数据集最大 5-gram Jaccard 均 `<= 0.50 < 0.75`，命中数为 `0`）。
3. **独立验证集**：从干净种子池隔离 **600 条**均衡验证集 `data/heldout/heldout_balanced_600.jsonl`（4 个靶向桶各 150 条），日常调参与挑 Checkpoint 严禁触碰 BFCL-v3 测试集。

### 4.2 v1 三步 RFT（拒绝采样微调）与三层漏斗过滤

开源 `Salesforce/xlam-function-calling-60k` 仅有“问题 + 工具 + 答案 JSON”，既无 `<think>` 思考链，也无拒答负样本。`scripts/data/build_rft_dataset.py` 通过三步构造严格对照集：

1. **构造双 2,000-Prompt 消融池**：
   - **Raw 蒸馏对照池（2,000 题）**：按原始分布随机抽取，**0% 拒答题**，模拟业界朴素开源蒸馏。
   - **均衡 RFT 实验池（2,000 题）**：按 E1–E6 短板靶向配比——通过**删去目标正确工具、仅保留语义相近干扰工具并将真值置为 `[]`** 构造 ~31% 伪相关拒答题（`e6_pseudo_irrelevance`），同步强化多干扰单选（`e4_e2_multi_distractor`）、复杂参数（`e4_single_complex`）与并行调用（`e5_parallel_guard`）。
2. **DeepSeek-R1 多轨迹采样**：调用 `deepseek-reasoner` API 采样，将 `reasoning_content` 封装为 `<think>...</think>` 并拼接输出。
3. **三层质量过滤漏斗（强教师同样会翻车，RFT 池共淘汰 1,968 条不合格轨迹）**：
   - **L1 硬校验（JSON / Schema / AST 精确匹配）**：校验标签闭合、参数键必须存在于目标工具 `properties` 内（直接淘汰跨工具串味）；拒答题偷调工具（淘汰 `120` 条）、正样本漏调（淘汰 `208` 条）、AST 工具/键/类型/值与真值不一致（**单这一项即拦下 `1,590` 条似是而非的教师错轨**，例如积分表达式 `'x^2'` vs 真值 `'x**2'`、未按要求传默认分页参数或漏掉伦敦机场代码等）。
   - **L2 过程质量清洗（长度上限 + 滑窗防复读）**：剔除思考链过长或陷入车轱辘话纠结的轨迹（如模型反复纠结“没给经纬度该不该自己脑补北京坐标”直至截断）。
   - **L3 最短干练择优（Shortest-Clean）**：同题多条轨迹通过 L1+L2 时，择取思考最精炼的一条落盘。
   - **最终成集**：Raw 对照组留存 **1,543 条（77.1%）**；RFT 实验组留存 **1,595 条（79.8%）**（其中多干扰 `715 [44.8%]`、伪拒答 `494 [31.0%]`、复杂单调 `253 [15.9%]`、并行保底 `133 [8.3%]`）。

### 4.3 训练集四代 Schema 演进史（训推对齐核心教训）

项目早期踩过严重的 `pyarrow` 读盘崩溃与训推模板失配坑，经历了四代数据结构演进才彻底收敛：

| 代际与代表文件 | 数据结构特征 | 暴露问题与结局 |
| :--- | :--- | :--- |
| **第 0 代：xLAM 原始数据** | `id` + `query` + `tools` + `answers` | 无对话角色、无 `<think>` 推理链、无拒答样本、未防泄漏去重，不可直接训练。 |
| **第 1 代：Filter 初筛产物**<br>`xlam_distill_raw.jsonl`<br>`xlam_rft_dedup_balanced.jsonl` | 顶层 `tools` 为嵌套 JSON 数组；`messages` 含自定义 `system`，且把工具列表用 ``Available tools: ```json ...``` `` 硬拼进 `user` 文本。 | ① **工程崩盘**：不同题目的 `default` 字段一会儿是 `int` 一会儿是 `str`，触发 `datasets/pyarrow` 类型推断直接报错；<br>② **训推失配**：与评测时 vLLM 渲染位置完全不符。 |
| **第 2 代：过渡修复版（已废弃）**<br>`xlam_rft_sft_ready.jsonl` | 将顶层 `tools` 转成字符串字段 `tools_json`，解决 `pyarrow` 报错。 | **冒烟评测 0%**：`messages` 仍保留把工具硬塞在 `user` 里的写法，模型完全不认识线上评测时 vLLM 注入在 `system` 里的 `<tools>` XML 标签。 |
| **第 3 代：标准 Hermes 终版（正式采用）**<br>`xlam_raw_hermes.jsonl`<br>`xlam_rft_hermes.jsonl`<br>`sft_v2_mixed_hermes_clean.jsonl` | 顶层仅保留 **序列化后的 OpenAI 标准 `tools` 字符串**（`[{"type": "function", "function": {...}}]`）+ **极简两轮 `messages`**（干净的纯 `user` 提问 + 带 `<think>` 的 `assistant` 回复）。 | **100% 逐字符训推对齐**：配合 `ms-swift` 的 `--agent_template hermes`，训练时框架自动将 `tools` 渲染为与 vLLM 线上推理完全一致的 `# Tools ... <tools>...</tools>` 系统提示词，同时彻底规避 `pyarrow` 异构字典报错。 |

### 4.4 SFT v2 跨源多干扰增量蒸馏（本机 26 分钟零 GPU 成本）

在第一阶段 GRPO 发现 1.5k 纯 xLAM 底座对真实口语 `Live` 分布覆盖不足后，通过 `scripts/data/build_sft_v2_pipeline.py` 实施跨源扩量：
- **配比与防泄漏校正**：放弃最初拍脑袋的 5,000 条计划（拒答占比易超 33% 恶化拒答税），精准定为 **2,472 条增量候选**（`sft_v2_prompts_2500.jsonl`，自动拦截 125 条 BFCL 相似题与 3,611 条旧 SFT 重复题）。
- **多干扰列表难度对齐**：引入 `hermes-function-calling-v1` / Glaive 真实对话题，**为每道题自动检索并注入 3–6 个真实干扰工具**，对齐 BFCL `live_multiple` 5–12 个候选工具的真实选型难度。
- **高性价比 API 选型与过滤合并**：经 4 模型实测与单价核算，接入阿里云百炼 OpenAI 兼容接口选用 `deepseek-v4.1-flash`（兼顾思考链质量与 4–6× 成本优势），本机 Mac **26 分钟**跑完 2,472 条采样（零 GPU 费用）；经 L1/L2 强校验保留 **1,795 条（72.6% 通过率，剔除 312 条 AST 偏差与 38 条假拒答）**，与 v1 的 1,595 条合并为 **3,390 条** `sft_v2_mixed_hermes.jsonl`（总拒答率 `29.8%`，跨源多干扰真实对话占 `36.6%`）。

---

## 五、SFT 两代迭代与两大生死级 Bug 排障

### 5.1 致命踩坑一：`-Base` 模型 LoRA 冻结词表层导致特殊 Token 坍缩为 `\tNdrFc`

- **诡异现象**：首次用常规 LoRA（`--target_modules all-linear`）训完 `Qwen3-4B-Base` 后，冒烟评测直接 **0%**，且每道题平均输出撞满 `1024 tokens` 不停机，日志里反复吐出神秘乱码字符串 `\tNdrFc`（Token ID `70564`）。
- **底层向量机理解析（为什么训 Instruct 不出事，训 Base 必踩坑？）**：
  1. `Qwen3-4B-Base` 词表（151,936 词）虽然预留了 `<think>` (`151667`)、`</think>` (`151668`)、`<tool_call>` (`151657`)、`</tool_call>` (`151658`)、`<|im_end|>` (`151645`) 的独立 ID，但**预训练阶段从未见过这些特殊控制符**，它们在 `embed_tokens` / `lm_head` 中的行向量完全是**未训练的随机/近似零向量**。
  2. 普通 LoRA 默认只挂在 Transformer 中间线性层，`embed_tokens` 与 `lm_head` 全程处于 `requires_grad=False` 冻结状态。
  3. 训练后中间层其实已经学会了正确的推理和 JSON 参数构造，并拼命把最后一层隐状态 $h$ 往特殊标签方向推；但解码时与被锁死的 `lm_head` 做点积 $\arg\max(W_{\text{lm\_head}} h)$，那几行“死向量”模长与方向全废，点积最高分每次都被词表里方向碰巧接近的冷门废词 `70564`（`\tNdrFc`）截胡——连结束符 `<|im_end|>` 也被替换成 `\tNdrFc`，导致 vLLM 永远收不到停机信号直至撞满 1024！
- **一行参数根治**：在 `swift sft` 中加入 **`--modules_to_save embed_tokens lm_head`** 解冻输入/输出词表层并在 `swift export --merge_lora true` 时完整写回权重，配合 `--agent_template hermes`，30 分钟重训后 `\tNdrFc` 彻底消失，**20 条冒烟集准确率当场从 `0%` 飙升至 `89.4%`**！

### 5.2 SFT v1 数据消融结果与“SFT 拒答税”发现

在相同基座、相同 2 Epoch 与完全一致的 LoRA 超参下严格对比两份 ~1.55k 训练集：

- **Raw SFT（1,543 条，0% 拒答）**：**58.32% Micro / 68.64% Macro**。正调用极度果断（`live_multiple` 高达 **74.4%**，`E2` 仅 `38` 题），但在拒答子集彻底崩盘（`irrelevance` 8.8%、`live_irrelevance` 10.4%，`E6` 高达 **1,010 题**）。
- **RFT SFT v1（`sft_qwen3_4b_rft_hermes_emb_20261128`，1,595 条，31% 伪拒答）**：**79.03% Micro（2,713/3,433）/ 82.98% Macro**，纯靠靶向配比与拒绝采样直接拉出 **+20.71% Micro** 硬差距，`E6` 暴降 **76.5%**（`1,010 → 237`），`live_simple` 达 **76.4%**（反超官方 74.4%）。
- **关键负向副产物——“SFT 拒答税”**：静态混入 31% 拒答数据后，模型整体调用阈值变保守，`E2` 保守漏调从 `38` 翻倍至 `89`（其中 `68` 题集中在 `live_multiple`），导致 `live_multiple` 从 `74.4%` 回落 `-3.9%` 至 `70.5%`。

<details>
<summary><b>展开查看：RFT SFT v1（79.03%）完整 8 子集 × E1–E6 交叉归因表</b></summary>

| Subset | Total | Acc | Fail | E1_FORMAT | E2_TOOL_SEL | E3_SCHEMA | E4_ARG_VAL | E5_PARALLEL | E6_OVER_CALL |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `simple` | 400 | 91.8% | 33 | 0 | 0 | 6 | 24 | 3 | 0 |
| `multiple` | 200 | 92.0% | 16 | 0 | 1 | 2 | 10 | 3 | 0 |
| `parallel` | 200 | 87.5% | 25 | 0 | 2 | 0 | 9 | 14 | 0 |
| `parallel_multiple` | 200 | 81.0% | 38 | 0 | 1 | 2 | 28 | 7 | 0 |
| `live_simple` | 258 | 76.4% | 61 | 0 | 17 | 2 | 40 | 2 | 0 |
| `live_multiple` | 1,053 | 70.5% | 311 | 2 | 68 | 11 | 211 | 18 | 1 |
| `irrelevance` | 240 | 88.3% | 28 | 0 | 0 | 0 | 0 | 0 | 28 |
| `live_irrelevance` | 882 | 76.4% | 208 | 0 | 0 | 0 | 0 | 0 | 208 |
| **总计 / Micro** | **3,433** | **79.03%** | **720** | **2 (0.3%)** | **89 (12.4%)** | **23 (3.2%)** | **322 (44.7%)** | **47 (6.5%)** | **237 (32.9%)** |

</details>

### 5.3 致命踩坑二：SFT v2 `<think>` 内部标签泄漏撞崩 vLLM 解析器（`+6.82%` 救回实录）

- **诡异反常现象**：用扩量至 3,390 条的初版 `sft_v2_mixed_hermes.jsonl` 训练 2 Epoch 后，评测总分竟暴跌至 **74.13% Micro**！但拆开归因表却发现：语义与拒答指标其实已全面碾压官方（`live_irrelevance` 93.0%、`irrelevance` 91.7%、`E6=82`、`E3=8`、`E4=245`），唯独 **`E1_FORMAT_ERROR` 从 v1 的 2 题离奇暴增至 366 题**（`parallel_multiple` 跌至 17.5%）。
- **逐层抓凶与全量历史审计**：
  1. 联查 EvalScope `reviews/*.jsonl` 与服务端 `vllm` 报错堆栈，定位到 `hermes_tool_parser.py:117 JSONDecodeError`——新蒸馏的数据里有 **496 / 3,390 条（14.6%）** 在 `<think>...</think>` 思考文本中**原样写出了字面量 `<tool_call>` 标签**（例如 *"We should emit three calls in separate `<tool_call>` blocks"*）。
  2. 模型学到这一习惯后，推理时在思考链里吐出未配对的 `<tool_call>` 字面量；而未开启推理剥离的 vLLM Hermes 解析器直接对全文做正则切分，把思考链里的自然语言当成 JSON 解析当场撞崩！
  3. 编写脚本一键审计 `outputs/eval/` 下全部 13 个历史实验目录，确认旧 SFT v1 / GRPO v1–v3 仅 4–8 条未解析（~0.15%），唯独 SFT v2 飙到 444 条，100% 锁定单一污染源。
- **根治重训（SFT v2 Clean）**：将全部 496 条样本 `<think>` 内部的裸标签替换为普通词 `tool call`（产出 `sft_v2_mixed_hermes_clean.jsonl`），并在 vLLM 部署侧显式开启 `--reasoning-parser qwen3` 先剥离思考块再进工具解析器。从 `Qwen3-4B-Base` 严格重训 2 Epoch（48 分钟）：
  - 总分从 `74.13%` **暴涨 +6.82% 至 80.95% Micro（2,779/3,433）/ 83.74% Macro**！
  - `E1` 暴降 **95.4%**（`366 → 17`），`live_irrelevance` 达 **92.5%**（超官方 +10.4%），`E3=17`、`E5=20`、`E6=89` 全面优于官方；剩余唯一主矛盾聚焦于强拒答带来的保守漏调 **`E2 = 203`** 与参数值 **`E4 = 308`**，为第二阶段 GRPO 提供了极其干净的攻坚靶点。

---

## 六、GRPO 强化学习五轮攻坚（奖励设计 × 难例挖掘）

### 6.1 三代奖励函数插件设计（`plugins/grpo_tool_reward.py`）

为防止线上 GPU 训练因边界异常（损坏 JSON、空串、类型错误、`NaN`）崩溃或发生静默 Reward Hacking，所有奖励逻辑均解耦在外部插件并通过本地 CPU 单元测试全覆盖后再上卡。插件共演进出 3 套注册于 `orms` 的奖励函数：

1. **消融对照臂 `tool_linear_reward`（朴素线性加权）**：
   - 公式：$R = 0.30 \cdot R_{\text{format}} + 0.30 \cdot R_{\text{tool}} + 0.40 \cdot R_{\text{arg}}$。
   - **缺陷（奖励稀释）**：当需要调工具但模型偷懒拒答时，只要没写坏标签，依然能稳拿 `0.30` 的格式同情分，加剧“保守拒答”倾向。
2. **严格分层门控主奖励 `tool_gated_reward`（值域 `[-0.8, 1.0]`）**：每一层门控精准对应阶段 2 抽检出的真实 Bad Case：

| 门控层级 / 场景 | 模型输出行为 | 奖励得分 | 针对的核心靶点 |
| :--- | :--- | :---: | :--- |
| **Gate 1：格式硬门控** | JSON 损坏、空输出、`<think>` 或 `<tool_call>` 未闭合/数量失配 | **`0.0`** | 一票否决杜绝 `E1` 格式错 |
| **Branch A：拒答题 (`gt=[]`)** | 未调任何工具且自然语言回复正文 `>= 5` 字符 | **`1.0 - len_penalty`** | 奖励礼貌追问/合规拒答（拦截空回复刷分） |
| **Branch A：拒答题 (`gt=[]`)** | 强行调用工具（不含常见伪造占位符） | **`-0.5`** | 非对称重罚 `E6` 过度调用 |
| **Branch A：拒答题 (`gt=[]`)** | 强行调用且命中占位符正则（`City, State`、`HH:MM`、`@example.com`、`TBD` 等） | **`-0.8`** | 靶向重锤 `live_irrelevance` 最高频占位符幻觉 |
| **Branch B：正样本 (`gt≠[]`)** | 保守拒答未输出任何工具调用 | **`0.0`** | **零同情分**，直接破除“SFT 拒答税（`E2`）” |
| **Branch B：正样本 (`gt≠[]`)** | 编造候选 Schema 之外的假工具名 | **`-0.3`** | 严打工具名幻觉（`E2`） |
| **Branch B：正样本 (`gt≠[]`)** | 工具集合匹配（无序贪心匹配 + 严格保类型比对 `"18" ≠ 18`） | **`0.20*F1 + 0.60*arg + 0.20*exact - len_penalty`** | 严打 `E3` 类型混淆/越界串味键与 `E4` 多填可选参，全对额外给 `+0.20` |
| **软长度护栏 (`len_penalty`)** | `<think>` 超过 `1,600` 字符按溢出比例线性扣分 | **`0.0 ~ -0.15`** | 防止 GRPO 思考链无限膨胀导致推理截断 |

3. **冠军版细粒度软梯度奖励 `tool_soft_gated_reward`（GRPO v5 破局关键）**：
   - **升级动因**：在硬门控 `GRPO v4` 中发现，参数值只要差一个词（如 `"New York"` vs `"New York, NY"`），单参数得分就从 `1.0` 断崖跌至 `0.0`，导致模型虽然敢调工具了（`E2` 降 30 题），但组内缺乏指引参数逼近真值的精细梯度，错题等量转移到了 `E4`（`+31` 题）。
   - **核心设计**：保留上述全部硬格式门控、拒答重罚（`-0.5 / -0.8`）与幻觉键重罚（每个 Schema 外越界键扣 `0.30`，多填可选键扣 `0.15`），将参数值比对升级为**连续相似度 `_soft_value_similarity`**：
     - **字符串**：`0.70 × 词级 Jaccard + 0.30 × SequenceMatcher 字符相似度`，部分分封顶 `0.75`；
     - **列表**：无序元素严格匹配 `F1`，部分分封顶 `0.75`；
     - **数值**：`25%` 相对误差内线性衰减，部分分封顶 `0.70`；
     - **跨类型严防死守**：`"18"` vs `18` 封顶 `0.25`，`"True"` vs `True` 封顶 `0.20`，绝不给类型混淆高分；
     - **精确匹配大奖**：合成公式为 `0.15 * tool_f1 + 0.60 * soft_arg + 0.25 * exact_bonus - len_penalty`，只有类型与值 100% 精确匹配才能拿到 `+0.25` 冲上满分 `1.0`。

### 6.2 单卡 GRPO 显存与吞吐排障

- 5 步冒烟跑通后发现 `num_generations=4` 组内采样太少导致 `frac_reward_zero_std`（组内零方差比例）偏高，遂升级至 **48GB GPU** 开启 **`vLLM Colocate` + `num_generations=8`**。
- 先后排除了三个典型显存坑：① 32GB 卡上 `vllm_gpu_memory_utilization=0.3` 导致 KV Cache 不足；② 开启 `--sleep_level 1` 触发 `cumem_allocator.cpp:249` 崩溃；③ `bs=16` 在 Qwen3 的 `151,936` 大词表上计算 `selective_log_softmax` 瞬时爆显存。
- **最终稳定配方**：`per_device_train_batch_size=2` + `gradient_accumulation_steps=16`（等效每步 32 completions）+ `vllm_gpu_memory_utilization=0.35` + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` + `--enable_thinking true`，全程显存稳跑在 **22–23 GiB**。

### 6.3 第一阶段 GRPO（基于 SFT v1 79.03% 底座：v1 → v2 → v3）

1. **GRPO v1（xLAM 1k，含 20% 简单删工具拒答）**：**77.80% Micro / 82.98% Macro**。`parallel_multiple` 暴涨 **+6.0%**（`81.0% → 87.0%`），`multiple` 冲上 **93.5%**（超官方），`E2` 降 9 题，平均输出压缩 **28%**（`152 → 109 tokens`）；但总分净掉的 42 题中有 **41 题全掉在 `live_irrelevance`（`E6 +41`）**——诊断日志发现简单拒答题 `8/8` 采样全满分（方差为 0，无任何强化梯度），而 80% 正样本有方差，单向把模型调用倾向整体往右拉偏！
2. **GRPO v2（35% 硬拒答：必填参缺失注入）**：编写 `build_grpo_v2_dataset.py`，不再简单删工具，而是向目标工具 Schema **自然注入用户未提供的必填参**（如 `auth_token`、`account_id`、`start_date`）构造高迷惑性硬负例。结果升至 **78.12% Micro / 83.02% Macro**，`irrelevance` 冲至 **89.2%**（超官方），`live_irrelevance` 拉回 `+14` 题，`E6` 下降 16 题。
3. **GRPO v3（50% Hermes + 50% xLAM 跨源混合）**：
   - *经典正则排障*：首轮运行 `build_grpo_v3_mixed_dataset.py` 时 Hermes 3 个桶产出全为 `0`！排查发现 Hermes 原始 system prompt 第一句就包含说明文字 `"within <tools> </tools> XML tags"`，导致 `re.search(r"<tools>(.*?)</tools>")` 每次只贪到第一个空标签即退出；改为 `re.findall` 过滤非空块后精准填满 1,000 条（同步拦下 54 条防泄漏样本）。
   - *结果与战略转折洞察*：取得 **78.18% Micro / 83.07% Macro**（宏平均反超 SFT v1，`E3` 压至 `18` 优于官方 `21`）。深入对比发现：在 1.5k 纯 xLAM 底座上，GRPO 在 Non-Live 题稳定涨 `+1.13%`，却在占 64% 权重的 Live 题跌 `~2%`——**证明 RL 只能激发底座已有分布，无法凭空修补 SFT 未见过的多干扰口语 API 分布**，从而直接催生了前文 **SFT v2（80.95%）** 的跨源扩量。

### 6.4 第二阶段 GRPO（基于 SFT v2 Clean 80.95% 底座：静态饱和 → DAPO 难例挖掘 → 软梯度突破）

1. **静态 1k GRPO 饱和诊断**：直接在 SFT v2 Clean 上跑静态 1k 集仅得 **81.01% Micro（+0.06%）**。训练日志揭露真相：末段连续出现 `reward=1.0`、`frac_reward_zero_std = 0.75~1.0`、`kl` 仅 `0.0006`（模型对绝大多数静态题 8 次采样全对或全同分，优势函数 $\hat{A}_i \equiv 0$ 原地空转），且 `max_completion_length=512` 截断了 12%–15% 的深度思考。
2. **DAPO 风格 `pass@4` On-Policy 边界难例挖掘（`mine_grpo_hard_boundary.py`）**：
   - 构造 **2,165 条**全新防泄漏多干扰候选池，用本地 vLLM 拉起 `sft-rft-v2-clean` 自身以 `n=4, temp=0.8` 跑摸底考并用 `ToolGatedORM` 实时打分：
   - **极具价值的诊断统计**：高达 **82.8%（1,792 / 2,165）** 的候选高难题对 81% 的强 SFT 模型已无有效梯度（`1,262` 条 4/4 全满分 + `437` 条低方差 + `93` 条 4/4 全零分）！
   - 最终仅筛出 **373 条（17.2%）** 落在 $0 < \text{pass@4} < 1$ 高方差决策边界的黄金难例（`grpo_hard_boundary_v4.jsonl`：含 `xlam_parallel_pos: 207`、`hermes_multi_pos: 92`、`xlam_multi_pos: 34`、`xlam_hard_irrel: 25`、`hermes_nat_irrel: 13`、`hermes_hard_irrel: 2`，即 89.3% 正样本边界 + 10.7% 硬拒答边界），恰好精准对准 SFT v2 的 `E2=203` 与多工具并行短板。
3. **硬门控（GRPO v4）vs 线性加权对照（Linear）vs 软梯度（GRPO v5 / v6）严格四臂单变量消融**：
   - 锁死完全相同的底座（`merged_sft_v2_clean`）、相同 373 条边界难例、相同超参（`max_completion_length=1024`、`num_generations=8`、`beta=0.005`、`lr=1e-5`、`max_steps=120`），**唯一变量仅为奖励函数**：
   - **GRPO Linear Control（朴素线性加权 `tool_linear_reward`）**：**81.24% Micro（2,789/3,433）/ 84.18% Macro**。线上日志与归因实锤了三大弊病：① **思考链膨胀与截断**：因缺乏软长度护栏，训练末步 `completions/mean_length` 暴涨至 **388 tokens**（触发 `6.25%` 撞满 1024 截断）；② **奖励稀释与方差萎缩**：`0.30` 格式保底分将分差压缩在窄区间，`reward_std` 一度跌至 `0.023`、末步 `frac_reward_zero_std` 仍达 `0.50`；③ **结构纪律退化**：无 Schema 越界惩罚导致 `E3_SCHEMA_TYPE` 恶化 **+29%（`17 → 22`）**、`E5_PARALLEL_CALL` 恶化 **+35%（`20 → 27`，`parallel_multiple` 跌回 `80.0%`）**。
   - **GRPO v4（硬 E4 `tool_gated_reward`）**：**80.75% Micro / 83.95% Macro**。`frac_reward_zero_std` 降至 `0.25`，`E2` 保守漏调一举砍掉 **30 题（`203 → 173`）**；但因二值参数匹配断崖，解锁出来的调用等量转化为参数小瑕疵 **`E4`（`+31` 题，`308 → 339`）**，呈现教科书式的 `E2 → E4` 瀑布迁移。
   - **GRPO v5（软 E4 v1 `tool_soft_gated_reward`）**：训练末段连续 4 步实现 **`frac_reward_zero_std = 0.0`**，冲至 **81.44% Micro（2,796/3,433）/ 84.62% Macro**，`E2` 累计砍掉 **50 题（`203 → 153`）**，`E4` 较 v4 回落 8 题。
   - **GRPO v6（软 E4 v2 `tool_soft_gated_v2_reward`，纯单模型最高冠军）**：在 v5 基础上将“乱填用户未提及的可选默认参”惩罚由 `-0.15/键` 强化至 `-0.25/键`，并新增 JSON Schema `enum` 违例压制（上限 `0.10`）。训练组内 `reward_std` 全程高达 `0.17~0.33`（线性对照的 2–3 倍），评测刷新纯单模型最高纪录 **81.53% Micro（2,799/3,433）/ 84.65% Macro**（总错题降至全场最低 **634 题**，`parallel` 冲上 **91.0%** 超官方 `+2.5%`，`E3` 压至全场最低 **16 题**，`E4` 进一步降至 `328` 题，拒答题误调率由 v5 的 `9.1%` 收敛回 `8.5%`）。

---

### 6.5 多轮交互与确定性 Schema 沙盒报错自纠拓展（Stage 7.5）

为打通从“单轮 Function Calling”向“多轮可自纠 Agent”的闭环，构建了零外部 API 依赖的 `plugins/schema_sandbox.py` 与防首轮污染两阶段多轮微调：
- **关键防退化设计（物理隔离 + `--loss_scale last_round`）**：若直接在多轮 SFT 数据中混入第 1 轮伪造错误调用并按默认全轮算 Loss，模型会被训练去在首轮主动犯错。因此将 **1,800 条全轮最优多轮数据**（500 条 Hermes 原生 `<tool_response>` 多步链 + 500 条缺参礼貌追问→用户补参→二轮调用 + 800 条单轮回放锚点，`--loss_scale default`）与 **450 条沙盒报错自纠数据**（拦截 6 类语法/类型/越界串味键错误回传 `role: tool` JSON，严格使用 `ms-swift --loss_scale last_round` 仅对第 2 轮修正动作计算交叉熵，验证集 Token 准确率达 **97.76%**）分阶段解耦训练（总耗时仅 ~13 分钟）。
- **BFCL-v3 Multi-Turn 600 Sessions 实测对比与瓶颈洞察**：
  - 单轮 `SFT v2 Clean` 零样本基线：`multi_turn_base` **1.0%** (2/200)、`multi_turn_miss_param` **1.0%** (2/200)、`Overall` **0.83%** (5/600)；
  - 多轮自纠 `SFT v3 + Sandbox SC`：`multi_turn_base` 跃升至 **4.5%（9/200，4.5 倍）**、`multi_turn_miss_param` 升至 **2.5%（5/200，2.5 倍）**、`Overall` 达 **2.50%（15/600，3.0 倍）**。
  - **深层技术反思**：BFCL-v3 Multi-Turn 并非静态问答，而是绑定有状态 Python 类实例（如 `GorillaFileSystem`、`TradingBot`），单个 Session 往往需要在**单轮用户指令内连续自主发起 3–4 次 `tool_call -> tool_output` 多跳状态探测**（全程累计 5–12 步串行执行）且要求最终内存对象状态 100% 吻合（单步准确率 $p$ 经 $K$ 步复合后按 $p^K$ 指数衰减）。静态 2 轮 `<tool_response>` SFT 虽能教会协议与追问，但要打穿长链有状态环境，下一代核心方向是对接可执行 Python 环境做 **On-Policy 多步轨迹级 GRPO**。

---

## 七、互补 Model Soup 终极收官与全周期实验总表

### 7.1 同源镜像互补分析与零训练权重融合

对比各阶段子集表现发现，同源于 `Qwen3-4B-Base` 的两支模型形成了完美的**能力镜像互补**：
- **SFT v1** 拒答约束适中、正样本出刀果断（`live_multiple` **70.5%**、`E2` 仅 `89`），但复杂拒答较弱（`live_irrelevance` 76.4%）；
- **GRPO v4 / v5** 经过跨源扩量与边界强化，拒答与多选结构极强（`live_irrelevance` **90.8%–91.3%**、`multiple` **92.0%–92.5%**、`E3=17`），但 `live_multiple` 仍受部分保守阈值拖累。

直接对两者合并后的 `safetensors` 全量权重做 **零训练成本 `0.5 / 0.5` 线性插值融合（Model Soup）**：
- **Soup A（`0.5 SFT v1 + 0.5 GRPO v4`）**：**81.36% Micro / 85.33% Macro**（距官方 `85.48%` 宏平均仅差 **0.15%**！），在 `live_simple`（**79.1%**）、`parallel_multiple`（**86.5%**）、`irrelevance`（**91.7%**）与 `E4=300` 上**全部同时超越两个父模型（涌现 `1 + 1 > 2` 效应）**，且平均输出仅 `115 tokens`、单题延迟 **2.059s**（比 SFT v2 提速 **43%**）。
- **Soup B（`0.5 SFT v1 + 0.5 GRPO v5`）**：**81.30% Micro / 85.06% Macro**，一举刷新 `multiple`（**94.0%**）与 `irrelevance`（**92.1%**）两项全场最高单项纪录，并将最难的 `live_multiple` 拉回 **69.9%**。

### 7.2 全周期 14 组核心实验与消融总表

| 阶段与模型标识 | 训练数据 / 核心策略 | Micro (Overall) | Macro (8子集等权) | E1 格式 | E2 选工具/漏调 | E3 Schema/类型 | E4 参数值 | E5 并行数量 | E6 过度调用 | 核心实验结论与里程碑意义 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **0. Qwen3-4B-Base** | 零样本预训练基座 | *调用全 0%* | - | 主导 | - | - | - | - | 0 | 无 `<tool_call>` 协议能力，需 SFT 冷启动 |
| **Ref. Qwen3-4B (nothink)** | **官方同尺寸全量后训练标杆** | **82.73%** (2840) | **85.48%** | 3 | 90 | 21 | 266 | 26 | 187 | 锚定 4B 目标线；Live 错题占 80.4% |
| **1. SFT v0 (踩坑版)** | 工具拼入 `user` + 冻结 `lm_head` | 0.00% | 0.00% | 全部 | - | - | - | - | - | 暴露训推失配与特殊 Token 坍缩 `\tNdrFc` |
| **2. Raw SFT v1** | xLAM 随机蒸馏 1,543 条 (0% 拒答) | 58.32% | 68.64% | - | 38 | - | - | - | 1,010 | 正调用强 (`live_multi` 74.4%)，拒答彻底崩盘 |
| **3. RFT SFT v1** | xLAM 靶向 RFT 1,595 条 (31% 拒答) | 79.03% (2713) | 82.98% | 2 | 89 | 23 | 322 | 47 | 237 | **较 Raw 暴涨 +20.71%**；发现“SFT 拒答税” |
| **4. GRPO v1** (on SFT v1) | xLAM 1k (20% 简单拒答) + `gated` | 77.80% | 82.98% | - | 80 | - | - | - | 278 | 并行多调 `+6%`，但简单拒答零梯度致 `E6+41` |
| **5. GRPO v2** (on SFT v1) | xLAM 1k (35% 缺必填参硬拒答) | 78.12% | 83.02% | - | - | - | - | - | 262 | `irrelevance` 达 89.2% 超官方，`E6` 回落 |
| **6. GRPO v3** (on SFT v1) | 50% Hermes + 50% xLAM 1k | 78.18% | 83.07% | - | - | 18 | - | - | - | 宏平均超 SFT v1；确诊 1.5k 底座缺 Live 分布 |
| **7. Soup v1** (`SFTv1+GRPOv3`) | 0.5 / 0.5 线性权重融合 | 78.09% | 82.94% | - | - | - | 322 | - | - | 验证同源融合可行性，延迟降至 1.977s |
| **8. SFT v2 (脏版)** | 跨源多干扰 3,390 条 (未洗 `<think>`) | 74.13% | - | **366** | - | 8 | 245 | - | 82 | 496 条 `<think>` 内 `<tool_call>` 撞崩 vLLM |
| **9. SFT v2 (Clean)** | 3,390 条洗净标签 + `qwen3` 解析器 | **80.95%** (2779) | **83.74%** | **17** | 203 | 17 | 308 | 20 | 89 | **修复泄漏暴涨 +6.82%**；`live_irrel` 92.5% |
| **10. Static GRPO** (on v2) | 静态 1k 集 (`max_comp=512`) | 81.01% | 83.96% | - | - | - | - | - | - | 75%–100% 步零方差饱和，仅微涨 `+0.06%` |
| **11. GRPO Linear Ctrl** | **373 边界难例** + `tool_linear_reward` | 81.24% (2789) | 84.18% | 6 | 169 | 22 | 330 | 27 | 90 | 训练末步思考链膨胀至 388 tok，`E3` (`17→22`) 与 `E5` (`20→27`) 退化 |
| **12. GRPO v4 (硬 E4)** | **373 边界难例** + `tool_gated` | 80.75% | 83.95% | - | 173 | - | 339 | - | - | `E2` 砍 30 题，但二值断崖致 `E2→E4 (+31)` 迁移 |
| **13. GRPO v5 (软 E4 v1)** | **373 边界难例** + `tool_soft_gated` | 81.44% (2796) | 84.62% | - | **153** | 17 | 331 | - | - | 打破 `E2→E4` 断崖 (+0.69% vs v4)，末段零方差率 0.0 |
| **14. GRPO v6 (软 E4 v2)** | **373 边界难例** + `tool_soft_gated_v2` | **81.53%** (2799) | **84.65%** | 12 | 164 | **16** | **328** | 21 | 93 | **纯单模型最高纪录**！`parallel` **91.0%** (超官方 +2.5%)，`E3=16` 全场最优 |
| **15. Soup A** (`SFTv1+GRPOv4`) | 0.5 / 0.5 互补模型融合 | 81.36% | **85.33%** | - | - | - | **300** | - | - | **全场最高 Macro**（距官方仅 0.15%），实测 93.5 tok，延迟 2.06s |
| **16. Soup B** (`SFTv1+GRPOv5`) | 0.5 / 0.5 互补模型融合 | 81.30% | 85.06% | - | - | - | - | - | - | 刷新 `multiple` **94.0%**、`irrelevance` **92.1%** 纪录 |

---

## 八、工程资产地图、标准复现命令与面试提纲

### 8.1 四层工程目录架构

遵循 **“数据防泄漏、配置可复现、CPU/GPU 分离、重资产不入 Git”** 四大原则组织：

1. **数据层（`data/`）**：
   - `data/raw/`：原始公开种子库（xLAM / Hermes），只读且 `.gitignore` 忽略；
   - `data/eval_locked/bfcl_v3_fingerprints.json`：封存的 4,441 条 BFCL-v3 指纹红线库（严禁参训）；
   - `data/heldout/heldout_balanced_600.jsonl`：600 条四桶均衡本地验证集；
   - `data/processed/`：经防泄漏与三层过滤的正式训练集（如 `xlam_raw_hermes.jsonl`、`xlam_rft_hermes.jsonl`、`sft_v2_mixed_hermes_clean.jsonl`、`grpo_hard_boundary_v4.jsonl`）。
2. **配置与插件层（`configs/` + `plugins/`）**：
   - `configs/eval/bfcl_v3_locked.yaml`：锁死的 EvalScope 评测基准配置；
   - `plugins/grpo_tool_reward.py`：挂载给 `ms-swift` 的外部奖励插件（注册 `tool_linear_reward`、`tool_gated_reward`、`tool_soft_gated_reward`）。
3. **执行脚本与测试层（`scripts/` + `tests/`）**：
   - `scripts/analysis/classify_errors.py`：纯 CPU E1–E6 瀑布错题归因与 Bad Case 抽样脚本；
   - `scripts/data/verify_dataset.py`：开机前必跑的 JSONL 格式、Schema 与 5-gram Jaccard 防泄漏校验脚本（配套造数管线：`build_rft_dataset.py`、`build_sft_v2_pipeline.py`、`build_grpo_v2_dataset.py`、`build_grpo_v3_mixed_dataset.py`、`mine_grpo_hard_boundary.py`）；
   - `tests/`：25 项 `pytest` 本地 CPU 单元测试（覆盖三套 GRPO 奖励边界、E1–E6 归因器、防泄漏校验器）。
4. **产出与沉淀层（`outputs/` + `reports/`）**：
   - `outputs/{checkpoints,eval,logs}/`：模型权重与逐条评测明细（被 `.gitignore` 忽略，强制 `save_total_limit=2~3`）；
   - `reports/`：实验主台账 `experiments.md` 与本复盘文档。

### 8.2 核心阶段标准复现命令速查

#### （1）开机前本地 CPU 必检（0 GPU 消耗）
```bash
# 1. 运行全量单元测试（校验奖励插件、归因器与防泄漏校验器）
pytest tests/ -v

# 2. 校验目标训练集 Schema 合法性与 BFCL-v3 防泄漏断言
python scripts/data/verify_dataset.py --input data/processed/sft_v2_mixed_hermes_clean.jsonl
python scripts/data/verify_dataset.py --input data/processed/grpo_hard_boundary_v4.jsonl
```

#### （2）SFT 训练标准命令（以 `Qwen3-4B-Base` 高秩 LoRA + 解冻词表层为例）
```bash
export MODELSCOPE_CACHE=/root/autodl-tmp/cache/modelscope
CUDA_VISIBLE_DEVICES=0 swift sft \
  --model Qwen/Qwen3-4B-Base \
  --tuner_type lora \
  --lora_rank 32 \
  --lora_alpha 64 \
  --target_modules all-linear \
  --modules_to_save embed_tokens lm_head \
  --agent_template hermes \
  --dataset data/processed/sft_v2_mixed_hermes_clean.jsonl \
  --split_dataset_ratio 0.05 \
  --torch_dtype bfloat16 \
  --num_train_epochs 2 \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 8 \
  --learning_rate 1e-4 \
  --warmup_ratio 0.05 \
  --max_length 4096 \
  --gradient_checkpointing true \
  --eval_steps 50 \
  --save_steps 100 \
  --save_total_limit 2 \
  --logging_steps 10 \
  --seed 42 \
  --output_dir outputs/checkpoints/sft_qwen3_4b_v2_clean
```

#### （3）GRPO 强化学习标准命令（DAPO 373 边界难例 + 软 E4 梯度奖励 + vLLM Colocate）
```bash
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
swift rlhf \
  --rlhf_type grpo \
  --model outputs/checkpoints/merged_sft_v2_clean \
  --dataset data/processed/grpo_hard_boundary_v4.jsonl \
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
  --output_dir outputs/checkpoints/grpo_qwen3_4b_v5_soft_gated
```

#### （4）双环境隔离评测与本地归因命令
```bash
# 终端 1（主环境）：拉起 vLLM 本地 OpenAI 兼容服务（带 qwen3 思考解析器）
export MODELSCOPE_CACHE=/root/autodl-tmp/cache/modelscope
CUDA_VISIBLE_DEVICES=0 swift deploy \
  --model outputs/checkpoints/merged_grpo_v5_soft_gated \
  --infer_backend vllm \
  --vllm_gpu_memory_utilization 0.85 \
  --vllm_max_model_len 8192 \
  --reasoning_parser qwen3 \
  --host 127.0.0.1 --port 8000 \
  --served_model_name qwen3-4b-grpo-v5

# 终端 2（独立 venv_eval 环境）：锁死参数跑 BFCL-v3 全量 3,433 题
source /root/autodl-tmp/venv_eval/bin/activate
evalscope eval \
  --model qwen3-4b-grpo-v5 \
  --api-url http://127.0.0.1:8000/v1 \
  --api-key EMPTY \
  --eval-type openai_api \
  --datasets bfcl_v3 \
  --dataset-args '{"bfcl_v3": {"subset_list": ["simple", "multiple", "parallel", "parallel_multiple", "live_simple", "live_multiple", "irrelevance", "live_irrelevance"], "extra_params": {"is_fc_model": true}}}' \
  --generation-config '{"temperature": 0.0, "max_tokens": 1024, "parallel_tool_calls": true}' \
  --work-dir outputs/eval/grpo_qwen3_4b_v5_soft_gated

# 本地 CPU：运行 E1-E6 瀑布错题归因与 Bad Case 抽样
python scripts/analysis/classify_errors.py \
  --eval-dir outputs/eval/grpo_qwen3_4b_v5_soft_gated \
  --sample-per-type 25 --seed 42
```

---

### 8.3 面试 3 分钟 STAR 讲述框架

- **S/T（背景与挑战）**：
  围绕权威的 BFCL-v3 全量 3,433 题单轮工具调用评测，从**零对话与零工具能力**的 `Qwen3-4B-Base` 毛坯基座出发，在单卡有限算力与严格防泄漏协议下，完整打通“错误归因 → RFT 数据工程 → SFT → GRPO → 模型融合”后训练闭环，对标官方全量后训练的 `Qwen3-4B`（82.73% Micro / 85.48% Macro）。
- **A（四大硬核动作与排障亮剑）**：
  1. **量化归因先行，拒绝盲目刷数**：自建 E1–E6 六级互斥瀑布归因器，精准锁定“跨工具参数串味（E3）”、“占位符脑补（E6）与保守反问（E2）跷跷板”及“类型/可选参偏差（E4）”四大根因。
  2. **抓出 `-Base` 模型 LoRA 特殊 Token 未训练陷阱 + RFT 严控消融**：定位首次冒烟 0% 与吐 `\tNdrFc` 的双根因（训推 Hermes 模板错位 + Base 模型词表层特殊控制符未受训被冷门词截胡），通过 `--agent_template hermes` 与 `--modules_to_save embed_tokens lm_head` 一举修通；在严格同规模对照中，5-gram 防泄漏 + 三层 AST 拒绝采样的 RFT 集较朴素蒸馏暴涨 **+20.71%**（58.32% → 79.03%）。
  3. **跨源扩量与解析器级深潜排障**：针对纯 xLAM 底座 Live 分布不足，本机零 GPU 成本增量合成 3,390 条多干扰混合集；深挖 `E1` 异常暴增至 366 题的真相，抓出 496 条样本 `<think>` 内引用 `<tool_call>` 字面量撞崩 vLLM 解析器，清洗重训后单次跃升 **+6.82% 至 80.95%**。
  4. **DAPO `pass@4` 边界挖掘 + 软梯度奖励破除 RL 断崖**：针对强 SFT 后静态 GRPO 零方差空转，实测证实 2,165 候选池中 **82.8% 已无梯度**，筛出 **373 条**高方差边界难例；发现硬门控二值参数匹配导致 `E2 → E4` 等量转移后，设计保类型的连续软梯度奖励 `tool_soft_gated_reward`，纯单模型冲至 **81.44% Micro / 84.63% Macro**；最后利用同源互补性做零成本 Model Soup，打出 **85.33% Macro** 与 **2.06s（-43%）** 低延迟。
- **R（结果与诚实的技术反思）**：
  仅凭 **3,390 条 SFT + 373 条 GRPO** 高信噪比样本，从 0% 起步在 5 个核心子集上反超官方 `Qwen3-4B`，宏平均逼近至 `0.15%` 以内；同时客观指出剩余约 `1.3%~1.7%` 的 Micro 差距主要集中在 `live_multiple` 的长尾领域隐式参数规范化（E4 世界知识与约定俗成格式覆盖），下一代演进方向是引入**可执行工具沙盒与多轮报错自纠（Execution-Feedback Multi-Turn RL）**。
