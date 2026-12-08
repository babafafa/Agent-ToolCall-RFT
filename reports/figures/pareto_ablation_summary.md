# GRPO 奖励消融与 Accuracy-Latency 帕累托对比表

| 实验 / 模型 | Micro Acc | Macro Acc | 正样本调用率 (Pos Call%) | 拒答题误调率 (Irrel OverCall%) | 平均输出 Tokens | 平均 `<think>` 字符数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Raw SFT v1 (0% Irrel)` | 58.32% | 68.64% | - | - | 148.0 | - |
| `RFT SFT v1 (1.6k)` | 79.03% | 82.98% | - | - | 152.0 | - |
| `GRPO v3 (on SFT v1)` | 78.18% | 83.07% | - | - | 109.0 | - |
| `SFT v2 Clean (3.4k)` | 80.95% | 83.74% | - | - | 195.0 | - |
| `GRPO v4 (Hard-E4)` | 80.75% | 83.98% | - | - | 168.0 | - |
| `GRPO v5 (Soft-E4 Best)` | 81.44% | 84.63% | - | - | 154.0 | - |
| `Model Soup (SFTv1+GRPOv4)` | 81.36% | 85.33% | - | - | 115.0 | - |
| `Official Qwen3-4B (nothink)` | 82.73% | 85.48% | - | - | 68.0 | - |
