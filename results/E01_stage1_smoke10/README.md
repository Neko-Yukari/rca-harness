# E01_stage1_smoke10

在 OpenRCA `Market/cloudbed-1` 前 10 例上运行官方 `EviRCA`（基座 `Qwen/Qwen3-14B-AWQ`）并经官方 `main/evaluate.py` 验真，全部 10 例零报错零回退完成（总墙钟 115.0s，单题均耗时 17.52s，均耗 23960 tokens）。
官方评分结果：Strict Acc = 30.0%，Partial Acc = 50.0%，Component Acc = 50.0%，与 EviRCA 原文 Market 29.7% 处于同一量级。
结论边界：本实验仅用于阶段一环境、遥测读取、vLLM 工具调用与官方评分链路验真，10 例样本量不足以作为系统级显著性比较依据。
