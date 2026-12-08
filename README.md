# 面向微服务根因分析的大语言模型智能体跨系统泛化能力研究

> 当前仓库包含**阶段一（第 1～3 周）任务目标、完成情况交付物**，以及衔接阶段二落地的**统一五工具只读评测框架（Harness 层）**代码与单元测试。

---

## 一、课题研究目标与三个递进研究问题

本课题旨在构建横跨 `OpenRCA 1.0`、`RCAEval` 与 `OpenRCA 2.0` 的统一五工具只读评测环境，在源微服务系统甲上微调轻量级开源大语言模型智能体，再不改动参数直接迁移至未见异构系统乙开展零样本（Zero-shot）评测，依次回答以下三个递进问题：

1. **RQ1 · 跨系统迁移总量**：在源系统甲训练获得的准确率提升，零样本迁移至未见异构系统乙后还能保留多少（统一在同一系统内部纵向对比训练后减训练前）？
2. **RQ2 · 证据获取层与最终决策层双层归因**：将多轮交互轨迹拆分为前半段**证据获取层**（工具调用序列与返回遥测摘要）和后半段**最终决策层**（根因结论推导），定位跨系统退化主要发生在证据搜索阶段还是结论判别阶段。
3. **RQ3 · 服务名匿名化记忆对照**：通过同例五处一致、跨例重新随机打乱的无意义编号替换，检验源系统提升中有多少依赖记住特定组件名字的快捷路径。

---

## 二、阶段一（第 1～3 周）任务完成情况核对

对照课题启动指南阶段一（第 1～3 周）验收标准与四项必交交付物，当前完成情况如下：

| 阶段一任务项 | 验收硬标准 | 当前状态 | 仓库对应交付文件 |
| :--- | :--- | :---: | :--- |
| **1. 核心文献精读** | 完成 10 篇必读文献及补充文献《ORCA-bench》阅读笔记，摸清方法与局限 | **已完成** | [docs/stage1_literature_notes.md](docs/stage1_literature_notes.md) |
| **2. 三基准样本核查与五列对比表** | 手动核对 `OpenRCA`、`RCAEval`、`OpenRCA 2.0` 真实遥测与真值文件，列清系统、题数、模态、真值格式与官方指标算法 | **已完成** | [docs/stage1_benchmark_comparison.md](docs/stage1_benchmark_comparison.md) |
| **3. 一页纸课题复述与框架设计草图** | 用自己的话复述三个研究问题，给出双基准统一评测框架与五工具接口设计 | **已完成（待老师确认）** | [docs/stage1_restatement_and_design.md](docs/stage1_restatement_and_design.md) |
| **4. 10 例环境跑通验真（`E01`）** | 10 例跑通零报错，得分与原仓库报告同量级，记录单题耗时与 Token 开销 | **已完成** | [results/E01_stage1_smoke10/](results/E01_stage1_smoke10/summary.csv) |
| **5. 四项需冻结实验设定方案草案** | 按「怎么做、为什么、备选是什么」提前起草数据划分、自加指标公式、基线选型与训练超参方案供审阅 | **已起草（待老师确认）** | [docs/stage1_frozen_proposals.md](docs/stage1_frozen_proposals.md) |

### 阶段一 10 例环境验真（`E01_stage1_smoke10`）实测摘要

- **评测子集与模型**：`OpenRCA Market/cloudbed-1` 前 10 例，基座模型 `Qwen/Qwen3-14B-AWQ`（`T=0.0`），经官方 `main/evaluate.py` 验算。
- **运行稳定性与开销**：10/10 例全部零报错、零回退跑通；单题平均耗时 **`17.52 s`**（中位数 `17.27 s`，总墙钟 `115.0 s`），单题平均消耗 **`23,960.3` tokens**。
- **得分量级核对**：`Strict Acc = 30.0%`，`Partial Acc = 50.0%`，`Component Acc = 50.0%`（与 `EviRCA` 论文报告的 `Market 29.7%` 处于同一量级，确认数据读取、工具调用与官方正则评分链路无误；四件套归档见 `results/E01_stage1_smoke10/`）。

---

## 三、统一五工具评测 Harness 层实现（`src/rca_eval/`）

在完成阶段一数据格式摸底的基础上，已先行把统一评测底座（Harness 层）落地为独立可安装的 Python 包 `rca-eval`，保证**同一份智能体代码不改一行即可运行于三套公开基准**：

- **五个标准只读查询工具（`src/rca_eval/tools.py`）**：
  1. `list_services()`：列出候选服务/Pod/节点层级及当前系统可用模态；
  2. `query_metrics(component, start_time, end_time, kpi_filter)`：自动计算相对窗外基线的 Z-score、首次异常时刻 `onset` 与降采样序列；
  3. `query_logs(component, start_time, end_time, keyword, limit)`：聚合错误/告警日志突增摘要，无日志系统（如 `Telecom`）返回结构化 `modality_unavailable` 提示；
  4. `query_traces(component, start_time, end_time, direction, only_anomalous)`：统计上下游调用延迟（p50/p95/max）与错误率，无调用链系统（如 `RE2-SS`）优雅降级；
  5. `get_topology(component)`：返回服务调用依赖有向边及 `Pod -> Node / Service` 归属关系。
- **三基准数据适配器（`src/rca_eval/adapters/`）**：自动归一化秒/毫秒/微秒/纳秒时间戳与 `UTC+8` 时区，屏蔽 `OpenRCA`（多 cloudbed CSV）、`RCAEval`（Parquet/CSV 盲测去路径真值泄漏，支持剔除与 `Market` 同源的 `RE2-OB`）及 `OpenRCA 2.0`（Parquet + PAVE 因果图）底层格式差异。
- **智能体与官方对齐评分器（`src/rca_eval/agents/`、`evaluators/`）**：提供极简多轮 `UnifiedReActAgent`、`PiRCAAgent`（通过隔离扩展 `pi_extension/rca_tools.ts` 将同一套 5 工具只读 Harness 接入 `@earendil-works/pi-coding-agent`、`--agent pi` 运行）、基线封装以及严格复现官方固定键序正则与 `±60 s` 全排列匹配的 `openrca_scorer` 和 `rcaeval_scorer`，均配有完整离线单元测试。

---

## 四、目录结构与快速验证命令

```text
rca-harness/
├── configs/                 # 默认评测参数配置 (default_eval.yaml)
├── docs/                    # 阶段一必交文档（文献笔记、三基准对比表、复述与设计草图、待确认方案）
├── results/
│   └── E01_stage1_smoke10/  # 阶段一 10 例环境跑通四件套归档
├── scripts/
│   └── run_eval.py          # 统一五工具 Harness 命令行评测入口（支持 --agent react / pi / baseline）
├── src/rca_eval/            # Harness 核心库（schema, timeutil, tools, adapters/, agents/, evaluators/）
├── tests/                   # 适配器、五工具、评分器与 ReAct 循环单元测试
└── pyproject.toml           # 包定义与 pytest 配置
```

本地安装依赖并运行单元测试（不依赖原始大体积数据集或 GPU，使用内置合成夹具验证全部五工具与评分器边界）：

```bash
pip install -e ".[dev]"
python -m pytest -v
```

连接本地或服务器 `vLLM` OpenAI 兼容接口运行评测示例（数据与模型权重均在服务器本地读取，不入库）：

```bash
python scripts/run_eval.py \
  --benchmark openrca \
  --data-root /path/to/OpenRCA \
  --system Market/cloudbed-1 \
  --agent react \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3-14B-AWQ \
  --limit 10 \
  --out-dir results/smoke_check
```

---

## 五、下一步计划与待指导教师确认事项

1. 请老师审阅 [docs/stage1_restatement_and_design.md](docs/stage1_restatement_and_design.md) 中的课题复述与框架草图是否存在理解偏差；
2. 请老师审阅 [docs/stage1_frozen_proposals.md](docs/stage1_frozen_proposals.md) 中拟定的四项核心方案（数据划分、证据层自加指标公式、双强基线选型、阶段三采样与微调超参）；
3. 经老师确认无误后，正式推进阶段二（第 4～6 周）双强基线（`OpenRCA RCA-Agent` 与 `EviRCA`）全集复现与误差核对。
