# 课题复述与双基准统一评测框架设计

本文档对应课题第 3 周必交的“一页纸课题复述”与“双基准统一评测框架与模块设计草图”，以平实、可落地的工程语言界定课题主线、三个递进研究问题（RQ1～RQ3）以及支撑全周期实验的软件模块契约。

---

## 一、一页纸课题复述

### 1.1 研究背景与现实动机

现代企业软件普遍采用微服务架构，一次局部资源耗尽或代码异常会沿网络调用链与共享底层基础设施向外级联扩散，致使大量上游接口同时告警。微服务根因分析（RCA）的任务，就是从故障期间产生的指标（Metrics）、日志（Logs）与调用链（Traces）三类多模态遥测数据中，准确定位出最早引发故障的源头组件及其原因与起始时刻。

由于单次故障的原始遥测数据常达数十兆字节以上，远超语言模型单次上下文窗口，业界通常构建基于 ReAct（推理—调用工具—观察结果）循环的大语言模型智能体来按需取证。近年来，已有研究尝试通过监督微调（SFT）或强化学习（RL）提升轻量级开源模型（如 `7B`～`14B` 参数规模）的根因分析能力，以兼顾部署成本与企业数据隐私。然而，现有训练工作普遍在同一微服务系统内部随机切分训练集与测试集——例如 `OpsAgent` 自身的消融实验（Table 2）显示，其 `Qwen2.5-14B` 在 `OpenRCA` 上从 `8.27%` 提升到 `16.54%` 时，去掉 PPO 训练仅靠同系统历史经验检索就已达到 `12.78%`，而去掉经验检索只留 PPO 更新仅为 `10.53%`。另一方面，`OpsHarness` 在跨基准测试中指出，面向 `OpenRCA` 定制的 `RCA-Agent` 直接迁移到 `RCAEval` 上测试时，Top-1 准确率跌至 `5.1%`（裸通用智能体为 `38.0%`）。

同系统内部评测掩盖了一个核心问题：微调后的小模型在原系统上取得的分数提升，究竟是因为学会了**跨系统通用的故障排查逻辑**（先抓业务入口异常窗口，再顺拓扑/调用链下钻，最后比对时间先后与幅度确定源头），还是仅仅记住了**这套固定系统的拓扑关系、常见故障类型或高频出事的服务名字**？

### 1.2 核心实验设计思路与三大递进研究问题

本课题构建一套统一的五工具只读评测框架，使同一份智能体代码在不做任何修改的前提下即可接入 `OpenRCA`、`RCAEval` 与 `OpenRCA 2.0`。在此基础上，基线复现沿用 `Qwen3` 系列（`Qwen3-32B-AWQ` / `14B`）以对齐已发表工作，而跨系统采样与微调主线升级至最新 `qwen3_5` 混合线性/全注意力架构系列（由 `Qwen/Qwen3.8-27B` 在训练系统甲 `OpenRCA Market` 上通过拒绝采样收集正确示范轨迹，对学生基座 `Qwen/Qwen3.8-27B` 执行 4-bit QLoRA 自蒸馏微调，或在 24 GB 单卡显存与吞吐约束下选用同架构 `Qwen/Qwen3.5-9B` 执行 LoRA SFT，已排除实测体量达 335.3 GB MoE 无法单卡部署的 `Qwen3.8-Flash-Next`，并可选保留 `Qwen3-8B` 对照组）。随后不改动任何参数，直接将其放到完全未见且架构异构的测试系统乙（同基准 `OpenRCA Bank` 与跨基准 `RCAEval RE2` 非同构子集）做零样本（Zero-shot）评测，并在同一基座内逐层拆解回答以下三个递进问题：

1. **RQ1 · 跨系统迁移总量（第 7～9 周回答）**
   在系统甲上训练好的开源小语言模型智能体，不改参数直接迁移到未见系统乙后，零样本准确率相比未微调基座提升了多少？以“同一系统内纵向计算训练后减训练前”为严格口径，对比系统乙的净迁移增益（$\Delta_{\text{乙}}$）与系统甲留出测试集的同系统增益（$\Delta_{\text{甲}}$），定量测定有多少比例的能力真正跨系统保留了下来。
2. **RQ2 · 证据获取层 vs 最终决策层双层归因（第 10～11 周回答，论文核心创新点一）**
   将多轮交互轨迹显式切分为前半段**证据获取层**（第 $1\dots T$ 轮发出的工具调用序列及工具返回的所有遥测原文）和后半段**最终决策层**（依据既有证据原文推导最终根因 JSON 结论）。先在第 10 周完全剥离最终答案，用三项独立指标——根因服务命中率（RCHR）、命中样本首次命中步数（FHS）及在 `OpenRCA 2.0` 上计算的因果路径节点覆盖率（CPR）——度量智能体“查得准不准、找得快不快”；再在第 11 周通过 **2×2 双层交叉替换实验**，把存盘的前半段证据原文分别喂给训练前与训练后的模型重新做最终判决，从而精确隔离换系统后的能力退化究竟是“不会在新系统找证据”，还是“已经查到了正确证据却在最后判错了”。
3. **RQ3 · 服务名匿名化记忆对照（第 12 周回答，论文核心创新点二）**
   针对测试系统乙全集与训练系统甲留出测试集，通过工具双向映射层在提示词、指标、日志、调用链与拓扑五处同步将所有带有业务语义的真实服务名（如 `inventory-db`、`checkoutservice`）替换为无意义编号 `service-01`, `service-02`, …，做到**同一个案例内部五处映射严格一致，不同案例之间重新随机打乱编号对应关系**，并在评测前运行脚本硬检查确保全部原服务名逐词检索 **0 命中**。分别重测训练前与训练后模型的 3 个随机种子结果：若准确率波动在 `2 × std` 以内，说明学到的是与服务名无关的通用排查策略；若显著跌落超过 `2 × std`，则直接量化出原有提升中依赖“记住服务名捷径”的占比。

---

## 二、双基准统一评测框架与模块设计草图

### 2.1 系统整体分层架构图

框架遵循“适配器抹平底层格式差异、工具层提供统一只读视角、匿名化层做透明双向拦截、轨迹持久化层支撑双层交叉替换”的原则设计，确保智能体代码一行不改即可横跨三大公开基准。

```mermaid
flowchart TD
    subgraph Layer1["顶层：智能体、基线与训练（换基准不改代码）"]
        Agent["ReActAgent（Qwen3 / Qwen3.8 系列统一调用）"]
        Baselines["强基线适配：OpenRCA RCA-Agent / EviRCA"]
        Trainer["训练链：拒绝采样 -> 4 项冒烟检查 -> LoRA SFT"]
        CrossSwap["第 11 周双层交叉替换器（固定 evidence_steps 重判）"]
    end

    subgraph Layer2["中层：统一五工具契约与双向匿名化拦截"]
        Tools["UnifiedToolset：1. list_services · 2. query_metrics · 3. query_logs · 4. query_traces · 5. get_topology"]
        Anon["第 12 周 BidirectionalServiceAnonymizer（同例一致、跨例打乱 + 0 命中硬检）"]
        Tools <--> Anon
    end

    subgraph Layer3["底层：数据适配器与标准评分器"]
        Adp1["OpenRCAAdapter（s/ms 自动归一化, UTC+8）"]
        Adp2["RCAEvalAdapter（RE2 Parquet/CSV, SockShop 无 Trace 门控）"]
        Adp3["OpenRCA2Adapter（Parquet + PAVE CausalGraph）"]
        Scorer["Evaluators：openrca_scorer（正则键序锁死）/ rcaeval_scorer / evidence_metrics"]
    end

    Agent --> Tools
    Baselines --> Tools
    Trainer --> Agent
    Agent -->|"保存 AgentTrajectory JSONL"| CrossSwap
    Anon --> Adp1
    Anon --> Adp2
    Anon --> Adp3
    Agent --> Scorer
    CrossSwap --> Scorer
```

### 2.2 核心模块目录与职责划分

工程代码根包位于 `src/rca_eval/`，各核心模块职责如下：

| 模块路径 | 核心类与函数 | 职责说明 |
| :--- | :--- | :--- |
| `src/rca_eval/schema.py` | `RCACase`, `ToolCallRecord`, `AgentTrajectory`, `CausalGraph` | 统一案例表示（时间窗、提问要素 `asked_fields`、待答故障数 `num_faults`、候选组件/原因闭集、真值）；将智能体单次运行轨迹显式切分为 `evidence_steps` 与 `decision_output` |
| `src/rca_eval/tools.py` | `UnifiedToolset`, 5 个标准只读工具及其 JSON Schema | 统一暴露给 LLM 的 tool-calling 接口，内置时间窗默认对齐、相对基线 Z-score 汇总、序列降采样与空查询可用键提示，控制小模型单轮上下文长度 |
| `src/rca_eval/anonymizer.py` | `BidirectionalServiceAnonymizer`, `verify_zero_original_name_hits` | 基于 `seed + case_id` 生成独立随机置换表，拦截并互译工具入参、工具出参及任务提示词中的服务名；按最长名优先替换防子串残留，并在评测前执行全量原名 0 命中扫描校验 |
| `src/rca_eval/adapters/` | `openrca_adapter.py`, `rcaeval_adapter.py`, `openrca2_adapter.py` | 读取原始磁盘文件或 Hugging Face Parquet 索引，屏蔽三基准列命名、秒/毫秒/纳秒量纲、时区以及模态缺失差异，向上提供一致的查询数据视图 |
| `src/rca_eval/evaluators/` | `openrca_scorer.py`, `rcaeval_scorer.py`, `evidence_metrics.py` | 100% 复现官方评分规则；提供 `format_openrca_prediction()` 强制锁死输出键序与故障数；实现证据获取层三项指标及三随机种子 `2 × std` 显著性统计 |
| `src/rca_eval/agents/` | `react_agent.py`, `baselines.py`, `cross_swap.py` | 统一 ReAct 循环与轨迹 JSONL 读写；封装 `RCA-Agent` 与 `EviRCA` 强基线；实现仅替换 `decision_output` 重判模型的交叉实验引擎 |
| `src/rca_eval/training/` | `rejection_sampling.py`, `smoke_checks.py`, `sft_lora.py` | 采样过滤、训练前 4 项强制冒烟检查（无泄漏、零重叠、首轮降损、5 例过拟合近 100%）与兼容 `Qwen3` / `Qwen3.8` 混合注意力架构（`all-linear`）的 LoRA 微调脚本 |

### 2.3 统一五工具接口契约（Tool Contract）

参考 `ORCA-bench` Appendix L.1 与 `EviRCA` 的经验，开放原始 CSV 或手写 SQL/Python 对轻量开源模型极易导致 `26%～40%` 以上调用失灵或代码报错。因此中层只读接口采用强 Schema 约束，全部五工具共遵循以下输入输出契约：

| 工具名 | 参数签名 | 返回内容与异常/缺失边界处理 | 对应诊断作用 |
| :--- | :--- | :--- | :--- |
| `list_services` | `()` | 返回系统层级、全部候选组件/服务列表（匿名模式下自动返回 `service-01..N`）、各组件可用模态清单（如标注 `logs_available: false`）与允许的故障原因候选集 | 首轮摸清全局组件空间与模态边界，避免盲猜不存在的服务名或死查缺失模态 |
| `query_metrics` | `(component, start_time=None, end_time=None, kpi_filter=None)` | 默认覆盖故障窗及注入前参考基线；返回各 KPI 的异常统计摘要（基线均值/标准差、窗内峰值、最大 Z-score、首次越界持续时刻 `onset`）及按固定步长降采样序列；若 `kpi_filter` 未命中则友好返回该组件实际可用 KPI 名称列表 | 定位资源饱和或性能拐点的精确起始时刻与相对偏差幅度 |
| `query_logs` | `(component, start_time=None, end_time=None, keyword=None, limit=25)` | 返回按模板/级别聚类的错误与告警频次突增对比（相对正常窗倍率）及最多 `limit` 条代表性日志行；对无日志系统（如 `OpenRCA Telecom`）返回明确的模态缺失结构化提示 | 识别内存溢出（GC 突发）、认证失败、写入拒绝等“指标静默但日志爆发”的故障原因 |
| `query_traces` | `(component, start_time=None, end_time=None, direction="both", only_anomalous=True)` | 返回指定方向（`upstream` / `downstream` / `both`）调用对的请求量、失败率、p50/p95 延迟变化及最早出现异常跳的调用边；对无调用链子集（如 `RCAEval Sock Shop`）返回明确的模态缺失提示 | 区分上游被拖慢的受害者与最下游出错的源头服务，识别静默消失（`PodKill` 零 span）异常 |
| `get_topology` | `(component=None)` | 返回服务间调用依赖有向边，以及存在基础设施共享时的 `Pod → Node` 与 `Pod → Service` 部署映射关系（针对不提供显式拓扑的 `OpenRCA 2.0` 评测模式可通过参数门控，避免违背其“无拓扑泄漏”协议） | 支撑跨节点垂直共驻故障（同宿主机多 Pod 并发延迟）与水平多跳级联路径核验 |

### 2.4 双层交叉替换轨迹数据契约

为严格保障第 11 周实验复现性与无污染重判，每次运行完整存盘一条 `AgentTrajectory` JSONL 记录：

```mermaid
sequenceDiagram
    participant U as Case 输入 (query + window)
    participant A as 模型 A (生成证据轮 1..T)
    participant T as UnifiedToolset (含可选匿名映射)
    participant D as 存盘 Trajectory.evidence_steps
    participant B as 模型 B (第 11 周重判决策)

    U->>A: 初始任务指令 (含约束格式说明)
    loop 第 t = 1..T 轮 (最多 15 轮)
        A->>T: 工具调用 (tool_name, args)
        T-->>A: 结构化遥测摘要原文 (observation)
        A->>D: 追加记录 (thought, tool_call, observation)
    end
    A->>D: 原始模型 A 输出 decision_output (构成组合 1 或 4)
    Note over D,B: 第 11 周交叉替换：保持 D 中 evidence_steps 原文一字不变
    D->>B: 仅喂入既有证据全文，禁止继续调用任何查询工具
    B-->>D: 模型 B 仅重判生成新的 decision_output (构成组合 2 或 3)
```

该设计保证在“只换决策层（训练后证据 + 训练前模型重判）”与“只换取证层（训练前证据 + 训练后模型重判）”两组反事实实验中，输入给重判模型的观测事实与原文顺序完全一致，从而将“证据查找能力”与“证据解读决策能力”彻底正交剥离。
