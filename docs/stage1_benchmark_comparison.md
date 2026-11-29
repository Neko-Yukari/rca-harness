# 阶段一三基准对比与工程避坑手册

本文档对应课题第 2 周必交产出，系统对比 `OpenRCA 1.0`、`RCAEval`（区分 `RE1`/`RE2`/`RE3`）与 `OpenRCA 2.0` 三个核心基准，并附导师补充第 4 基准 `ORCA-bench` 对照列；同时基于各仓库官方源码与数据样本，列出影响第 4 周适配器、第 6 周评分器及第 7 周数据集划分的三类工程与实验设计陷阱。

---

## 一、三大公开基准 + ORCA-bench 五维对照表

下表所有字段均核对自 `microsoft/OpenRCA`（含 `main/evaluate.py`）、`phamquiluan/RCAEval`（含 `README.md` 与 HF Parquet 说明）、`OpenRCA 2.0` 论文及附录、`ORCA-bench` 论文及附录。

| 基准名称 | 覆盖系统与规模 | 案例数量 | 遥测种类与存储格式 | 真值（Ground Truth）格式 | 官方指标与评分算法 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **OpenRCA 1.0**<br/>ICLR 2025<br/>`microsoft/OpenRCA` | 3 套企业级异构系统：<br/>1. `Bank`：14 Pod（6 服务），扁平层，8 类故障<br/>2. `Telecom`：43 组件（22 VM Node + 8 Pod + 13 DB），含 Node–Pod 共驻拓扑，5 类故障<br/>3. `Market`（`cloudbed-1` + `cloudbed-2`）：56 组件（6 Node + 40 Pod + 10 Service），含服务网格与主备倒换，15 类故障 | **335 例**<br/>• `Bank`：136 例<br/>• `Telecom`：51 例<br/>• `Market`：148 例<br/>（均切分为 30 min 故障窗；按要求回答要素数分 `task_1–3` Easy、`task_4–6` Middle、`task_7` Hard） | **68 GB+ CSV 文件**：<br/>• `Bank`：Metrics(s) + Logs(s) + Traces(ms)<br/>• `Market`：Metrics(s) + Logs(s) + Traces(ms)<br/>• `Telecom`：**仅 Metrics(ms) + Traces(ms)，完全无 Logs** | `query.csv` 中 `scoring_points` 声明待答要素组合与标准答案：<br/>1. 发生时刻 `datetime`（精确到秒）<br/>2. 根因组件 `component`（闭集）<br/>3. 故障原因 `reason`（闭集）<br/>支持单窗口多故障并发 | 官方 `main/evaluate.py`：<br/>• 时刻容差：`\|Δt\| ≤ 60 s`<br/>• 组件与原因：精确字符串匹配<br/>• 预测故障条数须**严格等于**真值数，否则整题得 `0`<br/>• 多故障取全排列最高分<br/>• **Strict Acc (`Correct`)**：单题 `score == 1.0` 占比<br/>• **Partial Acc**：单题子项得分均值求和后除以总题数 |
| **RCAEval**<br/>WWW 2025<br/>`phamquiluan/RCAEval` | 3 套开源微服务测试台：<br/>1. `Online Boutique`（OB）：12 服务，Go/Python/C#，gRPC<br/>2. `Sock Shop`（SS）：15 服务，Java/Node.js，HTTP<br/>3. `Train Ticket`（TT）：64 服务，Java，同步 REST + 异步队列 | **735 例**（共 9 个子集）：<br/>• **`RE1`（375 例）**：OB 125 + SS 125 + TT 125（5 类资源/网络故障，每服务-故障重复 5 次）<br/>• **`RE2`（270 例）**：OB 90 + SS 90 + TT 90（6 类故障，新增 `socket`，重复 3 次）<br/>• **`RE3`（90 例）**：OB 30 + SS 30 + TT 30（代码级故障 `f1`–`f5` / `f1`–`f4`） | **原始 CSV/JSON 约 38～50 GB**（HF Parquet 版 3.4 GB，含 `cases.parquet` 索引与 `inject_time.txt`）：<br/>• **`RE1`**：**仅 Metrics**，无 Logs 与 Traces<br/>• **`RE2` & `RE3`**：OB 与 TT 三模态齐全；**`RE2-SS` 与 `RE3-SS` 有 Metrics + Logs，无 Traces（`N/A`）** | 目录名格式 `{suite}_{svc}_{fault}_{id}` 直接编码真值；包含：<br/>• `root_cause_service`（服务级单一根因）<br/>• `root_cause_indicator`（具体异常指标或日志模式）<br/>• `inject_time.txt`（注入 Unix 秒级时刻） | 排序命中率指标：<br/>• **AC@k**（`AC@1`、`AC@3`、`AC@5`）：真实根因服务落入预测列表前 $k$ 位的比例<br/>• **Avg@5**：$k=1\dots5$ 命中率均值<br/>• 本课题阶段二统一取排名第 1 预测计算 **`Top-1`（即 `AC@1`）** |
| **OpenRCA 2.0**<br/>arXiv:2606.27154<br/>（第 10 周过程指标专用） | 3 套开源微服务测试台（27 类 Chaos Mesh 注入）：<br/>1. `TrainTicket`：44 服务，Java/REST + RabbitMQ + 共享 MySQL<br/>2. `OTel Demo`：15 应用服务，多语言 gRPC + Kafka<br/>3. `Hotel Reservation`：9 服务，Go/gRPC + Memcached + MongoDB | **500 例**（自 8,137 次原始注入经 PAVE 协议正向验证与分层精选）：<br/>• `TrainTicket`：320 例<br/>• `Hotel Reservation`：142 例<br/>• `OTel Demo`：38 例 | **OpenTelemetry Parquet 文件**：<br/>每例包含配对的正常期（`normal_*`）与故障注入期（`abnormal_*`）Traces、Metrics、Logs 标准化 Parquet 文件，直接挂载至 DuckDB 用 SQL 查询 | `causal_graph.json` 双层真值：<br/>1. **结果层**：`(service, fault_kind)` 集合（支持 pod/span/func 多粒度）<br/>2. **过程层**：经 PAVE 验证的因果传播有向图 $\mathcal{G}^*=(\mathcal{V}^*,\mathcal{E}^*)$ 及 `alarm_nodes`（平均每例 7.5 条因果边、最长链 2.7 跳） | • **结果层**：`Exact Match (EM)`（11 模型均值 20.7%）、`(service, fault_kind)` `F1`、`AnySvc`（均值 76.0%）<br/>• **过程层**：`Path Reachability (PR)`（均值 61.5%）、`Node F1`、`Edge F1`、证据 SQL 可执行率 `SQL Exec`（均按附录 G.2.1 归一化及去 `loadgen` 后计算） |
| **ORCA-bench**<br/>arXiv:2607.28545<br/>（导师补充对照基准） | `OpenTelemetry Astronomy Shop`（19 个微服务、13 种编程语言，基于 11 个内置 Feature Flag 组合 5 类并发/级联场景连续模拟 6 天负载） | **1,079 例**（Harbor 公开 755 例 + 留出 324 例防污染）：<br/>• 故障任务 **884 例**（Easy 288 / Medium 316 / Hard 280）<br/>• 静默期对照任务（Control）**195 例** | **50 GB+ 真实观测后端与完整应用源码**：<br/>• 通过 Grafana API 访问 Prometheus(Metrics)、OpenSearch(Logs)、Jaeger(Traces)<br/>• 终端直接访问全部微服务源代码；按 `detection_time` 截断历史查询视野 | 1. 与模糊用户报障症状相符的**可行根因集合 $G$**（并发情况下每题平均 2.00～4.41 个；Control 题 $G=\emptyset$）<br/>2. 专家 SRE 签核的 4 层症状 Rubric（Metrics/Logs/Traces/Frontend） | 基于人工重评校准（$\kappa_w=0.91$）的 `GPT-5.4` LLM-as-Judge：<br/>• **RCA Accuracy**：$\mathbb{I}[G \subseteq P]$（Medium 最高 25.3%，Hard 最高 10.0%）<br/>• **RCA Depth**：0～3 分档占满分百分比<br/>• **Hallucination Rate**：$\mathbb{I}[P\neq\emptyset \wedge P\cap G=\emptyset]$（7.2%～40.2%） |

---

## 二、时间戳单位与时区处理陷阱

不同基准（甚至同一基准内部的不同系统与不同模态文件）采用了完全不同的时间戳量纲与时区基准，第 4 周数据适配器必须强制在最底层完成标准化，绝不允许将原始大整数时间戳直接暴露给小参数语言模型。

| 基准与子系统 | Metrics 时间格式 | Logs 时间格式 | Traces 时间格式 | 时区基准 | 适配器标准化约定 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `OpenRCA Bank` | Unix 秒（10 位） | Unix 秒（10 位） | Unix 毫秒（13 位） | `UTC+8` | 统一按数值量级转算并对齐 `UTC+8` ISO 字符串（`%Y-%m-%d %H:%M:%S`）及浮点秒 |
| `OpenRCA Telecom` | Unix 毫秒（13 位） | **模态缺失** | Unix 毫秒（13 位） | `UTC+8` | 同上；调用日志工具返回明确模态缺失说明，避免循环重试 |
| `OpenRCA Market` | Unix 秒（10 位） | Unix 秒（10 位） | Unix 毫秒（13 位） | `UTC+8` | 同上；`cloudbed-1` 与 `cloudbed-2` 共用一套适配器模板 |
| `RCAEval`（`RE1/RE2/RE3`） | `time` 列（Unix 秒） | `time` 列（Unix 秒） | 时间列（秒或毫秒，依采样导出版本） | `UTC` | 统一按位数量级自动判定秒/毫秒/微秒/纳秒并对齐至 `inject_time` 同坐标系 |
| `OpenRCA 2.0` | Parquet 时间列（多为 19 位纳秒整数） | Parquet 时间列（纳秒） | Parquet 时间列（纳秒） | `UTC` | `causal_graph.json` 示例时间戳为 19 位纳秒（如 `1718234567000000000`）；DuckDB 查询时统一换算为相对故障窗偏移或标准 ISO |

工程实现时，在 `src/rca_eval/adapters/` 中统一以数值阈值自动识别时间戳量纲：绝对值 $\ge 10^{17}$ 视为纳秒（除以 $10^9$），$\ge 10^{14}$ 视为微秒（除以 $10^6$），$\ge 10^{11}$ 视为毫秒（除以 $10^3$），其余视为秒；面向智能体工具输出和最终预测格式均使用人类可读的 `YYYY-MM-DD HH:MM:SS`（对齐 `OpenRCA`）或相对异常起始偏移秒数（`+XXs`），彻底避免 `Qwen3-8B` 手动做毫秒/秒除法时产生算术幻觉。

---

## 三、`OpenRCA evaluate.py` 正则键序与故障个数硬约束

逐行核查 `microsoft/OpenRCA/main/evaluate.py`（共 253 行）源码后，发现官方评分器存在**四处极易导致非预期 0 分的硬编码实现细节**，必须在第 4 周输出格式化与评分校验阶段彻底封堵：

1. **正则硬匹配而非 `json.loads` 解析（第 19～26 行）**：
   源码直接对模型输出字符串执行 `re.findall(predict_pattern, prediction)`，其中正则模式写死为：
   ```python
   predict_pattern = (
       r'{\s*'
       r'(?:"root cause occurrence datetime":\s*"(.*?)")?,?\s*'
       r'(?:"root cause component":\s*"(.*?)")?,?\s*'
       r'(?:"root cause reason":\s*"(.*?)")?\s*}'
   )
   ```
   这意味着 JSON 对象内部三个键必须**严格按照“occurrence datetime → component → reason”的先后顺序排列**，且不得插入任何额外辅助字段（如 `"confidence"` 或 `"evidence"`）。一旦语言模型输出键序颠倒或附带解释字段，正则匹配即返回空列表，整题得 `0` 分。
2. **预测条数与真值条数严格相等检查（第 74 行）**：
   源码第 74 行条件为 `if scoringpoints_length == prediction_length:`。若某案例实际注入 2 个并发故障，而模型只输出 1 个或输出 3 个候选对象，该条件直接跳过评分循环，使 `scores_get = 0`——即**连单条命中的 Partial 分数也拿不到，整题强制判 0**。
3. **Partial 得分计算口径（第 186～194 行）**：
   源码第 186～189 行将早期“统计 `0 < score < 1.0` 案例数”的代码注释掉了，当前生效的第 192～194 行采用的是对所有样本的 `score` 直接求和，再除以样本总数（第 217 行 `partial_scores[key] / nums[key]`）。第 6 周复现对账时必须与第 192～194 行完全一致。
4. **模板难度分层与未提问字段（第 47～52、179 行）**：
   `scoring_points` 文本仅列当前问题要求回答的子项（`task_1`～`3` 为 `easy`、`task_4`～`6` 为 `middle`、`task_7` 为 `hard`）。虽然官方正则中三个键各带 `?` 可选匹配，但在对齐 `EviRCA` 的 `formatter.py` 做法时，最稳妥的方式是：由程序解析 `query.csv` 确认所需故障条数 `num_faults` 与提问子项 `asked_fields`，在智能体提交结构化结论后，使用确定性格式化函数按固定键序生成标准 JSON 串并校验元素数量严格等于 `num_faults`。

---

## 四、跨基准底层系统重名同构与模态缺失避坑矩阵

交叉比对四个公开基准的底层部署系统与微服务源码清单后，发现存在**三组高度重叠或完全同源的底层系统**，若在“训练系统甲 → 未见测试系统乙”实验中搭配不当，将造成严重的拓扑结构与组件词表泄漏，直接污染第 9 周零样本迁移结果与第 12 周匿名化结论。

| 重名/同构系统组 | 涉及基准与命名 | 底层同源事实与特征 | 泄漏风险与本课题严格规避方案 |
| :--- | :--- | :--- | :--- |
| **同构组 A**<br/>Online Boutique 系 | • `OpenRCA 1.0`: **`Market`**（`cloudbed-1`/`2`）<br/>• `RCAEval`: **`Online Boutique`**（`RE1-OB`/`RE2-OB`/`RE3-OB`） | `OpenRCA Market` 的 10 个核心微服务（`frontend`、`cartservice`、`checkoutservice`、`paymentservice`、`adservice` 等）即源自 Google Cloud 微服务示例 **Online Boutique** 架构 | **严禁跨该组做训练-测试迁移**：本课题选定 `OpenRCA Market` 为训练系统甲后，在接入 `RCAEval RE2` 作为跨基准未见系统乙时，**必须彻底剔除 `RE2-OB`（90 例）**，只保留 `RE2-SS`（90 例）+ `RE2-TT`（90 例）共 180 例 |
| **同构组 B**<br/>TrainTicket 系 | • `RCAEval`: **`Train Ticket`**（`RE1-TT`/`RE2-TT`/`RE3-TT`）<br/>• `OpenRCA 2.0`: **`TrainTicket`**（320 例） | 两者均为复旦大学开源的 `ts-*-service` Java 微服务测试台（共享相同 `ts-order-service`、`ts-travel-service`、`ts-station-service` 等服务体系） | **严禁在两者之间互训互测**：本课题中 `OpenRCA 2.0` 仅作为第 10 周计算因果路径覆盖率（CPR）的独立评测集，**完全不参与模型参数训练**；同时在汇报 `OpenRCA 2.0` 指标时，可分系统单独列示 `TrainTicket` 与 `OTel Demo` / `Hotel Reservation` 得分以供核对 |
| **同构组 C**<br/>OpenTelemetry Demo 系 | • `OpenRCA 2.0`: **`OTel Demo`**（38 例）<br/>• `ORCA-bench`: **`Astronomy Shop`**（1,079 例） | 两者均为 OpenTelemetry 官方开源电商演示系统 `opentelemetry-demo`（含 `productcatalog`、`recommendation`、`cart`、`checkout`、`accounting`、`kafka` 等多语言服务） | 本课题主实验不将 `ORCA-bench` 纳入训练或闭集评测，仅作为理论对照与工程启示文献引用；如未来扩展评估 `ORCA-bench`，亦不可与 `OpenRCA 2.0 OTel Demo` 交叉训练 |

### 跨系统模态缺失兼容策略

除了同构重名外，各基准内部还存在明确的系统级模态缺失（见第一节对比表）：

1. **`OpenRCA Telecom`（51 例）无日志（Logs）**：调用 `query_logs` 时不抛出异常，而是返回结构化说明 `"No log modality recorded in this system (OpenRCA Telecom); rely on metrics and traces."`，并提示可用指标与调用链工具。
2. **`RCAEval RE1`（375 例）仅 Metrics**：默认优先接入三模态信息丰富的 `RE2`（270 例）；若后续兼容 `RE1`，工具层应对 `query_logs` 和 `query_traces` 返回模态缺失提示并由 `list_services` 提前声明可用模态列表 `available_modalities`。
3. **`RCAEval RE2-SS` 与 `RE3-SS`（Sock Shop）无 Traces**：依据 `RCAEval` 官方数据集文档表确认，`Sock Shop` 子集提供了 Metrics 与 Logs，但 `Traces` 为 `N/A`；因此第 5 周适配器在加载 `RE2-SS` 时应显式标记 `has_traces = False`，防止智能体反复调用 `query_traces` 陷入无效轮次消耗。
