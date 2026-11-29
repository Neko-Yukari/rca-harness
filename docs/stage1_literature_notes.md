# 阶段一核心文献精读笔记（11 篇）

本文档按课题指南第 5 页与导师补充要求，整理阶段一全部 10 篇必读文献及补充第 11 篇《ORCA-bench》的精读笔记。全部分组与阅读目的严格对应课题的四个落地阶段，文中所有实验数值与开源状态均核对自各论文原文、附录及对应代码仓库。

| 组别 | 序号与文献简称 | 发表年份与载体 | 开源核验状态 | 主要支撑周次 |
| :--- | :--- | :--- | :--- | :--- |
| 第一组：全局与基准 | 1. OpenRCA | ICLR 2025 | 代码与数据已开源 | 第 1、4、6 周 |
| 第一组：全局与基准 | 2. RCAEval | WWW 2025 | 代码与数据已开源 | 第 2、5 周 |
| 第一组：全局与基准 | 3. OpsHarness | arXiv:2608.25661 (2026) | 论文未附源码链接 | 第 1、6 周 |
| 第二组：训练与基线 | 4. OpsAgent | ASE 2026 Companion / arXiv:2510.24145 | 匿名仓库公开代码与提示 | 第 2、7、8 周 |
| 第二组：训练与基线 | 5. AOI | arXiv:2603.03378 (2026) | 代码已开源 | 第 2、8、9 周 |
| 第二组：训练与基线 | 6. EviRCA | arXiv:2609.19825 (2026) | 代码与脚本完整开源 | 第 2、6 周 |
| 第三组：归因与记忆 | 7. Beyond Fault Localization | arXiv:2608.21310 (2026) | 论文声明公开代码与编码规范 | 第 1、10、11 周 |
| 第三组：归因与记忆 | 8. OpenRCA 2.0 | arXiv:2606.27154 (2026) | 数据集 CC-BY-SA 4.0 / 代码 Apache 2.0 | 第 2、10 周 |
| 第三组：归因与记忆 | 9. The SWE-Bench Illusion | arXiv:2506.12286 (2025) | 诊断实验范式与社区复现 | 第 3、12 周 |
| 第三组：归因与记忆 | 10. Can Agents Generalize to the Open World? | ICML 2026 / arXiv:2607.01084 | 代码已开源 | 第 3、12、15 周 |
| 导师补充必读 | 11. ORCA-bench | arXiv:2607.28545 (2026) | 代码与 755 例 Harbor 任务开源 | 第 1、4、10、15 周 |

---

## 第一组：建立全局视野与基准定义

### 1. OpenRCA：大语言模型能否定位软件故障根因

#### 文献信息与开源状态

- **题录**：Junjielong Xu, Qinan Zhang, Zhiqing Zhong, Shilin He, Chaoyun Zhang, Qingwei Lin, Dan Pei, Pinjia He, Dongmei Zhang, Qi Zhang. *OpenRCA: Can Large Language Models Locate the Root Cause of Software Failures?* ICLR 2025（arXiv:2407.01710）。
- **开源状态**：官方仓库 [`microsoft/OpenRCA`](https://github.com/microsoft/OpenRCA) 已完整公开基准数据集（超过 68 GB 遥测数据）、`query.csv` 任务文件、官方评分脚本 `main/evaluate.py` 及参考智能体 `RCA-Agent` 实现。

#### 研究问题

大语言模型（LLM，Large Language Model）在代码生成与静态缺陷修复领域已取得进展，但软件部署后的智能运维（AIOps，Artificial Intelligence for IT Operations）研究长期缺乏公开、可复现的多模态遥测基准。现有研究多依赖自然语言工单摘要做粗粒度分类，未能检验模型在海量异构运行时数据中联合定位“起始时间—根因组件—故障原因”的能力。该文旨在建立贴近企业运维场景的目标驱动根因分析（RCA，Root Cause Analysis）基准，量化现有大模型在该任务上的真实上限。

#### 核心方法

作者采集了 `Bank`、`Telecom` 与 `Market` 三个企业级微服务系统在真实故障期间产生的多模态遥测数据（Metrics、Logs 与 Traces），切分为 335 个长度各为 30 分钟的故障窗口，并由三名资深工程师核验每条标注均有遥测依据支撑。围绕同一份故障窗，数据集设计了 `task_1` 至 `task_7` 共七类难度递进的查询模板：Easy 仅考察单一要素（`task_1`～`task_3`），Middle 考察双要素组合（`task_4`～`task_6`），Hard 要求同时输出全部三要素（`task_7`）。

在方法基线上，作者除了测试截取遥测放入单次上下文的 `Balanced Sampling` 与人工预选关键 KPI 的 `Oracle Sampling` 外，还提出了参考智能体 `RCA-Agent`：采用控制器—执行器（Controller–Executor）架构，让语言模型在有状态 Python 内核中多轮编写并执行代码读取 CSV 文件，从而绕开单次上下文窗口限制。官方评分脚本 `main/evaluate.py` 采用全排列匹配评估单题或多故障预测，时间容差设为 ±60 s，组件与原因要求与闭集标签精确匹配。

#### 关键实验数字

- **数据规模**：共 335 例（`Bank` 136 例、8 类故障、14 个 Pod；`Telecom` 51 例、5 类故障、43 个组件；`Market` 148 例、15 类故障、56 个组件），总计超过 68 GB CSV 数据。
- **主表准确率（全对 `Correct` / 部分 `Partial`）**：`Claude 3.5 Sonnet` 配 `RCA-Agent` 取得原论文最高全对率 `11.34%`（部分得分 `17.31%`），优于其 `Oracle Sampling`（`5.37%`）与 `Balanced Sampling`（`3.88%`）；`GPT-4o` 配 `RCA-Agent` 仅为 `8.96%`（部分 `17.91%`）；`Gemini 1.5 Pro` 在 `RCA-Agent` 下为 `2.69%`（`Oracle Sampling` 下 `7.16%`）。
- **难度塌陷现象**：当任务从单要素推进到双要素与全要素时，准确率逐级减半；在要求同时定位时间、组件与原因的 `Hard` 子集上，原论文所有模型的全对率均接近 `0%`。

#### 方法局限与对本课题的具体落点

该文存在四项需要在工程上显式规避的局限：第一，`RCA-Agent` 依赖模型自主编写复杂 Python 代码处理原始表结构，在 `≤ 20 B` 开源小模型上因代码报错和路径幻觉几乎无法完成；第二，`main/evaluate.py` 未使用标准 `json.loads`，而是用固定键序正则表达式解析输出，且预测故障条数与真值不等时整题判 0；第三，`Telecom` 完全缺失日志模态，且三个系统的时间列混用秒（s）与毫秒（ms）；第四，`Market` 底层采用 Online Boutique 架构，存在跨基准重名同构风险。

对本课题的落点在于：以 `OpenRCA Market`（148 例）作为核心训练系统甲，以同基准异构的 `Bank`（136 例）作为同基准零样本测试集之一；第 4 周数据适配器必须统一处理秒/毫秒量纲与 `UTC+8` 时区，输出格式化层必须锁死键序与故障个数；第 6 周将 `RCA-Agent` 逻辑接入统一框架作为基线一进行复现。

---

### 2. RCAEval：面向微服务遥测数据的根因分析基准

#### 文献信息与开源状态

- **题录**：Luan Pham, Hongyu Zhang, Huong Ha, Flora Salim, Xiuzhen Zhang. *RCAEval: A Benchmark for Root Cause Analysis of Microservice Systems with Telemetry Data.* WWW 2025 (Companion)（arXiv:2412.17015）。
- **开源状态**：代码仓库 [`phamquiluan/RCAEval`](https://github.com/phamquiluan/RCAEval) 与 PyPI 安装包 `RCAEval` 均已公开；数据集托管于 Hugging Face（`phamquiluan/RCAEval`，Parquet 格式约 3.4 GB，含 `cases.parquet` 索引）、Figshare 及 Zenodo（原始解压后约 38～50 GB）。仓库近年持续维护，已支持 `rcaeval-agent` 导出盲测任务视图。

#### 研究问题

在 `RCAEval` 提出之前，传统因果推断、图随机游走与统计变化点检测类 RCA 算法多在各自搭建的小规模环境或单模态数据集上评测，存在系统复杂度单一、故障类型覆盖不全、数据读取接口与排序指标口径不统一的问题，导致不同方法之间难以展开可复现的横向对比。

#### 核心方法

作者基于混沌工程在三套开源微服务测试台——`Online Boutique`（12 个微服务，Go/Python/C#，gRPC）、`Sock Shop`（15 个微服务，Java/Node.js，HTTP）与 `Train Ticket`（64 个微服务，Java，同步与异步通信混合）——注入 11 类故障，构造出三大套件共 9 个数据集、735 个真实故障案例。

具体划分为：`RE1`（375 例，仅提供 Metrics，涵盖 CPU、MEM、DISK、DELAY、LOSS 5 类故障）、`RE2`（270 例，提供 Metrics、Logs 与 Traces 多模态数据，增加 SOCKET 故障，每服务-故障对重复 3 次）与 `RE3`（90 例，聚焦 F1～F5 五类代码级故障，提供多模态数据以支持从日志堆栈或 Trace 状态码定位代码问题）。数据集目录直接以 `{benchmark}_{service}_{fault}_{instance}` 命名，内置 `inject_time.txt` 故障注入时间戳，官方主要采用排序命中率 `AC@1`、`AC@3`、`AC@5` 与 `Avg@5` 在服务级和指标级上评测算法。

#### 关键实验数字

- **数据集体量**：共 735 例（`RE1` 375 例、`RE2` 270 例、`RE3` 90 例），涵盖 3 套系统、11 类故障；单机推荐约 50 GB 磁盘空间（HF Parquet 压缩版本为 3.4 GB）。
- **典型基线表现**：指标变化点检测基线 `BARO` 在 `RE2 Train Ticket` 上的 `Avg@5` 分别为 `CPU 0.72`、`MEM 0.99`、`DISK 1.00`、`SOCKET 0.83`、`DELAY 0.64`、`LOSS 0.80`；而基于因果发现的 `CIRCA` 与 `RCD` 在 64 服务的 `Train Ticket` 上总体 `Avg@5` 仅在 `0.46～0.54` 区间波动，且部分方法在 `DELAY` 与 `LOSS` 网络类故障上的 `AC@1` 低于 `0.10`。

#### 方法局限与对本课题的具体落点

第一，真值以单一根因服务及故障指标为主，不考核故障原因自然语言分类与分钟级起始时间（默认直接给定 `inject_time.txt`）；第二，`RE1` 仅有指标模态，且通过核对官方数据表确认 **`RE2-SS` 与 `RE3-SS`（Sock Shop）缺失 Traces 模态**（`Traces = N/A`）；第三，原始目录名直接包含真实根因服务名与故障类型，在用于 LLM 智能体测试前必须剥离路径泄漏并重新编号；第四，`Online Boutique` 与 `OpenRCA Market` 同源，`Train Ticket` 与 `OpenRCA 2.0 TrainTicket` 同源。

对本课题的落点在于：第 5 周编写 `RCAEval` 适配器时，优先接入多模态相对完整的 `RE2` 套件，并在第 7 周划分“跨基准未见系统乙”时，仅选用 **`Sock Shop`（90 例）+ `Train Ticket`（90 例）共 180 例**，刻意排除 `Online Boutique`（90 例）以杜绝与训练集 `Market` 的同构泄漏；同时在工具层为 `Sock Shop` 提供结构化的 Traces 缺失提示。

---

### 3. OpsHarness：从通用智能体到可自演化根因分析专家

#### 文献信息与开源状态

- **题录**：Haiyu Huang, Jiewei Lyu, Zhihan Jiang, Jinyang Liu, Xiao He, Tieying Zhang, Wu Xiang, Michael Lyu. *From General Agents to RCA Experts: A Self-Evolving Harness for Root Cause Analysis.* arXiv:2608.25661v1（2026 年 8 月，香港中文大学与字节跳动联合发表）。
- **开源状态**：截至文献调研时，论文正文中未提供公开 GitHub 源码仓库链接。

#### 研究问题

当前业界构建 LLM 根因分析系统主要分两条路线：直接使用现成通用编码智能体（如 Codex、Claude Code），或从头编写专用 RCA 智能体（如 `RCA-Agent`、`mABC`）。作者的定量对照发现，如今裸通用智能体在跨基准场景已明显反超从头编写的专用 RCA 智能体，但准确率仍难满足生产要求，瓶颈在于缺少适配运维环境的外部脚手架（Harness）与持续演化机制。

#### 核心方法

作者提出将问题重心从“重写智能体”转向“构建围绕通用智能体的可自演化外部脚手架 `OpsHarness`”，结构上划分为数据平面与控制平面。数据平面 $h=(\mathcal{K}, \mathcal{T})$ 包含四层渐进披露的运维知识库（$\mathcal{K}_0$ 通用排查原则、$\mathcal{K}_1$ 自动探测生成的目标系统画像、$\mathcal{K}_2$ 挖掘出的诊断工作流骨架、$\mathcal{K}_3$ 可复用操作技能及正负诊断规则）和“想法卡片（Idea-Card）”工具库 $\mathcal{T}$（保存算法思想、伪代码与参数契约，由智能体按实时数据结构现场写代码实现）。

控制平面协同 `setup → diagnose → evolve → verify` 四个流程。`evolve` 阶段对比正负轨迹的首次分歧点，生成原子更新提案；`verify` 阶段通过沙盒**双门控验证**把关：内门要求在源批次上准确率不降且成本增长不超过 5%（$\beta=0.05$）并至少改善一项指标；外门要求在按时间与故障族动态重采样的留出测试台 $\mathcal{B}$ 上不出现回归，只有双门同时通过才提交更新。

#### 关键实验数字

- **跨基准迁移暴跌对比（Table I & II）**：跨四个基座模型（`GPT-5.5`、`Claude Sonnet 4.6`、`GLM-5.2`、`DeepSeek-V4`），面向 `OpenRCA` 定制的 `RCA-Agent` 直接搬到 `RCAEval` 上测试时，Top-1 准确率暴跌至平均 **`5.1%`**（在 `GPT-5.5` 下，`RCAEval` 三系统仅为 `0.0%`、`5.6%`、`0.0%`），而无任何运维定制的裸通用智能体在 `RCAEval` 仍保持 **`38.0%`**。跨两基准 6 个子数据集均值：`RCA-Agent` 为 `17.9%`，`mABC` 为 `5.6%`，裸通用智能体 `Direct` 为 `36.1%`。
- **OpsHarness 总体效果**：完整 `OpsHarness` 跨四基座平均 `Final A@1` 达到 **`59.0%`**（相对 `Direct` 提升 `63.4%`，达到特化基线平均水平的 `4.02×`），其中冷启动基板（`no-evolve`）贡献 `+5.3` 个百分点至 `41.4%`，自演化再贡献 `+17.6` 个百分点。在工业数据集上，开源方案 `Open Code + GLM-5.2 / DeepSeek-V4` 达到 `0.73 / 0.57`（裸基座仅 `0.23 / 0.12`）。
- **验证门防过拟合效果**：去掉外门验证（`no-verify`）在 12 个连续窗口末期平均 `A@1` 跌至 `0.33`，低于完全不演化的 `0.43`（`DeepSeek-V4` 从峰值 `0.4` 崩溃至 `0.0`）；双门验证平均拦截了 `37%` 的有害或过拟合提案。
- **开销**：单题平均约 `106k` tokens、`325 s`，成熟后全部演化知识与工具卡片磁盘占用仅 `228 KB`。

#### 方法局限与对本课题的具体落点

第一，代码尚未开源，无法直接作为可复现源码基线接入第 6 周评测；第二，论文的“自演化”实质上仍在同一个目标系统的前 80% 历史病例上暖机积累系统专有规则（$\mathcal{K}_2$、$\mathcal{K}_3$ 与 $\mathcal{T}$ 均绑定具体系统），系统大变更后需要重跑 `setup` 并退回冷启动状态；第三，实验主要依托大型闭源或超大参数模型在编码沙盒内动态写脚本，未检验参数微调后的小模型跨系统零样本迁移能力。

对本课题的落点在于：第 1、3 周将其跨基准实证结果（`RCA-Agent` 在 `RCAEval` 跌至 `5.1%`）作为本课题立论的直接背景依据；第 6 周因源码未公开，按指南要求优先采用开源完整的 `EviRCA` 作为强基线二；其对渐进工具披露和外部经验防过拟合的讨论则为论文相关工作与系统设计提供参考。

---

## 第二组：训练配方与强基线参照

### 4. OpsAgent：面向微服务故障管理的可自演化多智能体系统

#### 文献信息与开源状态

- **题录**：Yu Luo, Jiamin Jiang, Jingfei Feng, Lei Tao, Qingliang Zhang, Xidao Wen, Yongqian Sun, Shenglin Zhang, Tong Liu, Wenjie Zhang, Dan Pei. *OpsAgent: An Evolving Multi-agent System for Incident Management in Microservices.* ASE 2026 Companion（arXiv:2510.24145v3，2026 年 5 月修订，南开大学、阿里云、联想与清华大学合作）。
- **开源状态**：论文附带匿名开源仓库链接 `https://anonymous.4open.science/r/OpsAgent-CCC0`，公开了代码、提示词模板及数据处理脚本，但部分 PPO 训练或工业部署细节在实际复现中需依赖自有环境配置。

#### 研究问题

已有深度神经网络方法属于黑盒且跨系统迁移代价高，而基于闭源大模型的智能体面临高昂推理成本与企业数据隐私外泄风险，且多依赖静态提示词或固定流程（SOP，Standard Operating Procedure），无法随着部署时间推移从已解决故障中持续成长。

#### 核心方法

`OpsAgent` 以 `14B` 级别本地开源模型为核心，包含三个模块：
1. **免训练数据处理器**：将多模态原始遥测直接转化为统一文本摘要。Metrics 通过滑动窗口 $3\sigma$ 异常检测与预训练 CNN（PatternMatcher，前 20 步后 10 步上下文）识别异常形状，汇总选出偏差分最高的 Top-5 实例与指标；Logs 经故障关键词过滤、`Drain3` 模板解析、`TF-IDF` 取 80 分位及以上高显著条目并按 1 分钟去重；Traces 按分调用类型 P95 阈值筛选高延迟 Span，按 60 秒窗口聚合统计并提取 3 跳高频异常路径。
2. **多智能体协同互审**：由意图解析器切分时间窗后，三个按任务分工而非按模态分工的专家角色——异常哨兵（AD）、故障诊断师（FT）与根因侦探（RCL）——基于同一份文本特征并行做思维链（CoT，Chain-of-Thought）推理，随后执行交叉评审（Cross-review），互相指出证据遗漏与推理漏洞并修订报告。
3. **双通道自演化机制**：内部采用近端策略优化（PPO，Proximal Policy Optimization）微调三个专家模型，奖励由“最终准确性（对 5 分/错 0 分）”与“外部大评判模型 `Qwen3-235B-A22B` 对推理链四维评分（0～5 分）”加权组成；外部采用 Reflection 机制将正确案例沉淀为 `<symptoms, experience>` 对存入 `FAISS` 向量库，供后续检索增强生成（RAG，Retrieval-Augmented Generation）复用。

#### 关键实验数字

- **主表结果（OpenRCA 随机 60% 训练 / 40% 测试，5 次重复均值）**：使用 `Qwen2.5-14B-Instruct-1M` 基座时，未演化版本 `OpsAgent (0%)` 为 `8.27% Correct / 27.07% Partial`；演化后 `OpsAgent (60%)` 达到 **`16.54% Correct / 41.35% Partial`**（单题均值 `71.18 s`），优于同基座的 `CoT`（`1.50%`）、`ReAct`（`0.75%`）、`Reflexion`（`2.26%`），也高于 `Claude 3.5 Sonnet + RCA-Agent` 的 `11.28%` 与深度学习模型 `ART` 的 `0.75%`。
- **关键消融实证（Table 2，必须重点关注）**：从 `8.27%` 提升到 `16.54%`（净增 `+8.27` 个百分点）的过程中：
  - 去掉数据处理器（`A1: w/o Data Processor`）直接喂原始数值：暴跌至 **`2.26%`**；
  - 去掉互审（`A2: w/o Cross-review`）：跌至 **`6.77%`**；
  - 去掉外部经验检索、仅保留 PPO 参数更新（`A3: w/o Reflection`）：仅达到 **`10.53%`**（相对基线仅 `+2.26` 个百分点）；
  - 去掉 PPO 更新、仅保留同系统经验检索（`A4: w/o PPO`）：已达到 **`12.78%`**（贡献了 `+4.51` 个百分点，超过纯 PPO 增量的一倍）。
- **生产部署数据**：在联想数据中心 53 天 10,492 起生产告警中总体准确率为 `84.09%`（常规局部故障 `97%`、复杂跨组件故障经 3 轮重判为 `54%`）。

#### 方法局限与对本课题的具体落点

第一，该文在同一系统内随机切分 60%/40% 做训练与测试，且消融实验自身已暴露出其半数以上提升源自同系统 `FAISS` 历史 `<症状, 经验>` 记忆（`12.78%` 对比纯 PPO `10.53%`），无法证明参数更新学到了跨系统可迁移的排查策略；第二，一次性静态预处理仅保留 Top-5 异常信号，不具备智能体在未知系统上通过工具按需下钻核实的能力（`Beyond Fault Localization` 实测显示该静态方式在 `RCABench` 仅得 `45.8%`，显著落后于交互探索框架的 `79.2%`）；第三，PPO 阶段依赖超大型评判模型 `Qwen3-235B-A22B`。

对本课题的落点在于：其 Table 2 消融数字是本课题论证“同系统切分掩盖记忆偏差”的关键前人实证；其实验还证实 `≤ 20 B` 模型直接跑开放代码检索或无约束 `ReAct` 几乎失效（`0.75%`），直接要求我们在第 4 周设计五个结构化标准工具时提供自动统计摘要与异常对齐，而非把原始 CSV 丢给 `Qwen3-8B`。

---

### 5. AOI：将失败轨迹转化为自主云诊断训练信号

#### 文献信息与开源状态

- **题录**：Pei Yang, Wanyi Chen, Asuka Yuxi Zheng, Xueqian Li, Xiang Li, Haoqin Tu, Jie Xiao, Yifan Pang, Dongdong Zhang, Fuqiang Li, Alfred Long, Lynn Ai, Eric Yang, Bill Shi. *AOI: Turning Failed Trajectories into Training Signals for Autonomous Cloud Diagnosis.* arXiv:2603.03378v4（2026 年 3 月初稿，2026 年 10 月更新）。
- **开源状态**：代码与配置已开源于 [`OpenEdgeHQ/aoi`](https://github.com/OpenEdgeHQ/aoi)。

#### 研究问题

企业云运维场景因隐私合规限制必须采用本地小模型（`< 100 B`），但小模型诊断推理能力有限且面临两点约束：一是生产环境绝不允许诊断阶段误执行变更命令，必须严格隔离读写权限；二是大量真实运行产生的失败排查轨迹往往被当作无效噪声丢弃，浪费了最具价值的纠偏监督信号。

#### 核心方法

`AOI`（Autonomous Operations Intelligence）由三部分组成：
1. **读写分离运行时架构**：通过权限矩阵将代理角色与记忆存储严格解耦。`Observer` 只读经 `Compressor` 浓缩后的上下文 $\mathcal{M}_{comp}$（每轮上限 `4,096 tokens`）与双时间尺度记忆（长期历史摘要 $H_{n-2}$ 最多 10 条 + 上轮详细压缩输出 $C_{n-1}$），负责规划与决策；`Probe` 仅能执行只读探测命令；`Executor` 受 47 条命令白名单门控，仅在证据充分时执行修复。
2. **Observer 步级 GRPO（组相对策略优化）训练**：以 `Claude Sonnet 4.5` 的成功轨迹经 `Purifier` 去冗余后做种子，在每步上下文下采样 $G=4$ 个候选决策，由 LLM 评判按六维加权打分（JSON 格式 0.10、摘要质量 0.15、动作类型 0.10、推理指令质量 0.30、目标资源命名空间准确性 0.30、置信度校准 0.05），用无评论家网络（Critic-free）的组内相对优势更新 `Qwen3-14B`（LoRA `rank = 64, alpha = 128, lr = 1e-5, batch_size = 16, epochs = 3`，最大交互轮数 `15` 轮，依据是 `95%` 成功轨迹在 `12` 轮内完成）。
3. **失败轨迹闭环演化器（Evolver）**：同样使用 GRPO 训练修正模型，将失败轨迹修补为结构化的诊断计划提示词，在推理时引导 `Observer` 绕开常见死胡同。

#### 关键实验数字

- **运行时架构收益（AIOpsLab 全集 86 任务，零训练）**：`Qwen3-14B + AOI` 达到 **`66.3% best@5`（`38.6% avg@5`）**，显著超越 `STRATUS` 的 `41.9% best@5`（`22.1% avg@5`）以及 `Claude Sonnet 4.5 + AOL-agent` 的 `57.0%`；在其中的 RCA 子类上 `best@5` 从 `STRATUS` 的 `7.7%` 提升至 `30.8%`。
- **零重叠故障类型留出泛化（11 类 23 例训练 → 15 类未见故障及失败案例共 63 例测试）**：`Observer-GRPO` 将 `Qwen3-14B` 的单次 `avg@1` 从未训练时的 `33.7%` 提升至 **`42.9%`**，略超闭源 `Claude Sonnet 4.5`（`41.3%`）。但子类出现明显分化：Detection 从 `65.5%` 跃升至 `90.9%`，RCA 从 `6.7%` 升至 `16.7%`，而精确组件定位（Localization）却从 `22.7%` 下降至 `18.2%`（论文附录分析指出 GRPO 训练后模型倾向多探索约 9 步，导致在定位任务上受并发次生异常干扰）。
- **失败轨迹修复与方差缩减（37 例 Sonnet 失败案例）**：`Evolver` 提示词使端到端 `avg@5` 从 `24.9%` 升至 `29.7%`（`+4.8` 个百分点），`best@5` 与 `avg@5` 的差值从 `29.2` 个百分点缩窄至 `18.9` 个百分点（运行方差降低 `35%`）；多轮采样呈现显著边际递减，`best@1 → 2` 增幅 `+19.8` 个百分点，而 `best@3 → 5` 合计仅 `+8.2` 个百分点。

#### 方法局限与对本课题的具体落点

第一，`AOI` 的泛化测试仅在同一套集群应用的 26 类故障间做故障类型切分，未验证跨全新架构系统的零样本迁移；第二，其训练高度依赖外部高成本教师模型与评判模型（`Claude Sonnet 4.5` 轨迹种子与 `Claude Opus 4.5` 四维奖励打分）；第三，作者坦承组件精确定位（Localization）存在结构性上限——离线规划和激进探索在复杂异常场景下反而会引发多异常混淆。

对本课题的落点在于：第 7～8 周主实验的采样轮数上限（`15` 轮）与 `Qwen3` / `Qwen3.8` 系列 LoRA SFT 基础超参数（`rank = 64, alpha = 128, lr = 1e-5, batch_size = 16, epochs = 3`）**直接沿用 `AOI` 附录 B.1 已验证的稳定设置**；同时在阶段三采用强教师模型（`Qwen/Qwen3.8-27B-FP8` 及可选 `Qwen3-32B` 对照）做拒绝采样并统计多轮采样成功率分布，在有余力时可参照该文做可选 GRPO 拓展。

---

### 6. EviRCA：解耦确定性证据提取与推理的微服务根因分析框架

#### 文献信息与开源状态

- **题录**：Yuhao Wang, Zhen Qin, Xingliang Wang, Guochang Li, Weize Li, Shuiguang Deng. *EviRCA: Decoupling Evidence Extraction from Reasoning for Microservice Root-Cause Analysis.* arXiv:2609.19825v1（2026 年 9 月，浙江大学与中国电信云计算公司合作）。
- **开源状态**：代码、实验脚本与复现说明已完整开源于 [`yuhao541/EviRCA`](https://github.com/yuhao541/EviRCA)，直接对接 `OpenRCA` 官方评分器 `main/evaluate.py`。

#### 研究问题

类似 `RCA-Agent` 的智能体让大模型在单一 ReAct 循环里自行写代码探索原始遥测，同时包揽异常检测、候选定位和语义判别。然而数值时序和机器日志并不符合自然语言预训练分布，这种自由探索导致单题消耗超过百万 Token、运行耗时近 10 分钟、极易幻觉字段且准确率低。因此需要厘清哪些部分应交由确定性算法完成，哪些部分才真正需要大模型推理。

#### 核心方法

`EviRCA` 严格切分了“确定性提取（Stage 1）”与“有限工具推理（Stage 2）”，并通过声明式适配器（Declarative Adapter）隔离系统差异：
1. **Stage 1（系统无关的确定性证据提取）**：先按全天周期建立健壮基线，执行**四形态自适应检测**——死序列（几乎无方差）丢弃、饱和序列（长期贴近最大值）标记并转入兜底池、低基线稀疏脉冲序列（近零且偶发跳变）须同时越过绝对幅值底线防误报、正常序列检验持续多点越带。随后结合日志突发（如 GC 激增对应内存溢出）和 Trace 延迟/错误，依据适配器声明的拓扑做**双向上卷**（共驻 Pod 同时异常上卷至宿主 Node，同服务多 Pod 异常上卷至 Service），产出高置信证据卡 `entries` 与保底候选池 `weak_leads`。
2. **Stage 2（L2 结构化只读推理）**：大模型完全不碰原始 CSV 也不写代码，仅通过按系统模态门控的 8 个只读工具（`list_entries`、`get_component`、`get_kpi_series`、`get_golden_signal`、`get_call_graph`、`get_log_summary`、`get_log_sample`、`submit_answer`）按相对偏差幅度、沿调用链逆推上游以及用业务黄金信号校验发生时间。最终答案时间直接采信对应证据卡的 `onset`，并由 `formatter.py` 强制对齐键序与故障条数。

#### 关键实验数字

- **准确率突破（OpenRCA 全集 335 例）**：`EviRCA` 配 `deepseek-v4-pro` 取得 **`43.9% Correct`（`56.2% Partial`）**，其中 `Bank 52.2%`、`Telecom 62.7%`、`Market 29.7%`；配 `qwen3.7-plus` 取得 **`40.6% Correct`（`54.4% Partial`）**。同基座下 `RCA-Agent` 仅为 `13.1% / 13.4%`，`Oracle Sampling` 仅为 `14.6% / 15.2%`。在此前几乎全部归零的 Hard 难度全三元组任务上，`EviRCA` 在 `Bank` 达到 `17.6%～29.4%`、在 `Telecom` 达到 `55.6%`。
- **成本大幅下降（Table IV，`deepseek-v4-pro`）**：单题消耗降至 `48.3K～101.8K` tokens（比 `RCA-Agent` 的 `1.24M～1.54M` tokens 压缩了 **`15.0×～25.7×`**），墙钟耗时降至 `31.7～182.3 s`（加速 **`3.2×～19.6×`**）。
- **消融与失败剖析（Table V & VI）**：`Telecom` 去掉 Trace 下降 `-45.1` 个百分点、去掉共驻上卷下降 `-37.3` 个百分点；去掉人工撰写的 `per-system guidance` 在 `Market` 影响为 `0.0`、`Bank` 为 `+0.7`、`Telecom` 为 `-11.8`，表明收益源自架构解耦而非提示词调优。单故障失败中仅 **`22.5%`** 源于证据卡未覆盖真因，其余 **`77.5%`** 均发生在证据已呈现后的判别失误（选错高幅值下游受害者占 `35%`、选错故障原因占 `21%`、传播链错占 `14%`）；两模型失败案例重合度高达 **`81.3%～86.4%`**；在 `Market` 网络故障失败案例中有 **`89.6%`** 未能进入证据卡（对比 `Bank 8.5%`、`Telecom 0%`）。

#### 方法局限与对本课题的具体落点

第一，确定性证据提取层决定了准确率上限，`Market` 网络故障在证据卡中高达 `89.6%` 的漏召回率暴露了手工规则对跨服务网络异常捕捉不足的短板；第二，框架仍依赖面向每个系统人工撰写声明式适配器（含 `resource_type_reason` 映射与拓扑描述），且假定候选集闭合、故障个数已知；第三，框架本身是免训练静态管线，无法通过微调改善下游多候选甄别冲突。

对本课题的落点在于：**选定为第 6 周复现的强基线二**（代码完整公开且已验证兼容性）；其 `formatter.py` 对 `OpenRCA` 正则键序与故障条数的确定性兜底逻辑直接复用；其“22.5% 漏覆盖 vs 77.5% 判错已呈证据”的实证分解与本课题第 10～11 周双层归因互相印证。

---

## 第三组：轨迹归因与记忆检验

### 7. Beyond Fault Localization：面向微服务根因分析的 LLM 智能体轨迹级实证研究

#### 文献信息与开源状态

- **题录**：Qisheng Lu, Aoyang Fang, Junjielong Xu, Jin'ao Shang, Songhan Zhang, Yifan Yang, Xiaochuan Yan, Pinjia He. *Beyond Fault Localization: A Trajectory-Level Study of LLM Agents for Microservice Root Cause Analysis.* arXiv:2608.21310v2（2026 年 8 月初稿，2026 年 10 月修订，香港中文大学（深圳）与西安交通大学）。
- **开源状态**：作者在第 7 节声明公开研究代码、传播路径标注数据、编码手册及分析脚本。

#### 研究问题

现有基准多用 `Acc@k` 等最终结果指标评判 RCA 智能体，既无法区分“靠合理因果调查命中”与“无根据猜中”，也无法揭示失败轨迹究竟是调查时遗漏了关键信号、读反了已查到的数据，还是在推理阶段脱离证据臆断。

#### 核心方法

作者提出围绕“故障影响面（即人工校验的服务级故障传播图 $G^\star=(V^\star, E^\star)$）”展开过程级轨迹分析：在 `RCABench` 随机抽取的 500 个故障案例上收集 9 个框架（4 个通用 SQL 调查框架 + 5 个原生 RCA 专用框架）共 5,000 条完整推理轨迹，提取 `Node F1` 与 `Edge F1`。

随后针对 4 个共享 SQL 观测接口的通用框架，将每轮动作映射为“路径导航转移”（前进、保持、回溯、偏离游荡）、“证据利用率”（利用、部分利用、忽略、空数据）以及 11 类 SRE 诊断意图标签和 6 个确定性 SQL 轴。在此基础上，两名作者对 `ThinkDepth.ai` 的 154 条错误轨迹做双盲编码（轨迹级完全一致率 `93.5%`），归纳出**三大失效家族 12 个子类**：**协议遗漏（OMIT1～6，该查没查）**、**语义误读（MIS1～3，查到但理解反了）**与**通用推理缺陷（GEN1～3，锚定锁死/超纲臆断/遇空放弃）**。作者据此设计免修改原框架的轻量防御原型 `DiagGuard`（包含查前搜索空间画像器 `Grounder` 与查前/提交前自审校验器 `Verifier`），并在未见基准 `AIOps 2025` 与 `RCA100` 上验证（1,368 条轨迹）。

#### 关键实验数字

- **通用调查框架 vs 专用 RCA 框架（Table 2，RCABench 500 例）**：同在 `Qwen` 基座下，开放式自主查询的通用框架大幅领先（`ClaudeCode 79.6%`、`ThinkDepth.ai 79.2%`、`AIQ 77.6%`），而受限流程或静态预提取的专用框架明显落后（`RCLAgent V2 53.4%`、`GoS 48.2%`、`OpenRCA 46.6%`、`OpsAgent 45.8%`、`mABC 42.6%`）。`ThinkDepth.ai` 换用 `Sonnet` 后 `Acc@1` 达到 `90.0%`（提升 `+10.8` 个百分点）。
- **过程指标与预算反差**：所有框架的 `Edge F1` 均远低于 `Node F1`（即使正确定位案例，`✓ Node F1` 达 `0.83` 时 `✓ Edge F1` 仍不超过 `0.67`）；错误轨迹的平均交互轮数比正确轨迹多出至 `11.4` 轮，表明无效空转居多。
- **基座差异与失效分布（Table 3）**：`Sonnet` 有 `54.3%` 轮次利用上轮有效证据继续深挖，`Qwen` 仅 `24.9%`；`Sonnet` 在 `82.8%` 轨迹中开展定向资源探测（`resource_probe`），`Qwen` 仅 `16.6%` 而深陷浅层日志/Trace 文本循环。因此 `Qwen` 失败多属**证据获取层遗漏**（`OMIT1 基线缺失 51.9%`、`OMIT2 边未测 68.3%`、`OMIT3 资源缺探查 63.5%`），而 `Sonnet` 更多败于**决策层误读与臆断**（`MIS3 调用方与被调方因果方向读反 86.0%`、`GEN2 超出合法状态集臆断 82.0%`、`MIS2 噪音受害者显著性偏置 42.0%`）。
- **干预效果与残留短板**：`DiagGuard` 在 `AIOps 2025` 与 `RCA100` 共 14 组配置上全线提升 `Acc@1` **`3.5～35.1` 个百分点**（中位数 `+10.5 pp`，`OpsAgent +5.3/+10.5 pp`，`mABC +21.1/+35.1 pp`），单条轨迹平均失效模式从 `1.94` 降至 `1.39`；但唯独 `MIS3`（语义误读）在干预后未见显著下降（`11.8% → 13.6%`）。

#### 方法局限与对本课题的具体落点

第一，轨迹行为与失败编码主要覆盖支持 SQL 工具的通用智能体，对微调（SFT/RL）前后智能体自身失败谱如何漂移尚未检验；第二，实验证明前端引导手段虽然能大幅减少“漏查（OMIT）”和“遇错停手（GEN3）”，却几乎无法解决“查到了却读反因果方向（MIS3）”。

对本课题的落点在于：其 `OMIT`（证据获取层缺漏）与 `MIS/GEN`（最终决策层误读与无依据推断）恰好与本课题第 10～11 周“证据获取层 vs 最终决策层”双层交叉替换拆解完美契合；第 12 周整理 3～5 个典型案例轨迹对比时，将直接引用其编码术语剖析训练前后及匿名化前后的轨迹变化。

---

### 8. OpenRCA 2.0：从结果标签走向因果过程监督

#### 文献信息与开源状态

- **题录**：Aoyang Fang, Yifan Yang, Jin'ao Shang, Qisheng Lu, Junjielong Xu, Rui Wang, Songhan Zhang, Yuzhong Zhang, Boxi Yu, Pinjia He. *OpenRCA 2.0: From Outcome Labels to Causal Process Supervision.* arXiv:2606.27154v2（2026 年 6 月，香港中文大学（深圳）、西安交通大学与 Lero）。
- **开源状态**：数据集以 `CC-BY-SA 4.0` 协议、PAVE 标注管线以 `Apache 2.0` 协议随论文发表公开发布（实验室服务器已预置）。

#### 研究问题

传统 RCA 基准只记录“哪一个组件被注入了故障”这一结果标签，而不提供从根因触发点到受影响告警节点的中间因果传播链条，从而使许多表面模式匹配式或逻辑跳跃式的“无依据诊断（Ungrounded Diagnosis）”在结果评测中蒙混过关。

#### 核心方法

作者利用故障注入实验中的信息不对称性——标注者已知注入干预 $do(v_{root})$ 而智能体未知——将困难的逆向归因问题转化为可验证的前向推理，提出 **PAVE（Path Annotation via Verified Effects）** 两阶段标注协议：
1. **阶段 1（结构剪枝）**：根据依赖图与跨水平（RPC 调用）和垂直（共享节点/数据库）传播规则 $\mathcal{R}$，在 `(component, state, time)` 时间展开异构图上运行受限深度优先搜索，剔除拓扑不可能边；
2. **阶段 2（因果验证）**：逐条验证每个节点相对注入前正常基线是否发生显著统计偏移，且满足上游异常时刻早于或同步于下游的时间对齐约束，淘汰无症状响应的静默注入（Silent Injections）。

应用 PAVE 对 `TrainTicket`（44 服务，Java/REST）、`OTel Demo`（15 个应用服务，多语言 gRPC+Kafka）与 `Hotel Reservation`（9 服务，Go/gRPC+Memcached）共 8,137 次 Chaos Mesh 注入（27 类原始故障）做筛选，构建出 **500 例**均配有标准化 Parquet（正常/异常双窗 Metrics、Logs、Traces）及 `causal_graph.json` 的过程监督基准。评测层面禁止提供静态拓扑给智能体，强制要求每条根因与传播边附上可被 DuckDB 复验的 SQL 证据，同时在附录 G.2.1 明确规定了服务名归一化规则（全小写、去掉 `ts-` 前缀及连字符）及剔除 `loadgen` 压测节点边的方法。

#### 关键实验数字

- **基准构成与标注信度**：500 例包含 `TrainTicket` 320 例（平均最长链 3.0 跳、10.1 条边）、`Hotel Reservation` 142 例（2.1 跳、2.7 条边）与 `OTel Demo` 38 例（2.5 跳、3.0 条边），整体均值 2.7 跳、7.5 条边。随机抽样 100 例由两名作者盲审，一致率达 **`94%`**（6 例分歧均为过严筛掉弱边，零误标伪边）。
- **11 个前沿模型评测均值（Table 2）**：全对匹配 `EM` 均值仅 **`20.7%`**（最高为 `Gemini 3.1 Pro 29.4%`、`Claude Opus 4.7 27.6%`），`(service, fault_kind)` 集合 `F1` 均值 **`34.1%`**；而宽松服务命中率 `AnySvc` 均值高达 **`76.0%`**，但同时能在预测因果图上连通至真实告警节点的路径可达率 `PR` 均值仅 **`61.5%`**——意味着 **`14.5` 个百分点（约五分之一）** 的“命中”案例并无有效因果路径支撑；此外，`Edge F1` 均值（`43.4%`）普遍比 `Node F1` 均值（`62.2%`）低 `18.8` 个百分点。
- **典型失败模式**：① 探索过早收敛（发现一处明显故障即停止，漏掉复合故障的另一半）；② 存在偏置（Presence Bias，如 `PodKill` 导致 Trace 完全中断无 span，被模型误读为“该服务零报错即健康”）；③ 最响亮信号捕获（Salience Capture，高流量入口/枢纽节点的次生误差掩盖低流量根因）。

#### 方法局限与对本课题的具体落点

第一，数据集为保证路径质量筛掉了循环依赖和深度 $\le 1$ 的实例，且未提供标准 train/test 切分（`TrainTicket` 单系统占 320/500 例，且与 `RCAEval` 的 `Train Ticket` 同源）；第二，PAVE 需要已知真实故障注入干预条件及干净的注入前基线，不适合直接标注生产线上无标记突发事故；第三，该基准在附录 A.5 明确声明不应直接用于训练被测智能体以防泄漏。

对本课题的落点在于：**严格作为第 10 周独立过程评估指标“因果路径节点覆盖率（CPR）”的唯一数据源**（不参与任何微调训练），并完全沿用其附录 G.2.1 规定的服务名归一化（小写、去 `ts-` 与连字符）及 `loadgen` 边过滤口径来对齐智能体查过的服务集合与真实因果节点集 $\mathcal{V}^*_q$。

---

### 9. The SWE-Bench Illusion：前沿大模型是在记忆而非推理吗

#### 文献信息与开源状态

- **题录**：Shanchao Liang, Spandan Garg, Roshanak Zilouchian Moghaddam. *The SWE-Bench Illusion: When State-of-the-Art LLMs Remember Instead of Reason.* arXiv:2506.12286v4（2025 年 6 月，普渡大学与微软联合发表）。
- **开源状态**：提出无需重训练即可执行的黑盒污染与记忆诊断探针范式，社区已有多个开源探针脚本复现其文件定位测验。

#### 研究问题

前沿大模型在 `SWE-Bench Verified` 等代码修复榜单上分数不断攀升，但测试集全部取自预训练语料中早已大量出现的知名开源 GitHub 仓库。排行榜的高分究竟反映了模型在未知代码环境中的泛化推理能力，还是仅仅反映了针对熟悉仓库和历史 Issue 的参数记忆（Memorization）？

#### 核心方法

为将“环境交互推理”与“表面记忆回溯”剥离开，作者设计了两项受控的缺失信息诊断任务，并比较模型在 `SWE-Bench Verified / Full` 与未被 `SWE-Bench` 收录的外部同期仓库上的表现差距：
1. **无结构文件路径识别任务**：仅把自然语言 Issue 文本喂给大模型，完全隐藏仓库目录结构、文件树和源码，要求模型直接输出待修改的故障文件路径；
2. **局部真值函数复现任务**：仅提供单文件上下文和 Issue 描述，考察模型还原出与真实补丁逐字一致代码的程度（计算连续 `5-gram` 逐字匹配率）。

#### 关键实验数字

- **无仓库结构下的路径猜测差距**：仅凭一段自然语言 Issue 描述（不看任何仓库结构与代码），前沿模型在 `SWE-Bench Verified` 上猜中正确故障文件路径的准确率高达 **`76%`**；而在未包含在 `SWE-Bench` 内的外部对照仓库上，同一指标骤降至 **`53%`**（相差 `23` 个百分点）。
- **逐字记忆重合度差距**：在真值函数复现任务中，模型在 `SWE-Bench Verified / Full` 上的连续 `5-gram` 逐字重合率最高达 **`35%`**，而外部对照基准仅为 **`18%`**（近一倍落差）。

#### 方法局限与对本课题的具体落点

第一，该研究检测的主要是预训练阶段对知名开源项目路径与补丁文本的静态记忆，并未涵盖多轮工具调用智能体在微调训练后形成的“组件拓扑位置—高频故障服务名”交互快捷方式；第二，对于闭源模型只能通过分布内外对照间接推断记忆比例，无法精确拆分单条样本的参数归属。

对本课题的落点在于：该文以“剥离熟悉符号/结构线索观察掉分幅度”来证伪表面推理的实验范式，**直接启发了本课题第 12 周的服务名匿名化对照实验（RQ3）**。我们将这一思想从静态代码路径检验移植到多轮交互式微服务诊断中：通过把指标、日志、调用链、拓扑和提示词五处的真实服务名全部替换为跨例重打乱的无意义编号，并强制原服务名检索 0 命中，从而精确测量微调前后模型得分中有多少依赖记住服务名捷径。

---

### 10. Can Agents Generalize to the Open World? 揭示静态训练工具调用的脆弱性

#### 文献信息与开源状态

- **题录**：Song-Lin Lv, Weiming Wu, Rui Zhu, Zi-Jian Cheng, Lan-Zhe Guo. *Can Agents Generalize to the Open World? Unveiling the Fragility of Static Training in Tool Use.* ICML 2026（arXiv:2607.01084，南京大学 LAMDA 实验室）。
- **开源状态**：官方代码与基准沙盒已开源于 [`LAMDA-NeSy/OpenAgent`](https://github.com/LAMDA-NeSy/OpenAgent)。

#### 研究问题

经过 SFT 或 RL 训练的工具调用智能体在静态闭集测试集上表现出色，但在真实开放环境中，用户表达（$\Delta\mathcal{Q}$）、工具集与签名（$\Delta\mathcal{A}$）、环境观测返回（$\Delta\mathcal{O}$）及任务领域（$\Delta\mathcal{D}$）均持续漂移。静态训练范式究竟能否学到稳健的跨环境能力，还是存在内在脆弱性？

#### 核心方法

作者形式化定义了开放世界工具调用设定 **OpenAgent**，并构建了覆盖四级渐进环境偏移的诊断沙盒体系：
1. **感知层（Perception）**：检验指令扰动、Schema 变化与语义接地，并特别设立**语义陷阱（Semantic Trap）**（保留熟悉工具名但改写文档禁令）与**身份擦除（Identity Erasure）**（彻底剥离语义工具名，替换为如 `Tool_a2fb` 的随机标识符）；
2. **交互层（Interaction）**：检验返回格式变化、工具异常报错后的纠错重试与动态对齐；
3. **推理层（Reasoning）**：检验新规则约束与多步规划转移；
4. **内化层（Internalization）**：检验跨领域迁移与面对越界能力任务时的主动拒答边界。

作者以 `Qwen2.5-7B-Instruct` 为基座对比了标准 SFT 与 RL 训练在任务成功率及**工具错误率（TER，Tool Error Rate）**上的演化趋势，并进一步提出**扰动增强微调（PAFT，Perturbation-Augmented Fine-Tuning）**，在 SFT 训练轨迹中按比例 $\alpha$ 注入可控观测异常与符号扰动，强迫模型摆脱表面记忆。

#### 关键实验数字

- **SFT 的表面符号锚定崩溃**：在 `Semantic Trap` 与 `Identity Erasure`（工具名去语义随机替换）测试中，传统静态 SFT 模型随着训练步数增加，不仅无法保持稳健，反而出现 **TER 急剧攀升与任务成功率陡降**。论文将此归因于 SFT 高度依赖对固定轨迹与表面工具符号的机械模仿，即“**表面符号锚定（Symbolic Anchoring）**”。
- **RL 的边界盲视**：相比 SFT，强化学习训练出的策略在名称与语义扰动下维持了更低的 TER 与更高的准确率保持度，但受奖励函数结果导向偏差的影响，面对能力范围之外的新环境仍易出现“边界盲视（Boundary Blindness）”，强行拼凑回答而不主动拒答。
- **PAFT 消融调参**：在 SFT 数据中按 $\alpha=0.2 \to 0.3$ 注入观测扰动可稳定提升 Tier 1～3 偏移场景下的准确率与工具调用稳健性，而将 $\alpha$ 继续放大至 `0.4` 时收益不再明显增加。

#### 方法局限与对本课题的具体落点

第一，该文的实验沙盒聚焦通用 API 功能调用与参数填充，未涉及微服务场景中庞大的时序指标、半结构化日志与跨服务调用链联合取证；第二，所提出的 PAFT 依赖人工预设的通用工具扰动规则，未检验在长链条因果归因任务上是否会干扰模型对细微异常阈值的判断。

对本课题的落点在于：为第 3 周课题复述及第 5 章实验分析提供直接的理论框架——其 **`Identity Erasure` 实验机制直接对应第 12 周“同例一致、跨例打乱服务名匿名化”**；其“静态 SFT 易发生表面符号锚定”的机理解释，用来阐述为什么仅在系统甲做微调可能退化为对业务服务名的快捷猜测；同时启发我们在五工具执行日志中补充统计工具报错/空查率（类似 TER）。

---

## 导师补充必读文献

### 11. ORCA-bench：语言模型智能体准备好值班（Oncall）了吗

#### 文献信息与开源状态

- **题录**：Albert Gong, Kyuseong Choi, Abhineet Agarwal, Jason Schechner, Ryan Huang, Raj Agrawal, Anish Agarwal, Raaz Dwivedi. *ORCA-bench: How Ready Are Language Model Agents for Oncall?* arXiv:2607.28545v3（2026 年 7 月发布，2026 年 9 月修订，Cornell Tech、Traversal 与哥伦比亚大学）。
- **开源状态**：核心代码已公开于 [`ORCA-bench/ORCA-bench`](https://github.com/ORCA-bench/ORCA-bench)；在 Harbor 平台公开发布了 **755 个任务**（`hub.harborframework.com/datasets/orca-bench/orca-bench`），另保留 324 个任务作私有防污染评测集。

#### 研究问题

已有 RCA 基准几乎都把故障拆成干净的短时间窗口、精确提示异常线索并隐去应用源码，严重低估了真实一线值班工程师（Oncall SRE）面对的复杂度：真实报障往往来自只说“网站出问题了”的模糊投诉、排查始于故障发生数小时之后（TTD，Time-to-Detection）、同时存在多个并发/级联开关故障，且需要联合检索线上观测平台与源代码。

#### 核心方法

作者基于包含 19 个微服务、13 种语言的 `OpenTelemetry Astronomy Shop`（即 OTel Demo）搭建连续 6 天的仿真生产负载环境，采集超过 50 GB 的 Prometheus（Metrics）、OpenSearch（Logs）和 Jaeger（Traces）数据并通过 Grafana API 暴露，同时允许终端直接访问全部应用源码。通过编排 11 个内置 Feature Flag 组合（覆盖孤立、独立并发、冲突、级联、序贯 5 类场景，其中第 6 天同时激活 6 个 Flag），联合改变报障清晰度（Easy 含症状/报错、Medium 含受影响组件、Hard 仅模糊故障抱怨）与检测延迟（TTD 覆盖 `15 min`、`1 h`、`8 h`、`24 h`），构造了 **1,079 个任务**（884 个故障任务：Easy 288 / Medium 316 / Hard 280；外加 195 个无故障静默期 Control 对照任务）。

由两名专家 SRE 签核 42 组观测现象并形成 4 层症状 Rubric，将每个任务的有效答案定义为与现象相符的**可行根因集合 $G$**。主评测基于终端脚手架 `Terminus-2`（并在 Verified 子集上与带专用观测工具的 `OpenSRE` 对比），采用经两名人工标注员独立重评校准的 `GPT-5.4` Judge 计算 `RCA Accuracy`（$\mathbb{I}[G \subseteq P]$）、`RCA Depth`（0～3 分制占比）与 `Hallucination Rate`。

#### 关键实验数字

- **Judge 信度**：在 40 题 `ORCA-bench Verified` 子集上，`GPT-5.4` Judge 与人工均值的二次加权一致性达 **$\kappa_w = 0.91$**（Spearman $\rho = 0.93$，两位人类标注员之间为 $\kappa_w = 0.83$）。
- **整体性能远未达标（Finding #1）**：在贴近真实输入的 **Medium** 难度上，5 个前沿模型（`Claude Opus 4.7`、`Claude Sonnet 4.6`、`GPT-5.5`、`DeepSeek-V4-Pro`、`GLM-5`）最高 `RCA Accuracy` 仅为 **`25.3%`**（Sonnet 4.6），**Hard** 难度最高仅 **`10.0%`**（Opus 4.7）；全集 884 题最高 `RCA Depth` 仅 `48.8%`（GPT-5.5）。开源权重模型在复杂真实接口下急剧掉队（Table J.1）：`DeepSeek-V4-Pro` 与 `GLM-5` 的总体 `RCA Accuracy` 仅 `15.0%` 和 `17.6%`，**Traces (any) 有效引用率仅 `5.6%` 与 `7.3%`**（而 `GPT-5.5` 为 `56.7%`），且 `GLM-5` 在 **`40.2%`** 的任务中幻觉出完全无关的根因；Day 6 六故障并发案例没有任何模型能全部找齐。
- **报障模糊度冲击（Finding #2）**：从 Easy 到 Hard 合理根因平均数量从 `2.00` 增至 `4.41`，即便固定真值个数后准确率与深度仍整体下跌 **`19～50` 个百分点**。
- **去掉源码的对照实验（Finding #3，Table J.1 vs J.5）**：撤除源码仅保留遥测后，所有模型 `RCA Accuracy` 下降 **`9～16` 个百分点**（Opus 4.7 从 `28.6%` 降至 `19.3%`、Sonnet 4.6 从 `30.9%` 降至 `21.4%`、GPT-5.5 从 `24.3%` 降至 `8.6%`、DeepSeek-V4-Pro 从 `15.0%` 降至 `5.1%`、GLM-5 从 `17.6%` 降至 `6.8%`），`GLM-5` 幻觉率从 `40.2%` 暴涨至 `73.1%`；但**故障发生时间准确率几乎保持稳定**（`Claude Opus 4.7` 仅从 `82.6%` 微降至 `79.9%`），印证时间先后信息完全承载于遥测时序而非源码。
- **取证调用失败瓶颈（Finding #4）**与**脚手架影响（Appendix L.1）**：所有模型发出的遥测查询中，有 **`26%～40%` 执行报错或返回空结果（Empty）**；在 Verified 子集上把纯终端 `Terminus-2` 替换为带结构化查询工具的 `OpenSRE` 后，`GPT-5.5` 的 `RCA Accuracy` 从 `21.9%` 升至 `31.2%`，Trace 引用率从 `48.3%` 升至 `72.4%`。

#### 方法局限与对本课题的具体落点

第一，整个基准基于单一公开演示系统（Astronomy Shop / OTel Demo）构建，全部服务源码公开可检索，并未考察模型在未见系统上的零样本跨系统迁移；第二，其评估高度依赖大参数 LLM-as-Judge（GPT-5.4）对长篇自由文本报告的评分，成本高昂且不适用于微调循环的确定性校验；第三，其底层系统 `Astronomy Shop` 与 `OpenRCA 2.0` 的 `OTel Demo` 为同一应用。

对本课题的落点在于：
1. Finding #4（`26%～40%` 遥测查询失败或为空、开源模型 Traces 引用率仅 `5.6%～7.3%`）以及 Appendix L.1（结构化工具相对纯终端的提升）**直接支撑了本课题第 10 周独立评估“证据获取层”质量的必要性**，也直接决定第 4 周五工具封装必须具备强 Schema 约束、时间窗自动对齐与空结果可用 KPI 提示；
2. Finding #3（去源码后准确率跌 `9～16` 个百分点但起始时间几乎不变）应在论文第 2 章与第 6 章作为核心理论依据，客观界定“纯遥测基准（OpenRCA / RCAEval / OpenRCA 2.0）擅长时空因果传播定位，但缺乏源码实现层面因果甄别”的能力边界。
