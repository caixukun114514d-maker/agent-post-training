# 大模型多轮 Agent 后训练全栈实战与深度精讲（Markdown 学习版 v1.0）

> **全书总导航 · `00_README.md`** ｜ 配套仓库：`E:\ai\antigravity\学习\agent-post-training` ｜ 教材版本：`v1.0`（2026-12-19 生成，随实测推进持续回填）
> 本书的使命只有一句话：**把 AI 代写的代码、脚本、公式与实测数据，全部拆成你自己看得懂、改得动、面试讲得出的知识资产。**

---

## 0. 真实进度横幅（先看这里，拒绝自嗨）

> [!IMPORTANT]
> **📍 真实进度坐标（截至 2026-12-19 01:10，与仓库日志严格同步）**
>
> **✅ 已实测完成（每一步都有真实日志可溯源）**
> - **Phase 0 底座**：协议、沙箱、Runner、评测骨架 6 分钟落地，首版 `14/14` 单测通过；`smoke_demo.py` 实测监督 Token 占比仅 `13.8%`（直观印证多轮观测截断的必要性）。
> - **Step 1.1–1.5 全部代码**：`format_bonus_mode` 三档防作弊门控、瞬态故障不误罚、考场 B 生成器（含 `db_assertions` 无关行不变性）、考场 A 检索与外测适配，本机实测全量 **`32/32` 单测通过（0.56s）**。
> - **Colab L4 真实基线实测**：无头 Colab MCP（`NVIDIA L4 23GB`）上传仅 `218.9 KB` 纯代码，云端构建正式双域底座——考场 B **1,089 题**（`train 840 / dev_id 150 / test_ood 99`，100% Oracle 通关、零泄漏）+ 考场 A **24,668 篇**去重维基段落；加载真实 `Qwen/Qwen2.5-3B-Instruct`（`bfloat16`，Greedy `T=0.0`）跑完 5+1 维基线与外部防遗忘回归：
>   - `ToolSandbox-ID (36题)` `Pass@1 = 55.56%`（`easy 66.67% → medium 55.56% → hard 33.33%`），全程零瑕疵率 `33.33%`，报错自恢复率 `44.74%`，越权改表 `8.33%`；
>   - `ToolSandbox-OOD (30题)` 断崖暴跌至 **`6.67%`**（`ood_sql_audit_and_escalation` `0/10`，触发 42 次 `SQL_EXECUTION_ERROR`），无效调用率 `44.66%`，11/30 耗尽轮数；
>   - `Research-ID (8题)` `25.00%`（轮次格式合法率仅 `15.62%`）、`Research-OOD (8题)` `12.50%`（门控拦截 `50%`）；
>   - 外部防遗忘：`GSM8K (20题) = 65.00%`、`IFEval = 100% (2/2)`、`BFCL-AST = 50.00% (1/2)`；
>   - 约 `1.7 MB` 报告已拉回 `outputs/eval/week1_base_3b/`，**L4 实例已立即销毁并核验 `list_runtimes = {}`**。
> - **Step 2.1 拒绝采样管线代码**：`src/agent_posttrain/data/pipeline.py` + `scripts/collect_trajectories.py`，全量 `32/32` 单测通过；本地同种子生成考场 B 1,089 题库（约 1.2 MB）。
>
> **⏸️ 中断待拍板（真实暂停点）**
> - Teacher `gemini-3.5-flash-lite` 考场 B 上限摸底**已落盘 `12 / 36` 题**（`Pass@1 = 75.00%`，9/12，`hard` 题 `100%`，越权 `0%`，`format_valid_ratio = 66.67%`），因 `Default Gemini Project` 免费层 **RPM 限速触发 `HTTP 429`** 暂停（复测已恢复 `HTTP 200`，非每日额度耗尽）。
> - 待你拍板二选一：**方案 A（推荐）** Colab `A100` 加载开源 `Qwen2.5-14B-Instruct` 同家族蒸馏 + 掩码验尸 + 训 `3B-SFT` 一条龙（零 429、同家族分布最契合）；**方案 B** 本机给 Gemini 加限速（`concurrency=1` + 5 秒间隔 + 429 长退避）免费续跑，或绑定 Google 会员每月 `\$10`（10 美元）结算额度解锁 RPM。
>
> **🧪【待实测阶段】（本书全部明确标注为预习指南，绝不冒充实测结果，并预留实测记录填空表）**
> - Phase 2 剩余：完整 Teacher 训练集批量拒绝采样 + 15%–20% 自恢复轨迹构造、Step 2.2 真实 `Qwen2.5` Tokenizer `loss_mask` 逐字验尸、Step 2.3–2.4 `3B-SFT` 主线与 Masking / LIMO / DPO 消融；
> - Phase 3–5：`verl` 多轮 GRPO、Reward 消融、五大 RL 算法公平横向复现（`Vanilla GRPO` / `Dr.GRPO` / `DAPO` / `GSPO` / `GiGPO` 或 `ARPO`）、单域 vs 双域正负迁移、`7B` 旗舰放大与全量 `BFCL v3 Multi-Turn` 复测；
> - Phase 6：开源发布、Technical Report 与三线求职定稿。

> [!WARNING]
> **阅读时请盯紧三种状态标记**：`✅ 已实测`（有真实日志与数字）、`⏸️ 待拍板`（已停在决策点）、`🧪【待实测阶段】`（只有方案与预习代码，没有结果）。本书宁可留白，绝不编造数字。

---

## 1. 为什么写这本书

### 1.1 缘起：一句原话

在 Step 2.1 跑出 12 题 Teacher 轨迹的同一时刻（12-19 00:57），项目主人在侧边对话里说出了这本书的直接触发源：

> *“我这全都让你做感觉我自己学不到什么东西啊，我想让你把你做的所有的东西全都沉淀成文字写成一个 pdf，能够让我仔细、充分学习到整个后训练的所有东西。”*

同时在实操中也曾直言：*“这两个考场都是什么时候建的？突然出现搞得我有点懵。”* 这两句话共同定义了本书的底线——**绝对不能写成“AI 炫技式 API 说明书”**。

### 1.2 目标：面试被深挖 5 层也能对答如流

本项目（`Unified Multi-Turn Tool & Research Agent Post-Training`）的求职定位，是同时能打 **大模型后训练算法实习** 与 **AI Agent 应用/工程实习** 的硬核标杆。目标不是“跑通脚本”，而是：**从公式、源码、曲线到踩坑复盘，被面试官连续深挖 5 层依然对答如流**。

### 1.3 读者画像：本书为你量身定做的坡道

- **已有优势**：能读 Python、有 Agent 应用层体感（读过 Pi 源码、写过注释版 `mini_pi.py`、了解 LangChain/LangGraph）、有系统化笔记习惯（130 篇 Obsidian 笔记）；学习悟性极高——5 站带学中 3 道后训练情景判断题全部一次答对。
- **真实薄弱点（本书主动铺平坡道，绝不跳步）**：`prefill` 与 Tokenizer/Encoder 的关系、`loss_mask` vs `attention_mask`、多轮长序列拼接为何数学等价、RFT 与 GRPO 的区别、多轮信用分配如何归因到第 1 轮；以及 SQLite 五表外键、B+ 树索引、依赖注入等工程前置概念。
- **因此**：凡涉及数据库/检索/服务化，本书会用 2–3 句话衔接你已学透的“超级 Excel 账本 / 主键外键门卫 / 倒排目录 / 大厨与外部递灶台”直觉，再进入数学与源码。

---

## 2. 教学法约定（全书通用规则）

### 2.1 四步讲透法（每一节核心内容的标准结构）

1. **① 直觉类比**：先用生活大白话说清“它到底在干嘛、为什么需要它”；
2. **② 数学不跳步**：公式从定义推到结论，每一步交代理由，不写“显然可得”；
3. **③ 15–35 行真实源码逐行中文注释**：只取本仓库真实存在的核心函数片段，逐行标注“这行在防什么坑”；
4. **④ 反例推演（不这么做会炸什么）**：给出一个具体反例——例如“把 `loss_mask` 写反，模型会学会背诵工具输出”——把抽象约定落到真实故障上。

### 2.2 三档阅读标签

| 标签 | 含义 | 阅读建议 |
| :---: | :--- | :--- |
| `★ 必读核心` | 主干知识、面试必问、代码必经之路 | 必须精读 + 亲手做自测 + 跑微实验 |
| `◆ 面试深挖` | 面试官追问第二/三层时的高频深水区 | 第一遍可跳读，面试冲刺期精读 |
| `◇ 进阶选读` | 工程拓展、前沿对照、可选加分项 | 按兴趣与时间选读，不阻塞主线 |

### 2.3 折叠自测块约定（标准 HTML details 标签）

每章核心小节后附“先答再看”的自测块，标准格式如下（GFM 与 Obsidian 均原生支持）：

<details>
<summary>🧠 自测示例：为什么工具观测 Token 的 loss 必须置 0？（先答再看）</summary>

- **参考答案**：工具返回是环境给出的“事实输入”而非模型应学的内容；若对其计损失，模型会学会“背诵/预测工具输出”而不是“正确调用工具”。这就是 `Observation Masking`（观测截断）的核心动机，对应 `loss_mask` 置 0 而 `attention_mask` 保持 1。
- **追问**：如果 `attention_mask` 也置 0 会怎样？——模型将看不到工具返回，多轮依赖直接断裂，任务不可完成。

</details>

### 2.4 「源码诊所」约定：不擅自改仓库代码

每章「源码诊所」环节严格遵守三条纪律：

1. **只读解剖**：只展示并逐行注释仓库现有源码，**不擅自修改仓库代码**；
2. **修复建议 + 单测断言**：如发现暗雷，以“最小修复建议 + 对应 `pytest` 断言”形式给出，等主人确认后再按**“先说后做”**（讲清目的、作用、改动清单 → 确认 → 动手）落地；
3. **1 秒可跑的微实验**：配套 `pytest` 微实验均能在本机 1 秒内跑通——例如改坏 `loss_mask` 亲眼看单测红灯、切 `format_bonus_mode="always"` 亲眼看 Dummy Mock 白嫖分。

### 2.5 真实不造假与协作偏好

- **真实不造假**：严格区分“已实测通过”与`【待实测阶段】`；所有未跑的 Phase 2 剩余 ~ Phase 6 均明确标注为预习指南并留实测填空表。
- **先说后做**：讲清目的、作用与改动清单，确认后再动手。
- **先讲原理 → 留空让我写/改 → AI 做 Code Review**：后续推进 Phase 2–6 的理想学习型协作模式。

---

## 3. 轻资产架构全景：本机 vs 云端 vs 私有 HF

> [!NOTE]
> 这套架构是**先实测、再决策**的产物（见第 6/7 章坑 7）：原打算把数据与权重放进两台自有服务器，SSH 只读巡检后发现内存与磁盘根本扛不住 PyTorch/FAISS，遂重构为“本机零大文件、云端现装现跑、HF 存权重”。

```mermaid
flowchart LR
    subgraph LOCAL["本机 Windows（RTX 5070 12GB）"]
        L1["纯代码仓库（小于 1 MB）<br/>src / scripts / tests / configs / docs"]
        L2["轻量报告与笔记（约 1.7 MB）<br/>outputs/eval + 本书 study_book"]
        L3["本地 pytest：32/32 全绿（0.63s）<br/>改坏看红灯的微实验基地"]
    end

    subgraph CLOUD["无头 Colab MCP（Google AI Pro · SUBSCRIPTION_TIER_PRO）"]
        C1["临时高速盘 252.9 GB<br/>L4 23GB / A100 / T4 试飞均已验证"]
        C2["现装现跑：PyTorch 2.14.1+cu130<br/>双域底座构建 + 3B 评测 + 后续训练"]
        C3["用完即毁：delete_runtime<br/>list_runtimes 归零，零残留计费"]
    end

    subgraph HF["私有 HuggingFace（账号 dddgfgf）"]
        H1["成品权重仓库（fineGrained Token）<br/>本机零大文件的关键"]
    end

    subgraph GEM["Gemini API（AI Studio 免费层 · Default Gemini Project）"]
        G1["Teacher：gemini-3.5-flash-lite<br/>stop 截断 + Teacher 专用 system_prompt_suffix"]
        G2["已落盘 12 / 36 题（Pass@1 75.00%）<br/>HTTP 429 撞免费层 RPM 暂停"]
    end

    subgraph SERVERS["两台自有小服务器（SSH 实测：均无 GPU，不承载重资产）"]
        S1["腾讯云 Ubuntu 26.04<br/>2C / 1.9 GiB RAM / 剩余 40 GB"]
        S2["美西 VPS Debian 12<br/>1C / 961 MiB RAM / 剩余 7.6 GB"]
    end

    L1 -- "上传 218.9 KB 纯代码包" --> C2
    C2 -- "拉回约 1.7 MB 评测报告" --> L2
    C2 -- "训练完成推送成品权重" --> H1
    H1 -- "按需拉取基座与成品权重" --> C2
    L1 -- "HTTPS 调 Teacher 拒绝采样" --> G1
    G1 --> G2
    G2 -- "逐题落盘轨迹 + resume 断点续跑" --> L1
    L1 -. "SSH 只读巡检：仅可放文档与轻服务" .-> S1
    L1 -. "SSH 只读巡检：仅可放文档与轻服务" .-> S2
```

### 3.1 五个节点一句话分工

| 节点 | 真实巡检数字 | 角色 | 关键事实 |
| :--- | :--- | :--- | :--- |
| **本机**（Windows + RTX 5070 12GB） | 仅留小于 1 MB 纯代码 + 约 1.7 MB 报告 | 代码与笔记主阵地 | 不下载几 GB 权重/语料；`uv` 锁定 Python 3.12.16；`pytest` 32/32 全绿（0.56s） |
| **无头 Colab MCP**（Google AI Pro） | 临时高速盘 **252.9 GB**；L4 23GB / A100 / T4 试飞 | 全部重型计算 | 无头开通（`gcloud 596.0.1` + ADC + `colaboratory.googleapis.com/mcp`）；`PyTorch 2.14.1+cu130`；0.10s 直连 HF；**用完即销毁归零** |
| **私有 HuggingFace** | 账号 `dddgfgf`（`fineGrained` Token） | 成品权重仓库 | 权重与成品模型推送至此，本机零大文件的关键 |
| **Gemini API**（免费层） | 已落盘 12/36 题，`Pass@1 = 75.00%` | Teacher 蒸馏数据源 | `gemini-3.5-flash-lite` + `stop=["<tool_response>"]` + Teacher 专用 `system_prompt_suffix`；免费层 RPM 429 暂停待拍板 |
| **腾讯云 / 美西 VPS** | 2C/1.9 GiB/40 GB；1C/961 MiB/7.6 GB，**均无 GPU** | 仅可放文档与轻服务 | 装 PyTorch/FAISS 必 OOM/爆盘，**不承载权重与语料** |

> [!TIP]
> 记住这张图的“现金流”一句话版：**代码在本机，计算在 Colab，权重在 HF，Teacher 在 Gemini，小服务器只放文档**——第 6 章会带你从 `gcloud` 安装一路复现到 `list_runtimes = {}`。

---

## 4. 全书章节目录与学习打卡

> **打卡用法**：每读完一章，把表格第一列的 `[ ]` 改成 `[x]`（Obsidian / VS Code 中即为可点击复选框）。
> **单文件通读**：所有章节合并为 [`FULL_BOOK.md`](FULL_BOOK.md)（单文件合订版，适合 `Ctrl+F` 全文搜索与连续通读；日常迭代请优先修改各分章源文件）。
> **文件命名**：`00_README.md`（本文件）与 `01_overview.md` ~ `08_interview_and_answers.md` 均位于 `docs/study_book/` 目录下。

| 打卡 | 章 | 章节文件 | 标题与核心看点 | 阅读标签 | 数据状态 |
| :---: | :---: | :--- | :--- | :---: | :---: |
| `[ ]` | 00 | [`00_README.md`](00_README.md) | **总导航**：真实进度横幅、教学法约定、轻资产架构图、全书目录、仓库索引、17 术语速查（本文件） | `★ 必读核心` | ✅ 已实测锚定 |
| `[ ]` | 01 | [`01_overview.md`](01_overview.md) | **第 1 章｜宏观全景与项目演进蓝图**：三降一对齐、POMDP 主战场、三层融合决策、双域 9 工具+24,668 篇全景图、路线图出处澄清（Phase 0–4 vs 42 天 Phase 0→6） | `★ 必读核心` | ✅ 已实测锚定 |
| `[ ]` | 02 | [`02_theory_math.md`](02_theory_math.md) | **第 2 章｜核心理论、数学底层与 PyTorch 手撕**：因果注意力一根红线、`attention_mask` vs `loss_mask`、LoRA 与 RFT、8 大 RL 算法公式对照表、20 行 PyTorch 手撕、5 种 Reward Hacking | `★ 必读核心` | ✅ 原理+Phase 0 实测 |
| `[ ]` | 03 | [`03_codebase_deep_dive.md`](03_codebase_deep_dive.md) | **第 3 章｜已有代码库源码级精读与微实验**：6 大模块真实源码逐行注释、DB/DI/索引大白话速补卡、**5 处真实 Code Review 诊所**、**6 个 1 秒 `pytest` 微实验** | `★ 必读核心` | ✅ Step 1.1–2.1 实测 |
| `[ ]` | 04 | [`04_week1_experiments.md`](04_week1_experiments.md) | **第 4 章｜Week 1 实测显微镜与轨迹解剖室**：Colab L4 成绩单（含 `12.50%` 勘误与 3 张 300dpi 实测图）、**4 失败 + 2 成功真实轨迹原文解剖**、Teacher 12 条诊断 | `★ 必读核心` | ✅ 全部真实实测 |
| `[ ]` | 05 | [`05_papers_map.md`](05_papers_map.md) | **第 5 章｜13 篇顶刊顶会论文精讲与映射**：3 条主线精讲（含 `Dr.GRPO` / `LIMO` 原文核实 COLM 2025）、演进图、项目映射矩阵与 3 套复现组合 | `◆ 面试深挖` | ✅ PDF 原文核验 |
| `[ ]` | 06 | [`06_future_playbook.md`](06_future_playbook.md) | **第 6 章｜Phase 2–6 实战预习与风控手册**：Teacher 方案 A/B、`labels` 验尸、`verl` HybridFlow、RAGEN-2 MI/SNR、6 道止损闸门、**5 张实测填空表** | `★ 必读核心` | 🧪 待实测阶段 |
| `[ ]` | 07 | [`07_debug_playbook.md`](07_debug_playbook.md) | **第 7 章｜高频踩坑与排障决策树**：分诊决策树 + 14 类典型异常速查表（严格区分 `[已实踩]` 与 `[高危预警]`） | `★ 必读核心` | ✅ 实踩+预警 |
| `[ ]` | 08 | [`08_interview_and_answers.md`](08_interview_and_answers.md) | **第 8 章｜费曼自检与大厂面试穿透题库**：**25 道大厂高频深度面试题** + **29 道自测题精解** + **一页公式速查卡 Cheat Sheet** | `◆ 面试深挖` | ✅ 完整题库 |

### 4.1 三条推荐阅读路线

1. **15 分钟速览**：本文件 → [`01_overview.md`](01_overview.md) 的全景架构 → [`04_week1_experiments.md`](04_week1_experiments.md) 的 3 张图与轨迹解剖室 → [`07_debug_playbook.md`](07_debug_playbook.md) 的 14 类异常总表；
2. **面试冲刺（2–3 天）**：[`02_theory_math.md`](02_theory_math.md) 的数学/8 大算法表/PyTorch 手撕 → [`03_codebase_deep_dive.md`](03_codebase_deep_dive.md) 的 5 处 Code Review 诊所 → [`04_week1_experiments.md`](04_week1_experiments.md) → [`07_debug_playbook.md`](07_debug_playbook.md) → [`08_interview_and_answers.md`](08_interview_and_answers.md) 全章；
3. **从零系统学（推荐主路线）**：`01 → 02 → 03 → 04 → 05 → 06 → 07 → 08`，每章配合折叠自测题与 1 秒 `pytest` 微实验，`【待实测阶段】` 的填空表在真实跑通后回填。

---

## 5. 仓库关键文件快速索引

> 表中相对路径均以本书所在目录 `docs/study_book/` 为基准（`../../` 即仓库根目录）。

| 相对路径 | 是什么 | 为什么值得读 | 对应章节 |
| :--- | :--- | :--- | :---: |
| [`../../configs/protocol.yaml`](../../configs/protocol.yaml) | 4 标签协议与奖励协议配置：`format_bonus_mode`（`always` / `require_positive_outcome` / `require_success`）、`format_bonus_gated_out` 诊断字段 | 防作弊门控的总开关，坑 1 的正面修复就落在这里 | 03 / 04 |
| [`../../configs/envs.yaml`](../../configs/envs.yaml) | 双域环境配置：考场 B 沙箱（含默认关闭的 `transient_error_prob=0.0`）、考场 A 检索参数 | 考场 A/B 行为的“配置层真相”，改实验先看这里 | 03 |
| [`../../src/agent_posttrain/`](../../src/agent_posttrain/) | 核心源码包：`harness/`（`AgentRunner`、重复调用签名）、`data/pipeline.py`（拒绝采样管线）、`eval/`、`backends/`（`DenseVectorRetriever` 等） | 全书“源码诊所”的解剖对象 | 02–06 |
| [`../../scripts/`](../../scripts/) | 可执行入口：`collect_trajectories.py`（Teacher 采样，逐题落盘 + `--resume` 断点续跑）、`build_research_corpus.py`、`smoke_demo.py` | 复现实测与续跑 12/36 题现场的入口 | 03 / 06 |
| [`../../tests/`](../../tests/) | 全量 `32/32` 单测（本机实测 `0.56s` 全绿） | 改坏看红灯的微实验基地；任何“最小修复建议”都应以这里的断言为准 | 03 |
| [`../../outputs/eval/week1_base_3b/WEEK1_BASELINE_SUMMARY.md`](../../outputs/eval/week1_base_3b/WEEK1_BASELINE_SUMMARY.md) | Colab L4 实测的 `Qwen2.5-3B-Instruct` 基线总表（双考场 5+1 维，注意 `Research-ID` 零瑕疵率勘误见第 4 章） | 本书所有基线数字的一手出处 | 01 / 04 |
| [`../../docs/execution-roadmap.md`](../../docs/execution-roadmap.md) | 仓库版 **Phase 0–4**（3–4 周）执行手册（注：42 天 6 周 Phase 0→6 完全体出自历史主对话 `dd5f93cb`） | 看模块设计节奏与 4 个集中租卡窗口的原型 | 01 / 06 |
| [`../../docs/14-day-sprint-playbook.md`](../../docs/14-day-sprint-playbook.md) | 14 天极速裁剪版手册（含提前挖出的 4 处源码暗雷） | 暗雷 1–4 的原始档案 | 03 / 07 |
| [`../../docs/notes/`](../../docs/notes/) | 5 篇黄金因果主线学习笔记 | 与本书互补的“因果链速记版” | 02 |
| `assets/*.png`（本目录子文件夹） | 3 张 `matplotlib` 300dpi 真实实测数据图（按模板断层、Badcase 分布、Teacher 12 条漏斗） | 第 4 章可视化锚点 | 04 |
| `../../.env`（本地私密，勿提交） | Gemini 与 HF 凭证（仅记录用途，全书不打印任何明文） | 配置排障参考见第 6 章 | 06 |

---

## 6. 高频核心术语极简速查表（17 条）

| # | 术语 | 一句话极简定义 | 易混点 / 记忆锚点 | 详解章节 |
| :---: | :--- | :--- | :--- | :---: |
| 1 | **POMDP** | 部分可观测马尔可夫决策过程：Agent 只能看到观测 `o_t`（工具返回/截断历史），真实环境状态 `s_t` 不可见 | 多轮工具调用 = POMDP → 需要 Observation Masking 与信用分配 | 02 |
| 2 | **ChatML** | 用 `<|im_start|>role ... <|im_end|>` 组织多角色消息的对话模板格式；Qwen2.5 即 ChatML 风格，叠加 Hermes 风格 4 标签（`<think>` / `<tool_call>` / `<tool_response>` / `<answer>`） | 模板错一位 → Train-Test Skew | 02 |
| 3 | **Prefill / Decode** | 推理两阶段：Prefill 并行吃下整个 prompt 建立 KV Cache（计算密集）；Decode 逐 token 自回归生成（访存密集） | Prefill 不是双向 Encoder，仍是因果注意力 | 02 |
| 4 | **Prefix Caching** | 相同前缀的 KV Cache 复用，跳过重复前缀的 Prefill 计算 | 多轮 Agent 的 system prompt + 历史观测天然共享前缀，因此不失效 | 02 |
| 5 | **KV Cache** | 缓存每层已算过的 Key/Value 张量，避免 Decode 时重算历史 token；显存随序列长度线性增长 | 多轮拼接越长越贵，是显存账本主角 | 02 / 06 |
| 6 | **attention_mask** | 控制 token 之间“谁能看见谁”（屏蔽 padding、因果掩码） | 与 `loss_mask` 职责完全不同：一个管可见性，一个管是否计损失 | 02 |
| 7 | **loss_mask** | 只对监督 Token（`<think>` / `<tool_call>` / `<answer>`）计交叉熵损失，其余置 0 | `attention_mask=1` 但 `loss_mask=0` 是观测截断的标配 | 02 |
| 8 | **Observation Masking** | 工具返回/环境观测 Token 保留在上下文但不计损失（`loss_mask=0`） | 不做 → 模型学会“背诵工具输出”而非调用工具；`smoke_demo` 实测监督占比仅 `13.8%` | 02 |
| 9 | **Train-Test Skew** | 训练与推理/评测的输入分布、模板或角色映射不一致，导致掉点 | 本项目实例：Teacher 专用 `system_prompt_suffix` 导出 SFT 时必须剥离；`role="tool"` 双重嵌套暗雷 | 02 / 06 / 07 |
| 10 | **LoRA** | 低秩适配：冻结原权重 `W`，只训练低秩增量 `ΔW = BA`，省显存、合并后推理零开销 | 3B/7B 显存账本对比见第 2 章（全参 vs LoRA 按算力预算择优） | 02 |
| 11 | **RFT** | Rejection Sampling Fine-Tuning：采样多条轨迹 → 按结果筛掉失败样本 → 用成功轨迹做 SFT | 本项目 Phase 2 拒绝采样管线即 RFT；与 GRPO 的区别是“只学正样本、无策略梯度” | 02 / 03 / 06 |
| 12 | **Exposure Bias** | 训练时看真值（teacher forcing）、推理时看自己输出，误差逐步累积 | 多轮 Agent 中靠 15%–20% 自恢复轨迹缓解（Phase 2 待实测） | 02 / 06 |
| 13 | **GRPO** | Group Relative Policy Optimization：同题采一组 G 条轨迹，用组内相对优势（无需 Critic）更新策略 | 源码手撕重点：Shift 错位、Clip 四象限、全零梯度组 | 02 / 06 |
| 14 | **RLVR** | Reinforcement Learning with Verifiable Rewards：奖励来自可验证的规则/断言（DB 断言、Oracle 校验），而非学出来的奖励模型 | 奖励可验证 ≠ 不可被 hack，见坑 1 | 02 / 03 / 04 |
| 15 | **Reward Hacking** | 模型钻奖励函数漏洞刷分：坑 1 中 Dummy Mock 躺平不改库，仍白嫖 `+0.15` 格式分（`AvgScore 0.2722`） | 对策：`require_success` 门控 + `format_bonus_gated_out` 诊断监控 | 02 / 03 / 07 |
| 16 | **RRF** | Reciprocal Rank Fusion：多路检索结果按 `1/(k+rank)` 求和融合排序（BM25 + Dense 混合检索） | 考场 A 离线检索的融合层 | 03 |
| 17 | **HybridFlow** | 单控制器 + 混合编程模型的 RL 编排框架，把 RLHF/RL 流程抽象为可组合 dataflow；`verl` 的底层架构 | Phase 3–4 讲 `verl` 与五大 RL 算法横向复现时的骨架 | 06 |

---

## 7. 版本与更新约定

- **版本**：`v1.0`（2026-12-19，Markdown 学习版首版）。
- **更新规则**：每完成一个 `【待实测阶段】` 里程碑（例如 Step 2.1 续跑、`3B-SFT`、GRPO 首轮），对应章节的“实测填空表”会回填真实数字并升级进度横幅，绝不提前写“预期结果”冒充实测。
- **勘误与反馈**：发现数字与仓库日志不一致，以 [`../../outputs/eval/`](../../outputs/eval/) 原始 JSON/JSONL 与仓库真实源码为准。

> [!CAUTION]
> 本书中所有价格为估算参考（如 Google 会员每月 `\$10` / 10 美元结算额度），实际以官方账单为准；所有 `【待实测阶段】` 内容均为预习指南，不构成实测结论。

---

*《大模型多轮 Agent 后训练全栈实战与深度精讲》· 00 总导航 · 完*
