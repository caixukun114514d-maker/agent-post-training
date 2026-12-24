# 第 5 章 13 篇顶刊/顶会论文精讲与本项目映射地图

[← 总导航](00_README.md)

> [!ABSTRACT] 本章导读
> 本章把桌面论文库 `后训练热门与顶会论文/` 中**逐篇打开核验过的 13 篇真实 PDF**，压缩成一张可直接用于**复现选题、算法改动、面试答辩**的作战地图。
> 阅读目标有三个：
> 1. **看结构**：13 篇论文不是散的，而是沿着 **RL 算法内核（主线一）→ 多轮 Agentic RL（主线二）→ SFT/RL 分工与数据策略（主线三）** 三条主线演进；
> 2. **看落点**：每篇论文都能对应到本项目 `Phase 0–4` 的某个具体环节和 `../../src/` 下的某个具体文件，论文不是读完就完，而是直接变成一次可写进简历的消融实验；
> 3. **看取舍**：明确告诉你哪 4 篇是「半天速读」必读、哪 3 套复现组合最适合你的时间预算与目标岗位。
>
> **事实核验声明（重要）**：13 篇中 **8 篇为正式顶刊/顶会论文**（Nature 2025、NeurIPS 2025 ×3、COLM 2025 ×3、ICML 2025），**5 篇为预印本/技术报告**（#04 GSPO、#07 ReTool、#09 ARPO、#10 RAGEN、#11 RAGEN-2）。
> 其中两处**必须显式标注的原文首页核验结果**：
> - `03_DrGRPO`（arXiv `2503.20783`）PDF 首页明确标注 **Published as a conference paper at COLM 2025**；
> - `13_LIMO`（arXiv `2502.03387`）PDF 首页明确标注 **Published as a conference paper at COLM 2025**。
> 本章所有数值（页数、百分比、超参、样本量）均来自上述 PDF 实测核验，**未做任何补全或推测**。

---

## 5.0 全局地图：三条主线 → Phase 与源码模块映射

### 5.0.1 论文演进主线总图

```mermaid
flowchart TD
    subgraph L1["主线一 ★/◆ RL 算法内核：从 GRPO 到无偏/序列级优化"]
        A01["#01 DeepSeek-R1 (Nature 2025)"]
        A02["#02 DAPO (NeurIPS 2025)"]
        A03["#03 Dr.GRPO (COLM 2025)"]
        A04["#04 GSPO (2025 preprint)"]
    end

    subgraph L2["主线二 ★/◆/◇ 多轮 Agentic RL：工具、检索、信用分配"]
        B05["#05 ToolRL (NeurIPS 2025)"]
        B06["#06 Search-R1 (COLM 2025)"]
        B07["#07 ReTool (2025 preprint)"]
        B08["#08 GiGPO (NeurIPS 2025)"]
        B09["#09 ARPO (2025 preprint)"]
        B10["#10 RAGEN (2025 preprint)"]
        B11["#11 RAGEN-2 (2026-04 preprint)"]
    end

    subgraph L3["主线三 ★ SFT 与 RL 的分工及数据策略"]
        C12["#12 SFT Memorizes, RL Generalizes (ICML 2025)"]
        C13["#13 LIMO (COLM 2025)"]
    end

    subgraph PH["本项目 Phase 0-4"]
        PH0["Phase 0 统一协议与奖励底座"]
        PH1["Phase 1 评测基线与错误剖析"]
        PH2["Phase 2 数据飞轮与 SFT 冷启动"]
        PH3["Phase 3 多轮在线 GRPO"]
        PH4["Phase 4 消融实验与作品集交付"]
    end

    subgraph MOD["源码模块 (相对路径)"]
        M1["../../src/agent_posttrain/rewards/verifiable.py"]
        M2["../../src/agent_posttrain/harness/masking.py"]
        M3["../../src/agent_posttrain/envs/research/retriever.py"]
        M4["../../src/agent_posttrain/envs/tool_sandbox/env.py"]
        M5["../../src/agent_posttrain/data/pipeline.py"]
        M6["../../src/agent_posttrain/eval/metrics.py"]
        M7["../../src/agent_posttrain/eval/bfcl_adapter.py"]
        M8["../../configs/protocol.yaml"]
    end

    A01 --> PH2
    A01 --> PH3
    A02 --> PH3
    A02 --> PH4
    A03 --> PH3
    A03 --> PH4
    A04 --> PH3

    B05 --> PH0
    B05 --> PH3
    B06 --> PH0
    B06 --> PH2
    B07 --> PH2
    B08 --> PH3
    B09 --> PH3
    B10 --> PH1
    B10 --> PH3
    B11 --> PH3

    C12 --> PH1
    C12 --> PH4
    C13 --> PH2

    PH0 --> M1
    PH0 --> M2
    PH0 --> M8
    PH1 --> M6
    PH1 --> M7
    PH2 --> M5
    PH3 --> M1
    PH3 --> M4
    PH3 --> M2
    PH3 --> M3
    PH4 --> M6
    PH4 --> M7
```

> [!TIP] 怎么用这张图
> 面试被问「你读过哪些论文」时，**不要按论文编号背**，而是按「我在哪个 Phase 遇到了什么问题 → 哪篇论文给了什么解法 → 我改了哪个文件 → 指标怎么变」这条链路回答。上图就是这条链路的骨架。

---

### 5.0.2 13 篇论文总览速查表

| # | 准确英文原题 | 会议 / 年份 / arXiv ID | 核心痛点 | 关键创新 | 对应 Phase 与源码相对路径 |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **01** | *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning* | **Nature 2025** (Vol. 645) · `2501.12948` · 86p | 推理强依赖昂贵人工 CoT 标注；Pure RL（R1-Zero）虽涌现 Aha moment 与反思，但可读性差、中英混杂 | 确立 **RLVR + GRPO** 范式（组内相对优势省去 Critic）；**冷启动 SFT → 推理 RL → 拒绝采样 RFT + SFT → 全场景 RL** 多阶段飞轮 + 蒸馏小模型 | Phase 2–4 · `../../src/agent_posttrain/rewards/verifiable.py`、`../../src/agent_posttrain/data/pipeline.py` |
| **02** | *DAPO: An Open-Source LLM Reinforcement Learning System at Scale* | **NeurIPS 2025** · `2503.14476` · 16p | R1/o1 的 RL 细节未公开；基于标准 GRPO 训长 CoT 频发**熵坍塌、全零梯度组浪费算力、长度偏置、超长截断奖励噪声** | 四大技术（去 KL 散度）：**Clip-Higher**（$\epsilon_{\text{low}}=0.2,\epsilon_{\text{high}}=0.28$）、**Dynamic Sampling**、**Token-Level Policy Gradient Loss**、**Overlong Reward Shaping** | Phase 3–4 · `../../src/agent_posttrain/rewards/verifiable.py`、`../../configs/protocol.yaml` |
| **03** | *Understanding R1-Zero-Like Training: A Critical Perspective* | **COLM 2025**（原文首页核实）· `2503.20783` · 20p | 标准 GRPO 两类优化偏置：**Response-level length bias**、**Question-level difficulty bias** | **Dr. GRPO**：去掉目标中 $\frac{1}{\|o_i\|}$ 与优势中 $\text{std}(\{R\})$ 除数，$\hat A_{i,t}=R(q,o_i)-\text{mean}(\{R\})$ | Phase 3–4 · `../../src/agent_posttrain/rewards/verifiable.py`、`../../configs/protocol.yaml` |
| **04** | *Group Sequence Policy Optimization* | 2025-07-24（PDF 修订 2025-09-12，预印本）· `2507.18071` · 7p | 奖励在**整条序列**却在 **Token 级**做重要性采样与裁剪，长序列 / MoE 下各 Token 不等权累积引发**不可逆崩溃** | **GSPO**：长度归一化**序列级重要性比率** $s_i(\theta)$，整条响应统一裁剪，同序列所有 Token 梯度等权 | Phase 3 / Phase 5–6 进阶 · `../../src/agent_posttrain/rewards/verifiable.py`（loss 粒度对比） |
| **05** | *ToolRL: Reward is All Tool Learning Needs* | **NeurIPS 2025** · `2504.13958` · 19p | SFT 工具调用易过拟合、难泛化；粗粒度答案匹配无法给多工具多参数有效细粒度反馈 | 系统研究奖励 4 维度；$R_{\text{final}}=R_{\text{format}}+R_{\text{correct}}$，$R_{\text{correct}}\in[-3,3]$ 细拆 **工具名 Jaccard + 参数名 Jaccard + 参数值精确匹配**；较 Base 提 17%、较 SFT 提 15% | Phase 0 / Phase 3 · `../../src/agent_posttrain/rewards/verifiable.py`、`../../configs/protocol.yaml` |
| **06** | *Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning* | **COLM 2025** · `2503.09516` · 31p | Prompt 驱动检索推理在复杂多跳问题上次优；检索返回文本若参与梯度计算会导致 RL 训练崩溃 | 推理与实时检索交错的多轮 RL + **Retrieved Token Masking** + 极简 Outcome-based Reward（EM）；7 个 QA 基准上 Qwen2.5-7B 提 24%、3B 提 20% | Phase 0 / Phase 2–3 · `../../src/agent_posttrain/harness/masking.py`、`../../src/agent_posttrain/envs/research/retriever.py` |
| **07** | *ReTool: Reinforcement Learning for Strategic Tool Use in LLMs* | 2025-04-15（预印本）· `2504.11536` · 16p | 纯文本 CoT 在精确计算、复杂方程、结构化求解上吃力；静态工具调用不会根据实时报错动态修正 | ① 合成代码增强长思维链做 **Cold-start SFT**；② 实时代码解释器交互的多轮 **Outcome-driven RL**（含执行反馈掩码），自发涌现 **code self-correction** | Phase 2–3 · `../../src/agent_posttrain/envs/research/calc.py`、`../../src/agent_posttrain/data/pipeline.py`、`../../src/agent_posttrain/eval/metrics.py` |
| **08** | *Group-in-Group Policy Optimization for LLM Agent Training* | **NeurIPS 2025** · `2505.10978` · 27p | 标准 GRPO 只给整条轨迹一个宏观优势，长程多轮稀疏奖励下无法区分各中间步骤优劣；逐状态重采样或加 Critic 成本太高 | 无 Critic 双层组优势 **GiGPO**：**Episode-level 宏观优势 $A^E$**（可选 $F_{\text{norm}}=1$ 类似 Leave-One-Out）+ **Step-level 微观优势 $A^S$**（**Anchor State Grouping** 事后跨轨迹按相同环境锚点状态分组） | Phase 3 / Phase 5–6 进阶 · `../../src/agent_posttrain/envs/tool_sandbox/db.py`、`../../src/agent_posttrain/harness/runner.py` |
| **09** | *Agentic Reinforced Policy Optimization* | 2025-07-26（Preprint）· `2507.19849` · 38p | 全局轨迹级采样未能针对关键高不确定性节点重点探索，步级工具交互间无法精细归因 | 发现**工具返回后 Token 熵显著突增**；**Entropy-based Adaptive Rollout**（$\Delta H_t=\text{Normalize}(H_t-H_{\text{initial}})$ 超阈值触发局部步级分支）+ **Advantage Attribution Estimation**（Hard/Soft）；复杂度 $O(n^2)\to O(n\log n)\sim O(n^2)$ | Phase 3 / Phase 5–6 进阶 · `../../src/agent_posttrain/harness/runner.py` |
| **10** | *RAGEN: Understanding Self-Evolution in LLM Agents via Multi-Turn Reinforcement Learning* | 2025-04-24（预印本）· `2504.20073` · 39p | 多轮随机环境 Agent RL 极易出现 **Echo Trap**：奖励方差骤降、梯度尖峰、训练崩溃；无精细推理感知奖励时浅层策略占优 | **StarPO** 轨迹级优化框架 + **StarPO-S** 稳定变体（轨迹方差过滤 + Critic/优势稳定 + 梯度稳定）；总结多轮 Rollout 塑形规律（多样初始状态、中等交互粒度、更高频采样） | Phase 1 / Phase 3 · `../../src/agent_posttrain/envs/tool_sandbox/task_generator.py` |
| **11** | *RAGEN-2: Reasoning Collapse in Agentic RL* | 2026-04-07（最新前沿，预印本）· `2604.06268` · 44p | 只盯熵 $H(Z\mid X)$ 会失明：熵稳定时模型仍可陷入**模板坍塌（Template Collapse）**——表面多样实则与输入无关的固定套话 | 信息论二维分解：**条件熵 $H(Z\mid X)$ + 互信息 $I(X;Z)$**；在线 **MI 代理族**（Retrieval-Acc、MI-Est、MI-Seq-Est、MI-ZScore）；**SNR 梯度分解**定位根因 + **SNR-Aware Filtering** 按奖励方差优先选高信号 Prompt | Phase 3 / Phase 5–6 进阶 · `../../src/agent_posttrain/eval/metrics.py`、`../../configs/protocol.yaml` |
| **12** | *SFT Memorizes, RL Generalizes: A Comparative Study of Foundation Model Post-training* | **ICML 2025** · `2501.17161` · 21p | SFT 与 RL 在规则推理与 OOD 泛化中的本质分工长期缺乏系统对比实证 | 在 GeneralPoints 与 V-IRL 上证明：① SFT 倾向记忆域内数据、OOD 差；② Outcome-based RL 能在未见规则与视觉变体上真泛化；③ **SFT 仍不可或缺**——稳定输出格式，为 RL 解锁增益前提 | Phase 1–4 · `../../src/agent_posttrain/eval/runner.py`、`../../src/agent_posttrain/eval/bfcl_adapter.py` |
| **13** | *LIMO: Less is More for Reasoning* | **COLM 2025**（原文首页核实）· `2502.03387` · 16p | 业界误认为激发复杂推理必须堆几十万条 SFT 数据，个人与小团队算力难以承受 | **Less-Is-More Reasoning Hypothesis**：预训练知识底座完备时，仅 **817 条**精选认知过程示范做简单 SFT，达 AIME24 63.3%、MATH500 95.6%，OOD 跨基准平均提 45.8%（超越 100× 数据量模型） | Phase 2 · `../../src/agent_posttrain/data/pipeline.py`、`../../scripts/collect_trajectories.py` |

---

## 5.1 主线一 ★/◆：RL 算法内核与优化偏置（#01–#04）

#### #01 · DeepSeek-R1 —— RLVR + GRPO 范式的开山之作

> **出处核验**：*DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*（DeepSeek-AI）· **Nature 2025**（Vol. 645）· arXiv `2501.12948`（2025-01-22）· 86 页

- **① 核心痛点**：传统推理能力提升强依赖**昂贵的人工 CoT 标注**；而纯 RL 路线（R1-Zero）虽能自发涌现 "Aha moment" 与自我反思，却**可读性差、中英混杂**，无法直接交付。
- **② 方法与核心公式**：确立 **RLVR + GRPO** 范式——用规则可验证奖励替代奖励模型，用**组内相对优势**省去 Critic：
  $$A_i=\frac{r_i-\text{mean}(\{r_1,\dots,r_G\})}{\text{std}(\{r_1,\dots,r_G\})+\epsilon}$$
  并给出**四阶段飞轮**：冷启动 SFT → 推理 RL → 拒绝采样 RFT + SFT → 全场景 RL，最后把大模型能力**蒸馏**到小模型。
- **③ 一句话结论**：**可验证规则奖励足以激发推理，但「冷启动 + 多阶段飞轮」才是让模型既强又可读的工程答案**。
- **④ 本项目精确映射**：Phase 2–4 的**范式背书**——`../../src/agent_posttrain/rewards/verifiable.py` 的分层规则奖励即 RLVR 落地；`../../src/agent_posttrain/data/pipeline.py` 的 RFT 拒绝采样即其第三阶段；直接支撑 `Pure RL vs SFT+GRPO` 对照实验。
- **⑤ 阅读重点与建议**：精读 §2.2 的 GRPO 目标函数与 §3 的 R1 多阶段流水线图，**跳过**纯工程基建细节（86 页里大半是训练基础设施）。重点看 Aha moment 案例截图，面试时可直接讲「涌现来自奖励信号本身，不是人工教的」。

#### #02 · DAPO —— 长 CoT RL 的四板斧（S 级首推复现）

> **出处核验**：*DAPO: An Open-Source LLM Reinforcement Learning System at Scale*（ByteDance Seed & 清华 AIR & HKU）· **NeurIPS 2025** · arXiv `2503.14476`（2025-03-18）· 16 页

- **① 核心痛点**：R1/o1 的关键 RL 细节未公开；社区照抄标准 GRPO 训长 CoT，**高频踩三个坑**——熵坍塌（输出越训越单调）、组内全对/全错导致零梯度白烧卡、回复长度偏置与超长截断引入奖励噪声。
- **② 方法与核心公式**：基于 `verl` 提出四大技术（**直接去掉 KL 散度**）：
  - **Clip-Higher**：解耦非对称裁剪，$\epsilon_{\text{low}}=0.2,\ \epsilon_{\text{high}}=0.28$
    $$\mathcal{L}_{\text{pg}}=-\min\big(\rho_{i,t}A_i,\ \text{clip}(\rho_{i,t},1-\epsilon_{\text{low}},1+\epsilon_{\text{high}})A_i\big)$$
  - **Dynamic Sampling**：过滤组内全对/全错（$\text{std}=0$）的无效组；
  - **Token-Level Policy Gradient Loss**：按全 Batch 有效 Token 数均摊，取代逐序列除以 $\|y_i\|$；
  - **Overlong Reward Shaping**：软惩罚缓解超长截断的奖励噪声。
- **③ 一句话结论**：**长 CoT RL 的稳定性问题，八成是「裁剪不对称 + 采样不做方差过滤 + loss 归一化粒度错」这三件事造成的**。
- **④ 本项目精确映射**：Phase 3–4 **S 级首推**——已直接写入第 4 站理论笔记的 PyTorch 源码与 Phase 3 的 `verl` GRPO 配方；`../../configs/protocol.yaml` 中的奖励权重与 `../../src/agent_posttrain/rewards/verifiable.py` 可直接做 `Vanilla GRPO vs DAPO` 的**熵曲线 + 收敛速度**消融。
- **⑤ 阅读重点与建议**：16 页很短，**全文精读**。重点是四小节各自的动机—做法—消融表；特别注意「去 KL」这一条与本项目 `kl_coef=0.005` 的取舍差异，这是一个很好的面试讨论点。

#### #03 · Dr. GRPO —— 标准 GRPO 的两类优化偏置（S 级极低成本复现）

> **出处核验**：*Understanding R1-Zero-Like Training: A Critical Perspective*（Sea AI Lab, NUS, SMU）· **COLM 2025**（**原文 PDF 首页明确标注 Published as a conference paper at COLM 2025**）· arXiv `2503.20783`（2025-03-26）· 20 页

- **① 核心痛点**：指出标准 GRPO 存在两类**系统性优化偏置**：① **Response-level length bias**——目标里除以 $\|o_i\|$ 使「负优势错答越长、惩罚越轻」，诱发长度膨胀；② **Question-level difficulty bias**——优势里除以组内 $\text{std}$ 反而放大极易/极难题的权重。
- **② 方法与核心公式**：提出无偏优化 **Dr. GRPO**，**同时去掉两个除数**：
  $$\hat A_{i,t}=R(q,o_i)-\text{mean}\big(\{R(q,o_j)\}_{j=1}^{G}\big)$$
  目标函数不再按 $\frac{1}{\|o_i\|}$ 归一化，而改用固定常数或全局有效 Token 归一化；同时指出 Qwen2.5 基座本身自带**预训练阶段的推理偏置**，因此「R1-Zero 式纯 RL 也能行」部分是基座红利。
- **③ 一句话结论**：**GRPO 的两个归一化分母不是「细节」，而是两个会真实扭曲梯度的偏置来源；去掉它们只需改几行代码，但收益可观测**。
- **④ 本项目精确映射**：Phase 3–4 **S 级极低成本复现**——只需改 `../../src/agent_posttrain/rewards/verifiable.py` 侧的优势计算与 loss 归一化几行，即可与标准 GRPO 做对照，观测 WandB 的 `response/length_mean` 漂移与 Token 效率。
- **⑤ 阅读重点与建议**：精读偏置推导部分（两个 bias 的数学来源）与「Qwen2.5 基座自带推理偏置」那节的对照实验。这篇 20 页、改动量极小，**是性价比最高的一个简历消融项**，建议优先做。

#### #04 · GSPO —— 序列级重要性比率（A 级前沿对比）

> **出处核验**：*Group Sequence Policy Optimization*（阿里通义 Qwen 团队）· 2025-07-24（PDF 修订版 2025-09-12，**预印本**）· arXiv `2507.18071` · 7 页

- **① 核心痛点**：GRPO 的**奖励给在整条序列**，却在 **Token 级**做重要性采样与裁剪；长序列与 MoE 架构下各 Token 不等权累积，引发**不可逆的模型崩溃**。
- **② 方法与核心公式**：提出 **GSPO**，让**优化粒度与奖励粒度对齐**——定义长度归一化的**序列级重要性比率**：
  $$s_i(\theta)=\left(\frac{\pi_\theta(y_i\mid x)}{\pi_{\theta_{\text{old}}}(y_i\mid x)}\right)^{\frac{1}{|y_i|}}=\exp\left(\frac{1}{|y_i|}\sum_t \log \frac{\pi_\theta(y_{i,t}\mid x,y_{i,<t})}{\pi_{\theta_{\text{old}}}(y_{i,t}\mid x,y_{i,<t})}\right)$$
  对整条响应**统一裁剪与优化**，使同序列内所有 Token 的梯度**等权**。
- **③ 一句话结论**：**当奖励是序列级的，重要性比率与裁剪也应该是序列级的；粒度错配会在长序列上累积成崩溃**。
- **④ 本项目精确映射**：Phase 3 / Phase 5–6 **A 级前沿对比**——在多轮长轨迹（本项目一个轨迹常含多次工具交互，Token 数远大于单轮）场景下，对比 `Token-level GRPO` vs `Sequence-level GSPO` 的稳定性与方差，是 `../../src/agent_posttrain/rewards/verifiable.py` 上一层 loss 设计的前沿选项。
- **⑤ 阅读重点与建议**：只有 7 页，**通读**。重点抓「长度归一化指数 $\frac{1}{|y_i|}$」为什么能解决 Token 不等权累积，以及它和 Dr. GRPO 去 $\frac{1}{\|o_i\|}$ 的**方向差异**（一个是去掉归一化、一个是把归一化搬进比率）——这个对比是面试高频加分点。

---

## 5.2 主线二 ★/◆/◇：多轮 Agentic RL 的工具、检索与信用分配（#05–#11）

#### #05 · ToolRL —— 奖励就是工具学习所需要的一切（S 级直接对应）

> **出处核验**：*ToolRL: Reward is All Tool Learning Needs*（UIUC）· **NeurIPS 2025** · arXiv `2504.13958`（2025-04-16）· 19 页

- **① 核心痛点**：SFT 工具调用易**过拟合、难泛化**到未见/更复杂工具；而工具调用涉及多工具、多参数，**粗粒度答案匹配给不出有效细粒度反馈**。
- **② 方法与核心公式**：系统研究工具 RL 奖励的 4 个维度（**类型、尺度、粒度、动态性**），提出：
  $$R_{\text{final}}=R_{\text{format}}+R_{\text{correct}},\qquad R_{\text{format}}\in\{0,1\},\quad R_{\text{correct}}\in[-3,3]$$
  其中 $R_{\text{correct}}$ 细拆为**工具名 Jaccard（$r_{\text{name}}$）+ 参数名 Jaccard（$r_{\text{param}}$）+ 参数值精确匹配（$r_{\text{value}}$）**，经最优匹配后缩放至 $[-3,3]$；结合 GRPO 较 Base 提 **17%**、较 SFT 提 **15%**。
- **③ 一句话结论**：**工具调用任务的性能瓶颈往往不在算法而在奖励函数设计——格式奖励 + 分字段细粒度正确性奖励是最优组合**。
- **④ 本项目精确映射**：Phase 0 / Phase 3 **S 级直接对应**——本项目 `../../src/agent_posttrain/rewards/verifiable.py` 的分层奖励（outcome + format + efficiency + invalid 惩罚）与 `../../configs/protocol.yaml` 的权重配置，正是这篇的工程化落地；尤其 `format_bonus_mode: "require_positive_outcome"` 可直接做**防 Format Farming 的消融对照**。
- **⑤ 阅读重点与建议**：精读奖励设计空间那一节与全部消融表（哪种奖励组合最优、动态奖励 vs 静态奖励）。**跳过**附录里的数据集构造细节。读完应该能立刻回答：「你的 format 奖励为什么是 0.15 而不是 0.3？」

#### #06 · Search-R1 —— 检索 Token 掩码与多轮检索推理（S 级直接对应）

> **出处核验**：*Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning*（UIUC, UMass, Google Cloud AI）· **COLM 2025** · arXiv `2503.09516`（2025-03-12）· 31 页

- **① 核心痛点**：Prompt 驱动的检索推理在**复杂多跳问题**上次优；更致命的是——多轮检索轨迹中**外部检索返回的文本若参与梯度计算，会导致 RL 训练直接崩溃**。
- **② 方法与核心公式**：构建「推理 ↔ 实时检索」交错的**多轮 RL 框架**，两大核心机制：
  - **Retrieved Token Masking**：检索返回的 observation 段在 loss 中置 $m_t=0$（与 SFT 的 `labels=-100` 同源）；
  - **极简 Outcome-based Reward**：只用 EM（exact match），不做过程奖励。
  - 结果：7 个 QA 基准上 **Qwen2.5-7B 提 24%、3B 提 20%**。
- **③ 一句话结论**：**多轮检索 RL 能否训起来，关键不在奖励多复杂，而在「观测 Token 必须被 Mask 掉」这一条物理红线**。
- **④ 本项目精确映射**：Phase 0 / Phase 2–3 **S 级直接对应**——100% 对应环境 A（`../../src/agent_posttrain/envs/research/retriever.py`、`server.py`、`env.py`）与 `../../src/agent_posttrain/harness/masking.py` 的 `build_qwen_token_loss_mask`；直接支撑**开/关 Observation Masking 消融实验**（本项目必做消融之一）。
- **⑤ 阅读重点与建议**：精读方法节的 Masking 设计与「不 mask 会怎样」的对照实验，这是本项目最硬的工程叙事之一。**跳过**检索服务器实现细节（本项目已用本地离线语料替代公网 API，见第 5 站笔记）。

#### #07 · ReTool —— 代码解释器交互与自纠错涌现（A 级对标）

> **出处核验**：*ReTool: Reinforcement Learning for Strategic Tool Use in LLMs*（ByteDance Seed）· 2025-04-15（**预印本**）· arXiv `2504.11536` · 16 页

- **① 核心痛点**：纯文本 CoT 推理在**精确计算、复杂方程、结构化求解**上吃力；且静态工具调用**不会根据实时报错动态修正策略**。
- **② 方法与核心公式**：两阶段流水线——
  1. **Cold-start SFT**：合成「代码增强」的长思维链（把计算交给代码块）；
  2. **Outcome-driven 多轮 RL**：模型与**实时代码解释器**交互，执行反馈同样做掩码处理，仅用终态结果驱动。
  - 训练中自发涌现 **code self-correction**（代码报错后自我纠正）这一**工具级 "Aha moment"**。
- **③ 一句话结论**：**把「会报错、也会改」的解释器放进 RL 回路，报错自纠错行为会自然涌现，无需人工标注纠错数据**。
- **④ 本项目精确映射**：Phase 2–3 **A 级对标**——对应 `../../src/agent_posttrain/envs/research/calc.py`（AST 白名单安全计算器）、`../../src/agent_posttrain/data/pipeline.py`（15%–20% 报错自恢复轨迹冷启动），以及 `../../src/agent_posttrain/eval/metrics.py` 中的 `error_recovery_rate`（报错自恢复率，本项目 5+1 维诊断指标之一）。
- **⑤ 阅读重点与建议**：重点看「执行反馈掩码」与自纠错涌现的案例分析图。**注意差异**：ReTool 的工具是代码解释器，本项目是「只读 SQL + 计算器 + 业务校验」，但**「报错 → 修正 → 成功」的行为模式完全同构**，这是本项目 15%–20% 自恢复样本比例设定的理论依据。

#### #08 · GiGPO —— 双层组优势解决多轮信用分配（A 级极佳进阶亮点）

> **出处核验**：*Group-in-Group Policy Optimization for LLM Agent Training*（NTU Singapore & Skywork AI）· **NeurIPS 2025** · arXiv `2505.10978`（2025-05-16）· 27 页

- **① 核心痛点**：标准 GRPO 只给整条轨迹**一个宏观优势**，在长程多轮稀疏奖励 Agent 环境中**无法区分各中间步骤优劣**；而逐状态重采样或引入 Critic 的成本又太高。
- **② 方法与核心公式**：提出无 Critic 的**双层组优势 GiGPO**：
  - **Episode-level 宏观优势 $A^E$**：同组完整轨迹对比（可选 $F_{\text{norm}}=1$，类似 Leave-One-Out）；
  - **Step-level 微观优势 $A^S$**：**Anchor State Grouping**——事后跨轨迹识别**相同的环境锚点状态**，把同一状态下采取的不同动作归为一组，按折扣回报算步级相对优势；
  - 最终组合双层优势，实现精准多轮信用分配。
- **③ 一句话结论**：**不需要 Critic，只要环境状态可复现，就能通过「事后锚点分组」得到步级优势**。
- **④ 本项目精确映射**：Phase 3 / Phase 5–6 **A 级极佳进阶亮点**——天然契合 `../../src/agent_posttrain/envs/tool_sandbox/db.py` 的**确定性 SQLite 状态沙箱**（相同初始/中间 DB 状态即天然锚点，可做锚点分组），直接解决第 4 站笔记提出的「多轮信用分配 4 解法」难题，是 3B 小模型上最有辨识度的加分实验。
- **⑤ 阅读重点与建议**：精读 Anchor State Grouping 的定义与状态哈希/匹配实现，以及 $A^E$ 与 $A^S$ 的组合权重消融。**思考一个面试题**：如果环境是随机性的（如公网检索），锚点分组还成立吗？——这正是本项目用**本地确定性语料**的隐藏优势之一。

#### #09 · ARPO —— 工具返回后的熵突增与自适应分支采样（A 级进阶探索）

> **出处核验**：*Agentic Reinforcement Policy Optimization*（中国人民大学 & 快手科技）· 2025-07-26（**Preprint**）· arXiv `2507.19849` · 38 页

- **① 核心痛点**：多轮工具调用中，传统**全局轨迹级采样**未能针对关键高不确定性节点重点探索，且无法在步级工具交互之间精细归因。
- **② 方法与核心公式**：核心观察是**工具返回后模型生成 Token 的熵显著突增**（不确定性集中爆发点），据此提出：
  - **Entropy-based Adaptive Rollout**：监测每步工具调用后前 $k$ 个 token 的相对熵变
    $$\Delta H_t=\text{Normalize}\big(H_t-H_{\text{initial}}\big)$$
    超过阈值即在**当前步**触发局部步级分支采样；
  - **Advantage Attribution Estimation**：Hard 版对共享段取均值 / Soft 版做隐式归因；
  - 将 Rollout 复杂度从 $O(n^2)$ 降至 $O(n\log n)\sim O(n^2)$。
- **③ 一句话结论**：**Agent 的不确定性不在整条轨迹均匀分布，而集中在「刚看到工具返回」的瞬间——把采样预算砸在熵突增点是最高效的探索**。
- **④ 本项目精确映射**：Phase 3 / Phase 5–6 **A 级进阶探索**——适用于强化 `../../src/agent_posttrain/harness/runner.py` 与 `verl` Rollout 的采样策略，解决多轮工具交互后的高熵分叉探索效率问题（算力有限时的关键优化点）。
- **⑤ 阅读重点与建议**：38 页较长，**精读「熵突增现象」那张图 + 自适应 rollout 算法伪代码**，其余实验表可略读。这是 2025 年下半年最贴 Agent 场景的算法改进方向，适合作为「我读过前沿并想清楚怎么用」的谈资。

#### #10 · RAGEN —— Echo Trap 与 StarPO 稳定化（A 级排障指南）

> **出处核验**：*RAGEN: Understanding Self-Evolution in LLM Agents via Multi-Turn Reinforcement Learning*（Northwestern, UW, Stanford, Microsoft 等）· 2025-04-24（**预印本**）· arXiv `2504.20073` · 39 页

- **① 核心痛点**：多轮随机环境 Agent RL 极易出现 **Echo Trap（回声陷阱）**——奖励方差骤降、梯度尖峰、训练崩溃；且在没有精细推理感知奖励时，**浅层策略占优**。
- **② 方法与核心公式**：提出 **StarPO**（Star-shaped Policy Optimization，轨迹级优化框架）与稳定变体 **StarPO-S**（**轨迹方差过滤 + Critic/优势稳定 + 梯度稳定**三件套）；并系统总结多轮 Rollout 塑形规律：**多样初始状态、中等交互粒度、更高频采样**。
- **③ 一句话结论**：**多轮 Agent RL 的失败模式是「回声陷阱」而不是过拟合——治它要靠方差过滤和梯度稳定，而不是调小学习率**。
- **④ 本项目精确映射**：Phase 1 / Phase 3 **A 级排障指南**——直接指导 `../../src/agent_posttrain/envs/tool_sandbox/task_generator.py` 生成**多样初始状态**，以及 Day 10 GRPO 训崩（奖励震荡、梯度尖峰、Echo Trap）的现场诊断与止损。
- **⑤ 阅读重点与建议**：重点读 Echo Trap 的现象刻画与 StarPO-S 的三项稳定化措施，**结合本项目 WandB 4 条生命线**（`reward/outcome_mean`、`policy/entropy`、`response/length_mean`、`val/ood_score`）建立对应关系——这是面试讲「我为什么这么监控训练」的底气。

#### #11 · RAGEN-2 —— 模板坍塌、互信息与 SNR 过滤（2026 王牌加分）

> **出处核验**：*RAGEN-2: Reasoning Collapse in Agentic RL*（Northwestern, UIUC, Stanford, Microsoft 等）· **2026-04-07（最新前沿）** · arXiv `2604.06268` · 44 页

- **① 核心痛点**：传统监控只盯熵 $H(Z\mid X)$，但模型即使**熵保持稳定**，仍可能陷入**「模板坍塌（Template Collapse）」**——对不同输入输出表面多样、实则与输入无关的固定套话，**常规指标完全失明**。
- **② 方法与核心公式**：信息论二维分解推理质量：
  $$H(Z\mid X)\ \text{（同输入内多样性）}\quad +\quad I(X;Z)\ \text{（跨输入可区分性）}$$
  提出在线 **MI 代理族**（Retrieval-Acc、MI-Est、MI-Seq-Est、MI-ZScore）；并用 **SNR（信噪比）梯度分解**解释根因——**低奖励方差使任务信号弱于正则噪声，从而抹除跨输入差异**；最后给出 **SNR-Aware Filtering**：按奖励方差优先选高信号 Prompt 参与更新。
- **③ 一句话结论**：**「熵没崩」不等于「推理没崩」；必须同时监控跨输入互信息，并按奖励信噪比筛选 Prompt**。
- **④ 本项目精确映射**：Phase 3 / Phase 5–6 **A 级 2026 王牌加分**——升级第 4 站笔记的 WandB 监控体系：在全局 Entropy 之外，于 `../../src/agent_posttrain/eval/metrics.py` 侧引入**跨输入 MI 监控**，并在 `../../configs/protocol.yaml` 侧加**按奖励方差过滤 Prompt**（与 DAPO Dynamic Sampling 天然呼应）。
- **⑤ 阅读重点与建议**：44 页，**只精读「Template Collapse 现象 + $H(Z\mid X)$ / $I(X;Z)$ 分解 + SNR-Aware Filtering 算法」三块**。这篇的价值在于**信息差**：2026 年最新、绝大多数候选人没读过，面试时能清晰说出「为什么熵监控不够」会非常亮眼。

---

## 5.4 主线三 ★：SFT 与 RL 的分工及数据策略（#12–#13）

#### #12 · SFT Memorizes, RL Generalizes —— 全项目叙事核心（S 级）

> **出处核验**：*SFT Memorizes, RL Generalizes: A Comparative Study of Foundation Model Post-training*（HKU, UC Berkeley, Google DeepMind, NYU）· **ICML 2025** · arXiv `2501.17161`（2025-01-28）· 21 页

- **① 核心痛点**：SFT 与 RL 在**规则推理与 OOD 泛化**中的本质分工，长期缺乏系统性的对比实证——工程界只能凭经验争论「要不要做 RL」。
- **② 方法与核心公式**：在文本规则任务 **GeneralPoints** 与真实导航任务 **V-IRL** 上做受控对比，得到三条结论：
  1. **SFT 倾向记忆域内数据、OOD 泛化差**；
  2. **Outcome-based RL 能在未见规则与视觉变体上实现真泛化**；
  3. **SFT 仍不可或缺**——它负责**稳定输出格式**，是后续 RL 能解锁增益的前提。
- **③ 一句话结论**：**SFT 管「格式与行为克隆」，RL 管「泛化与推理」；两者不是替代关系，而是「SFT 开门、RL 走路」**。
- **④ 本项目精确映射**：Phase 1–4 **S 级全项目叙事核心**——直接支撑 `Base → SFT → Multi-Turn GRPO` 全链路设计，以及 `ID vs Held-out OOD + BFCL v3` 的评测矩阵（`../../src/agent_posttrain/eval/runner.py`、`../../src/agent_posttrain/eval/bfcl_adapter.py`）。本项目「Base / SFT / SFT+GRPO」三版本统一复测主表，本质就是这篇论文在小模型业务场景上的一次复刻。
- **⑤ 阅读重点与建议**：**全文精读，必读第一篇**。重点抓 GeneralPoints 的任务设计（如何构造 OOD 规则变体）和三条结论的消融证据。这篇同时回答了两个高频面试问题：「为什么不能跳过 SFT 直接 RL？」「怎么证明你的 RL 真带来泛化而不是记住训练集？」

#### #13 · LIMO —— Less is More，817 条数据的反直觉结论（B 级数据策略背书）

> **出处核验**：*LIMO: Less is More for Reasoning*（上海交大, SII-GAIR, 复旦, PolyU）· **COLM 2025**（**原文 PDF 首页明确标注 Published as a conference paper at COLM 2025**）· arXiv `2502.03387`（2025-02-05）· 16 页

- **① 核心痛点**：业界普遍误认为「激发复杂推理必须堆砌几十万条 SFT 数据」，个人与小团队算力根本承受不起。
- **② 方法与核心公式**：提出 **Less-Is-More Reasoning Hypothesis**——当**预训练知识底座完备**时，仅用精心筛选的 **817 条**高质量认知过程示范样本做简单 SFT，即达 **AIME24 63.3%、MATH500 95.6%**，OOD 跨基准平均提 **45.8%**（超越数据量 **100×** 的模型）。
- **③ 一句话结论**：**数据质量（认知过程完整度）比数据数量重要得多；在小模型上，「少而精」是唯一可行的冷启动路线**。
- **④ 本项目精确映射**：Phase 2 **B 级数据策略背书**——直接支撑本项目用 **600–1,200 条**（全量版 1,500–3,000 条）经四门禁严格提纯的 RFT + 自恢复精品轨迹做轻量冷启动（`../../src/agent_posttrain/data/pipeline.py`、`../../scripts/collect_trajectories.py`），而不是盲目堆量。
- **⑤ 阅读重点与建议**：16 页，**通读**。重点看 817 条样本的筛选标准（认知过程示范的构成要素）与 OOD 泛化表。**注意边界**：LIMO 是**纯 SFT** 结论，不能推导出「RL 也不需要数据」——正确表述是「SFT 冷启动贵精不贵多，RL 阶段靠在线采样扩容」，这个边界说清楚就是加分项。

---

## 5.5 高效阅读先后路线图与 3 套复现组合

### 5.5.1 半天速读顺序（4 步，约 4–5 小时）

| 步骤 | 论文 | 用时 | 只回答一个问题 |
| :-: | :--- | :-: | :--- |
| **Step 1** | `#12 SFT Memorizes, RL Generalizes` + `#06 Search-R1` | ~1.5h | 为什么必须 SFT 打底 + RL 才能泛化？为什么观测 Token 必须 Mask？ |
| **Step 2** | `#02 DAPO` + `#03 Dr. GRPO` + `#05 ToolRL` | ~2h | GRPO 到底要改哪几行？奖励函数怎么设计才不被 Hack？ |
| **Step 3** | `#04 GSPO` + `#08 GiGPO` + `#11 RAGEN-2` | ~1h | 2025–2026 最前沿的三个方向是什么？（面试信息差储备） |
| **Step 4** | `#01 DeepSeek-R1` + `#13 LIMO` + `#07` / `#09` / `#10` | 抽读 | 补齐范式来源与数据策略，形成完整叙事 |

> [!NOTE] 速读原则
> - 每篇只读 **Abstract → 方法节 → 主实验表 → 消融表**，附录与相关工作**一律跳过**；
> - 读完一篇，立刻在纸上写三行：**「它治的痛点 / 我项目里对应哪个文件 / 我能做哪个消融」**——写不出来说明白读了；
> - **不要按 #01 → #13 顺序读**，那是按论文库文件名排的，不是按依赖关系排的。

### 5.5.2 3 套复现组合（按目标岗位与时间预算选一套）

> [!IMPORTANT] 组合 1（最稳的 14 天简历闭环，兼顾算法岗 + Agent 工程岗）
> **`#02 DAPO` + `#05 ToolRL` + `#06 Search-R1` + `#12 SFT Memorizes, RL Generalizes`**
> 复现内容：**Observation Masking 消融**（#06）→ **细粒度防作弊奖励设计**（#05）→ **Clip-Higher + Dynamic Sampling + Token-Level Loss**（#02）→ **ID / OOD / BFCL v3 三层泛化实证**（#12）。
> 适合：时间紧（14 天冲刺）、要同时投算法岗与 Agent 工程岗、希望每个改动都有明确论文出处的情况。

> [!TIP] 组合 2（偏纯后训练 RL 算法改进）
> **`#02 DAPO` + `#03 Dr. GRPO` + `#04 GSPO` + `#08 GiGPO`**
> 复现内容：在**同一份 3B 冷启动权重**上横向对比 `Vanilla GRPO / Dr. GRPO / DAPO / GiGPO` 四条 loss 配方，输出熵曲线、长度漂移、Token 效率与 Pass@1 主表。
> 适合：想投纯后训练/RL 算法岗、愿意在 loss 层面做精细消融、追求「一组干净的算法对比表」的情况。**注意**：#08 GiGPO 需要环境状态可确定性复现（本项目 SQLite 沙箱正好满足）。

> [!WARNING] 组合 3（偏多轮 Agentic RL 前沿排障）
> **`#07 ReTool` + `#09 ARPO` + `#10 RAGEN` + `#11 RAGEN-2`**
> 复现内容：聚焦**工具返回后熵突增**（#09）、**Echo Trap 与 StarPO-S 稳定化**（#10）、**报错自纠错涌现**（#07）、**模板坍塌 + MI 监控 + SNR-Aware Filtering**（#11）。
> 适合：算力较宽裕、想把作品集做成「多轮 Agent RL 稳定性治理」专题、或者面试目标是 Agent 方向且需要强信息差的情况。**风险**：这 4 篇中 #07/#09/#10/#11 均为预印本，复现不确定性高于组合 1/2，务必先在本地跑通 3 step Dry-run 再租卡。

> [!CAUTION] 预算与止损提醒
> 本项目本地 RTX 5070 + CPU 承担 Phase 0/1、数据处理与全部评测绘图（检索 `\$0` 成本、本地离线语料 50–150MB），云端**仅两次租卡**：SFT 约 60–120 元、GRPO 约 220–380 元，总预算控制在 **300–550 元**。任何复现组合都必须在**本地 100% 过单测 + 3 step Dry-run** 后才允许上云，并串联 `sleep 600 && shutdown -h now` 止损。

---

## 5.6 本章核心 Takeaways

1. **论文不是知识，是「改哪一行」的说明书**：13 篇里真正能改变本项目代码的只有 4 个点——**Observation Masking（#06）**、**分层可验证奖励 + format 门控（#05）**、**Clip-Higher / Dynamic Sampling / Token-Level Loss（#02）**、**去掉长度与难度两个除数（#03）**。其余论文要么是范式背书（#01/#12/#13），要么是进阶对比与排障（#04/#07–#11）。
2. **SFT 开门，RL 走路**：#12 给出实证——SFT 负责稳定格式与行为克隆（OOD 差），Outcome-based RL 负责真泛化；#13 进一步说明**冷启动数据贵精不贵多**（817 条即可）。这共同锁死了本项目的 `Base → SFT(600–1,200 条精品) → Multi-Turn GRPO` 路线，也解释了为什么不能跳过 SFT（Cold-Start / Zero-Reward Collapse）。
3. **多轮 Agent RL 的核心矛盾是「信用分配」与「训练崩溃」，不是「模型太小」**：#08 GiGPO（锚点状态步级优势）、#09 ARPO（熵突增自适应分支）、#10 RAGEN（Echo Trap）、#11 RAGEN-2（模板坍塌 + MI + SNR 过滤）构成一条完整的 2025→2026 演进线，而它们的解法都依赖**环境状态可复现**——这正是本项目选择**确定性本地语料 + 确定性 SQLite 沙箱**的深层理由。
4. **监控指标要与论文同频升级**：只盯 `reward/outcome_mean` 与 `policy/entropy` 已经不够——#11 明确指出熵稳定也可能模板坍塌，必须补上**跨输入互信息 $I(X;Z)$** 与**按奖励方差的 SNR 过滤**；#10 提醒要盯**奖励方差骤降 + 梯度尖峰**。把「WandB 4 条生命线」升级成「生命线 + MI/SNR 诊断」是本项目最前沿的加分动作。

---

## 5.7 自测思考题

### Q5-1 · 如果只能改三行代码，你会先复现 #02 DAPO 还是 #03 Dr. GRPO？为什么？

<details><summary>💡 先想再点：解题提示</summary>

**提示方向**：比较「改动成本 / 风险 / 可观测性」三个维度。

- **#03 Dr. GRPO**：只需去掉两个除数（目标里的 $\frac{1}{\|o_i\|}$、优势里的 $\text{std}$），改动约 2–3 行，风险极低，且能直接在 WandB 的 `response/length_mean` 上看到**长度膨胀是否缓解**——**性价比最高，适合作为第一个消融**。
- **#02 DAPO**：需要同时动 Clip-Higher 的 $\epsilon_{\text{high}}=0.28$、Dynamic Sampling（过滤 $\text{std}=0$ 组，涉及采样循环）、Token-Level Loss 归一化与 Overlong Reward Shaping 四处，改动面大但**收益更全**（熵、长度、算力浪费一次解决）。
- **结论建议**：14 天冲刺场景先做 **#03（低成本先拿到一条可写简历的对照曲线）**，再在同一基线上叠加 **#02 的 Clip-Higher + Dynamic Sampling**；如果有完整 3–4 周，则直接把 #02 作为 Phase 3 主配方，把 #03 作为消融臂。
- **加分点**：指出二者方向看似矛盾（#02 主张全局有效 Token 归一化、#03 主张去掉长度归一化），但**共同目标都是消除长度偏置**——只是 #02 把归一化从「逐序列」移到「全 Batch」，而 #03 直接移除。

</details>

### Q5-2 · 为什么「检索/工具返回的 Token 必须 `loss_mask = 0`」是红线，而不仅仅是优化技巧？

<details><summary>💡 先想再点：解题提示</summary>

**提示方向**：从「模型无法控制的内容不该被强化」和「梯度信号污染」两个角度回答。

1. **责任归属**：`<tool_response>` / 检索返回文本是**环境输出**，模型从未生成它。若给这些 Token 记梯度，等于要求策略「更可能生成维基百科段落」——这是**学不到也学不对**的目标。
2. **实证支撑**：#06 Search-R1 明确指出，多轮检索轨迹中**外部检索返回文本若参与梯度计算会导致 RL 训练崩溃**；其核心机制正是 Retrieved Token Masking。
3. **与 `attention_mask` 的区别（高频混淆点）**：`attention_mask` 管「**能不能看**」——`<tool_response>` 必须为 `1`（必须看得见才能推理）；`loss_mask` 管「**要不要算梯度**」——必须为 `0`。两者不是一回事。
4. **边界细节**：模型自己生成的 `<think>` / `<tool_call>` / `<answer>` 以及结尾 `<|im_end|>\n` 必须 `loss_mask = 1`（后者用于教会模型「调用完立刻闭嘴交权」）。
5. **加分点**：本项目必须做**开/关 Observation Masking 消融**（对应 `../../src/agent_posttrain/harness/masking.py`），把这条红线从「引用论文」变成「我亲手验证过」。

</details>

### Q5-3 · 你的 GRPO 训练中 `policy/entropy` 稳定在 0.8、`reward/outcome_mean` 缓慢上升，但 OOD 分数不涨反降。最可能是什么问题？怎么诊断与治理？

<details><summary>💡 先想再点：解题提示</summary>

**提示方向**：这正是 #11 RAGEN-2 的核心场景——**熵没崩，但推理可能已经崩了**。

1. **第一怀疑：模板坍塌（Template Collapse）**。只看 $H(Z\mid X)$（同输入内多样性）会失明；必须补看**互信息 $I(X;Z)$（跨输入可区分性）**——若模型对不同问题输出表面多样但实质相同的套话，MI 会显著下降而熵不变。用 #11 的在线 MI 代理族（Retrieval-Acc、MI-Est、MI-Seq-Est、MI-ZScore）诊断。
2. **第二怀疑：奖励信噪比过低**。按 #11 的 SNR 梯度分解，**低奖励方差使任务信号弱于正则噪声**，从而抹除跨输入差异。治理手段是 **SNR-Aware Filtering**：按奖励方差优先选高信号 Prompt 参与更新（与 #02 DAPO 的 Dynamic Sampling 过滤 $\text{std}=0$ 组呼应）。
3. **第三怀疑：Echo Trap 前兆**（#10 RAGEN）。检查**奖励方差是否骤降 + 梯度是否出现尖峰**，若是则启用 StarPO-S 式轨迹方差过滤 + 梯度稳定。
4. **第四怀疑：过拟合训练集**（#12）。ID 涨 OOD 降本身就是 SFT/RL 记忆化的典型信号；检查是否混入通用数据、KL 是否过小导致遗忘。
5. **加分点**：明确给出**诊断顺序**（MI 监控 → 奖励方差/SNR → 梯度尖峰 → 数据分布）与**每条对应的可执行改动文件**（`eval/metrics.py`、`configs/protocol.yaml`、`harness/runner.py`），体现工程闭环而不是只会背论文。

</details>

### Q5-4 · 面试官问：「你为什么用 600–1,200 条轨迹做 SFT 冷启动，而不是 5 万条？#13 LIMO 的结论能直接搬吗？」

<details><summary>💡 先想再点：解题提示</summary>

**提示方向**：既要引对论文，也要说清**边界条件**——说边界比引论文更显水平。

1. **支持「少而精」的论据（#13 LIMO）**：Less-Is-More Reasoning Hypothesis 的前提是**预训练知识底座完备**；在该前提下 817 条精选认知过程示范即可达 AIME24 63.3%、MATH500 95.6%、OOD 跨基准平均提 45.8%（超越 100× 数据量模型）。本项目 600–1,200 条（全量版 1,500–3,000 条）经**四门禁提纯**（`verification.success==True`、`all_turns_format_valid==True`、`duplicate_call_count==0`、择优简洁/自恢复路径）的 RFT 轨迹，正是同一逻辑。
2. **必须说清的 3 个边界**：
   - **LIMO 是纯 SFT 结论**，不能外推为「RL 也不需要数据」——正确表述是「SFT 冷启动贵精不贵多，RL 阶段靠在线采样（$G=8$）扩容」；
   - LIMO 的任务是**数学/科学推理**，本项目是**多轮工具调用业务场景**，因此额外注入 **15%–20% 报错自恢复轨迹**（治 Exposure Bias / 温室花朵效应），这是 LIMO 没有的维度；
   - **数据量不是越少越好**：SFT 只训 **1–2 Epoch**，若堆量到 5–10 Epoch 把 loss 压到近 0，会**熵坍塌**，进 GRPO 后同题采 8 条一字不差 → 零方差训不动。所以「少」是为了**保住多样性**，不只是省钱。
3. **闭环证据（最有力的一句）**：进 RL 前必做 **`T=1.0, G=8` 多样性门禁检查**——用实测的组内多样性数据证明「我的 SFT 没有训死」，而不是只引用 LIMO。
4. **加分点**：把 #12 接上——SFT 的职责是**稳定格式**而非灌知识，所以数据量需求天然低；真正需要数据规模的是 RL 的**在线采样次数**（本项目 Batch 32 × $G=8$ = 256 次多轮 Rollout）。

</details>

---

> [!SUCCESS] 本章完成
> 现在你手上应该有一张「13 篇论文 → 3 条主线 → 5 个 Phase → 8 个源码文件」的完整映射。
> 下一步建议：带着 **Q5-1 ~ Q5-4** 的答案去读 [第 8 章精解](08_interview_and_answers.md)，对照标准答法找出自己的表达漏洞；再进入 [下一章：第 6 章](06_future_playbook.md)，把论文里的前沿方向变成你的 3–4 周执行计划与进阶拓展路线。

[← 返回总导航](00_README.md) · [第 8 章精解](08_interview_and_answers.md) · [下一章：第 6 章](06_future_playbook.md)
