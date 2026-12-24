# Agent 后训练项目执行与全流程指南

> **项目定位**：基于 **Qwen2.5-3B → Qwen2.5-7B** 的统一多轮工具调用与深度检索 Agent 后训练系统（Unified Multi-Turn Tool-Use & Deep Research Post-Training）  
> **核心目标**：用可控的个人算力预算（约 300–550 元云端租卡 + 本地 RTX 5070 12GB），从零跑通「可验证环境 → 评测基线 → 数据飞轮与 SFT 冷启动 → 多轮在线强化学习（GRPO）→ 消融与跨任务泛化评估」全闭环，沉淀可直接用于大模型/Agent 算法岗求职的高含金量作品集。

---

## 一、全局架构与端到端流程总览

本项目把 **多轮工具调用（状态沙箱 + BFCL v3）** 与 **Deep Research（多跳检索 + 安全计算）** 统一在**同一套交互协议、同一套执行器、同一套可验证奖励与同一套训练管线**下，而不是做两个割裂的 Demo。

```mermaid
flowchart TD
    subgraph P0["Phase 0：环境与统一协议底座（已完成）"]
        A1["统一多轮协议<br/>think / tool_call / tool_response / answer"]
        A2["环境 A：Deep Research<br/>本地 BM25/RRF 检索 + AST 安全计算器"]
        A3["环境 B：SQLite 业务沙箱<br/>5 张表 + 9 个严格校验工具 + 终态 Verifier"]
        A4["分层 Verifiable Reward +<br/>Qwen2.5 Observation Loss Masking"]
    end

    subgraph P1["Phase 1：评测基线与错误剖析（Eval Harness）"]
        B1["扩充任务池与数据集<br/>ID 训练集 + OOD 测试集 + BFCL v3"]
        B2["接入真实模型后端<br/>本地 3B / 云端 Teacher API"]
        B3["跑出 Base 与 Teacher 基线表<br/>+ 5 维诊断指标 + Badcase 分类报告"]
    end

    subgraph P2["Phase 2：数据飞轮与 SFT 冷启动"]
        C1["Teacher 多轮采样 + 拒绝采样 RFT<br/>仅保留 Verifier 通过轨迹"]
        C2["刻意注入 15%~20%<br/>报错自恢复轨迹"]
        C3["带 Observation 掩码的 SFT<br/>LLaMA-Factory / ms-swift"]
    end

    subgraph P3["Phase 3：多轮在线强化学习（GRPO）"]
        D1["挂载 verl 多轮异步 Rollout<br/>本地 FastAPI 检索 + 内存 SQLite"]
        D2["组内采样 G=8 条轨迹<br/>计算分层 Verifiable Reward"]
        D3["策略优化与稳定性治理<br/>掩码 Observation + 防 Reward Hacking"]
    end

    subgraph P4["Phase 4：消融实验与作品集交付"]
        E1["阶段消融<br/>Base vs SFT vs Pure-RL vs SFT+GRPO"]
        E2["跨任务迁移消融<br/>单域 vs 双域混合 + OOD 泛化"]
        E3["开源级文档 / 曲线图 / 轨迹对比 / 面试问答"]
    end

    P0 --> P1 --> P2 --> P3 --> P4
```

### 为什么这套路线不能乱序？

| 顺序纪律 | 反面教训（常见翻车点） | 本项目的工程解法 |
| :--- | :--- | :--- |
| **先环境，后评测** | 直接调公网搜索 API 或手写假工具，导致后续 RL 限流、花冤枉钱、结果不可复现 | 本地内存 SQLite（毫秒级 `reset`）+ 本地 FastAPI 离线检索服务，100% 确定性 |
| **先评测，后训练** | 没有细粒度基准就急着微调，训完只看 loss 下降，面试答不出“到底提升了哪项能力” | Phase 1 先建立 ID/OOD 尺子与 5 维诊断指标，让每次训练都有明确靶子 |
| **先 SFT，再 RL** | 直接对 3B/7B Base 模型跑多轮 RL，容易因格式不稳导致全组 Reward=0、毫无梯度 | Phase 2 用高质量少量轨迹做 SFT 冷启动，把模型拉到“会遵守协议、能探索出正样本”的区间，再进 RL 放飞上限 |
| **先 3B 跑通，再 7B 出主表** | 一上来租 8 卡跑 7B，代码一个 Bug 烧掉几百块 | 本地 RTX 5070 + 3B 验证全链路，云端仅跑成熟配置出 7B 主实验 |

---

## 二、核心原理解读（先吃透“为什么要这么训”）

### 1. Agent 后训练与普通对话后训练的本质区别

普通对话模型优化的是单轮的 `P(response | prompt)`；而多轮 Agent 面对的是**部分可观测马尔可夫决策过程（POMDP）**：

$$\tau = (x,\; a_1,\; o_1,\; a_2,\; o_2,\; \dots,\; a_T)$$

其中：
- $x$ 是系统提示词与用户任务；
- $a_t$ 是模型在第 $t$ 轮生成的 `<think>...</think>` + `<tool_call>`（或最终 `<answer>`）；
- $o_t$ 是外部环境返回的 `<tool_response>...</tool_response>`（检索结果、数据库行、错误提示）。

这直接引出 Agent 后训练最核心的三大工程铁律：

1. **Observation Token Loss Masking（环境输出掩码，绝对红线）**  
   $o_t$ 是环境给的，**不是模型自己生成的**。如果不把 $o_t$ 对应的 token 的 `loss_mask` 设为 `0`：
   - 在 **SFT** 阶段，模型会被迫去背诵检索返回的维基正文、订单 JSON 甚至报错信息，严重浪费参数容量并诱发“自己编造 `<tool_response>` 幻觉”；
   - 在 **RL（GRPO）** 阶段，策略梯度会把正/负优势错误地反传到环境返回的 token 上，导致梯度噪声爆炸和训练崩塌。  
   👉 本项目已在 `src/agent_posttrain/harness/masking.py` 的 `build_qwen_token_loss_mask` 中从第一天就落地并写进单测守护。

2. **可验证奖励（RLVR，Reinforcement Learning with Verifiable Rewards）优于 Reward Model**  
   相比训练一个容易被模型钻空子的神经网络打分器（RM），多跳 QA 的规范化 EM/F1 和 SQLite 数据库终态断言 + 副作用守卫（Side-Effect Guard）都是**程序化、100% 客观、零延迟的确定性校验器**，能大幅降低 Reward Hacking 风险。

3. **为什么选择 GRPO（Group Relative Policy Optimization）而非 PPO？**  
   - **省近一半显存**：PPO 需要单独维护一个和 Actor 同规模的 Critic（Value Network），7B 模型双网络显存吃紧；GRPO 对同一个任务采样一组 $G$ 条轨迹（如 $G=8$），直接用组内 Reward 的均值与标准差做归一化得到优势值：
     $$A_i = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\}) + \epsilon}$$
   - **天然适配稀疏终态奖励**：整条轨迹在结束时拿一个标量分 $r_i$，再把这个优势 $A_i$ 广播到该轨迹中所有 `loss_mask = 1` 的 token（即模型自己写出的推理与工具调用）上进行策略更新。

### 2. SFT、RFT、DPO、GRPO 在本项目里的角色分工

| 方法 | 核心机制 | 擅长解决什么问题 | 局限性 | 在本项目中的定位 |
| :--- | :--- | :--- | :--- | :--- |
| **SFT** | 模仿高质量轨迹的交叉熵拟合 | 快速教会输出格式、工具 Schema、基础任务范式 | 容易死记硬背、OOD 泛化弱、遇到训练没见过的报错容易僵住 | **Phase 2 冷启动基石** |
| **RFT（拒绝采样）** | 让模型自己多采样几次，只保留 Verifier 通过的轨迹再 SFT | On-policy 分布更贴合模型自身能力，稳定提升 Pass@1 | 缺乏负样本显式惩罚，无法主动抑制坏习惯 | **Phase 2 数据飞轮提纯** |
| **DPO（可选对比）** | 构造（成功轨迹 vs 失败轨迹）偏好对做离线对齐 | 不需要在线环境 Rollout，省算力 | 离线分布偏移（Off-policy），长程多轮信用分配弱 | **可选对照实验** |
| **Multi-Turn GRPO** | 模型在真实沙箱中在线试错、按可验证结果强化策略 | 涌现多跳规划、学会动态调整查询、报错自恢复与 OOD 强泛化 | 对环境吞吐、Reward 设计、训练超参敏感 | **Phase 3 核心攻坚与简历最大亮点** |

---

## 三、分阶段详细执行手册（Phase 0 → Phase 4）

---

### Phase 0：环境与统一交互底座（已完成 ✅）

#### 1. 这一步做什么
- 建立 `uv` + Python 3.12 隔离项目骨架（核心零重型深度学习依赖，安装与单测均在秒级完成）。
- 实现统一多轮交互协议与解析器（`src/agent_posttrain/protocol/`）、SFT/RL Token 级掩码器（`src/agent_posttrain/harness/masking.py`）。
- 实现 **环境 A（Deep Research）**：多语 BM25/RRF 混合检索器、FastAPI 异步检索微服务、AST 白名单安全计算器、规范化 EM/F1 判分器。
- 实现 **环境 B（SQLite 业务沙箱）**：内存隔离数据库、9 个带 Pydantic 参数与业务约束校验的工具、确定性终态断言 + 未授权表篡改守卫（Side-Effect Guard）。
- 实现分层可验证奖励（`src/agent_posttrain/rewards/verifiable.py`）与多轮 `AgentRunner`（`src/agent_posttrain/harness/runner.py`）。

#### 2. 有什么用与技术意义
- **一次抽象，全链路复用**：评测（Phase 1）、轨迹采样（Phase 2）、在线 RL（Phase 3）全部共享同一份协议与 Verifier，彻底杜绝“评测用一套提示词、训练用另一套格式”的 Train-Test Skew 隐患。
- **把环境打造成确定性资产**：SQLite 沙箱毫秒级 `reset()`，为后续并发几百条 RL Rollout 铺平吞吐道路。

#### 3. 验收标准（已达标）
- [x] `uv run pytest -v` 全部 14 项单元测试通过（覆盖掩码零泄漏、安全计算器防注入、副作用守卫、防 Format Hacking）。
- [x] `uv run python scripts/smoke_demo.py` 在环境 A 和环境 B 上完整跑通。

---

### Phase 1：评测基线与错误剖析（Eval Harness）—— 下一步立即启动

> **核心理念**：没有评测就没有优化。Phase 1 的产出是整个项目的**标尺**与**问题清单**。

#### 1. 具体做什么
1. **接入统一真实推理后端（`src/agent_posttrain/backends/`，Phase 1 新建）**
   - 实现 `OpenAICompatibleBackend`（支持本地 Ollama / vLLM / SGLang 以及云端 DeepSeek / Qwen / OpenAI API，带重试、并发限流、温度/停词控制、Token 耗时统计）。
   - 可选实现 `LocalTransformersBackend`（直接在本地 RTX 5070 12GB 上加载 `Qwen2.5-3B-Instruct` 跑通真实评测，零 API 费）。
2. **构建正式规模的数据集与任务池（严格切分 ID 与 OOD）**
   - **环境 A（Deep Research）**：
     - 语料库构造策略（**省钱高质关键技巧**）：不要盲目拉 2100 万条全量 Wikipedia（光建向量索引就要上百 GB 内存）。从 **HotpotQA + 2WikiMultiHopQA + MuSiQue** 的上下文段落中抽取并去重合并，构造一个 **5 万–15 万段落级的高密度离线维基语料池**（同时包含金标准支持文档和大量高相似度干扰文档），BM25 毫秒级响应、单机内存占用 < 2GB，既有真实检索难度又极快！
     - 任务划分：
       - **ID 训练池**：HotpotQA 训练集采样 1,500–3,000 题（供 Phase 2/3 使用）
       - **ID 验证集**：HotpotQA Dev 采样 200 题
       - **OOD 泛化测试集**：2WikiMultiHopQA 100 题 + MuSiQue 100 题（训练期绝不碰！）
   - **环境 B（SQLite 业务沙箱）**：
     - 编写**可程序化任务生成器（`task_generator.py`）**：基于随机化用户档案、多订单组合、会员等级规则、库存数值和业务冲突模板，自动生成 **300–500 条 ID 训练任务**、**80 条 ID 验证任务**，并额外设计一套 **Held-out OOD 规则/组合测试集（50 条）**（如跨多订单批量核验、复合约束、未在训练集出现的只读 SQL 审计组合），每条任务都自带程序生成的精确 `db_assertions`。
   - **第三方权威基准（方案 A 亮点）**：
     - 接入 **`BFCL v3 Multi-Turn`**（开源多轮可执行函数调用子集，如 `multi_turn_base` / `multi_turn_miss_func`），作为完全独立的外部评测集，检验你在自建沙箱上训出的模型是否真的学会了通用多轮工具调用能力，而不仅仅是过拟合自家沙箱！
3. **构建自动化评测脚本（`scripts/run_eval.py`）与 5 维诊断报告**
   - 一键对任意模型跑完 `Research-ID`、`Research-OOD`、`ToolSandbox-ID`、`ToolSandbox-OOD`、`BFCL-v3-MT`，输出 Markdown 报告与完整轨迹 JSONL。
   - 必须拆解以下 **5+1 项指标**（远超只看一个总分）：
     1. **任务成功率 / EM / F1 / DB 终态 Pass@1**（核心结果）
     2. **格式与 Schema 合法率**（`format_valid_ratio`）
     3. **工具幻觉与无效调用率**（`invalid_call_count / total_tool_calls`）
     4. **错误自恢复率**（`error_recovery_rate`：报错后下一轮成功修正的比例）
     5. **重复冗余调用率与平均交互轮数**（衡量是否陷入死循环或过度搜索）
     6. **副作用违规率**（仅环境 B：是否误改无关表数据）
4. **跑出首版基线与 Badcase 分类剖析**
   - 评测 2 个核心参照系：
     - **下限（Base）**：`Qwen2.5-3B-Instruct`（及后续 `Qwen2.5-7B-Instruct`）Zero-shot
     - **上限参考（Teacher）**：强闭源或大参数开源模型（如 DeepSeek-V3 / Qwen2.5-72B / Qwen3-Max）
   - 人工抽检 30–50 条 Base 模型的失败轨迹，归类为典型失败模式（例如：JSON 格式截断、不会拆解多跳子查询、看到 `POLICY_LIMIT_EXCEEDED` 后直接放弃或原样重试死循环、口算出错不用计算器）。

#### 2. 有什么用与技术意义
- **数据驱动后续训练**：Phase 1 的 Badcase 分类报告直接决定 Phase 2 该合成什么数据、Phase 3 的 Reward 权重该怎么调。
- **面试杀手锏**：面试官问“你为什么想到设计重复调用惩罚和报错自恢复轨迹？”——你能直接甩出 Phase 1 的定量错误归因统计（例如：“基线 3B 模型在环境 B 触发业务报错后，有 68% 的概率直接原样重试或胡乱放弃”）。

#### 3. 验收标准（Definition of Done）
- [ ] 完成 `OpenAICompatibleBackend`（及可选本地 3B 推理验证）。
- [ ] 离线检索语料库与环境 B 生成器落盘，严格分离 `train / dev_id / test_ood`（**零数据泄漏校验**）。
- [ ] 输出 `outputs/eval/baseline_report.md`（含 Base 3B 与 Teacher 对比表 + Badcase 归因分析）。

---

### Phase 2：数据飞轮与 SFT 冷启动

> **核心理念**：SFT 的目标不是把模型刷到极限（那样会过拟合、丢熵、反而害死后续 RL），而是**稳定协议格式 + 注入多跳拆解与遇错自修正的先验行为分布**。

#### 1. 具体做什么
1. **多轮轨迹蒸馏与拒绝采样（RFT Pipeline，`scripts/collect_trajectories.py`）**
   - 用强 Teacher 模型在 **ID 训练集**（环境 A + 环境 B）上跑多轮 Rollout，每题采样 $k=2\sim 4$ 条。
   - **严格质量门禁过滤（Rejection Sampling）**：
     - `verification.success == True`（答案/DB 终态 100% 通过且无未授权副作用）；
     - `all_turns_format_valid == True`（零格式瑕疵）；
     - `duplicate_call_count == 0`（不把教师偶发的废话重复搜索教给学生）；
     - 过滤掉过长异常轨迹或推理与动作矛盾的样本。
2. **刻意构造「报错自恢复（Error-Recovery）」高价值样本（占 SFT 数据 15%–20%）**
   - 常规成功轨迹全是“一路顺风”，模型学不会“踩坑后怎么爬出来”。
   - 筛选 Teacher 在真实运行中首次触发业务报错（如 `BUSINESS_RULE_VIOLATION` / `POLICY_LIMIT_EXCEEDED` / `DOC_NOT_FOUND`）但后续成功修正并通关的轨迹；若数量不足，可通过受控扰动（注入一次合理的参数/规则试探及纠错）构造高质量自恢复轨迹，并同样过 Verifier 核验。
3. **数据配比与 Observation Loss Masking 导出**
   - 推荐初版 SFT 数据规模：**1,500–3,000 条高质量双域混合轨迹**（环境 A 约 50% + 环境 B 约 50%，另可选混入 5%–10% 通用高质量指令数据防通用对话能力退化）。
   - 使用 `trajectory_to_sft_record` 导出为标准多轮数据集，并在训练前**抽检前 10 条样本的 Token 级 `loss_mask`**，肉眼确认所有 `<tool_response>` 和 `<|im_start|>user` 全部为 `0`（或 `-100`）。
4. **执行 SFT 冷启动训练（LLaMA-Factory 或 ms-swift）**
   - **3B 实验**：单卡 4090 / A800 即可跑全参 SFT 或 LoRA（r=32/64），建议仅训 **2 个 Epoch**（学习率如全参 `1e-5` / LoRA `1e-4`，Cosine Decay，Warmup 5%），**切忌训到过拟合（例如 5–10 Epoch）**，否则模型输出熵坍塌，进 Phase 3 RL 时采样出 8 条一模一样的轨迹导致零梯度！
   - **7B 主实验**：在 3B 确认配方有效后，复用同一数据配比训练 `Qwen2.5-7B-Instruct-SFT`。
5. **用 Phase 1 的 Eval Harness 做全量复测**
   - 对比 `Base` vs `SFT` 在 ID / OOD / BFCL v3 上的所有 5 维指标。

#### 2. 有什么用与技术意义
- **验证冷启动价值**：你会非常直观地看到 SFT 后格式合法率从 Base 的较低水平飙升至 ~98%+，ID 任务大幅涨点；但同时会发现一个经典现象——**SFT 在 OOD 任务（如 MuSiQue / BFCL v3 / 未见工具组合）上的提升往往有限，甚至可能出现一定程度的模式僵化**。这恰恰为 Phase 3 引入在线 RL 提供了最硬核的动机！

#### 3. 验收标准（Definition of Done）
- [ ] 生成经过去重、质检、零泄漏审查的 `data/processed/sft_train_v1.jsonl`（附数据分布统计）。
- [ ] 完成 `Qwen2.5-3B-SFT` 训练并在 Eval Harness 上显著超越 Base（格式合法率 > 95%，ID 成功率显著提升）。
- [ ] 验证 SFT 检查点在温度 `T=0.7~1.0` 下对同一题目仍具备采样多样性（不会 8 次采样完全一致），满足进入 RL 的前提。

---

### Phase 3：多轮在线强化学习（Multi-Turn GRPO）—— 核心攻坚与亮点

> **核心理念**：SFT 教会模型“模仿标准动作”，而多轮 GRPO 让模型在真实沙箱里**靠试错学会规划、搜索改写、动态决策与跨领域泛化**。

#### 1. 具体做什么
1. **搭建 `verl` 多轮异步 Rollout 训练链路（云端 1–2×A800/H100 80G）**
   - 启动本地高速检索微服务（`scripts/run_search_server.py`，用 `--workers` 多进程并发承载高 QPS 查询）。
   - 将本项目的 `ResearchEnv`、`ToolSandboxEnv` 和 `compute_trajectory_reward` 封装为 `verl` 的自定义多轮 Tool/Agent Rollout Adapter 与 Reward Function（由于 Phase 0 已将协议、环境和奖励完全解耦，这里只需薄薄一层胶水代码！）。
   - 核验 **Multi-Turn Token Loss Mask** 在 `verl` 中完全生效：每一轮环境追加的 `<tool_response>` token 的 `response_mask = 0`。
2. **关键训练超参与现代 RL 稳定性工程（融入 DAPO / Dr.GRPO 最佳实践）**
   - **采样配置**：每步 Prompt Batch Size = `32~64`，每题组采样数 `G = 8`（每步产出 256–512 条多轮轨迹），`max_turns = 6~8`，`temperature = 1.0`。
   - **关键稳定性技巧（极其加分！）**：
     1. **Dynamic Sampling（动态组过滤）**：如果某题采出的 $G=8$ 条轨迹**全对**或**全错**，组内标准差为 0，梯度无效——跳过或补采有效组，大幅提升每卡时的有效学习信号。
     2. **Clip-Higher（非对称裁剪，如 $\epsilon_{\text{low}}=0.2,\; \epsilon_{\text{high}}=0.28$）**：放宽正向探索 token 的上界，缓解策略熵过快坍塌。
     3. **弱化或去除 KL 惩罚 / 适度设置低 `kl_coef`（如 `0.001~0.01`）**：防止把模型死死锁回 SFT 分布而学不出新策略，同时监控 KL 散度不发散。
     4. **分层 Reward 调优**：先用 `outcome + format_bonus - penalties` 跑通，重点观察是否出现 Reward Hacking。
3. **重点监控 WandB 6 条生命线曲线（随时诊断）**
   - `reward/mean` & `reward/outcome_mean`（确认是真正做对题，不是靠刷格式涨分）
   - `policy/entropy`（警惕熵跌到接近 0 导致探索死亡）
   - `response/length_mean` & `env/avg_turns`（警惕长度爆炸或盲目凑轮数）
   - `env/duplicate_call_rate`（确认重复调用惩罚有效压制死循环）
   - `env/error_recovery_rate`（观察模型在 RL 中是否真正涌现“读报错 → 纠错”能力）
   - `val/id_score` & `val/ood_score`（定期在验证集评估，防过拟合，选最佳 Checkpoint）
4. **先 3B 调通，再扩 7B 主实验**
   - 用 `Qwen2.5-3B-SFT` 跑通并调稳 100–200 step 的 GRPO（观察明确涨点曲线），顺手跑一组 **Pure RL（直接从 `Qwen2.5-3B-Instruct` 不经 SFT 跑 GRPO）** 作为核心消融对照！
   - 锁定最优超参后，对 `Qwen2.5-7B-SFT` 跑完整主实验，拿到最终核心模型 `Qwen2.5-7B-SFT+GRPO`。

#### 2. 有什么用与技术意义
- **解决 SFT 的天花板**：在多跳检索里学会“第一搜没找到就换实体/拆子词再搜”；在工具沙箱里学会“先查约束再动手、遇报错自动切兜底工单”。
- **真正的硬核踩坑经历**：工业界大模型后训练面试最看重你**真正亲手处理过 RL 训练里的异常**（熵坍塌、全零梯度、长度爆炸、Format Hacking、Rollout 吞吐瓶颈），Phase 3 的 WandB 日志和调参记录会成为你简历上无可替代的护城河。

#### 3. 验收标准（Definition of Done）
- [ ] `SFT + Multi-Turn GRPO` 在 ID 与 **OOD（MuSiQue / 2Wiki / ToolSandbox-OOD / BFCL v3）** 上均明确超越纯 SFT。
- [ ] 错误自恢复率提升、重复无效调用率下降、副作用违规率趋近于 0。
- [ ] 保存完整的 WandB 曲线、训练配置 YAML 与至少 2 个真实的异常定位与修复记录。

---

### Phase 4：系统消融实验与作品集交付

#### 1. 具体做什么
1. **补齐完整消融实验矩阵**（只保留最具说服力的 2 组核心消融，不瞎做浪费钱的实验）：
   - **消融 A（后训练阶段价值）**：`Base` vs `SFT` vs `Pure-RL` vs `SFT + GRPO`（回答：“为什么必须冷启动 + RL？”）
   - **消融 B（1+2 融合的核心故事——跨任务迁移）**：在 3B 上对比 `只训 Research` vs `只训 ToolSandbox` vs `双域混合训练`（回答：“多跳推理与状态型工具调用混合训练，是否产生正迁移？是否在第三方 BFCL v3 和 OOD 数据集上表现更好？”）
2. **整理高质感视觉与案例证据**
   - 挑选 3–5 组极具戏剧性反差的真实轨迹对比（`Base` 盲搜死循环 / 越权改库 → `SFT` 规矩但 OOD 失误 → `SFT+GRPO` 拆解多跳 + 报错自修正通关）。
   - 绘制干净的训练曲线图与柱状消融对比图。
3. **开源级项目包装与面试准备**
   - 精修 `README.md`（架构图 + 一键复现命令 + 核心结果主表 + 踩坑复盘）。
   - 撰写一份 `docs/interview-qa.md`，把每个设计决策背后的 Why 整理成 1–3 分钟流畅表达。

---

## 四、补充专题 1：本地 RTX 5070 + 云端租卡省钱 SOP

你的本机有 **NVIDIA RTX 5070（12GB 显存）**，这是巨大的成本优势。合理切分本地与云端工作量，能把整个项目的真实支出稳稳压在 **300–550 元** 内：

| 阶段 | 执行环境 | 建议规格与耗时 | 预估成本 | 省钱铁律 |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 0（环境与测试）** | **本地** | CPU + Python 3.12 | **0 元** | 已完成 |
| **Phase 1（评测基线）** | **本地 RTX 5070 + 少量 API** | 本地跑 3B 基线；Teacher API 跑 Dev 集（约 300–400 题） | **20–50 元** | 优先选高性价比 Teacher API（如 DeepSeek / Qwen API），严控 `max_tokens` |
| **Phase 2（轨迹采样 + SFT）** | **API 采样 + 云端单卡** | 采样 2,000–3,000 题；SFT 租 `1×4090 24G` 或 `1×A800 80G` 跑 3–6 小时 | **60–120 元** | 3B LoRA/全参非常快；先在本地用 50 条数据验证数据格式与掩码脚本 0 报错再上云 |
| **Phase 3（Multi-Turn GRPO）** | **云端多卡按需租用** | 3B 调试与消融：`1×A800 80G` 或 `2×4090`（约 10–15h）；<br>7B 主实验：`2×A800/H100 80G`（约 8–12h） | **220–380 元** | **绝不开着 80G 显卡写代码！** 上云先跑 5 step 冒烟确认显存/吞吐/Reward 正常再开正式训练；设自动关机脚本 |
| **合计** | 本地 + 按需云卡 | 全项目周期约 2–4 周（业余时间） | **300–550 元** | 相比盲目租卡直接省下 70%+ 费用 |

### 上云防烧冤枉钱 5 条军规
1. **代码在本地 100% 单测通过**后再 `git push` 到云机拉取，不在云机上从零写业务逻辑。
2. 所有长训练统一放在 `tmux` 里跑，配置定期保存 Checkpoint（如每 25–50 step）和自动上传/同步验证日志。
3. 开启正式 GRPO 前，必跑一次 `total_steps=3` 的 Dry-run，重点核对：GPU 利用率（Rollout 不被检索卡住）、`loss_mask` 中 0/1 比例、显存峰值（留 15% 余量防长轨迹 OOM）。
4. 挂一个训练结束自动延迟 10 分钟关机的命令（如 `python train.py && sleep 600 && shutdown -h now`），避免半夜训完空烧 8 小时卡费。
5. 评测与绘图统一下载轨迹 JSONL 回本地做，绝不占着训练卡画图分析 Badcase。

---

## 五、补充专题 2：实验主表模板（面向简历与面试展示）

这是你最终在 `README.md` 和简历里要填满的“核心战果表”（先立靶子，每完成一个阶段填一行）：

### 表 1：主实验与阶段消融（以 Qwen2.5-7B 为主表，3B 做辅助对照）

| 模型版本 | Research ID<br>(HotpotQA EM/F1) | Research OOD<br>(MuSiQue/2Wiki) | ToolSandbox ID<br>(DB 终态 Pass@1) | ToolSandbox OOD<br>(Held-out Pass@1) | BFCL v3<br>Multi-Turn | 错误自恢复率 | 格式合法率 | 重复调用率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base (`Qwen2.5-7B-Instruct`) | - | - | - | - | - | - | - | - |
| + Pure RL (无冷启动对照，3B/7B) | - | - | - | - | - | - | - | - |
| + SFT (轨迹蒸馏 + RFT + 自纠错) | - | - | - | - | - | - | - | - |
| **+ SFT + Multi-Turn GRPO (Ours)** | - | - | - | - | - | - | - | - |
| *Teacher 上限参考* | - | - | - | - | - | - | - | - |

### 表 2：双域混合迁移消融（Qwen2.5-3B，讲清「1+2 融合」的价值）

| 训练数据域（均采用 SFT + GRPO） | Research ID | Research OOD | ToolSandbox ID | ToolSandbox OOD | BFCL v3 Multi-Turn |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 仅 Deep Research | - | - | - | - | - |
| 仅 ToolSandbox | - | - | - | - | - |
| **Research + ToolSandbox 混合（Ours）** | - | - | - | - | - |

---

## 六、补充专题 3：Agent 后训练常见踩坑排查速查表

| 异常现象 | 最可能根因 | 排查与修复动作 |
| :--- | :--- | :--- |
| **SFT 后模型开始自己编造 `<tool_response>`** | Observation 没做 Loss Masking，或 ChatML 角色分隔符与推理不一致 | 用 `build_qwen_token_loss_mask` 抽检实际送入训练的 `labels`，确认 `<tool_response>` 全为 `-100` |
| **GRPO 训了几十步 Reward 纹丝不动** | 1）任务太难或太简单，导致组内 $G$ 条轨迹全 0 或全 1，优势全为 0；<br>2）SFT 过拟合导致采样无多样性 | 统计每步 `zero_std_group_ratio`；开启 Dynamic Sampling；调高 Rollout `temperature=1.0`；检查 SFT Epoch 是否过多 |
| **Reward 涨了，但实际答对率没涨** | **Format Reward Hacking**（靠刷格式分或长废话拿局部奖励） | 降低 `format_bonus` 相对 `outcome` 的占比；确保必须产出 `<answer>` 且最好在 `outcome > 0` 或按严格条件才给格式分（已在 `verifiable.py` 中初步防护） |
| **训练中响应长度暴涨（Length Explosion）或无限循环调工具** | 缺少重复调用惩罚或步数截断不合理；负样本过长被梯度放大 | 检查 `duplicate_call_penalty`；控制 `max_turns` 与单轮 `max_tokens`；必要时对 Token 级 Loss 采用序列长度归一化（参考 Dr.GRPO） |
| **RL 训练极慢，GPU 利用率只有 20%** | 检索或沙箱成为 Rollout 瓶颈，或单条极长尾巴轨迹阻塞整批同步 | 使用 FastAPI 异步多 Worker 检索服务 + `batch_search`；设置单工具超时熔断与合理 `max_turns`；使用 `verl` 异步多轮 Rollout |
| **域内涨点，但 OOD / BFCL v3 掉点** | 系统提示词写死特定工具名、任务模板过于单一，或 SFT 过拟合 | 在任务生成器中多样化表述风格；加入 Held-out 工具集验证；减少 SFT 步数、把更多提升空间留给在线 RL |

---

## 七、推荐执行节奏（业余时间 3–4 周落地方案）

- **第 1 周（Phase 0 + Phase 1）**：✅ Phase 0 已完成 → 接入真实模型后端 → 构造 5w–10w 级多跳语料、扩充 SQLite 任务生成器、对接 BFCL v3 → 跑出首版 Baseline 报告与 Badcase 分析。
- **第 2 周（Phase 2）**：完成 Teacher 采样、拒绝采样过滤与自纠错轨迹注入 → 验证 Observation Loss Masking → 上云跑通 `Qwen2.5-3B-SFT` 并出复测指标。
- **第 3 周（Phase 3）**：基于 `verl` 跑通 `3B` 多轮 GRPO + Pure-RL 与单双域消融 → 调稳超参与 Reward → 放大至 `Qwen2.5-7B-SFT` + `7B-GRPO` 产出主结果。
- **第 4 周（Phase 4）**：补全全套评测表、整理 WandB 曲线与真实轨迹对比案例、打磨开源 README 与面试问答稿。

---

## 八、面试高频灵魂拷问预备清单（随项目推进逐项补齐答案）

1. **为什么做 Multi-Turn Agent 后训练时必须对 Observation 做 Loss Masking？不做会有什么具体现象？**
2. **你同时做了 Deep Research 和状态型 Tool-Use，这两类任务的 Reward 和环境设计有什么共性与差异？混合训练有没有出现负迁移，怎么平衡配比？**
3. **SFT 和 GRPO 各自带来了什么维度的提升？如果只做 Pure RL（不冷启动）在你的 3B/7B 模型上发生了什么？**
4. **你在 GRPO 训练中遇到过 Reward Hacking、熵坍塌或全零梯度组吗？具体看哪几条监控曲线发现的，怎么解决的？**
5. **在多轮工具环境里，怎么衡量模型不是在“蒙答案”或“瞎调工具”？为什么引入 Side-Effect Guard 和错误自恢复率指标？**
6. **如果让你把这套离线沙箱训练出来的 Agent 迁移到真实线上公网搜索或真实企业 API，你会怎么处理延迟、长尾噪声和安全性？**
