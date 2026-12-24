# Agent 后训练知识笔记总索引

> 本系列笔记系统整理了 **Unified Multi-Turn Tool-Use & Deep Research Agent 后训练项目（Qwen2.5-3B → 7B）** 实践前所需的全部底层原理、数学直觉、PyTorch 源码推导与工程防坑要点，融合主线 5 站精讲与 11 轮深度专题追问，按严格的因果逻辑重组为 **5 篇黄金主线**。

---

## 一、5 篇黄金因果主线地图

```mermaid
flowchart LR
    N1["01 宏观定位与协议底座<br/>是什么 · 为什么 · 怎么交互"] --> N2["02 推理引擎与Mask机理<br/>Token怎么流 · 梯度怎么隔离"]
    N2 --> N3["03 权重微调与SFT冷启动<br/>怎么改权重 · 数据怎么提纯"]
    N3 --> N4["04 GRPO、奖励与PyTorch源码<br/>奖惩怎么算 · 策略怎么进化"]
    N4 --> N5["05 评测体系与verl系统架构<br/>怎么防过拟合 · 怎么低成本跑起来"]
```

| 序号 | 笔记文档 | 一句话核心问题 | 对应项目阶段与代码锚点 |
| :---: | :--- | :--- | :--- |
| **01** | [01-宏观定位与多轮交互协议.md](./01-宏观定位与多轮交互协议.md) | 后训练到底改了什么？多轮 Agent 怎么建模成 POMDP 与统一标签协议？如何消灭 Train-Test Skew？ | Phase 0：[parser.py](../../src/agent_posttrain/protocol/parser.py)、[schema.py](../../src/agent_posttrain/protocol/schema.py) |
| **02** | [02-Token流、推理引擎与LossMask机理.md](./02-Token流、推理引擎与LossMask机理.md) | 一条多轮轨迹在 GPU 里如何执行 Rollout（Prefill/Decode）？单向因果注意力如何同时解释 KV Cache、Encoder 差异与长序列拼接？`loss_mask` 如何防止编造工具返回？ | Phase 0：[masking.py](../../src/agent_posttrain/harness/masking.py)、[runner.py](../../src/agent_posttrain/harness/runner.py) |
| **03** | [03-权重微调策略与SFT冷启动飞轮.md](./03-权重微调策略与SFT冷启动飞轮.md) | 如何安全衔接预训练权重？LoRA vs 全参怎么选？为何必须先轻度 SFT + RFT 拒绝采样并刻意注入 15%–20% 报错自恢复数据？ | Phase 2：[tasks.py](../../src/agent_posttrain/envs/tool_sandbox/tasks.py)、[smoke_demo.py](../../scripts/smoke_demo.py) |
| **04** | [04-多轮RL核心-GRPO与RLVR奖励及PyTorch源码.md](./04-多轮RL核心-GRPO与RLVR奖励及PyTorch源码.md) | RLVR 分层奖励怎么防 5 种 Reward Hacking？GRPO 如何把终态分精准反传给每一步？20 行 PyTorch 源码与 DAPO/Dr.GRPO 如何落地？ | Phase 3：[verifiable.py](../../src/agent_posttrain/rewards/verifiable.py)、[env.py](../../src/agent_posttrain/envs/tool_sandbox/env.py) |
| **05** | [05-评测体系、离线检索与verl工程架构.md](./05-评测体系、离线检索与verl工程架构.md) | 如何靠 ID/OOD/BFCL v3 与 5 维诊断自证真泛化？为何 RL 必须用 5w–15w 本地离线检索而非公网 API？`verl` HybridFlow 与几百元预算如何打满效率？ | Phase 1/3/4：[retriever.py](../../src/agent_posttrain/envs/research/retriever.py)、[server.py](../../src/agent_posttrain/envs/research/server.py) |

---

## 二、高频核心术语一页速查

| 术语 | 一句话直觉 | 详述所在笔记 |
| :--- | :--- | :--- |
| **Post-Training（后训练）** | 不改网络结构，用高质量交互或环境赏罚微调权重 $\theta$，把“博学书呆子”变成实战专家 | [01](./01-宏观定位与多轮交互协议.md) |
| **POMDP（部分可观测 MDP）** | 模型初始不知全貌，需多轮发动作 $a_t$ 并接收外部观测 $o_t$ 逐步探明状态 | [01](./01-宏观定位与多轮交互协议.md) |
| **Train-Test Skew** | 训练与推理/评测时的模板、角色头、JSON 空格或停词出现细微漂移，导致 3B/7B 断崖掉分 | [01](./01-宏观定位与多轮交互协议.md) |
| **Rollout（轨迹采样）** | 让 Agent 在沙箱里真刀真枪跑完一整局任务，记录全过程产出一条 `Trajectory` | [02](./02-Token流、推理引擎与LossMask机理.md) |
| **Prefill / Decode** | `Prefill` 是 GPU 并行一口气读完输入建好 KV Cache；`Decode` 是复用 KV Cache 逐字自回归吐出 | [02](./02-Token流、推理引擎与LossMask机理.md) |
| **Prefix Caching** | 多轮对话或 GRPO 同题采 8 组时，复用公共前缀已算好的 KV Cache，免重算 Prefill | [02](./02-Token流、推理引擎与LossMask机理.md) |
| **`loss_mask` vs `attention_mask`** | `attention_mask` 管“能不能看见”；`loss_mask` 管“要不要算梯度”（`<tool_response>` 必须 `1` 看、`0` 学） | [02](./02-Token流、推理引擎与LossMask机理.md) |
| **LoRA（低秩适配）** | 冻住原权重 $W_0$，仅训练旁路低秩矩阵 $BA$（约 0.5%–3% 参数），省 10–30 倍优化器显存，推理合并零开销 | [03](./03-权重微调策略与SFT冷启动飞轮.md) |
| **RFT（拒绝采样微调）** | 同题高温度多采几次，用 Verifier 扔掉坏轨迹、只留满分干净轨迹做 SFT（把 Pass@k 固化成 Pass@1） | [03](./03-权重微调策略与SFT冷启动飞轮.md) |
| **Policy Entropy（策略熵）** | 模型思路的发散度与多样性；SFT 过拟合或 RL 对称 Clip 过严会导致熵坍塌、探索死亡 | [03](./03-权重微调策略与SFT冷启动飞轮.md) / [04](./04-多轮RL核心-GRPO与RLVR奖励及PyTorch源码.md) |
| **RLVR（可验证奖励 RL）** | 用程序可客观校验的结果（EM/F1、SQLite 终态、单测）替代易被钻空子的 Reward Model | [04](./04-多轮RL核心-GRPO与RLVR奖励及PyTorch源码.md) |
| **GRPO（组相对策略优化）** | 同题采 $G$ 条轨迹，用组内均值当基线算相对优势 $A_i$，砍掉 Critic 省近一半显存 | [04](./04-多轮RL核心-GRPO与RLVR奖励及PyTorch源码.md) |
| **Credit Assignment（信用分配）** | 只有终态 1 个总分时，如何判断中间哪一步立了功、哪一步拖后腿（统计期望广播 / 步级罚 / Tree / Critic） | [04](./04-多轮RL核心-GRPO与RLVR奖励及PyTorch源码.md) |
| **DAPO / Dr.GRPO 三板斧** | Dynamic Sampling（去零方差组）+ Clip-Higher（非对称裁剪保探索）+ Token-Level Loss（消长度偏置） | [04](./04-多轮RL核心-GRPO与RLVR奖励及PyTorch源码.md) |
| **Side-Effect Guard** | 沙箱全库快照 diff 守卫，拦截模型靠“暴力穷举乱改表”钻 Verifier 空子 | [04](./04-多轮RL核心-GRPO与RLVR奖励及PyTorch源码.md) |
| **RRF（倒数排名融合）** | 不校准分数量纲，只按 BM25 与 Dense 各自排名倒数相加融合检索结果 | [05](./05-评测体系、离线检索与verl工程架构.md) |
| **`verl` HybridFlow** | 同一批 GPU 在 vLLM 异步多轮 Rollout 与 FSDP 训练之间分时复用，极大提升 RL 吞吐 | [05](./05-评测体系、离线检索与verl工程架构.md) |

---

## 三、关联执行路线图

- 全阶段实战排期、实验主表模板与踩坑排查速查表见：[执行与全流程指南](../execution-roadmap.md)。
