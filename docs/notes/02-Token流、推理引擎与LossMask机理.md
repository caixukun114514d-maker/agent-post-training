# 02｜Token 流、推理引擎与 LossMask 机理

> **一句话直觉**：一条多轮 Agent 轨迹在 GPU 里经历 **Rollout（Prefill 读题 + Decode 写字）** 与 **单次长序列训练（前向 + 反向）**；而 **Decoder-only 单向因果注意力** 这一条底层原理，同时决定了为什么 Prefill 不是 Encoder、为什么 KV Cache 能跨轮复用、以及为什么多轮拼接 1 次 Forward 数学上严格等价于拆成 $T$ 次；最后再靠 **`loss_mask`** 把外部环境返回严丝合缝地隔离在梯度之外。

---

## 一、Rollout（轨迹采样）：让 Agent 在环境里真刀真枪跑完一局

### 1. 什么是 Rollout？

**Rollout（轨迹采样 / 演练展开）**指：**让 Agent 模型在真实/沙箱环境里从头到尾完整跑完一局任务，记录期间每一轮的思考、工具调用、环境返回与最终得分，产出一整条轨迹（Trajectory）的过程。**

打个比方：如果训练 Agent 是培养棋手，**Rollout 就是让他真的去下一整盘棋并存下整张棋谱**。在我们项目里，[runner.py#L53-L195](../../src/agent_posttrain/harness/runner.py#L53-L195) 中的 `run_episode()` 执行一遍就是 **1 次 Rollout**：

```text
env.reset(task)（重置 SQLite 沙箱 / 绑定题目）
  → 第 1 轮：模型生成 <think> + <tool_call> → 沙箱执行 → 喂回 <tool_response>
  → 第 2 轮：模型看反馈再生成 <think> + <tool_call> → 沙箱执行 → 喂回 <tool_response>
  → ...（循环直到输出 <answer> 或达到 max_turns）
  → Verifier 判分 + 计算 Reward
  → 产出 1 条完整 Trajectory
```

### 2. Rollout 在项目 3 个阶段里的不同角色

| 阶段 | 谁来做 Rollout？ | 每题跑几次？ | 核心目的 |
| :--- | :--- | :--- | :--- |
| **Phase 1（评测）** | Base / 训好的模型 | 通常 1 次（低温度） | 考试打分，摸清当前真实水平与 Badcase |
| **Phase 2（数据飞轮 / RFT）** | 强 Teacher 模型（或已冷启动的学生） | 2–4 次（较高温度） | 多探几条路，只把通过 Verifier 的优质轨迹留作 SFT 教材 |
| **Phase 3（在线 RL / GRPO）** | **当前正在训练的模型自己** | 一组 $G = 8$ 次（温度约 `1.0`） | 边玩边学：同题试 8 遍，对比谁高谁低，实时更新权重 |

> **为什么多轮 RL 总强调「Rollout 吞吐」？**  
> 1 个训练 Step（Batch 32 题 × 组大小 8）就要跑 **256 次多轮 Rollout**（上千次工具/检索调用）。在 Phase 3 里，**绝大部分时间和显卡账单花在 Rollout 采样，而不是反向传播算梯度**。一旦环境慢（如公网搜索每次等 2 秒），80G 显卡全在干等网络 I/O。

---

## 二、推理引擎底层：`Prefill` vs `Decode` 与 Prefix Caching

大模型每轮生成回复，底层都分成前后两阶段：**`Prefill`（预填充 / 读题）** 和 **`Decode`（解码 / 写字）**。

| 阶段 | 干什么 | 执行方式 | 硬件瓶颈 | 决定什么延迟指标 |
| :--- | :--- | :--- | :--- | :--- |
| **`Prefill`（预填充）** | 把整段输入上下文（System Prompt + 工具 Schema + 历史对话 + 最新工具返回）**一次性算完**，填满每一层的 **KV Cache**，并吐出第 1 个新 token | **高度并行**（所有输入 token 一起做大矩阵乘） | 计算密集型（Compute-bound，容易吃满算力） | **TTFT**（首字延迟） |
| **`Decode`（解码）** | 复用已建好的 KV Cache，**一个字一个字往外吐**，直到输出 `<\|im_end\|>` | **严格串行**（自回归，吐出第 $t$ 个才能算第 $t+1$ 个） | 显存带宽密集型（Memory-bound） | **TPOT**（单字生成速度） |

> **顺带区分易混词 `profile`**：工程里 **`profile`（Profiling）** 指“性能剖析”，即用工具测出整个训练/Rollout 链路到底卡在 GPU 推理、检索服务还是数据加载上；而 **`prefill`** 是上面说的推理预填充阶段。

### 多轮 Agent 的两个推理实战关键点

1. **Prefix Caching（前缀缓存 / KV Cache 复用）**  
   多轮 Agent 的上下文像滚雪球一样递增，且前缀高度重复：
   - 第 1 轮：`System(工具 Schema) + User`（约 1500 tokens）
   - 第 2 轮：`System + User + 第1轮输出 + 第1轮 <tool_response>`（约 2300 tokens）
   - 第 3 轮：`System + User + 第1轮 + 第2轮`（约 3200 tokens）  
   当推理引擎（如 `verl` 底层挂的 **vLLM / SGLang**）开启 Prefix Caching 后，第 2 轮不必把前面 1500 tokens 重新 `Prefill`，只需对最新拼进来的 `<tool_response>` 做极短增量 `Prefill`；而且 GRPO 同题采 $G=8$ 条轨迹时，公共前缀也能共享，吞吐直接翻倍！
2. **为什么必须截断超长 `<tool_response>`？**  
   [parser.py#L45](../../src/agent_posttrain/protocol/parser.py#L45) 设了 `max_chars=2500`，就是在防某次检索/SQL 返回塞进几万字，瞬间把每轮的 `Prefill` 计算时间和显存 KV Cache 打爆。

---

## 三、一条底层红线（单向因果注意力）同时打通 3 个核心机制

很多看似独立的名词——**「Prefill 为什么不是 Encoder」「KV Cache 为什么不会失效」「多轮训练为什么要拼成一条长序列」**——底层其实全由同一个数学机制驱动：**Decoder-only 模型的单向因果注意力（Causal Mask，第 $t$ 个 token 只能看 $1 \dots t$，严禁偷看 $t+1$ 之后的未来词）**。

### 1. 辨析：`Prefill` 和「编码」到底是什么关系？

把完整推理流水线摊开，两种“编码”的位置立刻一清二楚：

```text
用户输入文本
  │
  ▼  ① 分词编码（Tokenizer Encode，CPU 上查字典，微秒级）
Token IDs: [151644, 8948, ..., 271]
  │
  ▼  ② 预填充（Prefill，GPU 上把整段 ID 一次性并行算完，填满 KV Cache，产出第 1 个新 token）
首个生成 Token + 填好的 KV Cache
  │
  ▼  ③ 解码（Decode，GPU 上复用 KV Cache，每次只吐 1 个新 token，循环直到 <|im_end|>）
生成出的全部 Token IDs
  │
  ▼  ④ 反编码（Detokenize，CPU 查字典还原文本）
最终回复文本
```

- **相对 Tokenizer 编码（`tokenizer.encode`）**：**先编码，后 Prefill**。Tokenizer 只是 CPU 查词表把文字变数字 ID，不涉及神经网络；Prefill 才真正送进几十层 Transformer 算语义表示并预先填好 Key/Value 矩阵。
- **相对 Transformer Encoder（如 BERT / T5 编码器）**：**Prefill 很像 Encoder，但本质不是 Encoder**：

| 对比维度 | 经典 Encoder（如 BERT / T5） | 现代 LLM 的 Prefill（如 Qwen2.5 / GPT） |
| :--- | :--- | :--- |
| **共同点** | 全部输入 token 一次性并行矩阵乘，计算密集 | 同样一次性并行矩阵乘，计算密集 |
| **模型架构** | 独立 Encoder 模块（与 Decoder 权重不同） | **Decoder-only 架构**，Prefill 与 Decode 共用同一套权重 |
| **注意力方向** | **双向注意力**：第 3 个字既看前面，也看第 10 个字 | **单向因果注意力（Causal Mask）**：第 3 个字只能看第 1~3 个字，**严禁偷看后面** |
| **决定性后果** | 只负责静态理解全文 | **正因前面绝不偷看后面，新吐一个字时前面算好的 KV Cache 永远不变**，后续 Decode 和跨轮 Prefix Caching 才能直接复用（若是双向注意力，每多吐一字前面全得重算！） |

### 2. 训练端奇迹：为什么多轮轨迹拼成一条长序列，1 次 Forward 顶 $T$ 次且数学严格等价？

一个 6 轮任务，为什么训练时不拆成 6 条单轮样本，而是拼成一条交错长序列配合 `loss_mask = [0, 1, 0, 1, ...]`？有 **3 个核心作用**：

1. **算力省到极致（1 次 Forward 顶 $T$ 次，数学 100% 等价）**  
   - 若拆成 6 条样本分别喂进模型：超长的 System Prompt（工具 Schema）和前几轮几千字工具返回会被重复算 **6 次**前向和反向传播，计算量按轮数平方级膨胀。
   - 拼成一条长序列后，**只需 1 次 Forward + 1 次 Backward 同时算出全部 6 轮梯度**；而单向因果掩码保证第 1 轮动作 $a_1$ **绝对看不到**后面的 $o_1, a_2$，因此梯度和拆成 6 条样本在数学上**严格等价**！
2. **天然承载多轮 RL 的全局因果归因**  
   终态算出的全局优势 $A_i$ 直接通过 `loss_mask = 1` 反传到整条序列里的所有决策 token，把“前期铺垫 → 中期纠错 → 最终收尾”绑定为完整决策链。
3. **对齐线上长上下文分布**  
   让模型学会跨轮次“回头翻线索”（比如第 3 轮发券前，回头看第 1 轮查出的用户会员等级）。

---

## 四、Agent 后训练第一红线：`loss_mask`（Observation Token Loss Masking）

### 1. `loss_mask` 是什么？它和 `attention_mask` 有何本质区别？

**`loss_mask`（损失掩码）**是一个与整段 Token 序列完全等长、只含 `0` 和 `1` 的**“梯度开关数组”**：`1` 表示该位置的词要算损失并改权重，`0` 表示模型只“看”它做参考，但不为它算损失、不背诵它。

看一条 2 轮 Qwen2.5 ChatML 序列里两个 Mask 的对照，一眼彻底分清：

```text
Token 片段                                            attention_mask（能不能看）  loss_mask（要不要学/算梯度）
-----------------------------------------------------------------------------------------------------------
<|im_start|>system\n工具列表...<|im_end|>\n                    1（要看）                0（不背系统提示）
<|im_start|>user\n帮我取消订单...<|im_end|>\n                  1（要看）                0（不背用户提问）
<|im_start|>assistant\n                                        1（要看）                0（固定角色头不学）
<think>先查订单</think><tool_call>...</tool_call><|im_end|>\n  1（要看）                1 ✅（模型决策+主动交权）
<|im_start|>user\n<tool_response>{订单JSON}</tool_response>   1（必须看懂！）           0 ⛔（外部观测！绝不能学）
<|im_start|>assistant\n                                        1（要看）                0（固定角色头不学）
<think>已取消</think><answer>完成</answer><|im_end|>\n         1（要看）                1 ✅（模型推理+最终答复）
```

- **`attention_mask`**：管**“能不能看见”**（主要屏蔽 batch 对齐用的 `<pad>` 占位格）；
- **`loss_mask`**：管**“要不要扣分/改权重”**。工具返回对模型来说是 `attention_mask = 1`（必须看懂），但 `loss_mask = 0`（不归模型写，严禁算梯度）。

### 2. 数学公式、PyTorch 实现与项目代码锚点

设第 $t$ 个位置的掩码开关为 $m_t \in \{0, 1\}$：
- **SFT 损失**（PyTorch / HuggingFace / LLaMA-Factory 实际做法是把 $m_t = 0$ 的 `labels[t]` 置为 **`-100`**，由 `CrossEntropyLoss(ignore_index=-100)` 自动跳过）：
  $$\mathcal{L}_{\text{SFT}} = \frac{\sum_t m_t \cdot (-\log \pi_\theta(y_t \mid y_{<t}))}{\sum_t m_t}$$
- **RL（GRPO / `verl`）策略梯度**：
  $$\nabla_\theta J \propto \sum_t m_t \cdot A_i \cdot \nabla_\theta \log \pi_\theta(y_t \mid y_{<t})$$

对应项目真实代码：[masking.py#L63-L94](../../src/agent_posttrain/harness/masking.py#L63-L94) 的 `build_qwen_token_loss_mask`，以及单元测试 [test_parser_and_masking.py#L61-L97](../../tests/test_parser_and_masking.py#L61-L97)（强制断言零 `<tool_response>` 字符落入 `loss_mask == 1`）。

### 3. 面试必考 3 个隐蔽细节

1. **如果不 Mask `<tool_response>` 会发生什么灾难？**
   - **SFT**：模型浪费参数去背维基正文与数据库 JSON，且学会**“一人分饰两角演工具”**——写完 `</tool_call>` 不停，自己紧接着编造 `<tool_response>` 然后胡答！
   - **RL**：策略梯度把正负优势错误反传到不可控的外部观测词上，梯度充满噪声导致训练崩溃。
2. **为什么 `<|im_end|>\n` 必须在 `mask = 1` 里，而 `<|im_start|>assistant\n` 必须在 `mask = 0` 里？**
   - `<|im_start|>assistant\n` 是框架强塞的发言引导头，不是模型自己决定要说的，设 `0`（[masking.py#L84-L88](../../src/agent_posttrain/harness/masking.py#L84-L88)）；
   - `<|im_end|>\n`（EOS）**必须设 `1`**（[masking.py#L85-L92](../../src/agent_posttrain/harness/masking.py#L85-L92)），模型正靠监督 `</tool_call>` 紧跟 `<|im_end|>` 才学会“调用完立刻闭嘴，把执行权交还给环境”。
3. **监督 Token 占比只有 ~14% 正常吗？**  
   完全正常（如 `smoke_demo.py` 中为 `13.8%`），因为 System Prompt（9 个工具 Schema）+ 多轮 JSON 观测天然远长于模型自己写的 `<think>` 与 `<tool_call>`。

---

## 五、常见错误与自测复盘

### 常见排查场景（实战高频题）
- **现象**：训完的模型每次写完 `</tool_call>` 后**不停止，自己接着编造 `<tool_response>{"ok": true, ...}</tool_response>` 并直接胡答**。
- **第一时间查哪两个环节？**
  1. **查训练端 `loss_mask`**：是否漏把 `<tool_response>` 设成 `0`（学成了演工具），或误把 `<|im_end|>` 切掉没放进 `loss_mask = 1`（学不会停下来交权）。
  2. **查推理端配置**：推理框架（vLLM / API）是否把 `<|im_end|>`（及防御性停词 `<tool_response>`）设为 `stop_tokens`，以及推理模板是否与训练完全一致。

---

- **上一篇**：[01-宏观定位与多轮交互协议.md](./01-宏观定位与多轮交互协议.md)
- **下一篇**：[03-权重微调策略与SFT冷启动飞轮.md](./03-权重微调策略与SFT冷启动飞轮.md)
