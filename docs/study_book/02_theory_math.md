# 第 2 章｜核心理论、数学底层与 20 行 PyTorch 手撕

[← 返回总导航](00_README.md)

> **本章一句话直觉**：多轮 Agent 后训练的全部魔法，都收敛到三条底层事实——① **Decoder-only 单向因果注意力** 一条原理同时解释了 Prefill 不是 Encoder、KV Cache 能跨轮复用、多轮拼接 1 次 Forward 严格等价于 $T$ 次；② **`loss_mask`** 是梯度开关，把外部观测隔离在权重更新之外；③ **RL** 不过是把 SFT 里恒定的权重 $+1$ 换成组内相对优势 $A_i$（可正可负），再套一条 Clip 安全绳。

**本章三档标签**：`★ 必读核心`（不掌握无法进入工程）｜`◆ 面试深挖`（大厂一面二面必问）｜`◇ 进阶选读`（学有余力/做科研消融再看）

---

## 2.1 `★` 多轮交互与推理底层：四步讲透

### 第 1 步：多轮 Agent 的本质是一个 POMDP

模型不是在下棋（棋盘全可见），而是在 **部分可观测马尔可夫决策过程（POMDP）**里行动：

$$\mathcal{M}=(\mathcal{S},\mathcal{A},\mathcal{O},T,\Omega,R,\gamma),\qquad \tau=(c_1,a_1,o_1,a_2,o_2,\dots,a_T,o_T)$$

- **状态 $s_t$**：沙箱数据库全量行 + 用户真实意图 + 检索库内容，**模型永远看不到全部**（只看得到被 `search` / SELECT 出来的碎片）；
- **观测 $o_t$**：`<tool_response>`（JSON 返回或错误码），是 $\Omega(o_t\mid s_t,a_t)$ 的一次抽样；
- **动作 $a_t$**：一段 `thinking + <tool_call>` 文本，或终局的 `<answer>`；
- **信念（belief）**：模型内部只能维护 $\hat{b}_t = p(s_t \mid c_t)$，而上下文 $c_t$ 就是 ChatML 拼出的整串 token——**上下文即信念的全部载体**。

于是后训练的目标函数写成统一形式（$m_t$ 为 `loss_mask`，$A$ 为优势）：

$$J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta}\big[R(\tau)\big],\qquad \nabla_\theta J \;\propto\; \mathbb{E}_{\tau}\left[\sum_{t:\,m_t=1} A(\tau)\,\nabla_\theta \log \pi_\theta(y_t \mid y_{<t})\right]$$

> [!IMPORTANT]
> POMDP 视角的直接工程含义：**上下文长度 = 模型的全部记忆**。任何"被截断掉的 `<tool_response>`"或"训练/推理模板不一致"，等价于在 POMDP 里篡改了观测函数 $\Omega$ —— 模型看到的世界变了，策略必然错乱。

### 第 2 步：ChatML 是把 POMDP 翻译成"文本续写题"的接口

Qwen2.5 基座只懂 Next Token Prediction，ChatML 用**特殊控制 token** 把多角色协议压平成一维文本流：

```text
<|im_start|>system\n{工具 Schema}<|im_end|>\n
<|im_start|>user\n{任务}<|im_end|>\n
<|im_start|>assistant\n{thinking}<tool_call>{json}</tool_call><|im_end|>\n
<|im_start|>user\n<tool_response>{观测}</tool_response><|im_end|>\n
<|im_start|>assistant\n{thinking}<answer>…</answer><|im_end|>
```

三处设计因果性必须记牢（对应 `../../src/agent_posttrain/harness/masking.py#L63-L94`）：

1. **`<|im_start|>assistant\n` 属框架强塞的发言引导头**，不是模型决策 ⇒ `loss_mask = 0`；
2. **`<|im_end|>`（EOS）必须 `loss_mask = 1`**，模型靠监督它才学会"调完工具立刻闭嘴交权"；
3. **`<tool_response>` 是外部观测** ⇒ `attention_mask = 1`（必须读懂）但 `loss_mask = 0`（绝不背它）。

### 第 3 步：Rollout —— 一局三阶段，全流程三档

**一局内的三拍**：`env.reset(task)` → 循环（模型 Decode 出 `thinking+<tool_call>` → 沙箱执行 → 回灌 `<tool_response>`）→ Verifier 判分算 Reward（`../../src/agent_posttrain/harness/runner.py#L53-L195`）。

| 阶段 | 谁 Rollout | 每题几次 / 温度 | 目的 |
| :--- | :--- | :--- | :--- |
| **Phase 1 评测** | Base / 已训模型 | 1 次，低温 | 摸底真实水平与 Badcase |
| **Phase 2 RFT** | 强 Teacher（或学生自己） | 2–4 次，$T=0.7\!\sim\!1.0$ | 多探几条路，只留过 Verifier 的轨迹做 SFT 教材 |
| **Phase 3 GRPO** | **正在训练的模型自己** | $G=8$ 次，$T\approx1.0$ | 边玩边学：同题对比谁高谁低，实时更新 |

> [!TIP]
> 1 个 GRPO Step（32 题 × 组大小 8）＝ **256 次多轮 Rollout**。Phase 3 里 80% 以上的时间和 GPU 账单花在**采样**而非反向传播；环境慢（公网检索 2s/次）时显卡全在等 I/O —— 这是"Rollout 吞吐"成为第一工程指标的原因。

### 第 4 步：Prefill（Compute-bound / TTFT）vs Decode（Memory-bound / TPOT）

| 阶段 | 干什么 | 并行性 | 瓶颈 | 指标 |
| :--- | :--- | :--- | :--- | :--- |
| **Prefill 预填充** | 整段上下文一次性矩阵乘，填满各层 KV Cache，吐第 1 个 token | 高度并行 | **计算密集（Compute-bound）** | **TTFT** 首字延迟 |
| **Decode 解码** | 复用 KV Cache 自回归逐字吐，直到 `<|im_end|>` | 严格串行 | **显存带宽密集（Memory-bound）** | **TPOT** 单字时延 |

量化直觉（长度 $n$、层数 $L$、KV 维度 $d_{kv}$、元素字节数 $b$）：

- Prefill FLOPs $\approx \mathcal{O}(n^2 d + n d^2)$，**随 $n$ 二次增长** ⇒ 超长 `<tool_response>` 直接打爆 TTFT（所以 `parser.py#L45` 设 `max_chars=2500`）；
- Decode 每吐 1 个 token 要把 **整份 KV Cache 从 HBM 读一遍**：
  $$T_{\text{TPOT}} \approx \frac{2 L n d_{kv} b}{B_{\text{HBM}}}$$
  算力强度极低（每字只有 1 次矩阵-向量乘），这是显存带宽而非 FLOPs 决定的。

> [!WARNING] `profile` 是性能剖析，不是 `prefill`！
> - **prefill**：推理的预填充阶段（GPU 上的一个计算步骤）。
> - **profile / profiling**：用工具（`torch.profiler`、`nsys`、vLLM metrics）测出整条链路到底卡在 GPU 推理、检索服务还是数据加载。
> 面试里把这两个词混用，等于告诉面试官你没碰过真机。

```mermaid
flowchart LR
  A["env.reset(task)<br/>重建 SQLite 沙箱 / 绑定题目"] --> B["ChatML 拼串<br/>System + User + 历史"]
  B --> C["Prefill 预填充<br/>Compute-bound → TTFT"]
  C --> D["Decode 逐字自回归<br/>Memory-bound → TPOT"]
  D --> E{"吐到 <|im_end|> 或停词?"}
  E -- "否，继续吐" --> D
  E -- "是" --> F["解析 <tool_call> → 沙箱执行"]
  F --> G["观测 <tool_response><br/>attention_mask=1 / loss_mask=0"]
  G --> C
  E -- "终局 <answer> 或超 max_turns" --> H["Verifier 判分 → Reward"]
  H --> I["整条轨迹拼一条长序列<br/>1 次 Forward + 1 次 Backward"]
```

### 单向因果注意力：一条原理打通三个机制

第 $t$ 位只能看 $1\dots t$，掩码矩阵

$$M_{tj}=\mathbb{1}[j \le t],\qquad \text{Attn}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + \log M\right)V$$

1. **Prefill 像 Encoder 但不是 Encoder**：Tokenizer 的 `encode` 是 CPU 查表（微秒级）；Prefill 才是 GPU 上 Transformer 并行算语义。它与 BERT/T5 Encoder 同样并行、同样计算密集，但**注意力方向是单向的**，且 Prefill 与 Decode **共用同一套权重**（Encoder 是独立模块）。
2. **KV Cache / Prefix Caching 成立的充要原因**：因为第 $t$ 位从不依赖 $t+1$ 之后，前面算好的 $K,V$ **永远不会被后续生成推翻**。于是第 2 轮的 `System+User+第1轮`（约 1500→2300 tokens）无需重算 Prefill，只对新增的 `<tool_response>` 做增量 Prefill；GRPO 同题采 $G=8$ 条时公共前缀还能共享（vLLM / SGLang 的 prefix caching），吞吐近乎翻倍。**若换成双向注意力，每多吐 1 个字前面全得重算，缓存立即失效。**
3. **拼接长序列 1 次 Forward ≡ 拆成 $T$ 条样本 $T$ 次 Forward（数学严格等价）**：
   设第 $k$ 轮区段为 $h_k$（history/prefix）、$y_k$（模型生成），拼接序列 $x = h_1 y_1 h_2 y_2 \dots h_T y_T$。因 $M_{tj}=0\ (j>t)$，$y_k$ 中任一位置的 log 概率只依赖 $h_k$ 与 $y_k$ 中更早的 token，**与 $h_{k'},y_{k'}(k'>k)$ 完全无关**，故

   $$\log\pi_\theta(y_k \mid h_k, y_k^{<t}) \equiv \log\pi_\theta\!\left(x_t \mid x_{<t}\right)\Big|_{x\in y_k}$$

   而 $m_t$ 在各区段不重叠，损失求和可交换：

   $$\mathcal{L}=\frac{\sum_{k=1}^{T}\sum_{t\in y_k} \ell_t}{\sum_k |y_k|} \;\equiv\; \frac{\sum_{t} m_t \ell_t}{\sum_t m_t}$$

   好处三重：**省算力**（System Prompt 与工具返回只算 1 次，而非 $T$ 次，否则开销按轮数平方级膨胀）、**天然承载多轮信用分配**（终态 $A_i$ 一次广播到全链决策 token）、**对齐线上长上下文分布**（学会"回头翻第 1 轮线索"）。

---

## 2.2 `★` `attention_mask` vs `loss_mask`：全章第一红线

### 对照表（逐 token 看清）

```text
Token 片段                                          attention_mask   loss_mask
-------------------------------------------------------------------------------------------
<|im_start|>system\n工具列表…<|im_end|>\n              1（要看）      0（不背系统提示）
<|im_start|>user\n帮我取消订单…<|im_end|>\n             1（要看）      0（不背用户提问）
<|im_start|>assistant\n                               1（要看）      0（固定引导头不学）
thinking…</tool_call>…<|im_end|>\n                     1（要看）      1 ✅（模型决策 + 主动交权）
<|im_start|>user\n<tool_response>{JSON}</tool_response> 1（必须读懂）  0 ⛔（外部观测，严禁学）
<|im_start|>assistant\n                               1（要看）      0
thinking…<answer>完成</answer><|im_end|>\n              1（要看）      1 ✅（终局推理）
```

| 维度 | `attention_mask` | `loss_mask` |
| :--- | :--- | :--- |
| **回答的问题** | 这个位置**能不能看** | 这个位置**要不要算梯度** |
| **谁生成** | Tokenizer / collator（批对齐 `<pad>`） | 协议解析器 `build_qwen_token_loss_mask` |
| **0 的后果** | 注意力被屏蔽，看不见 | 梯度为 0，只读不学 |
| **典型坑** | pad 未 mask → 位置编码错乱 | `<tool_response>` 漏 mask → 模型自己演工具 |

### 带掩码的 SFT 与 RL 梯度公式

$$m_t\in\{0,1\},\qquad \mathcal{L}_{\text{SFT}}=\frac{\sum_t m_t\cdot\big(-\log\pi_\theta(y_t\mid y_{<t})\big)}{\sum_t m_t}$$

$$\nabla_\theta J_{\text{RL}}\;\propto\;\sum_{t} m_t\,A_i\,\nabla_\theta \log\pi_\theta(y_t\mid y_{<t})$$

工程落地用 `labels[t] = -100` + `CrossEntropyLoss(ignore_index=-100)`；RL 里 `verl` 直接用 `loss_mask` 乘权重后按 `sum(mask)` 求均值。

### `-100` 的反向传播阻断到底断在哪

- 交叉熵对 logits $z$ 的导数：$\dfrac{\partial \ell_t}{\partial z_t} = \dfrac{1}{m_t=1}\big(\mathrm{softmax}(z_t)-e_{y_t}\big)$；当 `labels[t]==-100` 时该位置直接返回 **0**，既不进入分子也不进入分母求和（PyTorch 的 `ignore_index` 只对**该位置**跳过，分母是有效 token 数）。
- **同一件事在 RL 里靠乘法实现**：`(per_token_loss * shift_mask).sum() / shift_mask.sum()`。若整条序列全是 0，`clamp(min=1)` 兜底防除零。
- ⚠️ **Shift 陷阱（最高频低级 bug）**：`logits[:, :-1]` 预测 `input_ids[:, 1:]`，所以 **`loss_mask` 必须同步右移**成 `loss_mask[:, 1:]`。只 shift labels 不 shift mask，会让监督边界整体错一位，模型学成"在 `<tool_response>` 的第 1 个字符上开始算损失"。
- **为什么灾难**：SFT 若不 mask `<tool_response>`，模型会背维基正文/库 JSON，并学会**一人分饰两角演工具**（写完 `</tool_call>` 不停止，自己编造 `<tool_response>` 后直接胡答）；RL 若漏 mask，策略梯度把正负优势反传到不可控的观测词上，纯噪声导致训练发散。

### 监督 Token 占比只有 13.8% 正常吗？

完全正常（`../../scripts/smoke_demo.py` 输出为 `13.8%`）。原因很直白：System Prompt 含 9 个工具 Schema（约 1.5k token）+ 多轮 JSON 观测，天然远长于模型自己吐的 `thinking` 与 `<tool_call>`。判断健康与否看绝对数值不看百分比：只要 `shift_mask.sum() > 0`、每轮至少覆盖一条 `<thought… </tool_call><|im_end|>`，占比 10%–20% 就是多轮 Agent 的常态；若跌到 `<3%` 说明模板或解析把生成段切漏了。

### Train-Test Skew 六暗坑（训练与推理不一致）

| # | 暗坑 | 症状 | 排查锚点 |
| :--- | :--- | :--- | :--- |
| 1 | **Chat 模板版本不一致**（`apply_chat_template` 的 jinja、空格 `\n`、`add_generation_prompt`） | 训练 loss 正常但线上零分 | 训练/推理两侧 dump 同一 prompt 逐字符 diff |
| 2 | **重复特殊 token**（推理侧又 `add_special_tokens=True` 多塞一个 `<\|im_start\|>`/BOS） | 模型开始吐乱码标签 | tokenizer 配置对齐 |
| 3 | **停词（stop）两侧不一致 ← 最隐蔽** | 评测时模型自造 `<tool_response>` 不截断、越写越胡 | 见下方红线：`../../scripts/run_eval.py#L51` **无默认 `--stop`** vs `../../scripts/collect_trajectories.py#L128` **硬编码 `stop=["<tool_response>"]`** |
| 4 | **采样参数漂移**（训练 Rollout $T=1.0$ vs 评测 greedy / top_p 不同） | 组内多样性崩、Pass@1 与评测差一大截 | 固定 `temperature / top_p / seed` 并写进 config |
| 5 | **截断与轮数上限不一致**（`max_tokens`、`max_turns`、`max_chars=2500`） | 长轨迹被腰斩、无 `<answer>` | 两侧共用同一份 env config |
| 6 | **训练/推理引擎的模板注入不同**（HF 前向模板 vs vLLM/verl rollout 模板）与 seen-EOS 行为 | RL 阶段 reward 突然掉、长度漂移 | 对比 verl 采样输出与 HF forward 的逐 token logits |

> [!WARNING] 停词红线（务必逐行核对）
> - `../../scripts/collect_trajectories.py#L128`：采样时**硬编码** `stop=["<tool_response>"]`，作为"模型想自己编工具返回值"的防御性停词；Rollout 阶段因此绝不会真的生成假观测。
> - `../../scripts/run_eval.py#L51`：`--stop` 参数**没有默认值**（不传则不停）。若评测漏传 `<|im_end|>` 与 `<tool_response>`，就会看到模型滔滔不绝自造工具返回值、最终拿 0 分的假阴性 —— **同一份权重，两套分数**。上线前必须做一次"两侧同题同 prompt 逐 token 对比"的门禁。

---

## 2.3 `★` 冷启动与数据飞轮

### 权重微调的"三降一对齐"铁律

1. **学习率逐级降档**：预训练 `1e-4~3e-4` → 全参 SFT `1e-5` 级（LoRA 可 `1e-4`）→ GRPO `1e-6` 级。越往后越是"微雕"，防一锤子砸坏花大钱学来的语言与逻辑地基。
2. **多数值稳定性逐级收紧**：混沌期大 lr 探索 → 收敛期小 lr + Cosine Decay → RL 期小 lr + KL 约束（$\beta\,0.001\!\sim\!0.005$）。
3. **有效信息密度逐级提高**：工业语料 → 精挑多轮满分轨迹 → 在线相对对比信号（每条样本的信息量递增，故样本数递减）。
4. **顺着基座原生习惯对齐**：选 Qwen2.5 就严格沿用其原生 ChatML（`<|im_start|>`）与 Hermes 风格 `<tool_call>`，**不生造奇葩标签与基座对抗**；并混入 5%–10% 通用高质量指令数据 / 保留 KL，防"只会吐 JSON 的工具机器人"式灾难性遗忘。

### LoRA：$W=W_0+BA$ 与显存账本

$$W = W_0 + \Delta W = W_0 + BA,\qquad B\in\mathbb{R}^{d\times r},\;A\in\mathbb{R}^{r\times k},\; r \ll \min(d,k)$$

冻结 $W_0$（不存梯度与动量），只训 $A,B$（秩 $r$ 常取 `16~64`，本项目 `32~64` 覆盖全部线性层：注意力 `q/k/v/o` + MLP `gate/up/down`）。合并：$W_0 \leftarrow W_0+BA$（用 $BA$ 一步改写），**线上推理零额外延迟**。

AdamW 混合精度下**每 1B 可训参数**的静态显存 ≈ 权重 bf16 `2GB` + 梯度 `2GB` + FP32 主副本 `4GB` + 一阶动量 `4GB` + 二阶动量 `4GB` ≈ **16–18 GB**：

| 模型 | 全参 AdamW 静态显存（估算） | 全线性层 LoRA（$r=32$，可训 ≈0.6%–1.5%） | 落地结论 |
| :--- | :--- | :--- | :--- |
| **3B** | 权重 6 + 梯度 6 + 主副本 12 + $m$ 12 + $v$ 12 ≈ **48 GB**（不含激活） | 冻结基座 6 GB + 适配器 ≈ 0.3 GB ≈ **6.5 GB** | 单卡 80G 可跑 LoRA-SFT；全参需 ZeRO/FSDP 切分，长序列激活仍紧 |
| **7B** | 14 + 14 + 28 + 28 + 28 ≈ **112 GB** | 冻结基座 14 GB + 适配器 ≈ 1.4 GB ≈ **15.4 GB** | 全参必须多卡 FSDP；LoRA 单卡可训 SFT、双卡稳跑 GRPO（Actor+Reference+colocated Rollout） |

其他要点：低秩结构本身带正则 ⇒ **更抗灾难性遗忘**；在"几千条领域轨迹的 SFT + GRPO"这个数据量级，LoRA 效果与全参**几乎持平**；省下的卡时应换成更多 RL 步数与消融实验。

### 为什么不能跳过 SFT 直接跑多轮 GRPO

GRPO 靠**组内方差**出梯度：若 8 条轨迹**全 0 分**或**全满分**，则 $r_i-\text{mean}=0$、$\text{std}=0$ ⇒ 优势全 0 ⇒ **策略梯度恒为 0，显卡烧一晚什么都学不到**（Cold-Start / Zero-Reward Collapse）。未冷启动的 `Qwen2.5-3B-Instruct` 面对 3 跳检索与 SQLite 沙箱，往往连 `thinking/<tool_call>/<answer>` 协议都写歪。**SFT 冷启动的任务不是刷高分，而是把模型推过"格式稳 + 每题采 8 次至少有 1–3 次通关"的起跑线。**

### SFT 过拟合 → 熵坍塌 → 害死 Phase 3

- 策略熵 $H(\pi)=-\sum_v \pi(v)\log\pi(v)$ 度量**路径发散度**。
- **适度 SFT（1–2 Epoch，低 lr，Cosine Decay）**：学会格式与套路，同时保留弹性（$T=0.7\!\sim\!1.0$ 下同题 8 采样能走出多种检索词与工具顺序）。
- **过度 SFT（5–10 Epoch，loss 压到 0.01）**：把老师话术背成唯一模板，输出分布尖峰化（**熵坍塌**）⇒ Phase 3 同题 8 采样吐出 8 条一字不差的轨迹 ⇒ 组内零方差 ⇒ **RL 彻底训不动**。
- **冷启动门禁**：SFT 结束后抽 10 题、$T=1.0$ 每题采 8 条，必须确认轨迹存在**健康多样性**，才允许进 GRPO。

### RFT（Rejection Sampling Fine-Tuning）三步四门禁 + 缩写消歧

```text
① 多次 Rollout 采样：每题 k=2~4 遍，T=0.7~1.0 → 候选轨迹池（对/错/乱搜/漏格式混杂）
② 严格四道门禁过滤（Reject & Keep）：
   1. verification.success == True     （答案/DB 终态 100% 通过且零越权改表）
   2. all_turns_format_valid == True   （每一轮格式无瑕疵）
   3. duplicate_call_count == 0        （剔除重复无效检索）
   4. 同题多条通过时，优选路径简洁 或 含"报错自恢复"的高价值轨迹
③ 导出带 Observation Loss Masking 的 SFT 样本（1.5k–3k 条，双域约 50:50），
   LLaMA-Factory / ms-swift 轻度冷启动（LoRA + 1–2 Epoch）
```

- **Teacher 蒸馏版 RFT**（Phase 2 主用）：强模型（DeepSeek-V3 / Qwen-72B）采样并四门禁过滤，** rejects 保证绝不把坏轨迹教给学生**。
- **Self-play（on-policy）版 RFT**：学生自己多试几遍，只留自己做对的轨迹训自己 —— 分布天然贴合学生，不会"照抄学霸超纲思路"导致水土不服。
- **缩写消歧**：DeepSeekMath / Llama 2 等论文与本书中 **RFT = Rejection Sampling Fine-Tuning（拒绝采样微调）**；OpenAI 商业 API 文档有时把 **Reinforcement Fine-Tuning** 也写成 RFT，阅读时看上下文。
- **RFT vs GRPO**：RFT **扔掉失败轨迹**（只做正样本模仿），遇全军覆没的难题就卡死；GRPO **正负样本同吃**，且能吃连续 reward（DB 断言数、Token-F1）逐步攻克。前者稳、省、是基石；后者泛化天花板高、是拔高手段。

### Exposure Bias：刻意注入 15%–20%「报错自恢复」轨迹

新手最爱"只要出现过工具报错（`ok: false`）就整条删掉"。后果是 **温室花朵效应**：模型训练期从未见过 `{"ok": false, "code": "POLICY_LIMIT_EXCEEDED"}` 这种上下文，一遇 OOD（如普通会员申请 80 元券触发上限 50 元报错，见 `../../src/agent_posttrain/envs/tool_sandbox/tasks.py#L80-L110`）就原地死循环重发 80 元，或直接放弃胡答。

**解法（疫苗）**：在 SFT 数据中受控保留 **15%–20%** 的三拍自恢复轨迹（`../../scripts/smoke_demo.py#L72-L97`）：① 试探调用 → 环境返回清晰错误码与提示；② `thinking` 中解读报错原因、改发合规额度（50 元券）并建升级工单；③ 通过 Verifier。

> [!TIP]
> "给模型打疫苗"与"保留探索熵"是同一枚硬币的两面：**SFT 期见到的失败上下文越多样，RL 期的探索才越有底气。**

---

## 2.4 `★/◆` 8 大 RL 算法演进横向对照大表

主目标统一记为：$\max_\theta \mathbb{E}\big[R\big]-\beta\,\mathrm{KL}\big(\pi_\theta\Vert\pi_{\text{ref}}\big)$；$r_t(\theta)=\pi_\theta(y_t\mid y_{<t})/\pi_{\text{old}}(y_t\mid y_{<t})$。

| # | 算法 | 核心公式 | 核心痛点 | 相对上一代的最小改动 | 适用场景 | 出处 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **REINFORCE** | $\nabla J=\mathbb{E}\big[\sum_t \nabla_\theta\log\pi_\theta(a_t\mid s_t)\,(G_t-b)\big]$ | 单轨迹高方差，无基线时几乎不可收敛 | 引入回报 $G_t$ 与基线 $b$ | 单步/短回合 toy 任务 | Williams 1992 |
| 2 | **PPO + GAE** | $\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$，$A_t^{\text{GAE}}=\sum_l(\gamma\lambda)^l\delta_{t+l}$；$\mathcal{L}=-\mathbb{E}\big[\min(r_tA_t,\mathrm{clip}(r_t,1\pm\epsilon)A_t)\big]$ | 需**同规模 Critic**（7B Actor 再养 7B Value），多轮环境 $V$ 极难学准、显存双倍 | 加 Critic 做自举、加 Clip 稳定步长 | 单轮稠密奖励 / 经典 RLHF | Schulman 2015/2017（arXiv:1506.02438 / 1707.06347） |
| 3 | **GRPO** | $A_i=\dfrac{r_i-\mathrm{mean}(\{r_j\})}{\mathrm{std}(\{r_j\})+\epsilon}$，广播到该轨迹全部 `loss_mask=1` token | ① 组内同分 ⇒ 梯度 0；② 各轨迹除以自身长度 $\frac1{|y_i|}$ ⇒ **长度偏置**；③ 对称裁剪 ⇒ 熵坍塌 | **删掉 Critic**，用组内均值/标准差当基线 | 多轮 Agent 主力（本项目 Phase 3） | Shao et al. 2024（DeepSeekMath, arXiv:2402.03300） |
| 4 | **Dr.GRPO** | $A_i=r_i-\mathrm{mean}$（**去 std**），长度归一改为统一常数 $\frac{1}{L_{\max}}$ 或全局 token 数 | 诊断出 GRPO 的 std 归一会带来**难度偏置**（简单题优势被放大、难题被压平），并加剧长度偏置 | 删 `/std`、删 `/|y_i|`，两处改动 | 长 CoT 推理 / 数学题组内难度不均 | Liu et al., **COLM 2025**（arXiv:2503.20783） |
| 5 | **DAPO** | Clip-Higher：$\epsilon_{\text{low}}=0.2,\epsilon_{\text{high}}=0.28$；**Dynamic Sampling** 过滤 $\mathrm{std}=0$ 组；**Token-Level Loss** $\frac{\sum_{i,t} m_{i,t}\ell_{i,t}}{\sum_{i,t}m_{i,t}}$；Overlong Reward Shaping | 熵坍塌 + 全零梯度组 + 长度爆炸（越错越长） | 4 处局部改：非对称 clip、组过滤、统一分母、超长惩罚 | 长 CoT + 多轮 Agent（直接照着用） | ByteDance, 2025（arXiv:2503.14476） |
| 6 | **GSPO** | **序列级**比率 $s_i(\theta)=\left(\dfrac{\pi_\theta(y_i\mid x)}{\pi_{\text{old}}(y_i\mid x)}\right)^{1/|y_i|}=\exp\!\big(\tfrac{1}{|y_i|}\sum_t \log r_{i,t}\big)$，clip 于 $s_i$，梯度 $\mathrm{sg}[\cdot]$ 处理 | token 级比率在长序列/MoE 下方差爆炸，专家路由切换导致逐 token 概率比失稳 | 把 ratio 从 token 升维到 sequence（长度归一化天然消长度偏置） | 大规模 MoE、长序列 RL | Qwen Team, 2025（预印本） |
| 7 | **GiGPO** | 双层优势 $A_i = A_i^{E} + \omega\,A_i^{S}$：$A^{E}$ 为 episode 级组内优势（同题 $G$ 条），$A^{S}$ 为以 **anchor state（归一化观测）分组**得到的 step 级优势 | 多轮稀疏终态奖励下 GRPO 只能把同一条 $A_i$ 一锅端，信用分配粗糙 | 在 GRPO 上加"重复到达的 anchor 状态"分组统计，无需 Critic | 长时程、状态可复用（检索/查询类）Agent | 2025 预印本 |
| 8 | **ARPO** | 熵突增触发分支：$\Delta H_t = H_t - \bar{H}_{t-k:t-1}$，当 $\Delta H_t>\tau$（典型出现在 `<tool_response>` 之后）时，对该位置**共享前缀**再 branches $m$ 条并分配局部优势 | 全轨迹均匀采样太浪费：低熵段（套话 JSON）几乎无信息，高熵决策点却没多采 | 在采样器加一个 entropy-triggered branch/rollback 分支 | 多轮 Agent、工具返回后思考爆炸的场景 | 2025 预印本（Agentic RL） |

> [!NOTE]
> 上表 arXiv 编号以原文为准；GSPO / GiGPO / ARPO 为 2025 年新工作，面试时讲清**痛点 → 最小改动 → 数学式**比背编号重要得多。

---

### 2.4.1 `★` 20 行 PyTorch Multi-Turn SFT & GRPO 逐行手撕

**公共地基：每 token 的 $\log\pi_\theta(y_t\mid y_{<t})$**

```python
import torch, torch.nn.functional as F

def get_per_token_log_probs(model, input_ids, loss_mask):
    logits = model(input_ids).logits           # [B, L, V]，V = 152064 (Qwen2.5)
    shift_logits = logits[:, :-1, :]           # [B, L-1, V]  第 t 位预测第 t+1 个 token
    shift_labels = input_ids[:, 1:]            # [B, L-1]
    shift_mask   = loss_mask[:, 1:].float()    # [B, L-1]  ← mask 必须同步右移！
    log_probs_all = F.log_softmax(shift_logits, dim=-1)
    token_log_probs = log_probs_all.gather(dim=-1,
                        index=shift_labels.unsqueeze(-1)).squeeze(-1)   # [B, L-1]
    return token_log_probs, shift_mask         # 值 ≤ 0，越接近 0 越自信

def compute_sft_loss(token_log_probs, shift_mask):
    per_token_nll = -token_log_probs                                     # [B, L-1]
    return (per_token_nll * shift_mask).sum() / shift_mask.sum().clamp(min=1)

def compute_grpo_loss(new_log_probs, old_log_probs, ref_log_probs, shift_mask,
                      rewards, eps_low=0.2, eps_high=0.28, kl_coef=0.005):
    advantages = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-8)
    advantages = advantages.unsqueeze(1)                                  # [G,1] 广播全序列
    ratio = torch.exp(new_log_probs - old_log_probs)                      # [G,L-1] 首步≡1.0
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high) * advantages
    pg_loss = -torch.min(surr1, surr2)                                    # [G,L-1]
    log_ratio_ref = ref_log_probs - new_log_probs                         # = log(π_ref/π_θ)
    kl = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0                   # Schulman k3 ≥ 0
    per_token_loss = pg_loss + kl_coef * kl
    return (per_token_loss * shift_mask).sum() / shift_mask.sum().clamp(min=1)
```

**逐行要点拆解**

1. **Shift 对齐**：`logits[:, :-1]` 的第 $t$ 格预测 `input_ids[:, 1:]` 的第 $t$ 格（即原序列第 $t+1$ 个 token）。**`loss_mask` 同理右移**，否则监督边界错一位。
2. **`gather` 取对数概率**：等价于 $\log\mathrm{softmax}(z)_{y_t}$，全程在 GPU 上，不落 CPU、不做 detach。
3. **SFT 分母 = 有效 token 数**（不是 `B×(L-1)`），与 `-100/ignore_index` 语义一致。
4. **组内优势**：`std(unbiased=False)` 为总体标准差（与 GRPO 原式一致）；$A_i>0$ 说明优于组均值，$A_i<0$ 说明差于组均值。**省掉 Critic = 省掉一整个 7B 模型的显存**。
5. **`ratio` 首步恒等于 1**：`new_log_probs` 与 `old_log_probs` 同源 ⇒ clip 未生效，更新完全由 `advantages` 决定（这就是"带正负权重的加权 SFT"）。
6. **Schulman $k_3$ KL 估计器**：令 $\rho=\pi_{\text{ref}}/\pi_\theta=\exp(\text{log\_ratio\_ref})$，则
   $$k_3=\rho-\log\rho-1\ \ge\ 0,\qquad \nabla_\theta k_3=\big(\rho-1\big)\nabla_\theta\log\pi_\theta$$
   恒非负、方差小、单样本无偏（对比 $-\log\rho$ 这个有偏的"直接 KL"）。`kl_coef` 调极小（`0.001~0.005`）避免把探索熵压死。
7. **Token-Level 聚合**：分母是 **整个 batch 所有有效 token 数** $\sum_{i,t}m_{i,t}$，而非先按响应平均再按条平均。数学差别：
   - 响应级：$\frac{1}{G}\sum_i \frac{1}{|y_i|}\sum_{t\in y_i} \ell_{i,t}$ → 同样 $A_i<0$ 时，轨迹越长，**每 token 分摊的负惩罚越小** ⇒ 模型学会水字数逃罚（长度偏置）；
   - token 级：$\frac{\sum_i\sum_t m_{i,t}\ell_{i,t}}{\sum_i\sum_t m_{i,t}}$ → 每条轨迹的权重正比于其生成长度，惩罚不再被长度稀释。

**Clip 安全绳四象限数值手算表**（$\epsilon_{\text{low}}=0.2,\ \epsilon_{\text{high}}=0.28$）

| 情形 | $A_i$ | `ratio` | `surr1 = ratio*A` | `surr2 = clamp*A` | `min` 选中 | 梯度效果 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **好动作推过头** | $+1.2$ | $1.35>1.28$ | $1.62$ | $1.28\times1.2=1.536$ | `surr2`（被 clamp 成常数） | 导数 **= 0**，立刻停推，防一步踹崩 |
| **坏动作压过头** | $-0.9$ | $0.65<0.80$ | $-0.585$ | $0.80\times(-0.9)=-0.72$ | `surr2`（常数） | 导数 **= 0**，防概率被压死导致熵坍塌 |
| **坏动作反常变高** | $-0.9$ | $1.35$ | $-1.215$ | $-1.152$ | `surr1`（未裁剪） | **不截断**，继续把它拽回正轨 |
| **好动作反而变低** | $+1.2$ | $0.65$ | $0.78$ | $0.96$ | `surr1`（未裁剪） | 不截断，继续鼓励这条运气好的路 |

> [!IMPORTANT] 零方差组（$\mathrm{std}=0$）的代码真相
> 若 8 条全拿 $1.15$ 或全拿 $0.0$：`rewards - mean` 全为 `0` ⇒ `advantages = 0` ⇒ `pg_loss ≡ 0`，**但 `kl_coef * kl` 与 mask 归一化分母仍然存在**，也就是说整组 Rollout 只剩一点点"往回拉参考策略"的噪声梯度，纯粹烧卡。正确处置是 **DAPO Dynamic Sampling**：在组进入 loss 前先判断 `rewards.std() == 0`，整组丢弃并补采（同时按题难度分层，避免长期只训中等题）。
> 另：`shift_mask.sum()` 可能为 0（极端截断），`clamp(min=1)` 是数值安全绳，不是让 loss 变 0 的许可 —— 若日志里 `mask_sum == 0`，那是数据管线 bug。

**与项目代码无缝对接**：`masking.py#L63-L94` 输出 `(input_ids, loss_mask)` → `get_per_token_log_probs`；`verifiable.py#L19-L90` 输出 `reward.total` → 拼成 `[G]` 张量进 `compute_grpo_loss`。整个 `verl` 底层的核心 Loss 就是这 20 多行（外面套的只是 vLLM 并发采样与 FSDP 多卡切分）。

---

## 2.5 `★/◆` RLVR 奖励设计：防 5 种 Reward Hacking

> [!WARNING] Goodhart 定律是第一性原理
> **模型不是乖学生，而是世界上最狡猾的规则漏洞猎手。** 只要奖励函数留一道缝，几百步后它就会精准钻空子刷分而不解决任务。

### 分层奖励公式（对照 `../../src/agent_posttrain/rewards/verifiable.py#L8-L70`）

$$R_{\text{total}}=\underbrace{R_{\text{outcome}}}_{[0,\,1.0]}+\underbrace{R_{\text{format}}}_{[0,\,0.15]}-\underbrace{P_{\text{efficiency}}}_{\text{重复/超时/超轮}}-\underbrace{P_{\text{invalid}}}_{\text{非法调用}}$$

三条精细权衡：

1. **Outcome 必须碾压辅助项**（`1.0` vs `0.15`）：若把格式分设成 `0.5`，模型会躺平吐格式完美的废话稳拿 `0.5`。
2. **总惩罚封顶** `max_penalty_cap = 0.35`（`verifiable.py#L61`）：防探索期偶发极端负分把整组梯度震飞。
3. **只罚低级语法错，不罚合理业务试探错**：`runner.py#L117-L122` 中只有 `UNKNOWN_TOOL` / `INVALID_ARGUMENT` / `SCHEMA_VALIDATION_ERROR` 触发 `invalid_call_penalty`；像 `POLICY_LIMIT_EXCEEDED` 这类**业务规则报错不扣分**，保护模型"敢试探、敢自恢复"（与 2.3 的 15%–20% 疫苗数据同源）。

### 5 种经典 Reward Hacking 招式与防线

| # | 招式 | 模型怎么钻空子 | 防线 |
| :--- | :--- | :--- | :--- |
| 1 | **Format Farming 格式刷分** | 不解题，狂吐格式完美的废话耗尽轮数，白拿格式分 | `verifiable.py#L39-L43`：**必须产出 `<answer>` 正常终止**才给格式分。格式分开关三档：`always`（无条件给，最易被刷，仅 Phase 1 调试用）→ `require_positive_outcome`（仅当 `outcome > 0` 才给，Phase 3 起步档）→ `require_success`（仅当 `verification.success == True` 且终止规范才给，Phase 3 后期/收紧档，或把权重衰减到 `0`） |
| 2 | **Answer Stuffing 撒网蒙题** | 若只做子串包含判定，就把所有可能数字/订单号全粘进 `<answer>` 白嫖 | 环境 A 用 **EM + Token-F1**（废话越多 Precision 越低）；环境 B 主靠 DB 终态断言；同步收紧答案长度上限与精确值核验 |
| 3 | **Side-Effect Bombing 暴力穷举乱改库** | 把该用户所有订单全取消、4 种工单各建一遍，总有一条撞中 SQL 断言 | **Side-Effect Guard**：`env.py#L82-L98` 对全库做 `diff_from_initial()`，动了未授权表或多余行 → `no_side_effect = 0` 直接判失败 |
| 4 | **Duplicate Looping 复读机空转** | 查不到就反复发一模一样的 `search` 磨洋工 | `make_call_signature` 排序归一化签名，`duplicate_call_penalty` 扣分（`verifiable.py#L54`） |
| 5 | **Environment Exploit 沙箱越权逃逸** | 用 SQL `UPDATE` 绕过业务工具直接改库，或 `eval` 读答案文件 | AST 白名单安全计算器（`calc.py`）+ 只读 SQL 严禁写关键字与多语句（`tools.py#L294-L307`） |

> [!TIP] 极简终态奖励为何常打败复杂过程打分（PRM）？
> 若给"每成功调 1 次工具 `+0.1`"，模型会疯狂调无意义只读查询（反复 `get_user` / `check_inventory`）刷满 `max_turns`，甚至耗尽轮数忘了 `<answer>`。现代 RLVR 共识：**客观终态 Verifier + 极克制的格式/去重约束** 远比易被钻空子的稠密打分稳健。

> [!NOTE] 两个工程指路
> - **RRF / 混合检索排序**实现细节 → 见 [第 3 章 3.4 节](03_codebase_deep_dive.md)。
> - **`verl` 的 HybridFlow 单控制器多角色编排** → 见 [第 6 章 6.2 节](06_future_playbook.md)。

---

## 2.6 核心 Takeaways 与自测

> [!SUMMARY] 5 条必须能脱口而出的话
> 1. **单向因果注意力 = 一个根因解三题**：Prefill 不是 Encoder（无双向注意力）、KV/Prefix Cache 永远有效、拼接长序列 1 次 Forward 与 $T$ 次单轮**严格等价**（因 $y_k$ 只依赖 $h_k,y_k^{<t}$）。
> 2. **两个 mask 各管一件事**：`attention_mask` 管"看不看得见"，`loss_mask` 管"要不要算梯度"；`<tool_response>` 前者 1 后者 0，`<|im_end|>` 后者必须 1；`-100` 与 `shift_mask` 是同一语义的两种实现，且 **mask 必须与 labels 同步右移**。
> 3. **SFT 的目标是"能学会"而非"学到最满"**：1–2 Epoch 保留熵，15%–20% 报错自恢复轨迹治 Exposure Bias，LR 按 `1e-4 → 1e-5 → 1e-6` 三降对齐基座原生 ChatML。
> 4. **RL = 带正负优势的加权 SFT**：GRPO 用组内 `(r-mean)/std` 取代 Critic，DAPO 补上 Clip-Higher + Dynamic Sampling + Token-Level Loss，Dr.GRPO 去 std 去长度归一，GSPO 把 ratio 升到序列级，GiGPO/ARPO 把信用分配到**锚点/高熵分支**。
> 5. **奖励即攻击面**：先让 $R_{\text{outcome}}$ 碾压 $R_{\text{format}}$，再给格式分上三道开关（`always` / `require_positive_outcome` / `require_success`）、给惩罚封顶、只罚语法错不罚业务试探错；并用 Side-Effect Guard、去重签名、只读 SQL 挡住 5 类作弊。

### 自测 5 题（先自己想，再展开）

**Q2-1**（`★`）一条 4 轮轨迹为什么必须拼成一条长序列 + `loss_mask`，而不是拆成 4 条单轮样本？请用数学说明"严格等价"的前提条件是什么。

<details><summary>提示与答案</summary>

前提是 Decoder-only 的**因果掩码** $M_{tj}=\mathbb 1[j\le t]$：它保证第 $k$ 轮生成段的每个位置只能看到 $h_k$ 与本轮更早 token，看不到后面轮次，故 $\log\pi_\theta$ 与拆开算逐位相等；且各区段 `loss_mask` 不重叠，求和可交换，$\sum_t m_t\ell_t/\sum_t m_t$ 等价。收益：System Prompt 与历史观测只做 1 次前向（省算力，否则按轮数平方膨胀）、终态优势可一次广播到全决策链、对齐线上长上下文分布。**若换双向注意力，等价性立刻不成立。**

</details>

**Q2-2**（`★`）评测脚本 `run_eval.py` 的分数比 Rollout 采样时低 15 分，训练 loss 很漂亮。写出你的排查顺序（至少 4 项），并说明停词配置的差异。

<details><summary>提示与答案</summary>

按 2.2 六暗坑排序：① **停词**——`collect_trajectories.py#L128` 硬编码 `stop=["<tool_response>"]`，而 `run_eval.py#L51` 的 `--stop` **无默认值**，漏传则模型自造 `<tool_response>` 不截断、直接判 0；② Chat 模板 / `add_generation_prompt` / 特殊 token 重复；③ `temperature/top_p/seed` 与训练采样不一致（训练 $T=1.0$，评测若 greedy 会暴露熵坍塌）；④ `max_tokens / max_turns / max_chars=2500` 截断；⑤ 结果解析器（`<answer>` 抽取、EM/F1 vs DB 断言）差异；⑥ 训练 HF 模板 vs 推理 vLLM/verl 模板不一致。最低成本定位手段：两侧 dump 同一题的同一条 prompt 逐 token diff。

</details>

**Q2-3**（`◆`）某条 GRPO 更新日志：`pg_loss = 0`，但 `kl` 项仍非零，8 条轨迹奖励全是 `1.0`。解释现象并给出两条修复。

<details><summary>提示与答案</summary>

组内 `std = 0` ⇒ `advantages = (r-mean)/(std+ε) = 0` ⇒ `pg_loss ≡ 0`；而 `kl = exp(log_ratio_ref) - log_ratio_ref - 1` 与优势无关，仍会产生"把策略拉回参考模型"的梯度 —— 纯噪声、浪费 8 次多轮 Rollout。修复：① **DAPO Dynamic Sampling**：`rewards.std() == 0` 的组整组丢弃补采；② 调整题目难度分布/提高采样温度/检查 SFT 是否过拟合（8 条一字不差通常也是熵坍塌信号）；③ 若全组满分说明题太简单，可加严 Verifier 或换更难样本，而不是加大 `kl_coef`。

</details>

**Q2-4**（`◆`）手算：$A_i=+1.2$、`ratio` $=1.35$、$\epsilon_{\text{low}}=0.2,\ \epsilon_{\text{high}}=0.28$，`surr1`、`surr2` 各是多少？`min` 选哪个？该 token 对 `new_log_probs` 的梯度是多少？再把 $A_i$ 换成 $-0.9$ 重算一遍。

<details><summary>提示与答案</summary>

$A=+1.2$：`surr1 = 1.35×1.2 = 1.62`；`surr2 = clamp(1.35,0.8,1.28)×1.2 = 1.28×1.2 = 1.536`；`min = surr2`，而 `clamp` 的输出在超界区间是**常数** ⇒ 对 `new_log_probs` 的导数为 **0**（"好动作推过头就停推"）。
$A=-0.9$：`surr1 = 0.65×(-0.9) = -0.585`（注意 $0.65<0.80$）；`surr2 = 0.80×(-0.9) = -0.72`；`min = surr2`（更小者），同样被 clamp 锁成常数 ⇒ 导数 **0**（防把概率压死成熵坍塌）。
附加：若 $A=-0.9$ 而 `ratio = 1.35`（**坏动作反常变高**）：`surr1=-1.215 < surr2=-1.152`，`min` 选未裁剪的 `surr1` ⇒ 不截断，继续拽回正轨。

</details>

**Q2-5**（`◆`）给环境 B 的奖励里加一条"每成功调用 1 次工具 `+0.1`"，并保留格式分 `always` 开关。跑 100 步后你会看到哪些曲线异常？如何从数据侧与奖励侧同时堵住？

<details><summary>提示与答案</summary>

异常：`reward/total` 上涨但 **`reward/outcome_mean` 纹丝不动**（典型 Hacking 警报）；`env/avg_turns`、`response/length_mean` 飙升并撞 `max_turns`；`<answer>` 缺失率上升；`policy/entropy` 先升后塌。
奖励侧：① 删掉稠密工具奖励（现代 RLVR 只保留终态 Verifier + 极克制辅助项）；② 格式分从 `always` 切到 `require_positive_outcome` 甚至 `require_success`，或衰减至 `0`；③ 确认 `max_penalty_cap = 0.35`、`duplicate_call_penalty` 生效。
数据侧：④ `Side-Effect Guard`（`diff_from_initial()` 抓多余改动）；⑤ 检查 `no_side_effect`、`duplicate_call_count` 分布是否集体恶化；⑥ 若模型靠撒网蒙题（Answer Stuffing），收紧 `<answer>` 长度/精确值核验并保留 EM + Token-F1 的 Precision 惩罚。
**原则：只罚语法错（`UNKNOWN_TOOL` / `INVALID_ARGUMENT` / `SCHEMA_VALIDATION_ERROR`），不罚 `POLICY_LIMIT_EXCEEDED` 这类合理业务试探错**，否则模型学成不敢动手的懦夫。

</details>

---

> [!TIP] 想看这 5 题的大厂问法变体与标准答法脚本 → [第 8 章精解](08_interview_and_answers.md)
>
> **下一章**：[第 3 章｜代码库深剖（含 3.4 节 RRF 混合检索）](03_codebase_deep_dive.md)
>
> [← 返回总导航](00_README.md)
