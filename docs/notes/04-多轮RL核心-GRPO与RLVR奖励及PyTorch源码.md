# 04｜多轮 RL 核心：GRPO、RLVR 奖励与 PyTorch 源码

> **一句话直觉**：策略梯度本质就是**“带正负权重的加权 SFT”**；GRPO 通过**组内相对对比**砍掉了 PPO 笨重的 Critic 显存，RLVR 用**客观沙箱裁判 + 防作弊守卫**砍掉了易被钻空子的 Reward Model；整套论文公式落到 PyTorch 其实只有 **20 多行张量运算**。

---

## 一、策略梯度（Policy Gradient）的底层直觉

撕掉复杂数学包装，记住这句核心心法：**策略梯度 = 带正负权重的 SFT。** 把两者的梯度更新放一起对比，瞬间通透：

- **SFT（监督微调）**：把示范答案的权重写死成 **`+1`**，无脑推高示范词概率：
  $$\nabla_\theta J_{\text{SFT}} = \sum_{t:\; m_t=1} (+1) \cdot \nabla_\theta \log \pi_\theta(y_t \mid y_{<t})$$
- **策略梯度（REINFORCE / GRPO）**：把固定的 `+1` 换成按结果算出来的**相对优势 $A_i$（可正可负！）**：
  $$\nabla_\theta J_{\text{RL}} = \sum_{t:\; m_t=1} A_i \cdot \nabla_\theta \log \pi_\theta(y_t \mid y_{<t})$$

1. **做得比同组好（$A_i > 0$，如 `+1.2`）**：与 SFT 同向——放大这次 `<think>` 与 `<tool_call>` 的生成概率（“这步拆解很妙，下次多这么干”）。
2. **做得比同组差（$A_i < 0$，如 `-0.9`）**：乘上负号变成**反 SFT**——压低重复搜索、格式出错、越权改库的概率（“这条路撞墙了，下次避开”）。
3. **为什么必须减均值算“相对优势”而不是直接乘原始分 $r_i$？**  
   若 3 条轨迹原始分是 `[0.1, 0.2, 0.9]`（全为正），直接乘 $r_i$ 连 0.1 分的烂轨迹也在被轻微鼓励；减去组均值（`0.4`）并标准化后变成 `[-0.8, -0.5, +1.3]`，瞬间拉开奖优罚劣对比度，方差小、收敛快。
4. **为什么需要 Clip（裁剪）安全绳？**  
   防止某条高分轨迹把新旧概率比 $\rho = \frac{\pi_\theta}{\pi_{\text{old}}}$ 一脚踹大 5 倍导致权重扯崩。Clip 把单步有效更新锁在 $[1-\epsilon_{\text{low}},\; 1+\epsilon_{\text{high}}]$ 区间内，小步快跑、绝不扯崩。

---

## 二、从 PPO 到 RLVR + GRPO：为什么个人租 2 张卡就能训 7B？

传统 **PPO** 需在显存里同时养 **4 个同规模模型**：Actor（7B）+ Critic 价值网络（7B）+ Reference（7B）+ Reward Model（7B），个人预算根本吃不消。**RLVR + GRPO** 精准砍掉了最重的两块：

1. **用确定性 Verifier 替代 Reward Model**：直接用 Phase 0 写好的 SQLite 终态检查 + EM/F1 算分，**0 显存、0 模型幻觉**；
2. **用「组内相对比较」替代 Critic**：对同一道题采一组 $G$ 条完整多轮轨迹（如 $G = 8$），直接用这 8 条的平均分当基准线算优势：
   $$A_i = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\}) + \epsilon}$$

---

## 三、RLVR 分层可验证奖励设计与 5 种 Reward Hacking 防线

做 RL 有一条铁律（Goodhart 定律）：**模型不是乖学生，而是世界上最狡猾的规则漏洞猎手。** 只要奖励函数留下一道缝，几百步后模型就会精准钻空子刷分却不解决任务。

### 1. 本项目分层奖励公式（对照 [verifiable.py](../../src/agent_posttrain/rewards/verifiable.py#L8-L70)）

$$R_{\text{total}} = \underbrace{R_{\text{outcome}}}_{\text{主信号 } [0, 1.0]} + \underbrace{R_{\text{format}}}_{\text{格式辅助 } [0, 0.15]} - \underbrace{P_{\text{efficiency}}}_{\text{重复与超时惩罚}} - \underbrace{P_{\text{invalid}}}_{\text{非法调用惩罚}}$$

3 个精细权衡设计：
1. **Outcome 权重必须碾压辅助项（`1.0` vs `0.15`）**：若把格式分设成 `0.5`，模型会躺平随便吐格式完美的废话稳拿 `0.5`。
2. **总惩罚设封顶**（[verifiable.py#L61](../../src/agent_posttrain/rewards/verifiable.py#L61)，`max_penalty_cap = 0.35`）：防止探索期偶发极端负分把整组梯度震飞。
3. **只罚低级语法错，不罚合理业务试探错**：见 [runner.py#L117-L122](../../src/agent_posttrain/harness/runner.py#L117-L122)，仅 `UNKNOWN_TOOL` / `INVALID_ARGUMENT` / `SCHEMA_VALIDATION_ERROR` 触发 `invalid_call_penalty`；像 `POLICY_LIMIT_EXCEEDED` 这类业务规则报错**不扣分**，保护模型敢试探、敢自恢复。

### 2. 5 种最经典 Reward Hacking 招式与防线

| 作弊招式 | 模型如何钻空子 | 本项目已埋好 / 计划加的防线 |
| :--- | :--- | :--- |
| **1. 格式刷分<br>（Format Farming）** | 不解题，狂吐格式完美的废话工具耗尽轮数混格式分 | ① [verifiable.py#L39-L43](../../src/agent_posttrain/rewards/verifiable.py#L39-L43)：**必须产出 `<answer>` 正常终止**才领格式分；<br>② Phase 3 可开关“仅在 `outcome > 0` 时给格式分”或后期衰减到 `0` |
| **2. 撒网蒙题<br>（Answer Stuffing）** | 若只看子串包含，把所有可能数字/订单号全粘进 `<answer>` 白嫖 | ① 环境 A 用 **EM + Token-F1**，废话越多 Precision 暴跌；<br>② 环境 B 主靠 DB 终态检查，Phase 1 同步收紧答案长度/精确值核验 |
| **3. 暴力穷举乱改库<br>（Side-Effect Bombing）** | 把该用户所有订单全取消、4 种工单全建一遍，总有一个撞中 SQL 断言 | **Side-Effect Guard（副作用守卫）**：[env.py#L82-L98](../../src/agent_posttrain/envs/tool_sandbox/env.py#L82-L98) 全库 `diff_from_initial()`，动了未授权表或多余行直接 `no_side_effect = 0` 判失败 |
| **4. 复读机式空转<br>（Duplicate Looping）** | 没搜到就反复发完全一模一样的 `search` 磨洋工 | `make_call_signature` 排序归一化签名 + `duplicate_call_penalty`（[verifiable.py#L54](../../src/agent_posttrain/rewards/verifiable.py#L54)） |
| **5. 沙箱越权逃逸<br>（Environment Exploit）** | 用 SQL `UPDATE` 绕过业务工具直接改库，或用 `eval` 读答案文件 | AST 白名单安全计算器（[calc.py](../../src/agent_posttrain/envs/research/calc.py)）+ 只读 SQL 严禁写关键字与多语句（[tools.py#L294-L307](../../src/agent_posttrain/envs/tool_sandbox/tools.py#L294-L307)） |

### 3. 为什么「极简终态奖励」往往打败「复杂过程打分（PRM）」？

如果给模型加一条“每成功调一次工具 `+0.1`”，模型很快学会**在答完前狂调无意义只读查询凑满 `max_turns` 刷分**（甚至超时忘答 `<answer>`）。现代 RLVR 证明：**核心终态 Verifier 足够客观且防作弊 + 极克制的格式与去重约束**，远比容易被钻空子的人工稠密打分或 PRM 稳健。

---

## 四、多轮信用分配（Credit Assignment）：终态只有 1 个分，怎么知道哪一步立了功？

走了 5 轮只在终点给 1 个总分，RL 怎么分清第 1 轮立了功还是第 3 轮拖后腿？工业界与学术界共有 **4 种解法**：

### 1. 标准 GRPO（本项目主力）：先“整条轨迹一锅端”，靠海量组内对比统计剥离功劳

标准 GRPO（DeepSeek-R1 / Search-R1）把终态算出的同一个相对优势 $A_i$ 直接广播到整条轨迹所有 `loss_mask = 1` 的 token 上。
- **单看 1 条确实分不清**（比如赢的那条里第 1 轮其实搜偏了、全靠第 3 轮救回来）；
- **但看成百上千条的统计期望，模型自己就能分清**：
  - “先查订单状态 → 已发货则建工单”几乎每次出现在**赢（$A > 0$）**的轨迹里 → 净梯度强正；
  - “不查状态直接硬改 / 报错死循环”几乎每次出现在**输（$A < 0$）**的轨迹里 → 净梯度强负；
  - 偶尔的无关废话随机出现在赢和输里 → 正负梯度相互抵消！

### 2. 另外 3 种进阶精准分配方法对比

| 方法 | 怎么判断单步得分高？ | 直观例子 | 优缺点 |
| :--- | :--- | :--- | :--- |
| **① 确定性步骤惩罚<br>（Step-level Rule Penalty）** | 终态分照常广播，但**程序能当场抓包的坏步**只扣那一轮 token | 第 2 轮重复搜或 JSON 语法炸了 → 只扣第 2 轮，不冤枉第 1 轮 | **零额外成本、绝对客观、不怕骗分**（本项目每步已记录 `duplicate_calls` / `invalid_calls`，可无缝升级） |
| **② 分叉采样<br>（Tree / GiGPO）** | 从同一个中间状态**分叉出多条分支**跑完，对比动作后的平均胜率 | 第 1 步同状态，第 2 步试动作 A（4 局赢 3，均分 0.75）vs 动作 B（全输 0）→ 铁证 A 远胜 B | 信用分配极准且无需训额外模型；缺点是采样算力更大 |
| **③ Critic 价值网络<br>（PPO + GAE）** | 额外训同规模 $V(s_t)$ 实时估算“当前局面预期胜率” | 第 2 步搜完胜率从 0.3 飙到 0.9 → 单步功劳 `+0.6` | 理论经典；但多占近一倍显存，且多轮环境很难训准 |
| **④ 过程奖励模型<br>（PRM）** | 标步骤数据另训裁判模型逐轮打分 | 裁判给第 1 步打 0.9、第 2 步打 0.2 | 标注极贵，最易遭遇 Reward Hacking（迎合裁判写漂亮废话） |

---

## 五、现代稳定性工程：DAPO & Dr.GRPO 三板斧

照搬 2024 年原始 GRPO 公式跑多轮 Agent 极易翻车，Phase 3 直接引入 2025–2026 最佳实践：

| 实战翻车坑 | 底层机理 | 现代解药（Phase 3 直接用） |
| :--- | :--- | :--- |
| **1. 全零梯度组<br>（Zero-Std Groups）** | 题太简（8 条全对）或太难（8 条全错）→ $r_i - \text{mean} = 0$ → 整组梯度为 `0` 白烧卡 | **Dynamic Sampling（DAPO）**：动态过滤 `std == 0` 的无效组，只把有区分度的组送进更新 |
| **2. 熵坍塌<br>（Entropy Collapse）** | 对称裁剪 `[0.8, 1.2]` 对低概率好探索卡太死（如 0.01 最多涨到 0.012），高概率老套路涨飞快 → 熵归零 | **Clip-Higher（DAPO）**：非对称裁剪 $\epsilon_{\text{low}}=0.2,\; \epsilon_{\text{high}}=0.28$ 放宽正向探索上界；KL 系数 $\beta$ 设极小（`0.001~0.005` 甚至 `0`） |
| **3. 长度偏置 / 爆炸<br>（Length Bias）** | 原始 GRPO 对每条轨迹各自除以自身长度 $\frac{1}{|y_i|}$：**错轨迹（$A_i < 0$）越长，单 token 分摊的负惩罚反而越小！** 模型学会水字数逃惩罚 | **Token-Level Loss（DAPO / Dr.GRPO）**：按整个 Batch 的所有有效 Token 总数统一平均（不再各除各的长度），并可去掉放大噪音的 $\text{std}$ 除数 |

---

## 六、从公式到 20 行 PyTorch 完整源码（逐行手撕版）

连 `verl` 底层 Loss 核心也完全就是下面这 20 多行代码（外面包的是 vLLM 并发采样与 FSDP 多卡切分）：

### 第 1 步：公共地基——算出每个 Token 的 $\log \pi_\theta(y_t \mid y_{<t})$

```python
import torch
import torch.nn.functional as F

def get_per_token_log_probs(
    model,
    input_ids: torch.Tensor,   # [B, L]  <-- 来自 masking.py 的 build_qwen_token_loss_mask
    loss_mask: torch.Tensor,   # [B, L]  <-- 1=模型写的动作/思考/eos，0=system/user/<tool_response>
):
    logits = model(input_ids).logits          # [B, L, V]，V 是词表大小（Qwen2.5 约 152,064）

    # 关键细节（Shift）：第 t 个位置的 logits 预测的是第 t+1 个 token！
    shift_logits = logits[:, :-1, :]          # [B, L-1, V]
    shift_labels = input_ids[:, 1:]           # [B, L-1]
    shift_mask   = loss_mask[:, 1:].float()   # [B, L-1]

    # 对词表维做 log_softmax，再按真实标签 shift_labels 把对应词的 log_prob 抠出来
    log_probs_all = F.log_softmax(shift_logits, dim=-1)                       # [B, L-1, V]
    token_log_probs = log_probs_all.gather(
        dim=-1, index=shift_labels.unsqueeze(-1)
    ).squeeze(-1)                                                             # [B, L-1]

    return token_log_probs, shift_mask
```

> `token_log_probs[b, t]` 就是公式里的 $\log \pi_\theta(y_t \mid y_{<t})$（负数，越接近 0 表示生成把握越大）。

### 第 2 步：Multi-Turn SFT Loss（2 行）

```python
def compute_sft_loss(token_log_probs: torch.Tensor, shift_mask: torch.Tensor) -> torch.Tensor:
    per_token_nll = -token_log_probs                                          # [B, L-1]
    return (per_token_nll * shift_mask).sum() / shift_mask.sum().clamp(min=1) # 标量
```

### 第 3 步：Multi-Turn GRPO Loss（15 行落地 DeepSeek-R1 / Search-R1 / DAPO 核心）

```python
def compute_grpo_loss(
    new_log_probs: torch.Tensor,  # [G, L-1] 当前正在更新的 Actor 算出的（带梯度！）
    old_log_probs: torch.Tensor,  # [G, L-1] 采样 Rollout 时旧策略算出的（torch.no_grad，无梯度）
    ref_log_probs: torch.Tensor,  # [G, L-1] 冻结的 SFT 参考模型算出的（torch.no_grad，无梯度）
    shift_mask: torch.Tensor,     # [G, L-1] Observation 掩码（1=模型生成，0=环境返回）
    rewards: torch.Tensor,        # [G]      每条轨迹的 Verifiable Reward（来自 verifiable.py）
    eps_low: float = 0.2,
    eps_high: float = 0.28,       # DAPO Clip-Higher：放宽正向探索上界
    kl_coef: float = 0.005,
) -> torch.Tensor:
    # 1. 组内归一化算相对优势 A_i（完全省掉 PPO 的 Critic 显存！）
    mean_r = rewards.mean()
    std_r  = rewards.std(unbiased=False)
    advantages = (rewards - mean_r) / (std_r + 1e-8)          # [G]，正=优于组均值，负=差于组均值
    advantages = advantages.unsqueeze(1)                      # [G, 1] -> 广播到整条多轮序列所有 token

    # 2. 新旧策略概率比 ratio = pi_new / pi_old = exp(log pi_new - log pi_old)
    ratio = torch.exp(new_log_probs - old_log_probs)          # [G, L-1]（第一小步恰好全等于 1.0）

    # 3. 带 Clip 安全绳的策略梯度损失（最小化负目标 = 最大化奖励）
    surr1 = ratio * advantages                                # [G, L-1]
    surr2 = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high) * advantages
    pg_loss = -torch.min(surr1, surr2)                        # [G, L-1]

    # 4. 无偏非负 KL 散度惩罚（Schulman k3 估计器，DeepSeekMath / GRPO 同款，恒 >= 0）
    log_ratio_ref = ref_log_probs - new_log_probs
    kl = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0       # [G, L-1]

    # 5. Token-Level 聚合：只对模型自己生成的 token（shift_mask == 1）求平均！
    per_token_loss = pg_loss + kl_coef * kl                   # [G, L-1]
    return (per_token_loss * shift_mask).sum() / shift_mask.sum().clamp(min=1)
```

### 第 4 步：代入具体数字“人肉跑一遍” Clip 安全绳四象限

- **好动作推过头了**（$A = +1.2$，`ratio` 涨到 `1.35 > 1.28`）：  
  `surr1 = 1.35 × 1.2 = 1.62`，`surr2 = 1.28 × 1.2 = 1.536`。`min` 选中被 `clamp` 锁成常数 `1.28` 的 `surr2` → **对 `new_log_probs` 导数瞬间变 `0`，立刻停推！**
- **坏动作压过头了**（$A = -0.9$，`ratio` 跌到 `0.65 < 0.80`）：  
  `surr1 = 0.65 × (-0.9) = -0.585`，`surr2 = 0.80 × (-0.9) = -0.72`。`min` 选中更小的 `-0.72`（锁在 `0.80` 的 `surr2`）→ **导数同样变 `0`，防概率被压死导致熵坍塌！**
- **坏动作反常变高了**（$A = -0.9$，`ratio` 涨到 `1.35`）：  
  `surr1 = -1.215 < surr2 = -1.152`，`min` 选中未裁剪的 `surr1` → **不截断，继续狠狠拽回正轨！**
- **全零梯度组的代码真相**：若 8 条全拿 `1.15` 或全拿 `0.0`，`rewards - mean_r` 全为 `0` → `pg_loss` 全为 `0`，白烧 Rollout 算力！
- **与本项目 Phase 0 无缝对接**：[masking.py#L63-L94](../../src/agent_posttrain/harness/masking.py#L63-L94) 输出 `(input_ids, loss_mask)` → 进 `get_per_token_log_probs`；[verifiable.py#L19-L90](../../src/agent_posttrain/rewards/verifiable.py#L19-L90) 输出 `reward.total` → 拼 `[G]` 张量进 `compute_grpo_loss`。

---

## 七、Phase 3 训练监控：WandB 4 条生命线曲线联动诊断

绝不能只看 RL 的 `loss`（它不具备单调下降意义），必须联动看 4 条指标：

1. **健康上涨**：`reward/outcome_mean` 稳步爬升 + `policy/entropy` 缓慢平滑下降 + `val/ood_score` 同步涨。
2. **Reward Hacking 警报**：`reward/total` 在涨，但 `reward/outcome_mean` 纹丝不动 → 模型正在刷格式或钻局部奖励空子。
3. **熵坍塌警报**：`policy/entropy` 在前 20 步断崖跌到 `< 0.05` → 停训！检查 SFT 是否过拟合、学习率过大、或未开 Clip-Higher。
4. **长度爆炸警报**：`response/length_mean` / `env/avg_turns` 飙升但正确率没涨 → 检查是否漏开 Token-Level Loss 或重复惩罚过弱。

---

## 八、自测复盘

1. **题 1（RL 稳定性诊断）**：GRPO 第 40 步发现 `zero_std_group_ratio = 0.65` 且 `policy/entropy = 0.02`，怎么办？  
   - **答**：开 **Dynamic Sampling** 过滤零方差组（并筛掉过简/过难题），同时开 **Clip-Higher**（如 $\epsilon_{\text{high}}=0.28$）、降学习率或调高采样温度（绝不能加大 `kl_coef` 或把 SFT 加训到 8 Epoch）。
2. **题 2（Reward Hacking 预判）**：给环境 B 加“每成功调用 1 次工具额外奖励 `+0.1`”，100 步后会怎样？  
   - **答**：模型会疯狂调用无意义的只读查询（反复 `get_user` / `check_inventory`）刷满 `max_turns` 骗工具奖励，甚至耗尽轮数忘了给 `<answer>`。

---

- **上一篇**：[03-权重微调策略与SFT冷启动飞轮.md](./03-权重微调策略与SFT冷启动飞轮.md)
- **下一篇**：[05-评测体系、离线检索与verl工程架构.md](./05-评测体系、离线检索与verl工程架构.md)
