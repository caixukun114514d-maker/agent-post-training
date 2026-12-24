# 第 6 章｜后续路线图与操作手册：Phase 2–6 原理预习 · 待实测指南

[← 总导航](00_README.md)

> [!IMPORTANT]
> **【待实测阶段 · 原理预习与操作指南】**
> 本章覆盖的 **Phase 2–6 全部实验尚未执行**。文中所有指标、成本、收益、吞吐均为**原理推导与计划目标**，**严禁当作已得结论引用**。任何未跑通实验的位置一律标注 `待实测`，必须由你本人跑完实验后填入第 6.5 节「我的实测记录填空表」。
>
> **出处澄清**：仓库内 `execution-roadmap.md` 的阶段编号为 **Phase 0–4**；本章采用的 **42 天 / 6 周完全体节奏** 出自历史主对话 **`dd5f93cb`**，两者阶段口径不同，引用时请注明来源，不要混用编号。

**本章三档标签**：`★` 必读必背（面试直接考）· `◆` 需要动手 | `◇` 可延后/选做。

---

## 6.1 `★` Phase 2：Teacher 蒸馏采样、Mask 验尸与 SFT 首战

### 6.1.1 当前坐标（已落盘的真实状态）

| 项 | 状态 | 数值/说明 |
| :--- | :--- | :--- |
| Phase 0 底座 + Step 1.1 加固 | ✅ 已实测 | 单测通过 |
| Step 2.1 拒绝采样管线代码 | ✅ 已实测 | 32/32 单测通过 |
| Colab L4 双域底座 + 3B 基线 | ✅ 已实测 | 考场 B 1,089 题 / 考场 A 24,668 篇维基 |
| `gemini-3.5-flash-lite` 考场 B 上限摸底 | ⏸ 暂停 | 已落盘 **12 / 36 题**，`Pass@1 = 75.00%`，免费层 RPM 触发 HTTP 429 |
| 批量拒绝采样 + 15%–20% 自恢复轨迹 | ⬜ 待实测 | — |
| Tokenizer `loss_mask` 逐字验尸 | ⬜ 待实测 | — |
| 3B-SFT 主线 + Masking / LIMO / DPO 消融 | ⬜ 待实测 | — |

> 上限摸底只有 12 题样本，**统计上不可当结论**，它只是用来确认「Teacher 有解题能力，值得蒸馏」。

### 6.1.2 Teacher 方案选型：A vs B（**待你拍板**）

| 维度 | **方案 A：Colab A100 跑 `Qwen2.5-14B-Instruct`** | **方案 B：Gemini 续跑（限速 / 绑 `\$10`）** |
| :--- | :--- | :--- |
| 数据来源 | 同家族 14B 模型本地自采 | 第三方闭源 API 自采 |
| 家族一致性 | ✅ **同家族、同 Tokenizer、同工具模板**，蒸馏分布无偏移 | ⚠️ 跨家族，工具格式/思维风格需二次清洗对齐 |
| 成本 | Colab A100 免费额度 / 或按需租卡（人民币量级，**待实测**） | `\$10`（约 70 元人民币）额度，**待实测**是否能跑完 |
| 限流风险 | ⚠️ Colab 会话上限、封号风险、需断点续采 | ⚠️ RPM/TPM 硬限（当前已 429），需退避重试 |
| 吞吐 | 批量离线生成，无网络往返，**待实测** tok/s | 受 API 延迟与限流约束，串行慢 |
| 可复现性 | ✅ 权重固定、可无限复采（在会话内） | ❌ 闭源模型版本会静默更新 |
| 推荐的工程防护 | 分片采样 + 本地 JSONL 落盘 + 断点续跑 | 本地限速队列 + 指数退避 + 计费封顶 |
| **结论** | **主线推荐**：同家族、可复现、无 429 | **兜底/加速旁路**：只用来补少量难例与做「异家族蒸馏」对照 |

> [!TIP]
> 不纠结：**先用方案 A 跑通 50 条样本的端到端链路**（采样 → 清洗 → Mask 验尸 → 1 step SFT），再决定谁当主力。**任何方案都不得在采样未通前租 80G 卡。**

### 6.1.3 `★` 真实 `Qwen2.5` Tokenizer `labels` 验尸（Step 2.2 骨架）

SFT 阶段最大的静默 bug：**Observation / tool 输出被算进了 loss**，模型于是学会「自己扮演环境」。必须用真实 Tokenizer 逐字打印 `labels != -100` 的位置人工检查。

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct", trust_remote_code=True)

def build_sft_example(messages, tok, max_len=4096):
    """messages: [{"role": ..., "content": ...}]，assistant 中已含 <tool_call> 文本。"""
    tokens, labels = [], []
    for m in messages:
        # 逐消息渲染（不要一次性 apply_chat_template 全对话，否则无法分层掩码）
        prompt_part = tok.apply_chat_template(
            [m], tokenize=False, add_generation_prompt=False
        )
        ids = tok(prompt_part, add_special_tokens=False)["input_ids"]
        # 只对纯 assistant 内容打 1；system/user/tool 一律 -100
        lab = ids if m["role"] == "assistant" else [-100] * len(ids)
        tokens += ids
        labels += lab
    tokens = tokens[:max_len]
    labels = labels[:max_len]
    return {"input_ids": tokens, "labels": labels, "attention_mask": [1] * len(tokens)}

def autopsy(tokens, labels, tok, n=40):
    """打印前 n 个带标签片段，肉眼核对边界。"""
    seg, seg_lab = [], []
    for t, l in zip(tokens, labels):
        if seg_lab and l != seg_lab[-1]:
            print(f"[label={seg_lab[-1]:>4}] {tok.convert_tokens_to_string(tok.convert_ids_to_tokens(seg))!r}")
            seg, seg_lab = [], []
        seg.append(t); seg_lab.append(l)
    print(f"[label={seg_lab[-1]:>4}] {tok.convert_tokens_to_string(tok.convert_ids_to_tokens(seg))!r}")
```

**验尸 6 条必查项**（逐条打勾才算过）：

1. **`role="tool"` 双重 `<tool_response>`**：`apply_chat_template([m])` 对单条 `role="tool"` 消息可能自动包裹一层 `<|im_start|>user\n<tool_response>…`，而你的文本里又手写了一层 → 出现 **两层嵌套标签**。修法：对 `tool` 消息只用**纯 content 文本**，或用 `add_generation_prompt=False` 并断言渲染结果中 `<tool_response>` 只出现一次。
2. **漏 Mask**：检查 `labels != -100` 的 token 串里**不得出现**任何工具返回内容 fragment（如 `"title":` / `"doc_id":` / `rank:`）。出现即漏 Mask。
3. **`<|im_end|>` / EOS 归属**：assistant 段末尾的结束符应被训练（label ≠ -100），否则模型学不会停。
4. **截断撕裂**：`max_len` 截断后若最后一段是半截 assistant，`labels` 尾部的半截 JSON 会教坏格式 → 必须整轮回退或丢弃该样本。
5. **0/1 占比体检**：报告每样本 `trained_tokens / total_tokens`，Observation Masking 生效时应显著低于 1（**具体比例 待实测**）。
6. **特殊 token 溢出**：`<tool_call>`、`<tool_response>` 必须已在 `tok.added_tokens_encoder` 中，否则会被切成碎片。

> [!WARNING]
> 验尸必须在**真实 `Qwen2.5` Tokenizer** 上做，不要用 GPT-2 / Llama 占位 Tokenizer 走通就当 OK。所有 Tokenizer 相关数字当前均为 `待实测`。

### 6.1.4 `★` 1–2 Epoch 防熵坍塌

- **原理**：SFT 数据经过 Teacher 拒绝采样，几乎全是高分轨迹、分布极窄。多轮 Epoch 反复拟合会迅速拉低输出熵 → 熵坍塌 → 后续 GRPO 采样多样性枯竭（`G=8` 全同 → 优势全 0 → 梯度为 0）。
- **工程守则**：
  1. **严格 1–2 Epoch**，绝不因 train loss 还在降就继续加；
  2. 监控 **每步输出熵 / token 级平均 NLL**，熵曲线断崖式贴地即止血；
  3. 数据量优先扩样而非扩 Epoch（2k–3k 题量级，**待实测**）；
  4. 训练后期混入 **5%–10% 自恢复轨迹**（报错→重试成功），保住探索多样性；
  5. 保留 **1 份随机种子对照**，验证熵坍塌是否可复现。

### 6.1.5 `★` `T=1.0, G=8` 混合组体检（SFT → GRPO 衔接）

GRPO 每个 prompt 采 `G=8` 条轨迹，组内奖励方差为 0 时该组**对梯度零贡献**。所以进 RL 前必须先给数据做「混合组体检」：

| 体检项 | 判据 | 处置 |
| :--- | :--- | :--- |
| 全对组占比 | 过高（**阈值待实测**，经验上 >30% 即偏易） | 降难度或换题 |
| 全错组占比 | 过高（模板坍塌信号） | 去掉/换更近邻 prompt |
| 有效组占比（`0 < 正确数 < G`） | 目标越高越好（**待实测**） | 有效组是 RL 的唯一燃料 |
| 组内奖励分布 | 检查是否出现 8 条全同轨迹 | 提高 `T` / 检查解码截断 |

采样设置：`temperature T = 1.0`、`G = 8`、开启 top-p 常规解码；记录每组奖励与轨迹哈希，输出「混合组体检报告」（**全部数值 待实测**）。

---

## 6.2 `★`/`◆` Phase 3–4：`verl` 多轮 GRPO 与五大 RL 算法横向复现

### 6.2.1 `★` Colocated HybridFlow 与显存调优

核心是**同一批 GPU 分时复用**：Rollout 阶段切给 vLLM/SGLang（Continuous Batching + Prefix Caching），Verifier 算分 + 优势广播 + 套 Observation Loss Mask，再切给 FSDP 训练引擎做反向传播，更新后权重同步回 vLLM。

| 显存调优旋钮 | 作用 | 风险点 |
| :--- | :--- | :--- |
| `gpu_memory_utilization`（vLLM） | 提高采样吞吐 | 训练阶段前须真正释放 KV-Cache |
| `rollout.n`（`G=8`） | 组内多样性 | 显存 × 轨迹长度线性膨胀 |
| 每卡 `max_model_len` / 轨迹条数 | 控单批显存峰值 | 长轨迹 OOM，是最大杀手 |
| `FSDP` / 激活重算（gradient checkpointing） | 省训练显存 | 慢 ~20%，**待实测** |
| `log_prob_inference_batch_size` | 控重算 logprob 峰值 | 过小则变慢 |
| 显存余量 | **留 15% 防长尾 OOM** | — |

**硬性纪律**：上云第一件事是 `total_steps=3` Dry-run，观察 GPU 利用率、`loss_mask` 0/1 占比、显存峰值三条曲线（**数值 待实测**）。

### 6.2.2 `★` WandB 6 条生命线 + RAGEN-2 模板坍塌判读

| # | 生命线 | 健康信号 | 病态信号（模板坍塌） |
| :--- | :--- | :--- | :--- |
| 1 | `reward / total` | 稳步上行后平台 | 长期贴底或骤降 |
| 2 | 有效组占比（非零方差组） | 保持高位 | 快速归零 → 梯度死 |
| 3 | **互信息 MI（动作↔状态）** | 高/稳定 | **暴跌** = 所有状态输出同一动作 |
| 4 | **SNR（组间方差/组内方差）** | 非零且稳 | 归零 = 组内全同 |
| 5 | 输出熵 / 平均回复长度 | 平稳 | 长度塌缩或爆炸式增长 |
| 6 | 无效工具调用率 `invalid_call_count/total` | 下降 | 上升 = 格式崩坏 |

**RAGEN-2 判读口诀**：**MI 与 SNR 同时下行 + 长度塌缩 = 模板坍塌（Template Collapse）**。此时奖励可能还在涨（模型学会一种投机套路），但泛化已死 → 立刻停训，回查数据难度分布、`T`、KL 系数与 batch 内 prompt 去重。**当前全部曲线 待实测。**

### 6.2.3 `◆` 五大 RL 算法最小源码改动要点表

| 算法 | 一句话改动 | 最小源码改动要点 | 关键超参 |
| :--- | :--- | :--- | :--- |
| **Vanilla GRPO** | 组内均值/标准差归一化优势 | baseline：无需 critic，advantage = `(r - mean)/std` | `G=8`、KL 小系数 |
| **Dr.GRPO** | 去掉长度/标准差偏置 | 优势改为 `r - mean`（除以 std 会放大短样本权重，去掉；同时去掉长度归一化偏置） | 无 std 缩放 |
| **DAPO** | 四项组合拳 | ① Clip-Higher（解耦上下裁切 `ε_low/ε_high`）② 动态采样丢弃全对/全错组 ③ Token-Level Loss ④ 超长奖励整形（overlong shaping） | `ε_high > ε_low` |
| **GSPO** | 序列级重要性比 | 把 token 级 ratio 换成**序列级**似然比并裁切，稳定长序列训练 | 序列级 clip |
| **GiGPO** | 组内 + 步级双优势 | 在 GRPO 之上加 **step-level 优势**（同一步跨轨迹分组），解决稀疏终局奖励 | 步级组大小 |

> 复现纪律：每个算法都跑**同数据、同 seed、同 step 预算**，只动算法相关代码，输出进第 6.5 节表 3。

### 6.2.4 `◆` Plan B：若 `verl` 工程成本失控

1. **TRL**（`GRPOTrainer`）：改动最小，单卡可跑，适合先验证 reward 与多轮环境接口；
2. **ms-swift**：配置化程度高，多算法内置，分布式支持好；
3. **Iterative RFT + DPO**：完全绕开 on-policy RL —— 迭代拒绝采样出正例、对比负例做 DPO（含 `3B-SFT` 之后的 Masking / LIMO / DPO 消融）。缺点是学不到在线探索收益，用于「RL 跑不通时仍可交付的保底路线」。

---

## 6.3 `◆`/`◇` Phase 5–6：迁移验证、Scaling 与交付

### 6.3.1 `◆` 跨任务迁移验证

- **双域正负迁移**：考场 A（Research 多跳检索）× 考场 B（SQLite/审计工具）交叉评测——A 训练的模型测 B、B 训练的模型测 A，量化「同家族能力增益」与「任务间干扰」。
- **Alignment Tax 外测表**：SFT/RL 之后必须复测通用能力（GSM8K、IFEval、BFCL），确认没把底座能力压坏。
- **第三方权威基准**：BFCL v3 Multi-Turn 全量复测（当前 Phase 1 仅有 AST 样例指标 `50.00%`，**全量 待实测**）。

### 6.3.2 `◇` `3B → 7B` Scaling

- 同配方、同数据、同 step 预算放大到 7B，观察 ID/OOD 增益曲线是否单调；记录「收益/成本」性价比拐点（**数值 待实测**）；
- 硬件前提：`2×A800/H100 80G`，8–12h（**待实测**）。

### 6.3.3 `★` 4 个租卡窗口的开/关机 Checklist

| 窗口 | 租什么 | 开机第一件事 | 关机前最后一件事 |
| :--- | :--- | :--- | :--- |
| **W1 采样/SFT** | `1×4090` 或 `1×A800`（3–6h） | 本地 50 条样本验通格式与掩码 | 下载 SFT 权重 + 日志到本地后再 `shutdown` |
| **W2 3B GRPO 调参** | `1×A800` / `2×4090`（10–15h） | `total_steps=3` Dry-run 三曲线 | 拉回轨迹 JSONL + WandB 链接 |
| **W3 五大 RL 消融** | 同 W2，按需续租 | 校验 Checkpoint 可恢复 | 落盘全部消融配置与 seed |
| **W4 7B 旗舰放大** | `2×A800/H100 80G`（8–12h） | 先用 3B 配方 Dry-run 估显存 | 复测 BFCL 全量 + 拉回报告 |

**开机 Checklist**：① `git push` 最新代码 → 云机 `git pull`；② `.env` 密钥安全注入；③ 单测全绿；④ `nvidia-smi` 确认卡型；⑤ WandB 登录。
**关机 Checklist**：① 确认 Checkpoint 与日志已下载回本地；② 存量数据落盘（拒绝只存在云盘）；③ 实例销毁/归零计费；④ 把花费记进第 6.5 节表 5。

### 6.3.4 `★` 上云军规（浓缩 5 条）

1. 本地单测 100% 过再上云；
2. 长训一律 `tmux`，每 25–50 step 持久化 Checkpoint 与验证日志；
3. 正式 GRPO 前必做 `total_steps=3` Dry-run，盯 GPU 利用率、`loss_mask` 0/1 占比、显存余量（留 15%）；
4. 挂自动关机：`python train.py && sleep 600 && shutdown -h now`（10 分钟宽限，防半夜空烧卡费）；
5. 评测、绘图、Badcase 复盘下载回本地做，**绝不占着训练卡分析数据**。

### 6.3.5 `◇` 开源与三线简历交付清单

- **开源发布**：代码（含 `envs/`、`eval/`、训练配置）+ 数据配方说明 + `README` + 许可协议 + 复现脚本；
- **Technical Report**：问题背景 → 环境与评测体系 → SFT/RL 方法 → 消融表 → 迁移与 Alignment Tax 结论 → 局限；**所有数字必须来自第 6.5 节实测表**；
- **三线简历**：
  1. **研究线**：算法机制与消融结论（GRPO 变体对比、MI/SNR 坍塌分析）；
  2. **工程线**：离线检索 RRF 微服务（< 5ms）、Colocated HybridFlow 吞吐、成本控制（300–550 元级）；
  3. **应用线**：多轮工具调用 Agent 的评测体系（三层评测 + 5+1 维诊断）与可迁移能力证据（BFCL v3）。

---

## 6.4 `★` 6 道硬止损闸门

```mermaid
flowchart TD
    G1["闸门1: 本地单测不全绿"] -->|"否 → 禁止上云"| STOP1["停: 回本地写单测"]
    G1 -->|"是"| G2["闸门2: loss_mask 验尸未过(双重标签/漏Mask)"] 
    G2 -->|"未过"| STOP2["停: 修 labels 再验 40 token"]
    G2 -->|"已过"| G3["闸门3: 3-step Dry-run 三曲线异常/OOM"]
    G3 -->|"异常"| STOP3["停: 调 max_model_len/显存余量"]
    G3 -->|"正常"| G4["闸门4: WandB MI 与 SNR 双降 或 长度塌缩"]
    G4 -->|"触发"| STOP4["停: 判模板坍塌, 回查 T/KL/难度分布"]
    G4 -->|"未触发"| G5["闸门5: 未挂 tmux 或 未挂 sleep 600 shutdown"]
    G5 -->|"未挂"| STOP5["停: 补挂再启动训练"]
    G5 -->|"已挂"| G6["闸门6: 未做 Alignment Tax 外测 就宣布收官"]
    G6 -->|"否"| STOP6["停: 补 GSM8K/IFEval/BFCL 复测"]
    G6 -->|"是"| RUN["放行: 进入下一阶段"]
```

**闸门含义速记**：1 质量门（本地单测）→ 2 掩码门（Tokenizer 验尸）→ 3 显存/吞吐门（Dry-run）→ 4 训练健康门（MI/SNR）→ 5 断电门（tmux + 自动关机）→ 6 泛化门（Alignment Tax + OOD）。**任一闸门未过，禁止进入下一步。**

---

## 6.5 `★` 我的实测记录填空表

> [!CAUTION]
> 下表**除「Base 3B」行外，全部为 `待实测`**。请勿填写任何估算值、回忆值或他处借来的数字。跑完实验后从云端下载原始报告逐一回填。

### 表 1｜双域主表（三层评测 · 主结果）

| 系统 | 考场 | ID 通过率 | ID F1 | OOD 通过率 | OOD F1 | 备注 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Base 3B**（`Qwen/Qwen2.5-3B-Instruct`） | B（考场 B） | **55.56%** | **0.8265** | **6.67%** | **0.4020** | 已实测 |
| Base 3B | A（考场 A） | **25.00%** | **0.2500** | **12.50%** | **0.1250** | ID 零瑕疵率 **12.50%** |
| 3B-SFT（主线） | B | 待实测 | 待实测 | 待实测 | 待实测 | — |
| 3B-SFT | A | 待实测 | 待实测 | 待实测 | 待实测 | — |
| 3B-GRPO（Phase 3） | B | 待实测 | 待实测 | 待实测 | 待实测 | — |
| 3B-GRPO | A | 待实测 | 待实测 | 待实测 | 待实测 | — |
| 7B 旗舰（Phase 5） | B | 待实测 | 待实测 | 待实测 | 待实测 | — |
| 7B 旗舰 | A | 待实测 | 待实测 | 待实测 | 待实测 | — |
| **BFCL v3 Multi-Turn**（Base 3B，AST 样例口径） | 第三方 | **50.00%** | — | — | — | 样例口径，非全量 |

### 表 2｜Alignment Tax 外测表（防底座能力被压坏）

| 系统 | GSM8K | IFEval（样例） | BFCL-AST（样例） | BFCL v3 全量 | 结论 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Base 3B** | **65.00%** | **100.00%** | **50.00%** | 待实测 | 已实测（样例口径） |
| 3B-SFT | 待实测 | 待实测 | 待实测 | 待实测 | — |
| 3B-SFT + Masking | 待实测 | 待实测 | 待实测 | 待实测 | — |
| 3B-GRPO | 待实测 | 待实测 | 待实测 | 待实测 | — |
| 7B 旗舰 | 待实测 | 待实测 | 待实测 | 待实测 | — |

### 表 3｜五大 RL 算法消融表（同数据 / 同 seed / 同 step 预算）

| 算法 | ID 通过率 | OOD 通过率 | 有效组占比 | 熵（末步） | MI | SNR | 训练时长 | 备注 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Vanilla GRPO | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 | baseline |
| Dr.GRPO | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 | 去 std/长度偏置 |
| DAPO | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 | Clip-Higher 等四项 |
| GSPO | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 | 序列级 ratio |
| GiGPO | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 | 步级优势 |

### 表 4｜数据配方与 Reward 门控消融表

| 配方 / 门控项 | ID 通过率 | OOD 通过率 | 格式合法率 | 无效调用率 | 错误自恢复率 | 结论 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| SFT 全量（1–2 Epoch） | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 | 对照基线 |
| − 自恢复轨迹（去掉 15%–20% 自恢复样本） | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 | — |
| LIMO 少即是多 | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 | — |
| DPO 替代在线 RL | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 | Plan B |
| Reward 门控：加格式门 | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 | — |
| Reward 门控：加副作用违规惩罚 | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 | 考场 B 专属 |

### 表 5｜租卡账本与闸门表

| 窗口 | 卡型 | 时长(h) | 实付(元) | 闸门 1–6 是否全过 | Dry-run 峰值显存 | 产出物已拉回本地 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| W1 采样/SFT | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 | ⬜ |
| W2 3B GRPO 调参 | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 | ⬜ |
| W3 五大 RL 消融 | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 | ⬜ |
| W4 7B 放大 | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 | ⬜ |
| **合计（预算区间 300–550 元）** | — | 待实测 | 待实测 | — | — | — |

---

## 6.6 Takeaways（4 条）

1. **先通链路，再谈规模**：50 条样本跑通「采样 → 清洗 → Mask 验尸 → 1 step SFT」的价值，远大于先租 80G 卡闷头开跑。
2. **Mask 验尸是本项目的生死线**：`role="tool"` 双重 `<tool_response>` 与漏 Mask 这类静默 bug，只有逐 token 打印 `labels != -100` 才抓得住；Observation Masking 一旦失效，模型学的是背语料而非策略。
3. **RL 的燃料是「有效组」**：`T=1.0, G=8` 下必须做混合组体检；训练中以 **MI + SNR 双降 + 长度塌缩** 作为模板坍塌的停机判据，而不是只看 reward。
4. **成本纪律即研究能力**：本地单测 → `tmux` + 3-step Dry-run → `sleep 600 && shutdown -h now`，六道闸门一关就能把租卡成本压进 300–550 元区间；同时**未实测一律写 `待实测`**，是技术报告可信度的底线。

### 自测题

**Q6-1** `★` 为什么 SFT 必须做逐 token 的 `labels` 验尸？`role="tool"` 的双重 `<tool_response>` 会造成什么后果？
<details><summary>提示</summary>想想「模型学会自己扮演环境」与「训练/推理分布不一致」，以及单条消息 `apply_chat_template` 的自动包裹行为。</details>

**Q6-2** `★` 什么现象组合可以直接判定发生了模板坍塌？此时奖励曲线可能是什么样子，为什么不能只看 reward 决定停不停？
<details><summary>提示</summary>看 MI、SNR、输出长度三者；参考模型学会投机套路时「奖励涨、泛化死」的情形。</details>

**Q6-3** `◆` DAPO 相对 Vanilla GRPO 的最小必要改动有哪几项？为什么去掉 std 缩放（Dr.GRPO）会影响长短样本的权重？
<details><summary>提示</summary>Clip-Higher、动态采样丢弃全对/全错组、Token-Level Loss、超长奖励整形；std 随样本本身波动大小变化。</details>

**Q6-4** `★` 上云前必须过哪 6 道闸门？如果你在 3-step Dry-run 看到显存余量只剩 5%，应该怎么办？
<details><summary>提示</summary>对照 6.4 的 Mermaid 流程图；15% 余量是长轨迹防 OOM 的红线，调 `max_model_len` / 批大小 / 激活重算。</details>

---

[← 总导航](00_README.md) · [第 8 章精解（答案与面试深挖）](08_interview_and_answers.md) · [下一章：第 7 章｜Debug 手册](07_debug_playbook.md)
