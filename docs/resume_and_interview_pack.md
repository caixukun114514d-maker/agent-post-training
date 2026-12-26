# 多轮 Agent 后训练项目：简历模板与资深面试官深度追问手册

> **适用岗位**：大模型后训练算法实习生（Post-Training / RLHF / RLVR）｜AI Agent 算法与工程实习生  
> **数据原则**：本文所有指标、显存数值、Logit 探针、训练曲线与耗时均 100% 源自本仓库真实实测落盘（Phase 2 本机 RTX 5070 12GB + Stage 5B Colab Pro L4 22.5GB，统一标尺 `Greedy T=0.0`、`max_tokens=768`、`max_turns=8`、零 prefill、`50/50` 单测通过），零虚构。

---

## 一、10 模型统一 7 项基准实测速查卡（面试速背）

| 阶段 / 模型 | 评测硬件与模式 | TS-ID (60) | TS-OOD (45) | Res-ID (30) | Res-OOD (30) | **4 域均值** | Res-ID 重复率 | Res-OOD 重复率 | GSM8K (40) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen3_4b_base` | RTX 5070 `bf16` | `80.00%` | `46.67%` | `16.67%` | `13.33%` | `39.17%` | `0.00%` | `0.00%` | `97.50%` |
| `qwen3_4b_sft_raw` (254 未筛选) | RTX 5070 `bf16` | `90.00%` | `55.56%` | `53.33%` | `60.00%` | `64.72%` | `3.12%` | `3.96%` | `97.50%` |
| `qwen3_4b_sft_main` (128 RFT + Mask) | RTX 5070 `bf16` | `100.00%` | `77.78%` | `30.00%` | `40.00%` | `61.94%` | `35.54%` | `16.05%` | `95.00%` |
| `qwen3_4b_sft_nomask` (128 无掩码消融) | RTX 5070 `bf16` | `100.00%` | **`100.00%`** | `50.00%` | **`66.67%`** | **`79.17%`** | `2.94%` | `1.69%` | `97.50%` |
| `qwen3_4b_simpo` (38 对离线偏好) | RTX 5070 `bf16` | `98.33%` | `57.78%` | `50.00%` | `63.33%` | `67.36%` | `0.00%` | `0.00%` | `97.50%` |
| `qwen3_4b_rl_grpo` (6 步在线 RL) | Colab L4 `bs=12` | `100.00%` | `71.11%` | `46.67%` | `50.00%` | `66.94%` | `20.31%` | `9.02%` | `95.00%` |
| **`qwen3_4b_rl_dr_grpo`** 🏆 (#1 RLVR) | Colab L4 `bs=12` | **`100.00%`** | `66.67%` | **`50.00%`** | **`63.33%`** | **`70.00%`** | **`0.00%`** | **`0.00%`** | **`97.50%`** |
| `qwen3_4b_rl_dapo` (6 步在线 RL) | Colab L4 `bs=12` | `100.00%` | `51.11%` | `46.67%` | `56.67%` | `63.61%` | `18.18%` | `14.37%` | `97.50%` |
| **`qwen3_4b_rl_gspo`** 🥈 (#2 RLVR / OOD 冠军) | Colab L4 `bs=12` | `98.33%` | **`77.78%`** | **`50.00%`** | `53.33%` | **`69.86%`** | `13.01%` | `11.68%` | `97.50%` |
| **`qwen3_4b_rl_gigpo`** 🥉 (#3 RLVR) | Colab L4 `bs=12` | **`100.00%`** | `68.89%` | **`50.00%`** | `53.33%` | **`68.06%`** | **`0.98%`** | **`2.48%`** | `97.50%` |

> **关键补充数字**：全 10 个模型 ToolSandbox-ID / ToolSandbox-OOD 副作用违规率均为 **`0.00%`**；全部 5 个 RLVR 模型 IFEval 均 **`100.00%` (2/2)**、BFCL-AST 均 **`50.00%` (1/2)**、GSM8K 均维持 **`95.00%–97.50%`**（零对齐税）。

---

## 二、双赛道简历写法（可直接复制微调）

### Track A：大模型后训练算法实习生（Post-Training / RLHF / RLVR）

**多轮工具调用与深度检索 Agent 后训练全链路实战（基于 Qwen3-4B-Instruct-2507）**｜独立作者｜`PyTorch / PEFT / FAISS / SQLite / Colab L4`

- **双域可验证环境与数据飞轮**：从零构建电商售后 SQLite 确定性状态沙箱（8 工具 + 副作用守卫 + 瞬态故障注入）与 24,668 篇多跳 Deep Research 混合检索环境（BM25 + `bge-base-en-v1.5` FAISS RRF + AST 安全计算器）；经拒绝采样（RFT）与错误自恢复门控筛选 128 条双域高质量轨迹（0 评测集泄露）与 38 对离线偏好对，统一 7 项基准（ID/OOD + GSM8K/IFEval/BFCL）以 `Greedy T=0.0` 零 prefill 标尺完成 10 组受控消融。
- **Non-Thinking 基座 `<think>` 强抑制根因定位与修复**：通过词表几何探针定位 `Qwen3-4B-Instruct-2507` 将 `<think>` 与 `<tool_call>` 注册为单 token 且 `lm_head` 输出向量余弦高达 **`0.9119`**、首 token 净差 **`-11.57`**，导致常规冻结 `lm_head` SFT 考场崩盘至 `10.0%`；设计 `lm_head` 差异化 `3×LR` LoRA + `<think>` 边界 `15×` 损失加权，将首 token 净差逆转至 **`+14.10`**，ToolSandbox-ID `Pass@1` 跃升至 **`100.0%`**（格式合法率 `0% → 100%`）。
- **151K 词表分块损失反向与显存压缩**：针对 Qwen3 `V=151,936` 词表长轨迹（`max_length=3584`）物化全量 `fp32` Logits 触发 `11.87 GB` OOM 与 WDDM 换页降速（`579s/step`），基于自定义 `torch.autograd` 实现严格等价的 `chunked_masked_ce` 与 `chunked_masked_token_logprobs`（梯度误差 `<1e-5`），单卡峰值显存压降至 **`6.42 GB`**（`-45.9%`），提速至 `10.6s/step`。
- **小样本观察掩码消融、SimPO 与五大现代 RLVR 算法同源横评**：从同一 `sft_main`（4 域均值 `61.94%`）出发系统对比 `sft_nomask`、离线 SimPO 与 5 种在线多轮 RLVR 算法（GRPO / Dr.GRPO / DAPO / GSPO / GiGPO）：
  - 实证揭示小样本下 `sft_nomask` 通过观察区 Schema 接地与梯度正则取得 **`79.17%`**（TS-OOD `100.0%`），并给出 SFT 与在线 RL 对 Observation Masking 的理论边界；
  - 证实 SimPO 虽消除 Research 重复调用（`35.54% → 0.00%`）但存在 off-policy OOD 漂移（TS-OOD `77.78% → 57.78%`），而在线 RLVR 全面兼顾多跳增益与防遗忘：**`Dr.GRPO`** 凭去 `/std` 无偏优势取得 4 域均值 **`70.00%`**（+8.06pp vs `sft_main`）、Research 重复率 **`0.00%`**、梯度范数方差降 **`5×`**；**`GSPO`** 凭 `[3e-4, 4e-4]` 序列级信任域以 **`77.78%`** 守住 RLVR 最高 TS-OOD 零漂移（均值 `69.86%`）；**`GiGPO`** 锚点步级优势将 Research 重复率压至 **`0.98% / 2.48%`**（均值 `68.06%`）；**`DAPO`** 实测触发 Dynamic Sampling 跳过零梯度组省算力 **`22.7%`**。
- **跨平台云端加速与可信评测审计**：定位 PEFT `save_embedding_layers` 冗余权重，实现 **`6.48×` bit-exact 适配器瘦身**（5 套适配器 `8.62 GB → 1.41 GiB`，合并后参数/Logits 误差 `0.0`）；实现左填充同步多轮批推理（`bs=12` + 递归 CUDA OOM 折半 + 动态活跃批收缩），在 Colab Pro L4 将吞吐从 `~22 tok/s` 提速至 **`103+ tok/s`（`~4.7×`）**，134.6 分钟零报错跑完 5 套全量 7 项基准。

---

### Track B：AI Agent 算法与工程实习生（Agentic Systems / Evaluation & Infra）

**双域多轮 Agent 沙箱环境、统一评测框架与高吞吐后训练系统（Qwen3-4B）**｜独立作者｜`Python / PyTorch / FastAPI / FAISS / SQLite / pytest`

- **高保真可验证 Agent 环境与反作弊评测基建**：构建面向电商售后事务的 SQLite 内存沙箱（支持订单取消/改址/发券/升级工单、只读 SQL 策略拦截、确定性瞬态故障注入与终态 DB 断言）与 24,668 篇多跳知识库（BM25 + FAISS Dense RRF 混合检索 + AST 白名单安全计算器 + FastAPI 检索微服务）；实现 5+1 维评测指标（Pass@1 / 格式合法率 / 报错自恢复率 / 重复调用率 / 副作用违规率 / 格式作弊拦截率）与全流程 50 项自动化单元测试。
- **端到端后训练提效闭环**：搭建 `Rollout → RFT 质量门控 → 掩码验尸（Autopsy）→ SFT/SimPO/多轮在线 RLVR` 自动化管线，定位并修复 Qwen3 `<think>` 词表共线性抑制、ChatML 双重 `<tool_response>` 嵌套与 `lm_head` 权重绑定污染等工程缺陷，将 `Qwen3-4B` 四域综合通过率从 **`39.17%` 提升至 `70.00%`（Dr.GRPO）/ `79.17%`（SFT-NoMask）**，ToolSandbox-ID 达 **`100.00%`** 且全系副作用违规 **`0.00%`**、GSM8K 保持 **`95.0%–97.5%`**。
- **多轮在线 Rollout 与批量推理性能优化**：通过 Rollout/Backward 阶段显存模式分离（恢复 KV-Cache）、RL 全网关闭 Dropout 保障 `ratio ≡ 1.0000` 与组内左填充批生成将在线 RL 提速 **`~3×`**；在评测端实现同步多轮批量推理引擎（`AgentRunner.run_episodes_batch` + `LocalTransformersBackend.generate_batch`），支持早停会话即时落盘释放句柄与 CUDA OOM 自动递归折半回退，将 Colab L4 推理吞吐从 `22 tok/s` 提升至 **`103+ tok/s`（`~4.7×`）**。
- **跨平台可移植性与可信实验审计**：解决 Windows 中文路径 FAISS 崩溃、Colab T4 Turing `is_bf16_supported(including_emulation=False)` 软仿真陷阱及 `tie_word_embeddings` 融合隐患；实现无损适配器打包（`8.62 GB → 1.41 GiB`）与断点续跑（`--resume --skip-if-done`），并通过 CPU `bf16` 等价性验证与轨迹取证精确定位跨卡 OOD 1-Prompt-15-Seeds 临界翻盘机理。

---

## 三、12 道高频资深面试官深度追问与硬核回答

### Q1：为什么冻结 `lm_head` 的首版 SFT Train Loss 降到 `0.23`，考场 Pass@1 却从 `80.0%` 暴跌至 `10.0%`？不靠 prefill 怎么根治的？
- **结论先行**：核心根因是 **`Qwen3-4B-Instruct-2507` 的 Non-Thinking 先验抑制叠加 `lm_head` 输出向量高共线性**，并非模型没学会推理逻辑。
- **取证数据**（见 [`docs/debug_postmortem.md`](debug_postmortem.md) 复盘 2）：
  1. 词表结构差异：与 Qwen2.5 把 `<think>` 拆为多子词不同，Qwen3 把 `<think>` (`151667`)、`</think>` (`151668`)、`<tool_call>` (`151657`)、`</tool_call>` (`151658`) 全部注册为单一 Added Special Token。
  2. 几何探针：计算 `lm_head` 行向量余弦相似度发现 **`cos(<think>, <tool_call>) = 0.9119`**、**`cos(</think>, </tool_call>) = 0.9246`**；且基座在助手首 token 位置对 `<think>` 的 logit 为 `11.31`，而 `<tool_call>` 高达 `22.88`（净差 **`-11.57`**）。
  3. 机理：冻结 `lm_head` 时，LoRA 只能转动隐藏状态 $h$。由于 $w_{\text{think}}$ 与 $w_{\text{tool\_call}}$ 夹角仅约 $24^\circ$，抬高 $h^\top w_{\text{think}}$ 几乎等比例同时抬高 $h^\top w_{\text{tool\_call}}$（SFT-v0 仅缩小净差至 `-6.31`），导致每轮开头仍被 `<tool_call>` 截胡并把思考正文写进 `<tool_call>` 触发 JSON 解析死循环。
- **修复与四阶消融**：在 [`scripts/train_local_sft.py`](../scripts/train_local_sft.py) 打开 `--include-lm-head true`，对 `lm_head` LoRA 施加 **`3×LR`** 分组学习率，并对 `<think>`/`</think>` 边界 token 施加 **`15×`** 损失加权。首 token 净差从 `-11.57 → -6.31 → -0.13 → +14.10`，ToolSandbox-ID 在**零 prefill** 下从 `10.0%` 恢复至 **`100.0%`**。

---

### Q2：151K 大词表下为什么 4-bit QLoRA 依然会在 12GB 显存 OOM？手写分块 `lm_head` 反向传播如何保证数学等价？
- **显存瓶颈拆解**：Qwen3 词表 $V = 151{,}936$。当多轮轨迹长度 $T = 3584$ 时，标准 `model(input_ids).logits.contiguous()` 物化单个 `fp32` 张量就占 $3584 \times 151{,}936 \times 4\text{B} \approx 2.18\text{ GB}$；叠加 `.contiguous()` 副本与反向梯度副本，单次前反向瞬态显存逼近 **`7 GB`**，总显存冲至 **`11.87 GB / 12.2 GB`**，触发 Windows WDDM 共享内存换页，单步退化到 **`579s/step`**。
- **数学等价实现**（见 [`src/agent_posttrain/harness/memory_efficient_loss.py`](../src/agent_posttrain/harness/memory_efficient_loss.py)）：
  - 先仅执行主干 `base_model` 得到 `hidden_states` $[B, T, D]$，彻底跳过全序列 `lm_head` 投影；
  - 筛选出 `labels != -100` 的有效监督位置（SFT 掩码后仅 `23.11%`），按 `chunk_size = 256` 切块；
  - 对每个块在 `torch.enable_grad()` 下计算 `chunk_logits = lm_head(chunk_h)` 与加权交叉熵（或 RL 用的 `log_softmax`），立刻反向传播累加 `hidden_states.grad` 与 `lm_head` LoRA 参数梯度，并释放 `chunk_logits`（峰值仅 **`~155 MB`**）。
  - 因为交叉熵在 token 维度完全可加，分块和与全量均值在数学上严格等价：[`tests/test_memory_efficient_loss.py`](../tests/test_memory_efficient_loss.py) 验证 loss 与所有参数梯度误差 **`< 1e-5`**。
- **收益**：`sft_main` 峰值显存 **`11.87 GB → 6.42 GB`**，`sft_nomask`（100% token 算 loss）也仅 **`6.46 GB`**，单步恢复至 `~10.6s/step`。

---

### Q3：为什么不开观察掩码的 `sft_nomask` 拿到全榜最高 `79.17%`（TS-OOD `100.0%`），大幅超过 `sft_main`（`61.94%`）？这说明 Observation Masking 是伪命题吗？
- **绝不是伪命题，而是小样本 SFT 与在线 RL 的作用机理存在本质分化**（见 [`docs/case_studies.md`](case_studies.md) 与 [`docs/debug_postmortem.md`](debug_postmortem.md) 复盘 3）：
  1. **OOD Schema 世界模型接地（World-Model Grounding）**：`sft_main` 在 TS-OOD 失败的 `10/45` 题全部集中在 `ood_readonly_sql_audit`——模型把库存字段猜成不存在的 `products.inventory`；而 `sft_nomask` 首轮直接写出 **`WHERE stock < 5`** 拿满 `15/15`。原因是字段名 `"stock"` 在训练集中只高频出现在 `<tool_response>` JSON 里，不开掩码让语言模型顺带建模了环境 Schema 分布。
  2. **隐式梯度正则（对应 NeurIPS 2024 *Instruction Tuning With Loss Over Instructions*）**：`sft_main` 有效监督比仅 `23.11%`，在 128 条小样本 + `lm_head 3×LR` 下，单 assistant token 有效梯度比 `sft_nomask`（`100%` 监督）高 **`4.3×`**，导致高频单 token `<tool_call>` 在英文多跳分布上轻微过拟合压过 `<answer>`（引发 `python_calc(0)` 死循环），而 `sft_nomask` 稀释了该过冲，使 Res-ID 重复率仅 `2.94%` vs `sft_main` `35.54%`。
  3. **为什么没出现角色串台**：审计 `sft_nomask` 全部 `627` 轮输出，`0` 次伪造 `<tool_response>`、`100%` 在 `</tool_call>`/`</answer>` 后被 `<|im_end|>` 截断，说明 Qwen3 在小学习率 LoRA 下具备极强 ChatML 边界先验；但代价可见于外部 IFEval 从 `100%` 降至 `50%`（格式指令泛化略受损）。
  4. **不可逾越的理论红线（在线 RL 必须严开 Mask）**：在 SFT 中不掩码可当作多任务世界模型辅助损失，但在 **在线 RLVR（GRPO/Dr.GRPO/DAPO/GSPO/GiGPO）** 中，`<tool_response>` 是环境转移 $P(o_t \mid s_t, a_t)$ 而非策略动作 $\pi_\theta(a_t \mid s_t)$；若不置零 `response_mask`，重要性采样比率 $\rho_t = \pi_\theta / \pi_{\text{old}}$ 与策略梯度将对环境文本求导，直接破坏无偏性（[`tests/test_rl_algorithms_and_adapter.py`](../tests/test_rl_algorithms_and_adapter.py) 已用零梯度单测锁死）。

---

### Q4：`sft_main` 在 Research 上为什么爆发 `35.54%` 重复调用和 `python_calc(0)` 死循环？为什么 20 步 SimPO 和 6 步 Dr.GRPO 都能治好，却出现不同的 OOD 表现？
- **病灶取证**：在 `sft_main` 的 Research-ID（`12/12` 达上限失败）与 Research-OOD（`8/8`）轨迹中（如 `hotpotqa_dev_id_5adbf0a255429947ff17385a`），模型已在 `<think>` 中推出 100% 正确的最终答案，却在 `</think>` 后输出了单 token `<tool_call>` (`151657`) 而非多 token `<answer>`，随后被迫补出无意义的 **`python_calc({"expression": "0"})`** 直至耗尽 8 轮。
- **为什么 SimPO 能迅速止血却掉 OOD**：
  - 38 对离线偏好对中，chosen 为干净 `<answer>` 收尾、rejected 包含多余轮次与失败探索，SimPO 在 20 步内直接拉大 `</think> → <answer>` 相对 `<tool_call>` 的隐式奖励边际（margin `0.1707 → 0.7605`），立刻将 Research 重复率从 **`35.54% → 0.00%`**，Res-ID/OOD 跃升至 **`50.00% / 63.33%`**。
  - 但这 38 对偏好样本全部来自 **ID 分布（34 ToolSandbox-ID + 4 Research-ID）**，离线 off-policy 优化过度推离初始策略，导致未见过的 ToolSandbox-OOD 从 **`77.78%` 回落至 `57.78%`（`-20.0pp`）**。
- **为什么在线 RLVR 打破权衡**：在线 RL 直接在当前策略采样轨迹上做可验证奖励更新（带 `duplicate_call_penalty=0.08` 与 `max_turn_exceeded_penalty=0.10`），例如 **`Dr.GRPO`** 仅用 6 步就把 Research 重复率同样清零（`0.00% / 0.00%`）、Res-ID/OOD 追平 SimPO（`50.00% / 63.33%`），同时将 TS-ID 拉回 **`100.00%`**、TS-OOD 保持 **`66.67%`**（4 域均值 **`70.00%`** 反超 SimPO `+2.64pp`）。

---

### Q5：请从数学公式和实测结果对比你们实现的五大现代 RLVR 算法（GRPO / Dr.GRPO / DAPO / GSPO / GiGPO）？
所有算法源码位于 [`src/agent_posttrain/rl/algorithms.py`](../src/agent_posttrain/rl/algorithms.py)，均在同源 `sft_main` 起点、`seed=2026`、24 题双域黄金池、`G=4`、6 步下公平对比：

| 算法 | 核心数学改动 | 训练期实测特征 | Colab L4 4 域均值与核心亮点 |
| :--- | :--- | :--- | :--- |
| **Vanilla GRPO** | $A_i = \frac{r_i - \mu_g}{\sigma_g + \epsilon}$，序列均值 `seq_mean`，对称 clip `0.2` | `grad_norm` `0.141–0.371`；高难度/低方差组梯度放大 | `66.94%`（`+5.00pp` vs `sft_main`），Res-ID 仍有 `20.31%` 重复 |
| **Dr.GRPO** (`2503.20783`) | 去除 `/std` 与长度倒数：$A_i = r_i - \mu_g$，常数分母 `1024.0` | `grad_norm` 仅 **`0.035–0.074`**（比 GRPO 低 **`~5×`**），极稳 | 🏆 **`70.00%`**（#1 RLVR），TS-ID `100%`，Res-OOD **`63.33%`**，双 Research 重复率 **`0.00%`** |
| **DAPO** (`2503.14476`) | Clip-Higher `[0.2, 0.28]` + Dynamic Sampling + `token_mean` + Overlong 软罚 | Step 3 触发 `skipped_zero_grad=True`，耗时 `985.1s`（省 **`22.7%`**） | `63.61%`；因小步数下跳过 1/6 步且非对称放宽上界，TS-OOD 回落至 `51.11%`，但 Res-OOD 达 `56.67%` |
| **GSPO** (`2507.18071`) | 序列级 log 几何平均比率 $s_i = \exp\!\left(\frac{1}{|y_i|}\sum_t \Delta\log\pi\right)$，超窄裁剪 `[3e-4, 4e-4]` | `ppo_epochs=2` 时 Epoch 2 触发序列级 100% 裁剪（均值 `clip_frac=0.50`） | 🥈 **`69.86%`**（#2 RLVR），**TS-OOD `77.78%`（RLVR 第一，零漂移）**，Res-ID `50.00%` |
| **GiGPO** (`2505.10978`) | 双层无 Critic 优势 $A(i,t) = w_{\text{ep}} A_{\text{ep}}(i) + w_{\text{step}} A_{\text{step}}(i,t)$（按 `(group_id, anchor)` 分组） | 精确奖惩长多轮中的局部多余动作（如多余 `python_calc(0)`） | 🥉 **`68.06%`**（#3 RLVR），TS-ID `100%`，Res 重复率压至 **`0.98% / 2.48%`** |

- **总结洞察**：在低算力/小样本步数场景下，**低方差无偏更新（Dr.GRPO）** 与 **强信任域约束（GSPO）** 最能兼顾多跳泛化与 OOD 保持；而 **锚点步级信用分配（GiGPO）** 对根治多轮冗余工具调用具有直接针对性。

---

### Q6：在线多轮 RL 中为什么 `old_logprobs` 与更新前 `new_logprobs` 必须严格一致？你们踩过哪些 RL 工程陷阱？
1. **Dropout 导致比率噪声污染**：LoRA 默认 `dropout=0.05`，Rollout 采 `old_lp` 时在 `eval()` 模式，策略更新算 `new_lp` 时在 `train()` 模式，导致未更新前 `ratio = exp(new_lp - old_lp) != 1.0`。对 token 级 `clip=0.2` 会引入噪声，对 **GSPO 序列级超窄区间 `[3e-4, 4e-4]` 更会直接导致 Epoch 1 就全批误裁**！修复：训练启动时遍历模型强制关闭全部 `nn.Dropout.p = 0.0`（commit `e870cb8`），保证首步 `ratio ≡ 1.0000`。
2. **Rollout 阶段误开 Gradient Checkpointing**：`gradient_checkpointing` 会强制禁用 `use_cache`，使自回归多轮生成每吐一个 token 重算全前缀，单算法 6 步耗时超 60 分钟。修复：Rollout 前 `gradient_checkpointing_disable()` + `use_cache=True`，反传前切回 `gradient_checkpointing_enable()` + `use_cache=False`（commit `cf9ae5b`），叠加组内左填充批生成 `bs=G=4`（commit `22a4fbe`），整体提速 **`~3×`**，5 大算法串联 `1h40m43s` 跑完。
3. **Observation Mask 严防环境文本反传**：所有 token/sequence 级 loss 都按 `response_mask` 掩码，并有单测验证修改观察 token 的 logprob 对所有参数梯度严格为 `0.0`。

---

### Q7：DAPO 的 Dynamic Sampling 和 GSPO 的 Epoch-2 `clip_frac=0.50` 怎么解读？后续长程训练该如何调参？
- **DAPO Dynamic Sampling**：当某批内全组轨迹奖励方差 `std <= 1e-6`（全对或全错）时，组内相对优势全为 0，反传只有显存/时间开销而无有效梯度。实训中 DAPO 在 Step 3 观测到 `zero_std_group_ratio = 1.0` 并触发 `skipped_zero_grad=True`，单算法耗时 **`985.1s`** 比 Vanilla GRPO（`1273.9s`）直省 **`22.7%`**。工程上长程训练应配合**动态补充采样缓冲池**（resample 直到凑够非零方差组），避免有效更新步数缩水。
- **GSPO 序列级超窄信任域**：GSPO 论文默认序列级裁剪为 `[3e-4, 4e-4]`（比 token 级小 3 个数量级），因为序列几何平均比率对策略偏移极度敏感。在 `ppo_epochs=2`、`lr=1.2e-5` 下，Epoch 1 以 `s_i = 1.0` 更新一次后，Epoch 2 序列比率即略微越出 `4e-4` 被全部裁剪（`clip_frac=0.50`，末轮 `grad_norm=0.0`），无需外挂 KL 惩罚即自动实现“单步保守信任域”，这也解释了 GSPO 拿到 **RLVR 最高 TS-OOD `77.78%`**。若要进一步释放多轮探索，可将 `lr` 微调至 `5e-6` 或设置 `ppo_epochs=1` + 更多在线 step。

---

### Q8：你们的 Verifiable Reward 如何防范 Reward Hacking？
代码位于 [`src/agent_posttrain/rewards/verifiable.py`](../src/agent_posttrain/rewards/verifiable.py) 与 [`configs/protocol.yaml`](../configs/protocol.yaml)：
1. **格式奖励门控（防瞎猜白嫖格式分）**：支持 `format_bonus_mode = require_positive_outcome`（默认）与 `require_success`。如果模型不查工具直接输出合法 `<think>...</think><answer>胡猜</answer>` 导致 `outcome == 0`，格式加分 `+0.15` 被硬门控清零并记入 `format_hacking_gated_rate` 诊断指标。
2. **副作用守卫（防越权改库）**：每个 SQLite 任务声明 `allowed_modified_tables` 白名单，只读巡检任务严禁修改任何表；若误调 `issue_coupon` 等写工具，直接判终态失败并计入 `side_effect_violation_rate`（实测全部 10 模型均 `0.00%`）。
3. **重复与非法调用惩罚 + 瞬态故障豁免**：参数键序无关签名 `make_call_signature` 统计重复调用（`-0.08/次`）与非法调用（`-0.05/次`），设总惩罚封顶 `max_penalty_cap=0.35` 防止负奖励爆炸；**特别对 `TRANSIENT_SERVICE_UNAVAILABLE` 豁免不计入已调用签名集**，确保模型合规重试瞬态故障不被误罚。

---

### Q9：单卡评测如何从本机 52 分钟卡死（`~22 tok/s`）优化到 Colab L4 `103+ tok/s`（`~4.7×` 加速），且保证 Greedy `T=0.0` 数学等价与永不 OOM？
1. **根因诊断**：本机 RTX 5070 12GB 评测 `rl_grpo` 实际前两项（TS-ID + TS-OOD）已耗时 47 分钟，进入 Research-ID 跑完 3 题后因无单题日志显得像卡死；核心瓶颈是 **`bs=1` 解码完全受限于显存带宽（memory-bandwidth bound）**，Colab L4 22.5GB 在 `bs=1` 时仅用了 `10.6 GB` 显存、`~22 tok/s`。
2. **同步多轮左填充批量推理**（[`local_hf.py`](../src/agent_posttrain/backends/local_hf.py) + [`harness/runner.py`](../src/agent_posttrain/harness/runner.py) + [`eval/runner.py`](../src/agent_posttrain/eval/runner.py)）：
   - `LocalTransformersBackend.generate_batch()` 使用线程锁保护 `padding_side="left"`（`finally` 还原）、传 `attention_mask` 与 `pad_token_id`、`torch.inference_mode()`、`sdpa`（支持优雅回退），与 `generate()` 共用同一 `_build_gen_kwargs()` 与 `_decode_and_postprocess()`；用 `attention_mask.sum()` 和 `_trim_batch_new_ids()` 剔除早停后补齐的 pad token，使 CPU 合成 `Qwen3ForCausalLM` 批/单输出与 token 统计完全一致。
   - `AgentRunner.run_episodes_batch()` 与 `run_episode()` 共享单源状态机 `_apply_assistant_turn()`：每轮打包活跃会话一次前向，提前答完的会话**立刻关闭独立 SQLite/Env 句柄并落盘 `trajectories.jsonl`**，动态收缩后续轮次活跃批大小。
   - **OOM 永不崩溃**：捕获 `torch.cuda.OutOfMemoryError` / OOM `RuntimeError` 后立刻 `del` 张量 + `gc.collect()` + `empty_cache()`，递归折半拆分至 `bs=1`（单测验证 `[4, 2, 2]` 且零重复计费）。
3. **硬件自适应细节**：用 `torch.cuda.is_bf16_supported(including_emulation=False)` 避开 PyTorch 2.x 在 Colab T4（Turing SM 7.5）上的 bf16 软件仿真 3–5× 降速；`--dense-device auto` 仅在显存 `>= 20 GB`（L4/A100/H100）把 `bge-base-en-v1.5` 放 CUDA，12–16 GB 卡保持 CPU。最终 L4 上 `bs=12` 稳定达到 **`103+ tok/s`**，5 套全量 7 项基准总耗时仅 **`134.6 min`**（`0` 报错）。

---

### Q10：为什么每个 PEFT LoRA 适配器高达 `1.84 GB`？怎么证明瘦身 `6.48×` 绝对无损？`tie_word_embeddings=True` 合并时有什么坑？
- **体积根因**：用 `safetensors` 逐张量审计发现，507 个 F32 张量中，单个 `base_model.model.lm_head.base_layer.weight` (`[151936, 2560]`, F32) 就占 **`1,483.75 MB`（84.6%）**——这是 PEFT 0.22 在 `lm_head` 进入 `target_modules` 且模型 `tie_word_embeddings=True` 时自动开启 `save_embedding_layers=True` 存下的未训练基座副本；而真正训练的 504 个主干 LoRA + 2 个 `lm_head` LoRA (`lora_A`/`lora_B`) 仅 **`270.86 MB`**。
- **无损数学验证**：
  1. 逐元素核对全部 6 个 checkpoint 的 `lm_head.base_layer.weight` 与原基座 `Qwen3-4B-Instruct-2507` `embed_tokens.weight`：`max_abs_diff = 0.0`（所有 5 个 RL 适配器彼此 `torch.equal == True`）。
  2. 在 CPU 合成 `Qwen3ForCausalLM(tie_word_embeddings=True)` 上跑完加载→解绑→`merge_and_unload()`，全量与瘦身适配器对比得 **`max_param_diff = 0.0`、`max_logits_diff = 0.0`**。5 套 RLVR 打包体积从 `8.62 GB` 降至 **`1.41 GiB`**，单个 GitHub Release 资产即可承载。
- **`tie_word_embeddings` 合并陷阱**：Qwen3-4B 默认 `embed_tokens.weight` 与 `lm_head.weight` 共享同一底层内存指针。如果直接 `merge_and_unload()`，原地写入 `lm_head` 会污染输入词嵌入 `embed_tokens`！我们在 [`local_hf.py`](../src/agent_posttrain/backends/local_hf.py) 实现 `_untie_lm_head_if_needed()`：加载适配器前（无论 `bf16`/`fp16` 还是 `4-bit`）先克隆解绑 `lm_head.weight` **并同步将 `config.tie_word_embeddings = False`**，既保住 `embed_tokens` 零污染，又消除了 PEFT `_check_merge_allowed()` 警告。

---

### Q11：同一套 `qwen3_4b_rl_grpo` 权重，为什么本机 RTX 5070 跑 ToolSandbox-OOD 只有 `35.56%`，迁到 Colab L4 变成 `71.11%`？你怎么确认不是代码 Bug 的？
- **两步科学取证（零猜测）**：
  1. **排除权重与代码差异**：在 CPU `bfloat16` 下严格对比旧版 `local_hf.py`（全量 `1.84 GB` 适配器 + `tie_word_embeddings=True`）与新版 `8be31ad`（瘦身适配器 + `_untie_lm_head_if_needed`），测得 **`max_weight_diff = 0.0`、`max_logits_diff = 0.0`**；且核对文件时间戳确认两者评测的是同一时刻（`22:24:09`）保存的完全相同 checkpoint。
  2. **轨迹逐题验尸定位“单提示 15 种子放大效应”**：
     - 统计 `tool_sandbox_test_ood_45.jsonl` 发现，`ood_sql_audit_and_escalation` 和 `ood_readonly_sql_audit` 两个 OOD 模板各自**全部 15 道题共用 1 条逐字相同的 Turn-0 Prompt**（仅底层 SQLite 数据库实例不同）。
     - 在本机 `35.56% (16/45)` 中，`ood_multi_order_selective_ops` 拿到 `15/15`，而 `ood_sql_audit_and_escalation` **全部 `0/15` 失败**（每题 Turn 0 全部猜了 `MIN(available_stock)` 报错放弃），而其父模型 `sft_main` 在同一模板猜 `p.stock` 拿到 **`15/15`**！
     - 因为 `products.stock` 未出现在工具 Schema 中，模型在 Turn 0 对 `stock` vs `available_stock` 处于极接近的临界平局。Blackwell SM 12.0 (`cu130`, `bs=1`) 与 Ada SM 8.9 (Colab L4, CUDA 12.x, `sdpa`, `bs=12`) 之间正常的 `bfloat16` GEMM 归约顺序差异导致 `~1e-3` logit 扰动，把 Turn 0 翻转回 `stock`，瞬间令全部 15 道同提示词任务集体从 `0/15 → 15/15`（`+33.33%`），叠加 `ood_readonly_sql_audit` `+1` 题恰好构成 `16/45 → 32/45 (71.11%)`，调用轮数同步从 `208 → 146`。
- **方法论价值**：既证实 Colab L4 5 大 RLVR 算法在**完全同构的硬件+软件栈**下对比 100% 公平可信，也反过来暴露了评测集设计上的改进点——OOD 模板应采用多样化自然语言 Prompt 避免贪心单点跳变。

---

### Q12：客观来看，本项目当前最大的局限是什么？如果给你 8×A100 100 小时，你会如何做下一阶段迭代？
- **清醒承认 4 个边界**：
  1. **RL 训练步数偏短**：受单卡 12GB 预算限制，Stage 5A 每个 RLVR 算法仅跑 6 步（每步 2 组 × `G=4` = 8 条轨迹，总计 48 条在线轨迹），虽已清晰暴露五大算法的动力学差异与稳定性排序，尚未触及长程 RL（100–300 步）的上限。
  2. **外部 IFEval / BFCL-AST 采样量小**：套件中 GSM8K 跑了 40 题 HF 真实测试集，而 IFEval 与 BFCL-AST 使用的是本地 2 题快验集（`bfcl_cli_guide` 已集成官方全量脚本但未跑满千题）。
  3. **OOD SQL 模板 Prompt 多样性不足**：如 Q11 揭示，15 题共用 1 条 Turn-0 提示词会放大 `bf16` 临界方差，应改写为 15 组异构业务表述。
  4. **Colab 临时 VM 落盘教训**：`USE_DRIVE=False` 时虽完整捕获了 5 份 verbatim 成绩单，但 VM 空闲回收导致原始 RLVR 轨迹 zip 下载超时，后续应强制开启 Google Drive 逐模型同步或每模型结束自动上传私有 Release/OSS。
- **8×A100 下一阶段升级路线**：
  1. **基座升级与冻结 `lm_head` 长程 RL**：从 `sft_nomask` 与 `sft_main` 两个冷启动分支切入，在 `verl` + vLLM/SGLang 异步引擎上将 5 大算法拉长至 100–200 步，并对比 `--freeze-lm-head` 对 OOD 保持的长期收益。
  2. **混合课程与动态重采样**：为 DAPO 加入在线 resample 队列消除零梯度跳过损失；结合 Dr.GRPO 无偏优势 + GiGPO 步级锚点优势构建面向长程多轮工具调用的混合算法。
  3. **评测扩尺**：扩展至全量 GSM8K (1,319)、IFEval (541)、BFCL v3 Multi-Turn 官方评测与 15 异构 Prompt OOD SQL 套件。

---

## 四、3 分钟项目口述讲稿（Elevator Pitch）

> “我独立做了一个基于 `Qwen3-4B-Instruct-2507` 的**多轮工具调用与深度检索 Agent 后训练全栈项目**，完整打通了环境沙箱、RFT 数据飞轮、SFT/SimPO 消融、五大现代在线 RLVR 算法横评和云端高吞吐评测。
>
> 项目包含两个可验证环境：一个是基于内存 SQLite 的电商售后沙箱，带 8 个工具、只读 SQL 守卫和瞬态错误注入；另一个是 24,668 篇多跳 Deep Research 知识库，配 BM25 + FAISS Dense RRF 混合检索和 AST 安全计算器。我们在统一 `Greedy T=0.0`、零 prefill 标尺下评测了 7 项基准、共 10 个模型。
>
> 过程中我们解决了三个很硬核的工程和算法问题：第一，发现 Qwen3 Non-Thinking 基座把 `<think>` 和 `<tool_call>` 做成了余弦 `0.912` 的单 token 共线向量，常规冻结 `lm_head` 的 SFT 考场直接崩到 `10%`；我们用 `lm_head` `3×LR` LoRA 加 `<think>` 边界 `15×` 权重把首 token 净差从 `-11.57` 翻到 `+14.10`，ToolSandbox-ID 零 prefill 达到 `100%`。第二，针对 Qwen3 151K 词表长轨迹 logits 显存爆炸，手写了数学等价的分块 `lm_head` 反向传播，单卡峰值显存从 `11.87 GB` 压到 `6.42 GB`。第三，从同一 SFT 起点系统横向对比了 `sft_nomask`、离线 SimPO 和 GRPO / Dr.GRPO / DAPO / GSPO / GiGPO 五大在线 RL 算法——发现小样本下无掩码 SFT 通过观察区 Schema 接地能拿到 `79.17%`，SimPO 虽消除了多跳 `python_calc(0)` 死循环却导致 TS-OOD 掉 `20` 个点；而在线 RLVR 中 **`Dr.GRPO`** 凭借无偏优势拿到 **`70.00%`** 4 域均值且 Research 重复率归零，**`GSPO`** 凭借 `[3e-4, 4e-4]` 序列级信任域守住了 **`77.78%`** 的最高 OOD 零漂移，全系 GSM8K 维持 `95%–97.5%`、副作用违规 `0%`。
>
> 最后为了把 5 套 RL 模型高效跑完统一评测，我还做了 `6.48×` bit-exact 适配器瘦身（`8.62 GB → 1.41 GiB`）和带 OOM 自动折半的同步多轮左填充批推理（`bs=12`），在 Colab Pro L4 上把吞吐提速近 `4.7×` 到 `103+ tok/s`，并且 50 项自动化单元测试全部通过。”
