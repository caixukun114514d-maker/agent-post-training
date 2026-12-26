# 多轮 Agent 后训练本机实战排障复盘手册（STAR 工程实录）

> **环境**：`NVIDIA GeForce RTX 5070 12GB`（Windows + `torch 2.14.1+cu130`）｜**基座模型**：`Qwen/Qwen3-4B-Instruct-2507`  
> **原则**：本文所有显存数值、Logit 探针、轨迹摘录、耗时与指标均来自本仓库真实运行日志与 Git 提交记录，零事后杜撰。

---

## 复盘 1：Qwen3 151K 词表 `lm_head` Logits 显存爆炸与 WDDM 换页降速（`11.87 GB → 6.42 GB`）

- **Situation（现象）**：在 RTX 5070 12GB 上启动 4-bit QLoRA SFT（`max_length=3584`）时，显存瞬时飙升至 **`11.87 GB / 12.2 GB`**，触发 `1.68 GB` OOM 告警并引发 Windows WDDM 共享内存换页，单步训练耗时从 `~40s` 断崖退化至 **`579s/step`**。
- **Task（目标）**：在不牺牲数学等价性、不截断多轮长轨迹（保持 `max_length=3584`）且允许 `lm_head` 参与 LoRA 训练的前提下，将 SFT / SimPO / RL 峰值显存压至安全水位（`< 8 GB`）。
- **Action（根因定位与修复）**：
  1. **根因定位**：Qwen3 词表高达 `V = 151,936`。标准 `model(input_ids).logits.contiguous()` + `F.cross_entropy()` 会在单次前向中同时物化整段 `fp32` logits 张量（`3584 × 151,936 × 4B ≈ 2.18 GB`），再叠加 `.contiguous()` 副本与反向梯度副本，瞬态显存消耗逼近 **`7 GB`**。
  2. **核心实现**：在 [`src/agent_posttrain/harness/memory_efficient_loss.py`](../src/agent_posttrain/harness/memory_efficient_loss.py) 中实现严格数学等价的分块损失函数（commit `6bcedcd`）：
     - 先仅运行 `base_model`（不含 `lm_head`）获得 `hidden_states`；
     - 对有效监督 token 按 `chunk_size = 256` 切块，逐块送入 `lm_head` 计算 `cross_entropy` 并用自定义 `torch.autograd` 显式累加 `hidden_states.grad` 与 `lm_head` LoRA 参数梯度，单块瞬态 logits 仅 **`~155 MB`**；
     - 同样为 SimPO 与在线 RL 的 `old_lp / new_lp` 提供 `chunked_masked_token_logprobs` 分块实现。
  3. **数值等价单测**：在 [`tests/test_memory_efficient_loss.py`](../tests/test_memory_efficient_loss.py) 中对比全量 logits 与分块反向的 loss 及所有参数梯度，误差 `< 1e-5` 全部通过。
- **Result（实测结果）**：
  - `qwen3_4b_sft_main`（监督比 `23.11%`）：峰值显存 **`11.87 GB → 6.42 GB`**，零 OOM，总耗时仅 `678.5s`（`~10.6s/step`）；
  - `qwen3_4b_sft_nomask`（监督比 `100%` 全序列算 loss）：峰值显存仅 **`6.46 GB`**，彻底消除 WDDM 换页。

---

## 复盘 2：Non-Thinking 基座 `<think>` 强抑制与 `lm_head` 共线性导致 SFT 崩盘至 `10%`

- **Situation（现象）**：首版 QLoRA SFT（v0，遵循常规做法仅微调 Attention/MLP、冻结 `lm_head`）的 Train Loss 顺利降至 `0.23`，但在真实多轮考场评测中 **`Pass@1` 从基座的 `80.0%` 暴跌至 `10.0%`**。轨迹验尸发现模型在每轮开头把思考过程写进了 `<tool_call>思考文本...</tool_call>`，触发解析器 JSON 报错死循环。
- **Task（目标）**：定位为何 Train Loss 极低却在推理时把 `<think>` 误生成为 `<tool_call>`，并在不引入任何推理期 prefill 作弊的前提下彻底修复。
- **Action（探针诊断与阶梯消融）**：
  1. **词表与 Embedding 几何探针**：
     - 与 Qwen2.5（将 `<think>` 拆成 3 个子词）不同，`Qwen3-4B-Instruct-2507` 将 `<think>`（`151667`）、`</think>`（`151668`）、`<tool_call>`（`151657`）、`</tool_call>`（`151658`）全部注册为单一 Added Special Token。
     - 计算 `lm_head` 输出向量余弦相似度惊人地发现：**`cos(<think>, <tool_call>) = 0.9119`**、**`cos(</think>, </tool_call>) = 0.9246`**！
     - 同时因为 `2507-Instruct` 是官方 Non-Thinking 变体，在首 token 位置对 `<think>` 施加了 **`-11.57`** 的强烈 logit 抑制（`<think> = 11.31` vs `<tool_call> = 22.88`）。冻结 `lm_head` 时，仅靠主干 LoRA 改变 hidden state 会几乎等比例同时抬高这对余弦 `0.912` 的共线向量，始终无法翻转 argmax！
  2. **修复方案**：在 [`scripts/train_local_sft.py`](../scripts/train_local_sft.py) 新增 `--include-lm-head true`、`--lm-head-lr-mult 3.0`（分组差异化学习率）与 `--think-tag-weight 15.0`（仅对 `<think>`/`</think>` 边界 token 加权）（commits `16dae24`, `9c82fd3`）。
- **Result（四阶段受控实测推进）**：

| 版本 | 策略变更 | 首 token `<think>` Logit | 首 token 竞品 Logit | 净差 Margin | 6 题快验 Pass@1 / 格式合法率 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `Base` | 官方权重 | `11.31` | `22.88` (`<tool_call>`) | `-11.57` | `80.0%` (60题) / `0.0%` |
| `SFT-v0` | 冻结 `lm_head`, 32 步 | `14.19` | `20.50` (`<tool_call>`) | `-6.31` | `10.0%` / 崩盘 |
| `SFT-v1` | `lm_head` LoRA 1×LR, `w=10`, 32 步 | `20.62` | `20.75` (`</think>`) | `-0.13` | `83.3%` (5/6) |
| **`SFT-v2 (Main)`** | **`lm_head` LoRA 3×LR, `w=15`, 64 步** | **`21.88`** | **`7.78` (`<tool_call>`)** | **`+14.10`** | **`100.0%` (6/6) / `100.0%`** |

全量 60 题 ToolSandbox-ID 正式评测：`Pass@1 = 100.0%`、`Format Valid = 100.0%`、`Error Recovery = 100.0%`，全程零 prefill。

---

## 复盘 3：小样本观察掩码悖论、`python_calc(0)` 死循环与 OOD Schema 隐式接地

- **Situation（现象）**：在受控消融 `sft_main`（128 条，Observation Mask=ON）vs `sft_nomask`（128 条，Mask=OFF）中，出现了两个极具学术价值的反直觉结果：
  1. `sft_nomask` 在 ToolSandbox-OOD 上拿到 **`100.0% (45/45)`**，显著领先 `sft_main` 的 **`77.8% (35/45)`**；
  2. `sft_main` 在 Research-ID 上重复调用率飙升至 **`35.5%`**（`12/30` 题打满 8 轮失败），而 `sft_nomask`（`2.9%`）与从 `sft_main` 继续训 20 步的 `simpo`（**`0.0%`**）均未出现此现象。
- **Task（目标）**：通过原始轨迹取证查清两个现象的精确机理，避免盲信“教条式结论”。
- **Action（逐条轨迹取证）**：
  1. **止停符与角色串台审计**：检查 `sft_nomask` 全部 4 项基准共 `627` 轮模型回复（`470` 轮工具调用 + `157` 轮最终作答），确认 **`0` 次伪造 `<tool_response>`**，且 **`100.0%`** 在 `</tool_call>` 或 `</answer>` 后以 `<|im_end|>` 干净截断（无拖尾字符）。说明在 2-epoch 小学习率 QLoRA 下，Qwen3 强预训练 ChatML 边界先验足以维持角色隔离。
  2. **OOD SQL 失败取证（World-Model / Schema Grounding）**：`sft_main` 在 ToolSandbox-OOD 失败的 `10/45` 题 **100% 集中在 `ood_readonly_sql_audit`**（从未见过的 `query_readonly_sql` 工具）。`sft_main` 将库存字段猜成不存在的 `products.inventory` 报错放弃；而 `sft_nomask` 在首轮即准确写出 **`SELECT product_id FROM products WHERE stock < 5`**！原因在于字段名 `"stock"` 在训练集中高频出现在 `<tool_response>` 观察 JSON 中——`sft_nomask` 对观察区算 CE Loss 无意中完成了**环境 Schema 世界模型接地**，且 `100%` vs `23.11%` 的监督覆盖率使单 token 有效梯度稀释了 **`4.3×`**，与 NeurIPS 2024 *Instruction Tuning With Loss Over Instructions* 的小样本流形正则结论高度一致。
  3. **Research `python_calc(0)` 死循环取证**：`sft_main` 在 Research-ID（`12/12`）与 Research-OOD（`8/8`）的 **100% `max_turns_reached` 失败**均为同一病症——模型在 `<think>` 内已经推出完全正确的最终答案，却在 `</think>` 后的下一 token 输出了单 token 特殊符 `<tool_call>`（`151657`）而非多 token `<answer>`，随后被迫补出无意义的 **`{"name": "python_calc", "arguments": {"expression": "0"}}`** 直至耗尽 8 轮！根因正是 `23.11%` 掩码下 `4.3×` 有效梯度叠加 `lm_head` `3×` LR，使高频出现的 `<tool_call>` 在英文多跳分布上轻微过拟合压过 `<answer>`。
- **Result（工程启示与后续修复）**：
  - **离线偏好对齐验证**：在 `sft_main` 之上仅用 38 对偏好样本跑 20 步 **SimPO**，立刻把 Research 重复调用率从 **`35.5% → 0.0%`**（`max_turns_reached` 从 `12/30 → 1/30`），Research-ID/OOD 分别跃升至 `50.0% / 63.3%`；但同时离线 ID 偏好对引发 off-policy 漂移，使 ToolSandbox-OOD 从 `77.8%` 回落至 `57.8%`——这正是需要进入 **Stage 5 在线多轮 RLVR** 的标准动机。
  - **关键边界**：小样本 SFT 中观察区 Loss 可起正则与 Schema 接地作用，但**在线 RL 阶段仍必须严格开启 Observation Masking**（环境返回的 token 不是策略采样动作，若不掩码会破坏重要性采样比率 $\rho_t$ 与策略梯度无偏性）。

---

## 复盘 4：在线多轮 RL 工程陷阱——Dropout 比率失真、Rollout 3× 加速与 GSPO 窄信任域自锁

- **Situation（现象）**：
  1. 早期代码审核发现 LoRA 默认 `dropout=0.05` 会导致在线 RL 中 `old_logprobs`（`model.eval()`）与首次更新前 `new_logprobs`（`model.train()`）不相等；
  2. 串行逐条 Rollout + `gradient_checkpointing` 常驻导致单算法 6 步 RL 预计耗时超 **`60 分钟`**，5 大算法串联将超过 5 小时。
- **Task（目标）**：消除 `old_lp != new_lp` 数值污染，并将单算法多轮在线 RL 训练提速 3 倍以上，确保五大现代 RLVR 算法在同源配置下公平跑完。
- **Action（针对性优化）**：
  1. **关闭 RL 阶段全网 Dropout**（commit `e870cb8`）：遍历模型将所有 `nn.Dropout.p = 0.0`，确保未更新前 `ratio = exp(new_lp - old_lp) ≡ 1.0000`，避免 GSPO 的超窄裁剪区间 `[3e-4, 4e-4]` 被随机 Dropout 噪声误裁。
  2. **Rollout / Backward 阶段分离显存模式**（commit `cf9ae5b`）：Rollout 前调用 `gradient_checkpointing_disable()` + `use_cache=True` 恢复 KV-Cache；策略更新前再切回 `gradient_checkpointing_enable()` + `use_cache=False`。
  3. **左填充组内并行批生成 `bs = G = 4`**（commit `22a4fbe`）：将每道题的 `G=4` 条多轮环境会话封装为有状态 `Session` 列表，每轮对所有未结束会话做一次左填充批推理 `_generate_batch_turns`。
- **Result（实测加速与算法行为验证）**：
  - 5 大算法（`GRPO / Dr.GRPO / DAPO / GSPO / GiGPO`）同源 `seed=2026` 串联实训全部在 **`1h40m43s`** 内 0 报错跑通（单算法 **`16.4–21.6 分钟`**，提速 **`~3×`**）；
  - **真实观测到 DAPO Dynamic Sampling 生效**：Step 3 遇到 `zero_std_group_ratio = 1.0` 全对零梯度组时，DAPO 自动跳过无效反向传播（`skipped_zero_grad: true`），总耗时 `985.1s` 比 Vanilla GRPO（`1273.9s`）直接省算力 **`22.7%`**；
  - **真实观测到 Dr.GRPO 梯度方差抑制**：去除组内 `/std` 并改用常数分母后，`grad_norm` 稳定在 `0.035–0.074`，比 GRPO（`0.141–0.371`）低约 **`5×`**；
  - **真实观测到 GSPO 序列级超窄信任域行为**：在 `ppo_epochs=2` 下，Epoch 1 以 `s_i = 1.0` 完成无裁剪更新，Epoch 2 序列级几何平均比率偏离超过 `4e-4` 触发 100% 裁剪（两轮均值 `clip_frac = 0.50`，末轮 `grad_norm = 0.0`），无需外挂 KL 惩罚即自动阻止第二轮 off-policy 过冲。

---

## 复盘 5：跨平台与数据卫生排障速查（FAISS 中文路径 / 双重 `<tool_response>` / bf16 LoRA 融合）

| 问题编号 | 现象与报错 | 根因 | 落地修复与验证 |
| :--- | :--- | :--- | :--- |
| **5A** | Windows 中文路径下 `faiss.write_index` / `read_index` 直接 C++ 崩溃 | FAISS 底层 C++ `fopen` 不兼容 UTF-8 中文目录（`学习`） | [`dense.py`](../src/agent_posttrain/envs/research/dense.py) 改用 `faiss.serialize_index` / `deserialize_index` + Python `Path.write_bytes`/`read_bytes`，72.27 MB 索引稳定加载 |
| **5B** | Qwen ChatML 模板出现 `<tool_response><tool_response>...` 双重嵌套 | 将已含 `<tool_response>` 标签的观察消息以 `role="tool"` 喂入 `apply_chat_template` | SFT 导出强制统一 `--sft-tool-role user`，并在 [`mask_autopsy.py`](../src/agent_posttrain/harness/mask_autopsy.py) 写死 `no_double_tool_response` 硬断言（30/30 实测通过） |
| **5C** | bf16 评测挂载未融合 `lm_head` LoRA 推理降速 3×，直接 `merge_and_unload()` 存在权重绑定风险 | Qwen3 `tie_word_embeddings=True` 共享 `embed_tokens` 与 `lm_head` 权重 | [`local_hf.py`](../src/agent_posttrain/backends/local_hf.py) 在非 4-bit 模式下先 `lm_head.weight.clone()` 安全解绑再 `merge_and_unload()`，并加 `78%` VRAM 水位 `empty_cache()` 守护，评测稳定提速至 `~25.6 tok/s` |

---

## 复盘 6：Colab Pro L4 云端迁移——`1.41 GiB` 无损瘦身、`bs=12` `4.7×` 批推理加速、1-Prompt-15-Seeds OOD 方差取证与临时 VM 持久化教训

- **Situation（现象）**：
  1. 本机 RTX 5070 12GB 串联评测 5 大 RLVR 模型时，首模 `qwen3_4b_rl_grpo` 仅 `ToolSandbox-ID`（`22.9 min` @ `22.3 tok/s`）与 `ToolSandbox-OOD`（`24.1 min` @ `24.6 tok/s`）即耗去 `47.0 min`，进入 `Research-ID` 后因无逐块进度输出且总时长超 `52 min` 被迫取消并迁移至 Google Colab Pro GPU；
  2. 本机 5 个 RLVR checkpoint 原始总磁盘占用达 **`8.62 GB`**（每个 `final/` 达 `1,765.58 MB`），超过 GitHub Release 单资产 `2 GiB` 上限；
  3. 初次迁上 Colab Pro L4（`22.5 GB` VRAM）后，`bs=1` 串行解码受限于 L4 `300 GB/s` HBM 带宽（仅 `~22 tok/s`，显存占用仅 `10.6 / 22.5 GB`），5 模预计总耗时 `6.5–7.5 h`，面临超时断连风险；
  4. `qwen3_4b_rl_grpo` 在 Colab L4 测得 `ToolSandbox-OOD = 71.11%`（高于本机取消前录得的 `35.56%`），需立即做数值等价性取证排除实现 Bug；
  5. 全部 5 模在 Colab L4 零报错跑通后，因会话采用无 Drive OAuth 弹窗模式，末尾手工浏览器下载 `colab_results_stage5b.zip` 超时恰逢 Colab 回收空闲 VM，原始 RLVR 轨迹 JSONL 未回落本地磁盘（仅实时捕获全部 5 份完整 `SUITE_SUMMARY.md` 成绩单）。
- **Task（目标）**：在保持 **100% Phase 2 统一尺子等价**（Greedy `T=0.0`、`max_tokens=768`、`max_turns=8`、无 prefill、stop=`["<tool_response>"]`）的前提下，解决云端传输体积、多轮解码吞吐、跨 GPU 架构数值审计与断连防丢问题。
- **Action（根因定位与工程落地）**：
  1. **6.48× 无损 Adapter 瘦身（`8.62 GB → 1.41 GiB`，commit `d967620`）**：
     - 扫描 `adapter_model.safetensors`（507 个 `F32` 张量，`1,754.68 MB`）定位罪魁祸首：因 `Qwen3-4B` 配置 `tie_word_embeddings=True` 且 `lm_head` 在 `target_modules` 中，PEFT `0.22.0` 自动触发 `save_embedding_layers=True`，把冻结未改动的 `base_model.model.lm_head.base_layer.weight`（`[151936, 2560]` `F32`，**`1,483.75 MB` / `84.6%`**）重复存进了每个 checkpoint；真正训练得到的 504 个主干 LoRA（`252.00 MB`）+ 2 个 `lm_head` LoRA（`18.86 MB`）合计仅 **`270.86 MB`**。
     - CPU 全量比对确认全部 6 个 checkpoint 的 `lm_head.base_layer.weight` 与基座 `model.embed_tokens.weight` 误差严格为 **`0.0`**；合成 `Qwen3ForCausalLM` 合并与非合并双路径测试验证剥离该张量后 **`max_weight_diff = 0.0`、`max_logits_diff = 0.0`**。
     - 在 [`scripts/pack_for_colab.py`](../scripts/pack_for_colab.py) 实现内存流式无损剥离（不修改本地原文件）并将打包副本的 `adapter_config.json` 中 `base_model_name_or_path` 清洗为 `Qwen/Qwen3-4B-Instruct-2507`，将 160 个文件（含 5 个 RLVR 瘦身权重、FAISS 索引、Phase 2 成绩单与单测）压成 **`1,442.70 MB`（`1.41 GiB`）**，直传 GitHub Release `v0.2-colab-eval-bundle`。
  2. **跨平台防御与左填充多轮批推理 `bs=12`（`~4.7×` 加速，commits `d967620`, `8be31ad`）**：
     - 在 [`src/agent_posttrain/backends/local_hf.py`](../src/agent_posttrain/backends/local_hf.py) 中改用 `torch.cuda.is_bf16_supported(including_emulation=False)` 防止 Colab T4（Turing SM 7.5）误走仿真 `bf16`；开启 CUDA `attn_implementation="sdpa"`（带自动降级）；合并前克隆 `lm_head.weight` 并设置 `config.tie_word_embeddings = False` 消除告警；在 [`scripts/run_model_eval_suite.py`](../scripts/run_model_eval_suite.py) 中将 `--dense-device auto` 阈值修正为 `>= 20.0 GB`（L4/A100 走 `cuda`，T4/RTX 5070 走 `cpu`）并新增 `--skip-if-done`。
     - 实现 `LocalTransformersBackend.generate_batch()`（线程安全 `padding_side="left"`、完整 `attention_mask`、与 `generate()` 共享 `_build_gen_kwargs` / `_decode_and_postprocess`、递归 CUDA OOM 半折回退至 `bs=1` 且零重复计费），配合 [`src/agent_posttrain/harness/runner.py`](../src/agent_posttrain/harness/runner.py) 的 `run_episodes_batch()`（早完结任务立即写盘并动态收缩活跃 batch）与 [`scripts/run_external_benchmarks.py`](../scripts/run_external_benchmarks.py) 批量评测外部基准；在 [`colab/run_agent_posttrain_colab.ipynb`](../colab/run_agent_posttrain_colab.ipynb) 加入按显存自动定档 `EVAL_BATCH_SIZE`（A100 `24` / L4 `12` / T4 `4` / CPU `1`）、`_run_stream()` 实时流式输出与 `SYNC_LATEST_CODE_FROM_GIT=True`（1 秒拉取 `origin/main` 代码覆写，免重传 1.41 GiB 权重包）。
     - 在 [`tests/test_local_hf_and_eval_suite.py`](../tests/test_local_hf_and_eval_suite.py) 中新增 8 项 CPU 单元测试，总计 **`50 passed`**，实证 `generate_batch` vs `generate` 逐 token 与统计量完全一致、`batch_size=4` vs `1` 与 `--resume` 零偏差。
  3. **`rl_grpo` ToolSandbox-OOD `35.56% → 71.11%` 跨架构差异取证（确认零 Bug）**：
     - CPU `bfloat16` 等价性校验确认：同一份 `qwen3_4b_rl_grpo/final` 权重在旧版全量合并与新版瘦身+`tie_word_embeddings=False` 合并下 **`max_weight_diff = 0.0`、`max_logits_diff = 0.0`**。
     - 逐模板拆解本地旧日志（`16/45 = 35.56%`）发现：`ood_sql_audit_and_escalation`（15 题）与 `ood_readonly_sql_audit`（15 题）各自在 **15 个数据库种子间共享完全相同的 Turn-0 Prompt**，且工具 Schema 故意省略了列名 `products.stock`。`rl_grpo` 在 Turn-0 对 `p.stock`（继承自父代 `sft_main` `15/15`）与幻觉列名 `available_stock` 处于刀锋近打平状态：RTX 5070（Blackwell SM 12.0, `cu130`, `bs=1`）与 Colab L4（Ada SM 8.9, CUDA 12.x, `sdpa`, `bs=12`）正常的 `bfloat16` 归约序微小差异翻转了该 Turn-0 token，令 `ood_sql_audit_and_escalation` 15 题整批由 `0/15` 翻回 `15/15`（`+33.33%`），总调用从 `208` 轮降至 `146` 轮。因此 Colab L4 评测完全可信，且 5 大 RLVR 算法均在完全一致的 Colab L4 `bf16 + sdpa + bs=12` 栈下公平同台完成；同时也提示 OOD SQL 评测模板后续应增加 Prompt 表面措辞多样性以消除单 token 相关性方差。
  4. **临时 VM 持久化教训与规范**：
     - 为避免无人值守跑全本被 Drive OAuth 弹窗阻塞，本次 Colab 运行保留了 `USE_DRIVE = False`，结果落盘于临时盘 `/content/colab_persist`；全部 5 模跑通后浏览器下载 `colab_results_stage5b.zip` 超时恰遇 VM 回收，导致原始轨迹 JSONL 未能回传。
     - 本仓库严格遵守零杜撰原则：将实时捕获的 5 份完整 `SUITE_SUMMARY.md` 原文指标以 `"provenance": "colab_pro_l4_bs12_verbatim_transcript"` 写入 `outputs/eval/qwen3_4b_rl_*/suite_summary.json` 并如实标注缺失原始轨迹；后续云端长跑规范强制要求开启 `USE_DRIVE = True` 或每完结 1 个模型即通过 `gh release upload` / 对象存储增量持久化。
- **Result（实测结果）**：
  - **云端提速**：Colab Pro L4 上 `bs=12` 将多轮吞吐从 `~22 tok/s` 拉升至 **`~103.4 tok/s`（`~4.7×` 加速）**，显存稳定 `13.4–18.5 / 22.5 GB` 零 OOM，5 大 RLVR 全套 7 项统一基准仅 **`134.6 min`** 零报错完赛（`grpo 1230.2s` / `dr_grpo 1482.6s` / `dapo 1841.1s` / `gspo 1852.9s` / `gigpo 1651.8s`）；
  - **5 大现代 RLVR 同台实测定论**：全部 5 个 RLVR 算法均超越父代 `qwen3_4b_sft_main`（4 域宏平均 `61.9%`）且 `SideEffectViol = 0.0%`、`GSM8K = 95.0%–97.5%` 零遗忘——其中 **`RL-Dr.GRPO`** 以 **`70.0%`** 宏平均（Research-ID/OOD 重复调用率彻底清零至 **`0.0% / 0.0%`**，Research-OOD **`63.3%`**）夺冠，**`RL-GSPO`** 以 **`69.9%`** 宏平均与 **`77.8%`** ToolSandbox-OOD 零漂移居次，**`RL-GiGPO`** 以 **`68.1%`** 宏平均与 `1.0% / 2.5%` 极低重复率位列第三。
