# 14 天极速简历冲刺实操手册（预期结果、风险预警与应对预案）

> **文档定位**：本手册是 [execution-roadmap.md](execution-roadmap.md) 的**「14 天极速简历裁剪版」**，面向**同时投递大模型后训练算法实习 & AI Agent 应用/工程实习**的求职目标。  
> **裁剪原则**：锁死 `Qwen2.5-3B-Instruct` 单模型先打穿全链路（Day 12 有余力再扩 7B）；主攻已有完整底座的 **环境 B（`ToolSandboxEnv` SQLite 电商售后沙箱）**，搭配 **外部公开多轮基准（`BFCL v3 Multi-Turn` 轻量接入）** 保证 OOD 公信力；**纯本地写代码、测数据、跑评测，云端按需集中租卡仅两次**。  
> **预期说明**：文中所有“预期指标形态 / 健康参考区间”均为同类 3B 多轮 Agent 后训练实验的**经验监控标尺与异常警戒线**，并非保证达成的数值承诺；实际指标受任务难度、Teacher 质量与超参影响，请严格以本人实测日志为准。

---

## 0. 全局总览与 4 道止损闸门

### 0.1 14 天作战全景表

| 天数 | 阶段 | 核心目标 | 执行环境 | 是否租卡 | 关键里程碑交付物 |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Day 1** | Phase 1 | 单测体检 + 推理后端 + 任务生成器骨架 | 本地 CPU | 否 | `backends/openai_compat.py`、`task_generator.py` |
| **Day 2** | Phase 1 | 批量生成 ID/OOD 数据集 + 5 维评测脚本 | 本地 CPU/GPU | 否 | `data/tool_sandbox/{train,dev_id,test_ood}.jsonl`、`run_eval.py` |
| **Day 3** | Phase 1 | 跑 Base/Teacher 基线 + 接入 BFCL + Badcase 归因 | 本地 RTX 5070 + API | 否 | `baseline_report.md`、`badcase_audit.md`（**闸门 1**） |
| **Day 4** | Phase 2 | Teacher 批量多轮 Rollout + 拒绝采样门禁 | 本地 + API | 否 | `collect_trajectories.py`、初版通过轨迹池 |
| **Day 5** | Phase 2 | 专项补齐 15–20% 报错自恢复轨迹 + 去重质检 | 本地 + API | 否 | `sft_train_v1.jsonl`、数据分布报告 |
| **Day 6** | Phase 2 | Token 级 `loss_mask` 终极验尸 + 训练脚本冒烟 | 本地 | 否 | `verify_sft_mask.py` 报告、SFT 配置入库（**闸门 2**） |
| **Day 7** | Phase 2 | **第 1 次租卡**：主线 SFT + 1 组 SFT 消融 | 云端单卡 24–48G | **是** | `3B-SFT` 与消融权重、Loss 曲线、关机停费 |
| **Day 8** | Phase 2 | 本地全量复测 SFT + 高温采样多样性体检 | 本地 RTX 5070 | 否 | `sft_eval_report.md`、`Pass@8` 多样性报告（**闸门 3**） |
| **Day 9** | Phase 3 | 本地 Mock 跑通 RL Adapter → **第 2 次租卡** Dry-run | 本地 → 云端 1×80G | **是** | `3–5 step` GRPO 冒烟成功（掩码/显存/Reward 正常） |
| **Day 10** | Phase 3 | 正式跑通 `SFT + Multi-Turn GRPO` + 曲线排障 | 云端 1×80G | **是** | GRPO 主曲线、最佳 Checkpoint、异常排查日志（**闸门 4**） |
| **Day 11** | Phase 3 | 补跑 1 组论文机制/算法消融 → 拉回产物立即关机 | 云端 1×80G | **是** | 对照组 Checkpoint & WandB 日志、全量关机停费 |
| **Day 12** | Phase 4 | 全版本模型统一复测出主表（+ 可选 7B 决策点） | 本地为主 | 视进度 | 最终实验总表（ID / OOD / BFCL / 5 维指标） |
| **Day 13** | Phase 4 | 3 组高反差轨迹 Case Study + 曲线图 + 踩坑复盘 | 本地 | 否 | `figures/`、`case_studies.md`、`debug_postmortem.md` |
| **Day 14** | Phase 4 | 精修开源级 README + 双版本简历 + 面试模拟问答 | 本地 | 否 | 最终 `README.md`、算法岗/应用岗简历初稿、`interview_qa.md` |

### 0.2 必须提前知晓的 4 处现有代码“隐蔽暗雷”

在动手写第一行 Phase 1 代码前，以下 4 个基于当前仓库源码核查出的细节务必提前防备：

1. **暗雷 1：Format Bonus 当前未绑定任务正确性（高发 Format Reward Hacking 风险）**
   - 现状：`src/agent_posttrain/rewards/verifiable.py` 中的 `answered_cleanly` 仅检查 `terminated_reason == "answered"` 且 `final_answer` 非空，**未检查 `verification.score > 0`**。
   - 风险：进 Phase 3 GRPO 后，模型极易学出“不调工具直接瞎猜并包好 `<think>` + `<answer>`”来白嫖 `+0.15` 格式分且规避报错扣分。
   - 对策：Phase 1–2 保持原样做诊断基线；进 Phase 3 后重点盯防，或者直接将“**无门控 Format Bonus vs 正确性门控 Format Bonus**”做成你的核心 RL 防作弊消融实验！
2. **暗雷 2：`ToolSandboxEnv` 的副作用守卫是“表级”而非“行级”**
   - 现状：`SandboxDatabase.diff_from_initial()` 在 `verify()` 中核查被修改的表是否在 `allowed_modified_tables` 内，但**无法自动拦截“改了允许表里的无关行”**（例如允许改 `orders` 表里的 `ORD-5001`，模型误把 `ORD-5002` 也改了）。
   - 对策：Day 1–2 编写 `task_generator.py` 时，凡是涉及写操作的任务，必须自动附带至少 1–2 条**无关干扰行的不变性 `db_assertions`**（如检查干扰订单状态/余额未变）。
3. **暗雷 3：`trajectory_to_sft_record` 的 `role="tool"` 送入第三方 SFT 框架极易错位**
   - 现状：`harness/masking.py` 的 `trajectory_to_sft_record()` 导出工具观测角色为 `"tool"`，而 `build_qwen_token_loss_mask()` 会把 `"tool"` 映射为 ChatML 的 `<|im_start|>user\n<tool_response>...`。
   - 风险：若直接把 `role="tool"` 喂给 `LLaMA-Factory` / `ms-swift` 的内置 `qwen` 模板，不同框架版本可能**再次自动包裹一层 `<tool_response>`（导致双重嵌套）**，或者未正确将 `tool` 角色标为 `-100`。
   - 对策：Day 6 必须在本地用训练框架实际使用的模板 + 真实 `Qwen2.5` Tokenizer 跑出 `labels`，肉眼与代码双重核验无重复标签且观测 Token 全为 `-100`。
4. **暗雷 4：`AgentRunner` 遇到重复工具调用仍会实际执行**
   - 现状：`harness/runner.py` 检测到重复调用签名后会记录 `duplicate_calls`，但仍会执行工具。对 `issue_coupon`、`create_support_ticket` 等写操作，重复调用会在 SQLite 里多插一条脏记录，直接导致终态校验失败。
   - 对策：这符合真实业务风险，无需改成拦截，但要在 Day 3 Badcase 分析中专门统计“写操作重复执行导致失败”的比例，并在 RL 中重点观察 `duplicate_call_penalty` 的压制效果。

### 0.3 4 道硬止损闸门（Go/No-Go Gates）

| 闸门 | 检查时间 | 通过标准 | 未通过时的果断降级策略 |
| :--- | :--- | :--- | :--- |
| **闸门 1** | Day 3 晚 | 已有 Base 3B 与 Teacher 在 ID/OOD 上的定量对比表 + Badcase 分类；Base 与 Teacher 间存在明显可优化空间（如成功率差距 ≥ 20 个百分点）。 | 若 Base 已太高（任务太简单），立刻提高 `task_generator.py` 难度（增加多约束、报错陷阱、跨表核验）；若 Teacher 都做不对，说明任务模板或断言有 Bug，立即修任务。 |
| **闸门 2** | Day 6 晚 | 本地已产出经 Verifier 100% 过滤的高质量 SFT 轨迹（含自恢复样本），真实 Tokenizer 下 `loss_mask` 校验 0 泄漏，框架配置在 10 条样本上预处理无报错。 | **绝不提前租卡！**宁可压缩半天 Day 7，也要在本地修完格式与掩码问题再开机。 |
| **闸门 3** | Day 8 晚 | `3B-SFT` 格式合法率显著高于 Base、ID 明确涨点，且在高温采样（`T=1.0`）下同一题目 `Pass@8 > Pass@1`（具备采样多样性）。 | 若发现 SFT 过拟合丢熵（8 条采样完全雷同），立刻退回 Epoch 1 的 Checkpoint 或减小 Learning Rate 重训 SFT（3B SFT 很便宜），不要带着僵死权重进 RL。 |
| **闸门 4** | Day 10 晚 | 云端已跑通多轮 GRPO 正式曲线，且观察到真实 Reward 上升或清晰的失败/调参现象。 | 若主选框架（如 `verl` 多轮）自 Day 9 开机起超过 24 小时仍卡在底层通信/环境适配未能跑出有效步数，**立刻切换 Plan B**：改用轻量 `TRL` / `ms-swift` 的 GRPO，或切换为“**在线多轮拒绝采样迭代（Iterative RFT）+ 轨迹级 DPO**”，确保 Day 11 产出真实 RL/偏好对齐消融结果。 |

---

## 第一阶段（Day 1–3）：Phase 1 评测基线与错误诊断（纯本地，0 租卡费）

### Day 1：环境体检 + 推理后端 + 任务生成器架构

- **执行环境**：本地 CPU（无需租卡）
- **核心动作**：
  1. 安装评测可选依赖并跑通现有单测：`uv sync --python 3.12 --extra dev --extra eval`，执行 `uv run pytest -v` 与 `uv run python scripts/smoke_demo.py`。
  2. 新建 `src/agent_posttrain/backends/openai_compat.py`，实现符合 `ModelBackend` 协议的 `OpenAICompatibleBackend`（支持本地 Ollama/vLLM 以及云端 DeepSeek/Qwen API；内置指数退避重试、并发信号量限流、自定义 `temperature`/`max_tokens`/`stop`、Token 与耗时统计）。
  3. 设计并编写 `src/agent_posttrain/envs/tool_sandbox/task_generator.py`：利用 `ToolSandboxEnv.reset()` 已支持的 `metadata.initial_sql_overrides`，参数化生成差异化用户/商品/订单/库存/余额状态及对应 `db_assertions`。
  4. 任务模板必须覆盖完整 9 个工具，并特意覆盖目前 `tasks.py` 缺失的 `inventory_issue`、`general` 工单类型以及**行级无关记录防篡改断言**（规避暗雷 2）。
- **预设预期结果与验收标准**：
  - [ ] 现有 14 项单测 + 冒烟脚本 100% 通过。
  - [ ] `OpenAICompatibleBackend` 能成功调通 1 个本地 3B 推理服务（或便宜云端 API）和 1 个强 Teacher API，完成 1 条多轮端到端对话并正确解析 `<think>` / `<tool_call>` / `<answer>`。
  - [ ] 任务生成器设计出至少 **6 类 ID 模板**（取消退款+回库存、正常改址、已发货改址触发报错建工单、发券超限报错拆分+升级工单、库存核查与缺货工单、综合查询+选择性操作）和 **2–3 类独立 Held-out OOD 模板**（仅在 OOD 测试集出现：如多订单复合条件筛选 + 只读 SQL 审计组合、跨多业务冲突联动）。
- **高频潜在问题与挑战**：
  1. **本地 RTX 5070 跑 3B 推理部署踩坑**：Windows 原生装 `vLLM` 困难，易浪费半天配 CUDA。
  2. **任务生成器生成的 `db_assertions` 与初始状态自相矛盾**：例如生成的 SQL 覆盖语句违反外键约束或 `CHECK(stock>=0)`，导致任务本身无解。
  3. **Prompt 模板过于死板单一**：如果几百道题句式完全相同（只改了人名和订单号），模型后续会直接背模板，OOD 崩塌。
- **应对策略**：
  1. 本地 Windows 跑 3B 评测**不要硬折腾原生 vLLM**，直接用 **Ollama / LM Studio / llama.cpp server**（或 WSL2 下的 vLLM）暴露 OpenAI 兼容接口，10 分钟跑通；或者直接调用极低价的云端 Qwen2.5-3B/7B 推理 API 跑基线。
  2. 给 `task_generator.py` 配套写一个**“参考解验证单测（Oracle Test）”**：每类模板配套一段确定性工具调用序列，在生成的全量任务上跑一遍，**确保 100% 的生成任务在正确操作下 `verify().success == True`**，彻底杜绝“死题/错题”。
  3. 每类模板预写 4–6 种自然语言表述变体（口语化、工单式、多约束条件倒装），并在生成器里随机抽样。

---

### Day 2：正式数据集落盘 + 零泄漏校验 + 5 维 Eval Harness

- **执行环境**：本地 CPU / 本地 RTX 5070
- **核心动作**：
  1. 使用固定随机种子批量生成并落盘环境 B 任务集（推荐半个月规模）：
     - `data/tool_sandbox/train.jsonl`：300–400 条 ID 任务（供 Day 4–5 采样和 Day 9–11 RL 使用）
     - `data/tool_sandbox/dev_id.jsonl`：60–80 条 ID 验证任务
     - `data/tool_sandbox/test_ood.jsonl`：50–60 条 Held-out OOD 任务（**使用独立模板/新规则组合/新实体 ID 段**，训练期严禁触碰）
  2. 编写数据质检与零泄漏校验脚本（集成到 `tests/`）：检查 `train/dev_id/test_ood` 三份文件的 `task_id` 零重叠、`prompt` 去重且编辑相似度无泄露、OOD 模板类型与 Train 严格隔离、Oracle 通关率 100%。
  3. 编写统一评测入口 `scripts/run_eval.py`：支持并发调用 `AgentRunner.run_episode()`、断点续跑（按 `task_id` 跳过已跑完记录，防止 API 断流重跑）、保存完整轨迹 JSONL，并汇总输出 **5+1 维诊断 Markdown 表**：
     - 终态 Pass@1（`verification.success`）与平均 `verification.score`
     - 格式合法率（`format_valid_ratio`）
     - 工具无效/幻觉调用率（`invalid_calls / total_tool_calls`）
     - 报错自恢复率（`error_recovery_rate`）
     - 重复冗余调用率与平均交互轮数
     - 副作用违规率（`1 - no_side_effect`）
- **预设预期结果与验收标准**：
  - [ ] 落盘 3 份数据集且零泄漏校验 + Oracle 验证 100% 通过。
  - [ ] `scripts/run_eval.py --limit 10` 能在 1 分钟内跑通小规模端到端评测，生成规范的轨迹 JSONL 和 5 维诊断 Markdown 报告。
  - [ ] 断点续跑测试通过：手动中断后再执行同命令，能无缝接续而不覆盖或重复计费。
- **高频潜在问题与挑战**：
  1. **多轮停词（Stop Token）与格式泄露**：部分推理服务不会在 `</tool_call>` 后停下，模型一口气自己编造出 `<tool_response>` 和 `<answer>`，导致解析器报 `mixed_tool_and_answer`。
  2. **API 并发触发限流（429）或偶发超时**导致脚本崩溃、半路白跑。
- **应对策略**：
  1. 在 `OpenAICompatibleBackend` 显式配置合理 `stop` 序列（或评估真实原生态输出，记录 `mixed_tool_and_answer` 作为 Base 的典型 Badcase 之一——**注意：Base、SFT、GRPO 评测时的 `stop` 和 `temperature` 策略必须完全一致，严禁双标**）。
  2. `run_eval.py` 必须做成**每完成 1 条立即追加写入 JSONL（JSON Lines append + flush）**，并带并发数参数 `--concurrency 4` 和自动重试，彻底避免中途断流丢进度。

---

### Day 3：基线评测全量跑通 + 外部 BFCL v3 对接 + Badcase 定量归因（闸门 1）

- **执行环境**：本地 RTX 5070 + 少量 Teacher API
- **核心动作**：
  1. 在 `dev_id` 和 `test_ood` 上跑完两个核心基线：
     - **下限 Base**：`Qwen2.5-3B-Instruct`（Greedy 或低温如 `T=0.0/0.2` 保证可复现）
     - **上限参考 Teacher**：选定的强模型 API（如 DeepSeek-V3 / Qwen-Max / Qwen2.5-72B 等）
  2. **轻量对接外部公开基准 `BFCL v3 Multi-Turn`**：
     - **核心原则：绝不手写 BFCL 的底层仿真环境！** 优先在独立虚拟环境或子脚本里直接调用官方 `bfcl-eval` 工具链，把你的模型封装为 OpenAI-compatible 推理端口，抽跑 `multi_turn_base` 子集（例如 50–100 题，固定抽样清单）作为外部 OOD 泛化标尺。
  3. 人工抽查 **30 条 Base 3B 的失败轨迹**，按根因打标签汇总成 `outputs/eval/badcase_audit.md`（例如：格式错误/漏 `<think>`、参数 Schema 错误、遇 `BUSINESS_RULE_VIOLATION` / `POLICY_LIMIT_EXCEEDED` 后原样死循环或直接放弃、未查库存/状态直接操作、只读 SQL 写错或误改表）。
- **预设预期结果与验收标准（健康参考形态）**：
  - 预期能观察到清晰的能力梯度：
    - **Base 3B**：在简单单步查询/操作上能部分做对，但在多步组合、触发业务报错后的自纠错、以及只读 SQL 审计上**明显吃力**（常见现象：格式偶发不稳、遇到 `POLICY_LIMIT_EXCEEDED` 不会拆分发券+建工单、或反复调用同一失败工具直到轮数耗尽）。
    - **Teacher**：ID/OOD 终态 Pass@1 显著高于 Base 3B（理想区分度在 **25 个百分点以上**），证明任务有清晰的优化空间且题目本身可解。
  - [ ] 产出 `outputs/eval/baseline_report.md`（含 Base 3B 与 Teacher 的完整 5 维表 + BFCL 子集基线分）。
  - [ ] 产出 `outputs/eval/badcase_audit.md`（30 条人工抽检统计占比 + 3 条典型 Badcase 原文摘录）。
  - [ ] **通过闸门 1**。
- **高频潜在问题与挑战**：
  1. **Base 3B 分数太高（例如直接 85%+）**：任务过于简单，后续 SFT 和 RL 根本拉不开差距，简历没故事讲。
  2. **Teacher 分数也很低（例如不到 60%）**：大概率是 System Prompt 没把业务规则/工具返回约定讲清楚，或者 `answer_must_contain` 关键词匹配过于苛刻（比如要求精确匹配某中文词但模型换了同义表述）。
  3. **BFCL v3 官方包依赖冲突或格式适配耗时太长**。
- **应对策略**：
  1. 若 Base 3B 太高，立即在 `task_generator.py` 调高难度：增加必须先查多表再做条件判断的复合任务、强制触发业务限制后需改走兜底工单的任务、多订单混淆干扰项。
  2. 若 Teacher 偏低，抽看 10 条 Teacher 失败轨迹——若是 `answer_must_contain` 过死，改为只校验核心事实 ID/数值（如 `ORD-5001`、`50`、`TKT-0001`），不要卡自然语言措辞；**修改任务后务必重跑 Base 与 Teacher 保持同一把尺子**。
  3. 若 BFCL 官方 CLI 当天环境冲突严重，先用轻量兼容方案：从 BFCL v3 公开数据集导出固定 50 题多轮样本做受控调用评测，或先记入待办在 Day 8 统一和本地模型推理端口一次跑完，**不让 BFCL 依赖卡死 Day 3 主线**。

---

## 第二阶段（Day 4–6）：Phase 2 数据飞轮、拒绝采样与 SFT 准备（纯本地 + API）

### Day 4：Teacher 批量采样与拒绝采样（RFT）管线

- **执行环境**：本地 + Teacher API（无云卡费）
- **核心动作**：
  1. 编写 `scripts/collect_trajectories.py`：仅在 `data/tool_sandbox/train.jsonl`（**绝不碰 `dev_id` 和 `test_ood`**）上使用 Teacher API 进行多轮 Rollout（温度 `T=0.6~0.8`，每题采样 `k=2~3` 条以获取多样且可择优的轨迹）。
  2. 落地严格的 **拒绝采样（Rejection Sampling）质量门禁**：
     - 必选硬条件：`verification.success == True`（含 `no_side_effect == True`）
     - 必选硬条件：每轮 `parsed.is_format_valid == True`（零格式瑕疵）
     - 必选硬条件：`duplicate_calls == 0`（过滤掉教师模型偶发的无意义重复调用）
     - 合理长度上限：过滤异常超长废话或轮数极度冗余的样本（例如明明 3 轮可完成却兜了 8 轮的轨迹，同一题目优先保留“最短且思维链清晰”的通过轨迹）。
  3. 跑完首轮全量训练集采样，落盘原始轨迹池与过滤通过池。
- **预设预期结果与验收标准**：
  - [ ] 300–400 条 ID 训练集 × `k=2~3` 采样后，经严格门禁过滤，预计沉淀 **500–900 条** 高纯度通过轨迹（每题最多保留 2 条不同推理路径，避免同一题权重过高）。
  - [ ] 打印漏斗统计日志：`总采样数 → 格式通过数 → 终态通过数 → 去重/无冗余最终保留数`，以及按任务类别的覆盖率统计（确认没有任何一类任务通过率为 0）。
- **高频潜在问题与挑战**：
  1. **Teacher 生成的 `<think>` 过短（一句话敷衍）或过长（动辄上千 token）**：过短不利于小模型学推理，过长导致后续 SFT/RL 序列长度爆炸、显存暴涨。
  2. **API 账单超预期**：多轮对话每轮都带历史上下文，Token 消耗呈二次增长。
  3. **某类高难度模板 Teacher 通过率极低**，导致训练集类别严重倾斜。
- **应对策略**：
  1. 采样时限制单轮 `max_tokens`（如 512–768），并在门禁里设置思维链长度合理区间（过滤空洞敷衍或冗长跑题样本）。
  2. 优先选用性价比高、指令遵循与工具调用能力强的国产/开源强模型 API（如 DeepSeek 系列或 Qwen 系列 API），并利用 `collect_trajectories.py` 的“同题一经采满 `m` 条通过样本即提前停止剩余重试”机制省一半费用。
  3. 对通过率偏低的难点模板，检查是否提示词缺清晰规则描述，必要时仅针对该模板补采 `k=4` 并在系统侧记录难度分桶（后续非常适合留作 RL 阶段的高价值难题池！）。

---

### Day 5：报错自恢复轨迹专项构造 + 数据集审计

- **执行环境**：本地 + 少量 API
- **核心动作**：
  1. 统计 Day 4 通过轨迹中“**天然包含报错后自修正（`had_tool_error == True` 且 `recovered_from_prior_error == True` 且最终 `success == True`）**”的样本占比。
  2. 若占比不足 **15%–20%**，专门针对两类报错构造高价值自恢复轨迹：
     - **业务规则报错自恢复**：例如模型先尝试 `update_order_address` 触发 `BUSINESS_RULE_VIOLATION` 或尝试 `issue_coupon` 触发 `POLICY_LIMIT_EXCEEDED`，在 `<tool_response>` 中看到错误码和业务提示后，下一轮 `<think>` 明确分析原因并切换为合法的拆分操作 / 建兜底工单，最终 100% 通过 Verifier。
     - **受控试错自恢复**：对少量样本，在首轮工具调用遇到参数/库存/规则边界返回错误后，由 Teacher 接管后续轮次完成纠错并过 Verifier（**严禁人工瞎编伪造无 Verifier 验证的假轨迹**）。
  3. 组装最终 SFT 训练集 `data/processed/sft_train_v1.jsonl`（建议总量控制在 **600–1,200 条** 精品多轮轨迹，兼顾覆盖面与 3B 快速收敛），同时生成一份**对照消融数据集**（如 `sft_train_no_recovery.jsonl`，剔除自恢复轨迹，供 Day 7 做 SFT 消融选用）。
  4. 可选混入 **5%–10%** 通用高质量指令对话（防灾难性遗忘），并完成全量去重、长度分位数统计（P50 / P90 / P99 Token 数）以及再一次与 `dev_id`/`test_ood` 的零泄漏比对。
- **预设预期结果与验收标准**：
  - [ ] 产出 `data/processed/sft_train_v1.jsonl`（600–1,200 条，100% 通过 Verifier，其中约 15%–20% 为真实报错自恢复轨迹）。
  - [ ] 产出数据审计报告：各类任务占比均衡、P99 序列总长度清晰可控（理想情况单条多轮轨迹 ≤ 4,096 tokens，极大减轻云端显存压力）。
  - [ ] 人工肉眼抽读至少 **20 条最终训练样本**，确认逻辑自洽、没有脏字符或格式错位。
- **高频潜在问题与挑战**：
  1. **自恢复样本里出现“明知故犯”的蠢错误**：如果强行诱导 Teacher 犯低级 Schema 错（如漏填必填字段），容易把小模型教成“先故意填错一次再改正”的坏习惯。
  2. **超长尾巴样本（如某条查 SQL 返回 50 行撑到 8,000 tokens）**拖垮整个 Batch 的显存。
- **应对策略**：
  1. 自恢复样本**优先保留合理的业务探查/规则边界触发型恢复**（如尝试操作后获知订单状态/额度限制而优雅降级），少塞低级语法错。
  2. 过滤或截断超过 4,096 tokens 的极少数长尾样本，并在 `configs/protocol.yaml` 中核查 `max_observation_chars`（当前为 2500）是否需要收紧到 1500–2000，确保绝大多数多轮对话落在 3k–4k token 以内。

---

### Day 6：Observation Loss Masking 终极验尸 + 训练配置入库（闸门 2）

- **执行环境**：本地 CPU/RTX 5070（**最省钱的一天，替云端省下大量排错时间**）
- **核心动作**：
  1. 选定 SFT 训练框架（推荐 **`LLaMA-Factory`** 或 **`ms-swift`**，二者对 Qwen2.5 与 LoRA/全参支持均极成熟）。
  2. **彻底排掉暗雷 3**：编写 `scripts/verify_sft_mask.py`，加载真实的 `Qwen/Qwen2.5-3B-Instruct` Tokenizer，按所选框架的实际 Data Collator / Chat Template 对 `sft_train_v1.jsonl` 前 20 条样本做编码，**逐 Token 还原并打印 `label != -100` 与 `label == -100` 的区间**。
     - **核心核验 3 点**：
       1. 是否出现 `<tool_response><tool_response>` 双重标签嵌套？
       2. `system`、初始 `user`、以及**每一轮环境返回的 `<tool_response>`** 是否 **100% 全部被标为 `-100`**？
       3. **每一轮 `assistant` 的 `<think>`、`<tool_call>`、`<answer>` 以及结尾 `<|im_end|>`** 是否 **100% 参与 Loss 计算**？（特别警惕部分框架默认只算“最后一轮 assistant”而把中间轮次也误 Mask 成 `-100`！）
  3. 若所选框架对 `role="tool"` 行为不符合预期，立刻将导出脚本中的工具观测消息显式映射为框架严格支持掩码的角色（如与 `build_qwen_token_loss_mask` 一致的 `user` 角色包裹 `<tool_response>`，并在训练配置开启多轮所有 assistant 均计算 loss，例如 LLaMA-Factory 的 ShareGPT/OpenAI 多轮模板校验），直到 `verify_sft_mask.py` 100% 断言通过。
  4. 写好两套 SFT YAML 配置文件（主线 `sft_main.yaml` + 消融 `sft_ablation.yaml`），在本地用 10 条样本做一次数据预处理与单步前向校验（或准备云端一键脚本），全部 `git push` 推送到远程仓库。
- **预设预期结果与验收标准**：
  - [ ] `scripts/verify_sft_mask.py` 100% 通过：确认所有 `assistant` 轮次（含中间工具调用轮与最终回答轮）`loss_mask == 1`，所有 `system / user / tool_response` `loss_mask == 0`（`-100`），且监督 Token 占比处于合理区间（通常约 20%–45%）。
  - [ ] 云端一键拉取、安装、启动训练、自动关机的 Shell 脚本已写好并经静态检查。
  - [ ] **通过闸门 2**（不通过绝不租卡）。
- **高频潜在问题与挑战**：
  1. **框架只监督最后一轮 Assistant，把前几轮 `<tool_call>` 全 Mask 掉了**：这是多轮 Agent SFT 最隐蔽也最致命的 Bug，训完后模型完全不会调工具。
  2. **结尾 `<|im_end|>` 被误 Mask 为 `-100`**：导致模型训完后停不下来，一直无限输出直到 `max_tokens`。
- **应对策略**：
  - 将上述两条直接写成 `verify_sft_mask.py` 的硬 `assert` 断言：统计每条多轮轨迹中 `label != -100` 的连续段数量，**必须严格等于 `assistant` 轮次数**，且每一段的末尾必须包含 `<|im_end|>` token ID！

---

## 第三阶段（Day 7–8）：首次租卡 — SFT 冷启动与关键消融

### Day 7：第 1 次租卡 — 跑通主线 `3B-SFT` 与 1 组 SFT 关键消融

- **执行环境**：云端单卡（推荐 `1×4090 24G` 或 `1×L40S 48G`；跑 3B LoRA 非常快，24G 显存开 `bf16 + gradient_checkpointing` 足够；若做全参 SFT 优先 48G/80G 卡）
- **核心动作**：
  1. 开机拉代码、同步 `sft_train_v1.jsonl`、拉取 `Qwen/Qwen2.5-3B-Instruct`（优先使用国内镜像/ModelScope 避免 HuggingFace 龟速白烧卡费）。
  2. **5 分钟冒烟**：先用 `max_steps=10` 跑一次，确认显存安全、无 NaN、Loss 正常下降且验证框架日志打印出的样本解码文本与 Day 6 完全一致。
  3. **正式跑主线 `3B-SFT`**：
     - 推荐保守冷启动配方（**防过拟合丢熵是第一要义**）：LoRA（如 `r=32, lora_alpha=64, target=all-linear`）或全参微调；**仅训 2 Epoch**（保留 Epoch 1 和 Epoch 2 两个 Checkpoint），Cosine LR 调度，Warmup 5%。
  4. **顺手跑完 1 组 SFT 关键消融（二选一，推荐选项 A 或 B）**：
     - **选项 A（强烈推荐，直击后训练原理面试题）**：关闭 Observation Loss Masking（即把 `<tool_response>` 也算进 Loss），同数据同超参训出 `3B-SFT-NoMask`。
     - **选项 B（贴近数据工程）**：用剔除自恢复轨迹的 `sft_train_no_recovery.jsonl` 训出 `3B-SFT-NoRecovery`。
  5. 若使用 LoRA，完成 Merge 导出独立权重（方便后续进 RL 和本地评测）；把权重、WandB/TensorBoard 日志和训练曲线打包下载/上传网盘后，**立即关机停计费**！
- **预设预期结果与验收标准**：
  - [ ] 主线 `3B-SFT` 的 Train Loss 平滑下降（例如从 1.x–2.x 稳步降到 0.3–0.6 左右，没有瞬间归零到 < 0.05 的严重背题迹象），无梯度爆炸/NaN。
  - [ ] 拿到主线 `Epoch 1`、`Epoch 2` 以及消融组的完整合并权重与 Loss 日志。
  - [ ] 云端实例已彻底关机，无挂起计费。
- **高频潜在问题与挑战**：
  1. **下载 HuggingFace 模型极慢，光等下载烧掉 1 小时卡费**。
  2. **OOM（显存溢出）**：因为多轮序列较长（4,096 tokens），`per_device_train_batch_size` 设大了直接爆显存。
  3. **Train Loss 降得过快（< 0.08）**：说明学习率偏高或 Epoch 太多，模型开始死背轨迹。
- **应对策略**：
  1. 选带常用基座模型公共缓存盘的算力平台，或预先设置 `HF_ENDPOINT` 国内镜像 / 使用 ModelScope 下载，并先用低配 CPU 实例或平台无卡模式下载好基座权重再切 GPU 卡。
  2. 设 `per_device_train_batch_size=1` 或 `2`，配合 `gradient_accumulation_steps` 凑齐全局有效 Batch Size（如 16–32），同时务必打开 `bf16` 和 `gradient_checkpointing`。
  3. 无论怎样都保存每个 Epoch（甚至每 0.5 Epoch）的 Checkpoint，Day 8 在本地选最佳而非盲用最后一个步数。

---

### Day 8：本地全量复测 SFT + 高温多样性体检（闸门 3）

- **执行环境**：本地 RTX 5070（0 租卡费）
- **核心动作**：
  1. 在本地用同一套 `scripts/run_eval.py`，对 `3B-SFT (Epoch 1 & 2)` 和 `SFT 消融组` 跑完 `dev_id`、`test_ood` 和 `BFCL v3` 子集，生成 `outputs/eval/sft_eval_report.md`。
  2. **进入 RL 前的必做体检——采样多样性测试（`Pass@k` Check）**：
     - 从 `train.jsonl` 中随机抽 30–50 道中等偏难题，用选定的 `3B-SFT` Checkpoint 在 `temperature=1.0` 下每题采样 `G=8` 条轨迹，统计：
       - **全错组占比（0/8）**
       - **全对组占比（8/8）**
       - **混合组占比（1/8 ~ 7/8，即能给 GRPO 提供有效非零梯度的黄金题目比例！）**
       - 组内轨迹的平均去重率（是否 8 条一字不差）。
  3. 对比观察 `SFT` 与 `SFT 消融组` 的具体差异并保存 2 条典型对比案例（例如关闭 Masking 的模型更容易自己编造 `<tool_response>` 或被长观察文本干扰；缺自恢复数据的模型遇错后恢复率明显落后）。
- **预设预期结果与验收标准（健康参考形态）**：
  - **主线 SFT 预期形态**：
    - `format_valid_ratio` 应从 Base 显著拉升至高位（理想 > 90%–95%）；
    - `dev_id` 终态 Pass@1 明显优于 Base；
    - `test_ood` 与 `BFCL v3` 预期会有一定提升或持平，但通常仍有明显提升空间（甚至暴露“遇到未见规则组合时僵化”）——这正是引入 Phase 3 在线 RL 的黄金科学动机！
  - **RL 入口体检预期形态**：
    - 在 `T=1.0, G=8` 下，**混合组（既有成功也有失败）占比应至少达到 30%–50% 以上**，确保进入 GRPO 后有充足的非零优势梯度。
  - [ ] 选定最终进入 Phase 3 的冷启动 Checkpoint（优先选格式已稳但熵未坍塌的那个，比如 Epoch 1 或 2）。
  - [ ] **通过闸门 3**。
- **高频潜在问题与挑战**：
  1. **SFT 在 `test_ood` 或 `BFCL v3` 反而比 Base 掉点（过拟合/格式冲突）**。
  2. **体检发现 80% 的题目都是全对（8/8）或全错（0/8），混合组太少**：直接拿去跑 GRPO 会出现大面积 `std=0` 零梯度，白烧 80G 显卡费！
- **应对策略**：
  1. 若 OOD 掉点明显，检查两点：① 是不是训了太多步（退回 Epoch 1 通常立竿见影）；② 是不是 SFT 提示词把工具名写死、破坏了模型原有泛化能力。
  2. 若混合组太少：
     - **全对组（8/8）太多**：说明 `train.jsonl` 里简单题过多！立刻利用今天跑完的结果做**难度筛查（Curriculum Filtering）**，把简单题剔出 RL 训练集，专门用 `task_generator.py` 补一批高难度多步冲突题喂给 Phase 3 RL！
     - **全错组（0/8）太多且轨迹雷同**：说明 SFT 训僵了或任务太难，优先退回更早的 SFT Checkpoint 或调高采样温度测试。

---

## 第四阶段（Day 9–11）：二次租卡 — Multi-Turn GRPO 与论文机制消融

### Day 9：本地写完 RL Adapter → 第 2 次租卡跑通 Dry-run

- **执行环境**：上半天本地 CPU（写代码 + Mock 测试），下半天云端 **`1×80G` 卡（A800 / A100 / H800）**
- **核心动作**：
  1. **先在本地做好准备（不开卡！）**：
     - 锁定要接入的开源 RL 框架版本（首选 **`verl`** 的最新稳定多轮 tool-use 示例；同时提前读好备选 **`TRL` / `ms-swift`** GRPO 接口，心里留好 Plan B）。
     - 编写极薄的胶水适配器（如 `src/agent_posttrain/rl/verl_tool_adapter.py`）：复用现有 `ToolSandboxEnv`、`parse_assistant_turn`、`compute_trajectory_reward`，仅负责把框架每轮吐出的 Assistant 文本送入沙箱、返回 `<tool_response>`、标记本轮观测 `response_mask = 0`、在回合结束返回标量 Reward 与诊断字典。
     - 本地写单元测试对 Adapter 做 Mock 多轮并发压测（如模拟 64 并发轨迹同时 `reset`/`execute_tool`/`verify`），确认内存 SQLite 线程/进程完全隔离、无句柄泄漏、毫秒级响应。
  2. **开机租 `1×80G` 云卡**：
     - 拉取仓库、上传选定的 `3B-SFT` 权重与筛过难度的 RL 训练集，安装框架（**优先选用算力平台自带 PyTorch/vLLM/verl 的官方镜像，别从零编译 flash-attn**）。
  3. **执行 `3–5 step` 极小规模 Dry-run**（例如 `batch_size=8, G=4`）：
     - 核查 5 项硬指标：
       1. 实际送进 PPO/GRPO Update 的 `response_mask` 中，`<tool_response>` Token 是否全为 `0`；
       2. 显存峰值是否留有至少 15%–20% 余量（防正式训练偶发长轨迹 OOM）；
       3. 单 step 耗时与 GPU 利用率是否合理（不卡在沙箱 I/O）；
       4. Reward 不是全 0、Advantage 不是全 0/NaN；
       5. WandB（或本地日志）已成功上报 `reward/mean`、`reward/outcome`、`policy/entropy`、`response/length`、`env/avg_turns`。
- **预设预期结果与验收标准**：
  - [ ] 本地并发压测通过，无 SQLite 锁表或跨轨迹串库问题。
  - [ ] 云端 `3–5 step` Dry-run 完整跑通并顺利完成 Checkpoint 保存测试，5 项核查全部绿灯。
- **高频潜在问题与挑战**：
  1. **`verl` + `vLLM`/`SGLang` + `CUDA` 版本依赖地狱**，装环境卡半天。
  2. **多轮 Rollout 显存爆掉（KV Cache 与 FSDP/Actor 抢显存）**。
  3. **忘记关闭 Ray / 多进程里残留的 SQLite 连接**导致内存缓慢增长。
- **应对策略**：
  1. **直接用官方 Docker 镜像（如 `verl` 官方镜像）启动云实例**，把配环境时间从 6 小时压到 15 分钟！
  2. 单张 80G 跑 3B 时，合理分配推理引擎显存占比（如 `gpu_memory_utilization=0.45~0.55`），开启参数/优化器 offload 或 `gradient_checkpointing`，限制 `max_turns=6~8`、`max_response_length=2048~3072`。
  3. 每次 episode 结束在 `finally` 块强制调用 `env.close()` 销毁内存数据库连接。

---

### Day 10：正式跑通 `SFT + Multi-Turn GRPO` 主实验（闸门 4）

- **执行环境**：云端 `1×80G` 卡（全程 `tmux` 运行 + WandB 监控）
- **核心动作**：
  1. 放开到正式轻量配置（参考起点：每步 Prompt Batch = `16~32`，组采样 `G=6~8`，`temperature=1.0`，低 `kl_coef` 如 `0.001~0.01`，总步数先设 `80~150 steps`，每 `20~25 steps` 在 `dev_id` 跑一次轻量验证并保存 Checkpoint）。
  2. **开启并验证现代 GRPO 关键稳定性机制**（直接成为你简历的算法深度亮点）：
     - **Dynamic Sampling（动态组过滤）** 或日志监控 `zero_std_group_ratio`（过滤全对/全错的零梯度组）；
     - **Clip-Higher**（非对称裁剪如 `clip_low=0.2, clip_high=0.28`，缓解熵坍塌）；
     - 密切盯防 **暗雷 1（Format Bonus Hacking）**：同时画 `reward/total` 和 `reward/outcome` 两条线！
  3. **实时盯盘 6 条生命线曲线**（每隔 15–20 step 扫一眼，不对劲立刻止损调参，绝不盲等 8 小时）：
     - `reward/outcome_mean`（真正做对题的趋势）
     - `reward/format_mean`（是否只涨格式分不涨结果分？）
     - `policy/entropy`（是否断崖式跌破 0.05 陷入探索死亡？）
     - `response/length_mean` & `env/avg_turns`（是否暴涨到上限或塌缩到 1 轮直接胡答？）
     - `env/duplicate_call_rate` & `env/error_recovery_rate`
     - `val/dev_id_pass1`（验证集真实泛化分，防止在训练集过拟合）
  4. **全程截屏 & 记录真实异常**：如果中途真的发生了 Format Hacking、长度漂移、熵塌缩或全零梯度组，**千万别删掉日志！把异常曲线截屏 + 导出 3 条作弊轨迹 + 记录你修改了什么参数/代码治好了它**——这是面试里最值钱的“真干过 RL”铁证。
- **预设预期结果与验收标准（健康参考形态）**：
  - 健康训练曲线形态通常表现为：
    - `reward/outcome_mean` 随步数呈阶梯/震荡上升趋势；
    - `env/duplicate_call_rate` 下降、`env/error_recovery_rate` 逐步抬升；
    - `policy/entropy` 温和缓慢下降而非瞬间归零；
    - `val/dev_id_pass1` 较 SFT 冷启动基线有可观测提升（哪怕绝对涨点是温和的 5–15 个百分点，只要在 OOD/自恢复率上有清晰改善，就已经是非常真实且硬核的结果）。
  - [ ] 跑出完整、收敛的 `SFT + Multi-Turn GRPO` 主曲线并锁定验证集最优 Checkpoint。
  - [ ] **通过闸门 4**。
- **高频潜在问题与挑战**：
  1. **现象 A：总 Reward 涨了，但 `outcome_mean` 没涨甚至跌了（典型 Format Reward Hacking）**：模型发现直接 `<think>...</think><answer>瞎猜</answer>` 稳拿 `+0.15`，比调工具出错扣 `-0.05` 更划算。
  2. **现象 B：训了 30 步 Reward 毫无变化，曲线一条直线**：可能是 `zero_std_group_ratio` 高达 70%+、或者学习率太小（如设了 `1e-7`）、或者 `kl_coef` 太大把策略死锁在 SFT 上。
  3. **现象 C：训练中后期突然崩盘（Reward 断崖下跌 / 输出乱码 / 长度顶满）**：学习率过大、缺少梯度裁剪、或 Clip 过宽导致策略偏离过大。
  4. **现象 D（闸门 4 触发）：主选框架的多轮交互仍有顽固 Bug，到 Day 10 上午依然跑不出正常更新**。
- **应对策略**：
  1. **治现象 A**：立刻将 `verifiable.py` 中 `format_bonus` 改为**门控奖励**（例如仅当 `verification.score > 0` 或至少完成了有效工具探查时才发放，或将 `format_bonus` 从 `0.15` 降到 `0.05`），**并把改前改后的对比曲线保留下来直接作为 Day 11 的消融故事！**
  2. **治现象 B**：检查日志里的 `zero_std_group_ratio` 和 `kl_loss`；调低 `kl_coef` 至 `0.001` 甚至 `0`、适当调高学习率（3B GRPO 常见起点 `1e-6 ~ 5e-6`）、剔除训练集里 SFT 已经 8/8 全对的送分题。
  3. **治现象 C**：回退到崩盘前最近的安全 Checkpoint，把学习率减半、开启严格 `grad_clip=1.0`，同时检查是否偶发超长异常轨迹未截断。
  4. **治现象 D（Plan B 止损）**：不恋战！立刻切到更轻量的 `TRL` / `ms-swift` GRPO 脚手架，或在最极端情况下改跑 **2 轮在线迭代拒绝采样（Online Iterative RFT）+ 沙箱真实正负轨迹构造的多轮 DPO**——既复用同一套沙箱与 Verifier，又能按期在 Day 11 拿出真实多轮偏好优化对照结果。

---

### Day 11：补跑 1 组核心 RL 消融 → 拉回全部产物并彻底关机

- **执行环境**：云端 `1×80G` 卡 → 跑完立刻关机
- **核心动作**：
  1. 趁热利用已跑稳的 RL 环境，只补跑 **1 组含金量最高的对照消融（3 选 1，优先选你 Day 10 最有体感的那组）**：
     - **消融选项 1：`Pure GRPO`（直接从 `Qwen2.5-3B-Instruct` 不经 SFT 跑同样步数的 GRPO）** —— 经典对照，直观回答面试高频题“为什么不直接对 Base 做 RL，一定要先 SFT 冷启动？”。
     - **消融选项 2：Reward Hacking 治理前后对比**（原始无门控 Format Bonus vs 正确性门控/重复惩罚治理后的曲线与终态成功率对比）。
     - **消融选项 3：论文稳定性机制对比**（标准 GRPO vs 引入 DAPO 动态过滤 + Clip-Higher 后的熵曲线、有效梯度比例与收敛速度对比）。
  2. 同步以下全部核心资产回本地/持久化存储：
     - 所有关键 Checkpoint（`GRPO-best`、`RL消融-best`）；
     - 完整训练配置 YAML、WandB 离线导出的 CSV/JSON 指标数据；
     - 训练过程中采样的真实 Rollout 轨迹样本（早/中/晚期各抽若干条，供 Day 13 做演化分析）。
  3. **确认全部文件完整落盘并校验 MD5/文件大小后，销毁/关停云端 GPU 实例，结束全部算力支出！**
- **预设预期结果与验收标准**：
  - [ ] 对照消融跑完并呈现出清晰的曲线或指标差异（哪怕两组在某个指标上打平，只要能从日志给出合理解释，也是扎实的科研/工程结论）。
  - [ ] 所有权重、曲线、配置已安全下回本地，云端零实例在运行。
- **高频潜在问题与挑战**：
  1. **贪心想把 3 组消融全跑完，或者想顺手再改架构**，结果超支且拖延 Day 12–14 复测与简历打磨。
  2. **急着关机忘了拉训练配置文件或 WandB 日志**，回到本地复盘时想不起来某组实验用的超参。
- **应对策略**：
  1. 严守**“1 组主实验 + 1 组核心 RL 消融即封板”**的纪律，保证有完整 3 天（Day 12–14）做评测、归因与面试准备。
  2. 关机前严格核对“附录 A 关机前 Checklist”。

---

## 第五阶段（Day 12–14）：全量复测、案例归档与简历/面试交付

### Day 12：全版本统一复测出主表（+ 可选 7B 决策点）

- **执行环境**：本地 RTX 5070（0 租卡费）
- **核心动作**：
  1. **严守“同一把尺子”原则**：用完全相同的 `scripts/run_eval.py`、相同的 System Prompt、相同的解码参数（如 Greedy `T=0.0` 保证主表零随机噪声），统一复测全部模型版本：
     - `Qwen2.5-3B-Instruct`（Base）
     - `3B-SFT`（冷启动主线）
     - `3B-SFT-Ablation`（Day 7 消融组）
     - `3B-SFT+GRPO`（最终主模型）
     - `3B-RL-Ablation`（Day 11 消融组）
     - *参考上限*：`Teacher API`
  2. 评测覆盖全部 3 个维度：**`ToolSandbox-ID (dev_id)` + `ToolSandbox-OOD (test_ood)` + 外部公开基准 `BFCL v3 Multi-Turn` 子集**。
  3. **防虚高/防随机波动检查**：对 `SFT` 与 `SFT+GRPO` 在 `test_ood` 上再额外跑一次 `Avg@4 (T=0.6)`，确认提升不是单次解码的运气波动。
  4. **可选 7B 决策点**：只有当 **Day 12 中午已全部出完上述主表且预算充裕**时，才考虑用同一套冻结代码花半天租卡补一轮 `7B` 主线验证；否则果断跳过 7B，把 3B 的分析做深做透。
- **预设预期结果与验收标准**：
  - [ ] 产出最终实验主表 `outputs/eval/final_results_table.md`（每一格数字都能直接追溯到对应 JSONL 轨迹文件）。
  - [ ] 在 `ToolSandbox-ID`、`ToolSandbox-OOD`、报错自恢复率或冗余调用率等核心维度上，`SFT + GRPO` 相比 `Base` 与纯 `SFT` 形成清晰的叙事链条；在 `BFCL v3` 上至少保持不掉点或实现正向迁移（若某项持平或略微波动，如实记录并分析原因）。
- **高频潜在问题与挑战**：
  1. **出现反直觉结果**：例如 `SFT+GRPO` 在 ID 涨了，但在 `BFCL v3` 略微掉点；或者在某类任务上和 `SFT` 打平。
  2. **合并后的 LoRA 权重推理输出乱码/停不下来**：常见于导出权重时 `tokenizer_config.json` 或 `eos_token` 配置与原始模型不一致。
- **应对策略**：
  1. **千万不要篡改数字或藏起掉点！** 如果 `BFCL v3` 略掉点，立刻抽查 10 条掉点案例，通常能定位到具体原因（例如：训练数据里没混入通用对话导致格式强绑定、或沙箱专属系统提示词把模型训得过于保守）——在报告里把原因分析透，反而比“全线暴涨无懈可击”更让资深面试官信任。
  2. 若推理异常，第一时间对比 Base 与合并后权重的 `generation_config.json` 和 `eos_token_id`（Qwen2.5 需确保 `<|im_end|>` 正确配置为停止符）。

---

### Day 13：高反差轨迹 Case Study + 视觉图表 + 排障复盘

- **执行环境**：本地（0 租卡费）
- **核心动作**：
  1. **精挑 3 组“同一道 OOD/高难题”上的真实多轮轨迹演进对比**（`docs/case_studies.md`）：
     - Case 1（**报错自恢复**）：展示 `Base` 遇到 `POLICY_LIMIT_EXCEEDED` / `BUSINESS_RULE_VIOLATION` 原样死循环 → `SFT` 规矩但在新组合下漏步骤 → `SFT+GRPO` 读懂报错后自主拆解并走兜底工单一次通关。
     - Case 2（**安全与副作用意识**）：展示 `Base` 盲改无关订单或虚构参数 → `SFT+GRPO` 先查后改、零副作用通关。
     - Case 3（**消融证据**）：展示关闭 Observation Masking（或无门控 Format Bonus）时的真实翻车轨迹，直观印证你的工程设计为什么必不可少。
  2. **绘制 3 张高清晰、干净利落的实验图表**（保存至 `docs/figures/`）：
     - 图 1：主实验 5 维指标对比柱状/雷达图（Base vs SFT vs SFT+GRPO）；
     - 图 2：GRPO 训练核心 WandB 曲线组图（`outcome_reward`、`entropy`、`avg_turns/length`、`val_score`）；
     - 图 3：关键消融对比图（例如 Format Hacking 治理前后或 Pure RL vs SFT+GRPO 的曲线对比）。
  3. **撰写 `docs/debug_postmortem.md`**：用 STAR 结构写清你在 14 天里真实遇到的 **2–3 个技术踩坑**（现象曲线/日志 → 排查假设 → 根因定位 → 修复方案 → 修复后量化效果）。
- **预设预期结果与验收标准**：
  - [ ] 3 张高清实验图、3 组真实轨迹对比、1 份真实排障复盘文档全部就位。
  - [ ] 任意挑出一张图或一个指标，你自己都能在 1 分钟内脱口说出背后的实验条件和结论。
- **高频潜在问题与挑战**：
  - 图表直接截 WandB 乱糟糟的原始小图，字体糊、坐标轴没标注，放进 GitHub README 显得业余。
- **应对策略**：
  - 从 WandB 导出原始 CSV，用 Python `matplotlib` 统一配色、平滑窗口（EMA）和高清 DPI（300dpi）重新出图，干净且专业。

---

### Day 14：开源级门面包装 + 双版本简历定稿 + 面试自检

- **执行环境**：本地（0 租卡费）
- **核心动作**：
  1. **精修项目 `README.md`**（面试官点进你 GitHub 仓库的 30 秒黄金印象）：
     - 顶部放一张清晰的架构流程图 + 核心实验主表；
     - 放 2 张最有冲击力的曲线/消融图与 1 组精炼轨迹对比折叠块；
     - 给出清晰的一键复现命令与目录说明（**清理干净临时文件、敏感 API Key 检查零泄露**）。
  2. **产出两版可直接投递的简历项目描述**（控制在 4–5 条高密度 Bullet，全部用真实跑出来的数据填空）：
     - **版本 A（投大模型后训练算法实习）**：突出 `Observation Loss Masking`、`RLVR 可验证奖励与拒绝采样/自纠错冷启动`、`Multi-Turn GRPO + 论文稳定性/防作弊机制`、`ID/OOD/BFCL 阶段消融与异常治理`。
     - **版本 B（投 AI Agent 应用/工程实习）**：突出 `确定性 SQLite 业务沙箱与副作用守卫`、`5 维自动化 Eval Harness 与定量 Badcase 驱动迭代`、`面向小模型工具幻觉与报错死循环的后训练闭环优化`。
  3. **按 10 道高频深挖题完成口述模拟**（写出要点卡片 `docs/interview_qa.md`，不背全文但把逻辑链讲顺）：
     - 为什么不直接用 Prompt Engineering / RAG，而要做后训练？
     - 为什么不用单轮 SFT 直接训完，而要“SFT 冷启动 + 多轮 GRPO”？
     - Observation Loss Masking 的具体实现与不做的后果？
     - 为什么用 GRPO 不用 PPO？组内优势公式怎么算，全对/全错组怎么处理？
     - Reward 怎么设计的？如何防 Format Hacking 和死循环刷工具？
     - SFT 为什么不能训太多 Epoch？怎么判断冷启动权重适不适合进 RL？
     - 自建沙箱怎么防止过拟合、数据泄露和“自说自话”？
     - 训练中实际遇到最棘手的 1 个 Bug/异常曲线是什么，怎么排查的？
     - 如何把你这套离线沙箱训练管线迁移到真实线上高延迟、非确定性企业 API？
     - 如果再给你 10 倍算力和 1 个月时间，你下一步最优先迭代哪 2 件事？
- **预设预期结果与验收标准**：
  - [ ] GitHub 仓库整洁、无任何硬编码 Key、README 展示力强。
  - [ ] 两版简历文本定稿，每一个指标都能在本地 `outputs/eval/` 中找到原始日志佐证。
  - [ ] 10 道深挖题全部能流利讲出“场景背景 + 具体做法 + 量化结果/教训”。

---

## 附录 A：云端租卡标准 SOP（防空烧、防丢产物的三段 Checklist）

### 开机前（本地必查，缺一不开卡）
- [ ] 本次训练涉及的代码和配置已在本地跑通单元测试 / 预处理校验，并已 `git push`。
- [ ] 数据集文件已通过零泄漏校验与 `loss_mask` 抽检。
- [ ] 已明确本次开机的**唯一目标、最大步数、超时止损线**（例如：Dry-run 排错超 2 小时无进展先停卡查文档）。

### 运行中（云端必做）
- [ ] 所有长任务在 `tmux` 内运行，避免 SSH 断开中断训练。
- [ ] 开启定期 Checkpoint（如每 20–25 step / 每 Epoch）与外部日志监控（WandB / TensorBoard）。
- [ ] 启动正式长训练前必跑 `3–10 step` 冒烟确认显存与吞吐。
- [ ] 夜间/无人值守长跑务必串联延迟自动关机命令，例如：
  ```bash
  bash scripts/train_grpo.sh && sleep 600 && shutdown -h now
  ```

### 关机前（防丢产物必查）
- [ ] 最佳 Checkpoint（及合并后权重）已下载回本地或备份至持久化对象存储。
- [ ] 训练脚本、最终生效的 YAML/命令行参数、WandB 指标日志、抽样轨迹已同步回本地。
- [ ] 回到算力平台控制台确认实例状态已变为**已关机 / 已释放**（特别留意是否还有残留的按量计费磁盘费用）。

---

## 附录 B：高频故障应急速查卡

| 报错 / 异常症状 | 高概率根因 | 立即执行的排查与修复 |
| :--- | :--- | :--- |
| **SFT 后模型开始自己编造 `<tool_response>`** | Observation 未被正确 Mask 成 `-100`，或 ChatML 角色模板与推理不一致 | 重跑 `verify_sft_mask.py`，打印训练框架实际喂给模型的 `labels` 对应解码片段，修复角色映射 |
| **SFT 后模型永远停不下来，直撞 `max_tokens`** | 末尾 `<|im_end|>` 被 Mask 掉了，或推理端未设置正确 `eos_token_id` | 检查最后一段 assistant label 是否包含 `<|im_end|>`；比对 `generation_config.json` 与原基座一致 |
| **GRPO 连续 20+ step 曲线完全平直** | `zero_std_group_ratio` 过高（全 0 或全 1 组太多）、LR 过小、或 `kl_coef` 锁死了更新 | 打印有效梯度组占比；剔除过简单题；将 `kl_coef` 降至 `0.001`；将 3B LR 调整至 `1e-6 ~ 5e-6` |
| **总 Reward 上涨但 `outcome_mean` 停滞或下降** | 触发暗雷 1（Format Bonus Hacking：模型靠直接瞎答稳定赚 `+0.15` 格式分） | 将 `format_bonus` 改为绑定 `outcome > 0` 或有效工具调用门控，或大幅下调权重至 `0.05` |
| **训练中回答越来越长、工具越调越多** | 缺少有效重复惩罚或负样本梯度放大导致长度漂移 | 核查 `duplicate_call_penalty` 是否生效、收紧 `max_turns` 与单轮 `max_tokens`、检查 Token 级长度归一化 |
| **训练中 `policy/entropy` 暴跌趋近 0** | Clip 过窄、SFT 过拟合、或学习率偏大导致过早坍缩 | 回退更早 SFT Checkpoint；开启非对称 Clip-Higher（如 `0.2 / 0.28`）；保持 Rollout `T=1.0` |
| **多轮 Rollout 极慢，GPU 长期空闲** | 同步阻塞等待工具、单条异常长轨迹拖慢整个 Batch、或并发不足 | 确保 `ToolSandboxEnv` 走纯内存 SQLite 并发执行、设置单步超时熔断并开启异步 Rollout |

---

## 附录 C：每日 3 分钟实验日志模板（直接沉淀为面试素材）

建议每天晚上把以下 5 行追加记到 `docs/sprint_log.md`，第 14 天写简历和背面试题时直接复用：

```markdown
### Day X（YYYY-MM-DD）| 阶段：Phase X | 租卡状态：无 / 规格+时长
- **今日交付**：（链接到实际脚本 / 数据集 / Checkpoint / 报告文件）
- **关键数据/曲线观察**：（如 Base Pass@1=xx%, 报错自恢复率=xx%, zero_std_ratio=xx%）
- **遇到的坑与根因**：（具体报错或异常现象 + 排查过程）
- **采取的应对与效果**：（改了什么配置/代码 + 改动后的变化）
- **明日第一件事**：（写一条最具体的起步命令或任务，第二天零启动摩擦）
```
