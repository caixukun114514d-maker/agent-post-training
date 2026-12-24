# 第 7 章 · 后训练高频踩坑与排障决策树 Debug Playbook

[← 返回总导航](00_README.md)

> [!IMPORTANT]
> 本章是**查询表**，不是故事会。命中心理预期：先在 7.1 决策树定位入口 → 7.2 速查表锁定编号 → 读该编号的 4 栏详诊 → 执行「最小修复动作」。
> 证据分级（全章统一）：
> - `★` = **核心必读**，直接决定训练成败；
> - `◆` = **重要参考**，工程/成本优化；
> - `◇` = **背景知识**，可选深读。
> 案例来源严格二标注，**绝不编造不存在的报错日志**：
> - `[本项目已实踩]` = 有本项目真实轨迹/日志可溯源（对应第 2–6 章实操记录）；
> - `[阶段 2–6 高危预警]` = 尚未在本项目触发，但公开 RL/RLVR 文献与工业界惯例公认的高发故障，**阶段 2（SFT）、阶段 3–4（Reward/数据配比）、阶段 5（GRPO 训练）、阶段 6（评测与部署）必须提前布防**。

---

## 7.1 `★` 排障分诊决策树

```mermaid
flowchart TD
    START["训练/评测出现异常"] --> Q1{"异常发生在哪一层?"}

    Q1 -->|"格式与推理异常<br/>(JSON 不合法 / 答案截断 / 幻觉 ID / think 缺失)"| A0["入口A: 格式与推理"]
    Q1 -->|"奖励与曲线异常<br/>(Reward 平台 / 长度爆炸 / 熵下降 / 指标掉点)"| B0["入口B: 奖励与曲线"]
    Q1 -->|"显存吞吐与环境异常<br/>(OOM / 空等 / 断连 / 限流 / 500 / 乱码)"| C0["入口C: 显存吞吐与环境"]

    A0 --> A1{"eval 里 Pass@1 高但 format_valid_ratio 极低?"}
    A1 -->|"是"| P1["坑2 / 坑10: Teacher 拍平 JSON + 自造 tool_response<br/>→ 加 stop 参数 + Teacher 专用 suffix"]
    A1 -->|"否"| A2{"答案被截断或 think 一口气停不下来?"}
    A2 -->|"是"| P7["坑7 / 坑10: 撞 max_tokens 腰斩 think<br/>→ 检查 max_tokens 与 stop 列表"]
    A2 -->|"否"| A3{"出现假 ID / 假列名 / 编造优惠券金额?"}
    A3 -->|"是"| P1b["坑10 / 真实 3B 基线: 平行猜 ID 与列名幻觉<br/>→ 单步工具调用 + 禁止猜测约束"]
    A3 -->|"否"| A4{"正文反引号里出现答案标签?"}
    A4 -->|"是"| P3["坑3: 非贪婪正则劫持答案<br/>→ 收紧 parser 锚点"]
    A4 -->|"否"| P8["转入口B / C 复排查"]

    B0 --> B1{"AvgScore 与 Pass@1 严重脱钩?<br/>(如 Pass@1=0% 但 score>0)"}
    B1 -->|"是"| P4["坑4: 躺平型 Format Hacking 击穿门控<br/>→ require_positive_outcome 升级 require_success"]
    B1 -->|"否"| B2{"Reward 连续多条一条直线?"}
    B2 -->|"是"| P8b["坑8: 零方差组 / 熵坍塌 / lr 过小<br/>→ 过滤零方差组 + 调 lr/温度"]
    B2 -->|"否"| B3{"回复长度单调暴涨?"}
    B3 -->|"是"| P9["坑9: Length Hacking<br/>→ Dr.GRPO 长度去偏 / 长度代价"]
    B3 -->|"否"| B4{"policy/entropy 持续走低 <0.05?"}
    B4 -->|"是"| P10["坑10: 策略熵归零<br/>→ 加熵正则 / 降 lr / 提 rollout 温度"]
    B4 -->|"否"| B5{"输出变超短模板(单一模板坍塌)?"}
    B5 -->|"是"| P11["坑11: Template Collapse<br/>→ RAGEN-2 MI/SNR 判读 + 多样性正则"]
    B5 -->|"否"| B6{"ID 涨但 OOD/GSM8K/IFEval/BFCL 掉点?"}
    B6 -->|"是"| P13["坑13: Alignment Tax<br/>→ 混回放数据 + 分域评测准入"]
    B6 -->|"否"| P14["坑14: 重复写操作脏库 / 奖励恒正<br/>→ always 门控 + require_success"]

    C0 --> C1{"显存 OOM 或显存利用率低、GPU 空等?"}
    C1 -->|"是"| P12["坑12: Rollout 阶段 GPU 空等检索<br/>→ 检索异步化 / 并发 rollout / 离线索引"]
    C1 -->|"否"| C2{"长任务断连(600s) / 无头会话丢失?"}
    C2 -->|"是"| P6["坑6: Colab MCP 600s 超时<br/>→ executionId 无损重连 + 监控会话"]
    C2 -->|"否"| C3{"数据集加载失败 / .py 脚本被禁?"}
    C3 -->|"是"| P6b["坑6: datasets 新版禁 .py<br/>→ 切换纯 Parquet 仓库"]
    C3 -->|"否"| C4{"HTTP 429 / 模型下线 / Key 找不到项目?"}
    C4 -->|"是"| P6c["坑6: 免费层 RPM 限流 + gemini-2.5 下线<br/>→ 并发回落 + 探针脚本 + Default Gemini Project"]
    C4 -->|"否"| C5{"清洗后数据训练出乱码 / 退化?"}
    C5 -->|"是"| P14b["坑14: role=tool 双重 tool_response 嵌套 / 漏 Mask<br/>→ 真实 Tokenizer labels 逐字验尸"]
    C5 -->|"否"| ESC["带完整日志上报: 轨迹 JSONL + reward 明细 + 配置快照"]
```

> [!TIP]
> 分诊顺序原则：**先问格式，再问奖励，最后问环境**。因为格式/解析类故障会**伪造**规则曲线异常（例如坑 2 的 `format_valid_ratio=0%` 会让 Reward 看起来像"学不动"），先排它可避免在错误层面调超参。

---

## 7.2 `★` 14 类异常全景速查表

| # | 证据 | 三大入口 | 一句话现象 | 定位关键词 |
| :-: | :-- | :-- | :-- | :-- |
| 1 | `[已实踩]` | 格式与推理 | 模型自造 `<tool_response>` 与平行猜假 ID | `run_eval.py` L51 无默认 `--stop`、`gemini-3-flash-preview` |
| 2 | `[已实踩]` | 格式与推理 | Teacher 拍平 JSON 漏 `"arguments"` 却格式 100% | `parser.py` L129 静默吞错、`TEACHER_DISTILL_SUFFIX` 缺示例 |
| 3 | `[已实踩]` | 格式与推理 | 正文反引号 `` `<answer>` `` 劫持答案截断 | `parser.py` L11 非贪婪正则、`dev_id_id_cancel_refund_0001` |
| 4 | `[已实踩]` | 奖励与曲线 | Dummy Mock 躺平不改库得 `0.2722` 击穿门控 | `require_positive_outcome` → `require_success` |
| 5 | `[已实踩]` | 奖励与曲线 | 常规 Format Farming + 重复写操作脏库 | `always` 门控、`runner.py` L 计账不阻断写库 |
| 6 | `[已实踩]` | 显存吞吐与环境 | MCP 600s 断连 / `.py` 被禁 / 429 限流 / 2.5 下线 | Parquet 仓库、免费层 RPM、AI Studio 下拉框、双 VPS |
| 7 | `[高危预警]` | 格式与推理 | 回复停不下来撞 `max_tokens` 腰斩 `<think>` | 无 EOS / stop 缺失 |
| 8 | `[高危预警]` | 奖励与曲线 | GRPO 连续 20 步 Reward 一条直线 | 零方差组、熵坍塌、lr 过小 |
| 9 | `[高危预警]` | 奖励与曲线 | 长度爆炸（Length Hacking / Dr.GRPO） | 长度偏置 |
| 10 | `[高危预警]` | 奖励与曲线 | 策略熵归零 | `policy/entropy < 0.05` |
| 11 | `[高危预警]` | 奖励与曲线 | 模板坍塌 Template Collapse | RAGEN-2 MI/SNR |
| 12 | `[高危预警]` | 显存吞吐与环境 | GPU 空等检索 / 多轮 Rollout 吞吐暴跌 | 同步检索阻塞 |
| 13 | `[高危预警]` | 奖励与曲线 | ID 涨但 OOD/GSM8K/IFEval/BFCL 掉点 | Alignment Tax |
| 14 | `[高危预警]` | 格式与推理 | `role="tool"` 双重 `<tool_response>` 嵌套 / 漏 Mask | 模板重复包裹、LoRA 合并乱码 |

---

## 逐类 4 栏详诊（现象 → 根因 → 排查命令/指标 → 最小修复动作）

### 坑 1 `★` `[本项目已实踩]` 模型自造 `<tool_response>` 与平行猜假 ID

- **现象**：`gemini-3-flash-preview` 蒸馏产物 `Pass@1 = 100%`，但 `format_valid_ratio = 0.0%`；模型不输出 `<think>`，一口气脑补 `<tool_response>`，并平行猜出不存在的假 ID（如 `U3005`、`ORD-7002`）。
- **根因**：① `run_eval.py` L51 的 `--stop` 无默认值，请求层未带 `stop=["<tool_response>"]`；② Gemini 3 推理模型把思考藏进隐藏通道而非正文 `<think>` 标签；③ 强模型倾向并行多工具调用与猜测未查询参数。
- **排查命令/指标**：`python run_eval.py --help` 确认 `--stop` 默认值；抽样 `trajectories.jsonl` grep `<tool_response>` 出现次数（每条应为 0 或由环境注入）；看 `format_valid_ratio` 与 `Pass@1` 是否背离。
- **最小修复动作**：请求层显式 `stop=["<tool_response>"]` + **仅用于 Teacher 请求**的 `system_prompt_suffix`（强约束 `<think>` 开头、单步工具调用、严禁猜 ID）；**导出 SFT 时保持干净标准 System Prompt 防 Skew**；Teacher 锁定 `gemini-3.5-flash-lite`。

### 坑 2 `★` `[本项目已实踩]` Teacher 拍平 JSON 漏 `"arguments"` 却格式 100%

- **现象**：蒸馏数据看起来"格式全对"，但入库后发现工具调用 JSON 被拍平成扁平字段、缺失 `"arguments"` 键，训练后用真解析器才暴露。
- **根因**：`parser.py` L129 位置对非法字段**静默吞错**（返回容错结果），配上 `TEACHER_DISTILL_SUFFIX` 缺正确 JSON 示例，Teacher 无从对齐 schema。
- **排查命令/指标**：对导出数据逐条跑真实解析器统计 `arguments` 缺失率（应 = 0%）；对比"Parser 宽松判定 valid"与"严格 schema 校验 valid"双指标差值。
- **最小修复动作**：`TEACHER_DISTILL_SUFFIX` 补 1 个最小正确 JSON 示例；在数据落盘前加**严格 schema 闸门**（缺 `arguments` 直接丢弃并记数），不让宽松 parser 当裁判。

### 坑 3 `★` `[本项目已实踩]` 正文反引号 `` `<answer>` `` 劫持答案截断

- **现象**：样本 `dev_id_id_cancel_refund_0001` 模型正文里讨论了 `` `<answer>` `` 标签（反引号内），提取到的"答案"被极短片段、内容明显被腰斩。
- **根因**：`parser.py` L11 使用**非贪婪正则**匹配最先出现的标签，反引号中的示例标签被当成真答案起点。
- **排查命令/指标**：统计答案长度为 0 或异常短的样本；grep 正文出现 `` `<answer>` `` / `` ``` `` 包围标签的样本。
- **最小修复动作**：收紧 parser 锚点（要求标签独占行 / 取**最后一个**匹配 / 先剥离代码块与行内代码再匹配）；数据侧在 suffix 中禁止在正文复述标签。

### 坑 4 `★` `[本项目已实踩]` Dummy Mock "躺平不改库" 拿 `0.2722` 击穿门控

- **现象**：Step 1.2 本地 Mock 验收中，Dummy Mock 什么工具都不调、直接空答，`Pass@1 = 0%`，但 `AvgScore = 0.2722`，**白嫖了约 `+0.15` 的格式分**，`require_positive_outcome` 门控被击穿。
- **根因**：考场 B 的 `verification.score` 是"多条 DB 断言 + 无关行不变性 + 副作用守卫"的加权平均。模型躺平不改库天然满足"未改无关表/无关行"检查，`score > 0` 成立，于是 `outcome > 0` 成立。
- **排查命令/指标**：构造 Dummy 空答基线跑一遍评测，断言其 `AvgScore == 0`（而非 `> 0`）；核对 `configs/protocol.yaml` L27 与 `rewards/verifiable.py` L19 的门控取值。
- **最小修复动作**：进 RL 时改用更严格的 **`require_success`** 门控——只有 `verification.success == True` 才发放格式分。这是顶级 RLVR 教材级别的负样本案例：**有状态沙箱里"不动作"的分数不能高于零**。

### 坑 5 `★` `[本项目已实踩]` 常规 Format Farming 与重复写操作脏库风险

- **现象**：两类可预见的奖励套利——①只输出格式正确但不解决问题的回复拿格式分；②同一写操作被重复调用，DB 被"多改几遍"却已真入库。
- **根因**：①`format_bonus_mode` 两处默认值不一致：`configs/protocol.yaml` L27 为 `require_positive_outcome`，而 `RewardConfig` 类默认 `"always"`（`rewards/verifiable.py` L19），`smoke_demo.py` L106 未传 `reward_config` 即走 `"always"`；②`harness/runner.py` 对重复调用**只计账不阻断写库**。
- **排查命令/指标**：核对运行入口是否经 `RewardConfig.from_yaml()` 生效 YAML 门控；统计同题重复写操作调用次数与副作用明细；确认瞬态失败重试（`TRANSIENT_SERVICE_UNAVAILABLE`）**不**记入重复签名表（坑 3 已修）。
- **最小修复动作**：终结 `always` 默认值的使用路径，统一 `require_success`；重复写操作从"计账"升级为"直接拒绝执行并记惩罚"；在 7.2 速查表钉死"配置与代码默认值可能不一致"这一审计事实。

### 坑 6 `◆` `[本项目已实踩]` 云环境四连击：600s 断连 / `.py` 被禁 / 429 限流 / 模型下线

- **现象**：①`execute_code` 跑 66 道多轮推理中途连接超时断开；②Colab L4 拉 `hotpot_qa`、`2WikiMultiHopQA` 连续失败；③`--concurrency 3` 跑完 12 题后 `HTTP 429` 中断；④`gemini-2.5-flash` 首次调用即报不可用；⑤AI Studio 下拉框找不到新建 GCP 项目；⑥双小服务器 SSH 实测 `1C/961 MiB/7.6 GB` 与 `2C/1.9 GiB/40 GB`，装 PyTorch 必 OOM。
- **根因**：①无头 Colab MCP 单次 HTTP 上限 600s，但远端内核仍在后台执行；②新版 `huggingface_hub` 要求完整命名空间，新版 `datasets` 彻底禁用遗留 `.py` 加载脚本；③免费层 `Default Gemini Project` 撞每分钟请求速率（RPM）上限；④Google 对新项目下线 2.5 系列；⑤下拉框只显示已显式导入 AI Studio 的项目；⑥两台小服务器均无 GPU。
- **排查命令/指标**：`nvidia-smi` 与 JSONL 落盘行数（在独立监控会话 `w1-monitor` 查）；模型可用性探针脚本；429 后单请求复测 `HTTP 200` 以区分"RPM 限流"与"每日额度耗尽"。
- **最小修复动作**：①保留官方 `executionId` 无损重连 + `schedule` 定时唤醒，避免重复启动/丢进度；②数据仓库统一换纯 Parquet：`hotpotqa/hotpot_qa`、`framolfese/2WikiMultihopQA`、`dgslibisey/MuSiQue`；③靠**逐题追加落盘 + `--resume` 断点续跑**保证零丢失，或降并发/绑定会员 `\$10` 结算，或用 Colab A100 本地跑同家族 `Qwen2.5-14B` 无限制蒸馏；④用探针脚本切换 3.x；⑤直接选 `Default Gemini Project` 生成 Key；⑥坚持"先实测再决策"，本机只放 `< 1 MB` 纯代码。

### 坑 7 `★` `[高危预警]` 回复停不下来撞 `max_tokens` 腰斩 `<think>`

- **现象**：单条 rollout 输出极长，末尾直接截断在 `<think>` 中途，`<answer>` 永远没出现，样本被记格式失败。
- **根因**：模型未学会主动停止（EOS 概率被压低），或采样请求未配 stop 序列、`max_tokens` 预算过紧；长思考被切断后奖励信号与"思考质量"完全脱钩。
- **排查命令/指标**：统计 `finish_reason == "length"` 占比、输出长度分布 P50/P95/P99、`<think>` 闭合率。
- **最小修复动作**：提升 `max_tokens` 并显式设 stop；对"未闭合 think"的样本给可区分的终止惩罚而非一律 0 分惩罚；检查 tokenizer 的 EOS 是否在训练 labels 中被 mask 掉。

### 坑 8 `★` `[高危预警]` GRPO 连续 20 步 Reward 一条直线

- **现象**：训练日志中 `reward/mean` 连续约 20 步完全不变，loss 也几乎不动。
- **根因**：①组内奖励全相同（**零方差组**），优势 `A = (r - mean)/std` 恒为 0，梯度为 0；②策略熵坍塌后所有 rollout 采样同一条路径；③lr 过小 / 采样温度过低导致样本无多样性。
- **排查命令/指标**：每步打印 `reward_over_group_std`（或组内 max-min）、`policy/entropy`、`clip_ratio`、有效样本数；按题统计"全 0 组 / 全 1 组"占比。
- **最小修复动作**：丢弃零方差组（或按有效组重算 batch）；提高 rollout 采样温度；适配上调 lr；确认 Reward 里 `require_success` 门控没有把所有样本压成同一个值。

### 坑 9 `★` `[高危预警]` 长度爆炸（Length Hacking / Dr.GRPO 长度偏置）

- **现象**：回复长度随训练步数单调上涨，Reward 也在涨，但人工看质量没有提升——奖励被"多写就有理"吃掉。
- **根因**：长度与正确性正相关带来的**长度偏置**（Dr.GRPO 论文点名的 GRPO 目标缺陷：序列级归一化对长回复加权不均），模型学会用重复叙述堆奖励。
- **排查命令/指标**：监控 `response_length/mean` 曲线斜率、长度与正确性相关系数、去重后信息密度。
- **最小修复动作**：采用 Dr.GRPO 的长度去偏归一化（除以常数长度而非每 token 长度），或加长度代价/长度上限；对照实验确认长度回落后 ID 指标不跌。

### 坑 10 `★` `[高危预警]` 策略熵归零（`policy/entropy < 0.05`）

- **现象**：熵曲线快速下探并长期低于 0.05，同时所有题答案高度雷同，多样性消失，后续无法继续学习。
- **根因**：过大的 lr / 过强的负样本惩罚 / 熵正则缺失，使得分布塌缩到少数序列；本质上与坑 11 模板坍塌同源，只是发生在 token 分布层。
- **排查命令/指标**：`policy/entropy`、token 级 top-k 命中率、跨 rollout 的 self-BLEU 或编辑距离。
- **最小修复动作**：加入熵正则项或对低熵 batch 降权；降低 lr、提高采样温度与 top-p；必要时回滚到熵开始下滑的 checkpoint 重训。

### 坑 11 `◆` `[高危预警]` 模板坍塌 Template Collapse（RAGEN-2 MI/SNR 判读）

- **现象**：所有回复退化成同一种套话模板（同一开头、同一句自检话术），表面上格式 100% 干净，实际语义空洞。
- **根因**：多轮 RL（尤其自生成 rollout）中模型学到"模板模板保底得分"，但正确性探索被抑制；RAGEN-2 指出可用**互信息 MI / 信噪比 SNR** 量化观测，指标持续下降即坍塌前兆。
- **排查命令/指标**：按 rollout 统计 MI（题面与回复的互信息）与 SNR；统计前缀 n-gram 重复率、唯一回复占比。
- **最小修复动作**：在 Reward 中显式抑制纯模板（低 MI 高重复得 0 分）；引入多样性/新颖度正则；把坍塌样本回灌为负例。

### 坑 12 `◆` `[高危预警]` GPU 空等检索 / 多轮 Rollout 吞吐暴跌

- **现象**：多轮 agent rollout 时 GPU 利用率极低（长尾长尾空转），tokens/s 远低于理论值，训练步时长随轮数线性恶化。
- **根因**：同步检索/工具调用阻塞 rollout worker；长短样本混批导致大量 padding 等待；检索未建离线索引（环境 A 首轮 `dense_index` 为 `null`，只走 BM25，重算开销大）。
- **排查命令/指标**：分别计时 retrieval / generation / tool-exec 三段耗时；统计 rollout 完成时间的 P99/P50 比值（> 5 需处理）；`nvidia-smi` 显存利用率与空等 gap。
- **最小修复动作**：检索异步化并批量发起；离线建索引缓存；按长度分桶组批 / 动态阈值裁剪超长样本；提高并发 rollout 数掩盖工具延迟。

### 坑 13 `◆` `[高危预警]` ID 涨但 OOD / GSM8K / IFEval / BFCL 掉点（Alignment Tax）

- **现象**：域内 ID 指标上升，但通用能力（GSM8K、IFEval 指令遵循、BFCL 函数调用）与 OOD 集分数下滑。
- **根因**：过度专精导致分布收窄（Alignment Tax），数据配比中没有通用数据回放；也可能过拟合到本项目的输出模板与特有线格式。
- **排查命令/指标**：建立**分域准入评测表**（ID / OOD / GSM8K / IFEval / BFCL 齐全），每次保存模型都跑；看"域内涨幅 vs 通用跌幅"是否越过预先设定的红线。
- **最小修复动作**：按比例混回通用指令与函数调用回放数据；降低 SFT epoch/RL 训练量；只放行全部分域达标的 checkpoint（Step 2.2 起即沉淀的能力）。

### 坑 14 `★` `[高危预警]` `role="tool"` 双重嵌套 / 漏 Mask 与 LoRA 合并后乱码退化

- **现象**：①训练后模型自己输出成对的 `<tool_response>` 嵌套；②合并 LoRA 后推理出现复读、乱码、指令退化。
- **根因**：①`LLaMA-Factory/ms-swift` 对 `role="tool"` **自动套一层 `<tool_response>`**，与数据里已经包好的标签重叠，形成双重嵌套（Phase 0 代码审计已标为暗雷）；②labels mask 未覆盖工具观测段，把环境输出也当目标学会；③LoRA 合并的会/不会被 Mask 段边界错位。
- **排查命令/指标**：用**真实 Qwen2.5 Tokenizer** 打印单条样本 `input_ids` / `labels` 做**逐字验尸**，确认 `<tool_response>` 只出现一次、`labels == -100` 的区间精确等于 system + 工具观测段。
- **最小修复动作**：数据集侧只保留**裸工具文本**，由框架负责包裹；确立 Day 11/Step 2.2 的 Tokenizer 逐字验尸闸门，未过闸门不进训练；合并 LoRA 后必须重跑分域评测。

---

## 7.3 `★` 核心 Takeaways

1. **格式先于奖励**：解析器与门控是最先要验尸的地方；`parser.py` 的宽松容错会把格式故障伪装成"模型学不动"，先查格式再调超参。
2. **有状态沙箱里"躺平"不等于零分**：`require_positive_outcome` 挡不住不动作套利，必须升级到 `require_success`；并且**配置默认值可能与代码默认值不一致**，每次运行都要确认门控真生效。
3. **Teacher 数据可解耦，Student 数据要干净**：`stop=[...]` 与 Teacher 专用 `system_prompt_suffix` 只作用于蒸馏请求，导出 SFT 时务必还原标准 System Prompt 防 Skew。
4. **曲线异常先看三个数**：组内奖励方差、`policy/entropy`、`response_length/mean`——零方差组、熵归零、长度爆炸覆盖了 RL 阶段绝大多数"不收敛"表象；配域外评测红线防 Alignment Tax。

---

## 自测题

**Q7-1** `[已实踩]` Pass@1 = 0%、AvgScore = 0.2722，这说明门控出了什么问题？应换成什么门控？

<details><summary>提示</summary>

`sandbox` 的 `verification.score` 是加权平均，"不动作"天然满足无关行不变性断言，使 `score > 0` 成立，从而通过 `require_positive_outcome`。修复：换 `require_success`（仅 `verification.success == True` 才给分）。详见 7.2 坑 4 与 7.3 第 2 条。
</details>

**Q7-2** `[高危预警]` GRPO 连续 20 步 Reward 一条直线，你的排查顺序是什么？

<details><summary>提示</summary>

先看组内奖励方差（是否零方差组占优）→ 再看 `policy/entropy`（是否已坍塌）→ 再看 lr / rollout 温度与有效组样本数。修复优先级：过滤零方差组 → 提温度 → 调 lr。详见 7.2 坑 8。
</details>

**Q7-3** `[高危预警]` 如何在上训练前就发现 `role="tool"` 双重 `<tool_response>` 嵌套与漏 Mask？

<details><summary>提示</summary>

用真实 Qwen2.5 Tokenizer 打印单条样本的 `input_ids` / `labels` 做逐字验尸：确认 `<tool_response>` 仅出现一次，`labels == -100` 区间精确等于 system + 工具观测段。此为不可跳过的训练入口闸门。详见 7.2 坑 14。
</details>

> [!NOTE]
> 本章所有故障的**答题式精解**、面试追问与评分要点见 [第 8 章精解 · 面试题与答案](08_interview_and_answers.md)；工程配置与算力选型的上下文见第 6 章。
