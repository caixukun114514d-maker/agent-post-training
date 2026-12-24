# 03 · 代码库深度精读（上）：协议 → 执行 → 奖励 → 双域沙箱

[总导航](00_README.md) · 上一章：[02 理论与数学地基](02_theory_math.md) · 下一章：同上 03 下半部分（3.5 ~ 3.9）

> [!IMPORTANT]
> **阅读标签图例**
> - `★` = **必须逐行精读**，是整条 RLVR / SFT 数据链路的承重墙，面试与复现都必问。
> - `◆` = **建议精读**，工程实现细节，踩坑高发区。
> - `◇` = **可速览**，接口胶水 / 配置蓝本层。
>
> 本章所有代码片段均为 `docs/study_book/_sources/inventory_code.md` 中的**原样摘录**（只读盘点，零仓库改动），
> 每段代码后附**逐行中文注释表**；源码引用统一使用相对路径 `../../src/...#Lxx-Lyy`。

---

## 3.0 全局鸟瞰：单个 Episode 的多轮数据流与模块调用

先看骨架，再拆零件。下面这张 `flowchart TD` 描述**一道题（一个 Episode）从任务装载到奖励结算**的完整调用链，
节点名中的括号、斜杠、尖括号、反引号等特殊符号**全部用双引号包裹**，避免 Mermaid 解析歧义。

```mermaid
flowchart TD
    A["TaskSpec 任务装载<br/>(envs/base.py L11-20)"] --> B["create_env(env_name)<br/>(envs/registry.py L11-35)"]
    B --> C["env.reset(task)<br/>环境 B: 重建 :memory: SQLite + initial_sql_overrides<br/>环境 A: 只读索引, 无状态"]
    C --> D["render_system_prompt(domain_instruction, tools, max_turns=8)<br/>(protocol/parser.py L14-40)"]
    D --> E["model.generate(messages)<br/>ScriptedMockBackend / OpenAICompatibleBackend"]
    E --> F["parse_assistant_turn(text, turn_idx, max_tool_calls=3)<br/>(protocol/parser.py L89-178)"]
    F --> G{"三分支状态机<br/>(harness/runner.py L53-196)"}
    G -->|"分支① 无工具调用 + 有 answer"| H["terminated_reason = 'answered'<br/>写入 final_answer, 结束 Episode"]
    G -->|"分支② 有 tool_calls"| I["make_call_signature(call) 去重记账<br/>dup_count +1 但不拦截执行"]
    I --> J["env.execute_tool(call)"]
    J --> K{"res.error_code ==<br/>'TRANSIENT_SERVICE_UNAVAILABLE' ?"}
    K -->|"是 (环境 B 确定性瞬态故障)"| L["不写入 seen_signatures<br/>允许模型合规重试, 不误罚"]
    K -->|"否"| M["seen_signatures.add(sig)"]
    L --> N["format_tool_observation(results, max_chars=2500)<br/>per_item_budget = max(300, max_chars // n)"]
    M --> N
    N --> O["messages.append(role=user, content=obs_text)<br/>追踪 prior_had_error / recovered_from_prior_error"]
    O --> E
    G -->|"分支③ 既无工具也无 answer"| P["注入 protocol_validator 的 FORMAT_ERROR 观测<br/>引导模型自我纠错, 不立刻判死"]
    P --> E
    H --> Q["env.verify(final_answer)<br/>环境 B: db_assertions + side_effect_guard + answer_must_contain<br/>环境 A: EM / F1 双信号"]
    Q --> R["VerificationResult(score, success, details)"]
    R --> S["compute_trajectory_reward(trajectory, RewardConfig)<br/>(rewards/verifiable.py L33-114)"]
    S --> T["outcome + 门控 format_score - 封顶按比例分摊 penalties"]
    T --> U["Trajectory 落盘 trajectories.jsonl<br/>→ eval/metrics.py → data/pipeline.py (SFT/DPO)"]
```

> [!NOTE]
> 这张图里有两个"反直觉"的连线，是本仓库最值钱的工程判断，请先在图上记住：
> 1. `dup_count +1 但不拦截执行` —— Runner 只**记账**不**执法**，写操作风险由工具层规则 + SQLite 事务 + 终态守卫承担（见 3.2、3.4.2）。
> 2. `不写入 seen_signatures` —— 瞬态故障被显式排除在"重复"之外，否则合规重试会被误罚（见 3.2）。

---

## 3.1 `★` 协议与解析层：`configs/protocol.yaml` + `protocol/schema.py` + `protocol/parser.py`

### ① 直觉类比

把协议层想成**海关的报关单模板 + 报关员**：
- `protocol.yaml` 是**法条**：允许哪几种标签、最多几轮、多少个工具调用、惩罚系数多少。
- `schema.py` 是**报关单格式**（Pydantic 模型）与**拒收理由印章**（9 类 `ParseIssue`）。
- `parser.py` 是**报关员**：模型吐出来的文本哪怕格式歪七扭八，报关员也要尽量**把它放进来**（容错反序列化），
  但同时在单据上**盖一个瑕疵章**（`INVALID_TOOL_STRUCTURE`）——货照收，罚照记。
  这就是"**既不断流（保证 Episode 能继续）又保留惩罚信号（保证 RL 能学）**"的双轨设计。

### ② 核心类与数据契约表

| 符号 | 位置 | 关键字段 / 默认值 | 契约要点 |
| :--- | :--- | :--- | :--- |
| `protocol.base_models` | `configs/protocol.yaml` L3–5 | `dev: "Qwen/Qwen2.5-3B-Instruct"`、`main: "Qwen/Qwen2.5-7B-Instruct"` | 基线模型声明 |
| `protocol.tags` | `configs/protocol.yaml` L6–14 | `<think>`、`<tool_call>`、`<tool_response>`、`<answer>` | 四类受控标签 |
| `protocol.rollout` | `configs/protocol.yaml` L15–19 | `max_turns=8`、`max_tool_calls_per_turn=3`、`max_observation_chars=2500`、`allow_parallel_tool_calls=true` | 与 `AgentRunner` 构造默认值一致 |
| `protocol.reward` | `configs/protocol.yaml` L20–31 | `outcome_weight=1.0`、`format_bonus=0.15`、`format_bonus_mode="require_positive_outcome"`、`duplicate_call_penalty=0.08`、`invalid_call_penalty=0.05`、`max_turn_exceeded_penalty=0.10`、`max_penalty_cap=0.35` | YAML 里已升级为门控模式；`RewardConfig` 代码默认值仍是 `"always"`（见 3.3 差异坑） |
| `ParseIssue(str, Enum)` | `../../src/agent_posttrain/protocol/schema.py` L9–20 | 9 项：`EMPTY_OUTPUT` `MISSING_THINK` `EMPTY_THINK` `INVALID_TOOL_JSON` `INVALID_TOOL_STRUCTURE` `TOO_MANY_TOOL_CALLS` `EMPTY_ANSWER` `MIXED_TOOL_AND_ANSWER` `NO_ACTION_OR_ANSWER` | 单轮格式诊断标签，同时喂给 Phase 1 报表与 Phase 3 Format Reward |
| `ToolSpec` | `schema.py` L23–38 | 含 `to_openai_tool()` | 环境工具 ↔ OpenAI function-calling 双向兼容 |
| `ToolCall` | `schema.py` L41–47 | `call_id` `name` `arguments` `raw_text` | `call_id` 形如 `t{turn_idx}_c{idx}` |
| `ToolResult` | `schema.py` L50–58 | `call_id` `name` `ok` `error_code` `content` | 强制结构化，不让业务异常炸穿 Runner |
| `ParsedTurn` | `schema.py` L61–80 | 属性 `is_format_valid` / `has_tool_calls` / `has_answer` | Runner 三分支判据来源 |
| `TrajectoryStep` | `schema.py` L83–94 | 保留 `assistant_raw`、解析诊断、工具结果、错误自恢复标记 | 同时服务 Eval / SFT / RLVR 三类下游 |
| `VerificationResult` | `schema.py` L97–103 | `score` 约束 `[0.0, 1.0]` | **值域钳制**：防止环境把分数写飞 |
| `RewardBreakdown` | `schema.py` L106–114 | 拆项奖励明细 | 可解释、可诊断 |
| `Trajectory` | `schema.py` L117–132 | 含 `terminated_reason`、`final_answer`、`steps` | 全链路唯一载体 |
| `make_call_signature(call)` | `../../src/agent_posttrain/protocol/parser.py` L78–86 | `sort_keys=True` 序列化 `(name, arguments)` | 参数**键序无关**的调用指纹 |
| `parse_assistant_turn` | `parser.py` L89–178 | `turn_idx=0`, `max_tool_calls=3` | 正则非贪婪抽标签 + 容错反序列化 |
| `format_tool_observation` | `parser.py` L43–67 | `max_chars=2500`，`per_item_budget = max(300, max_chars // max(1, len(results)))` | 防上下文爆炸 |

### ③ 原样核心源码 + 逐行中文注释

**片段 1｜9 类 `ParseIssue`（`../../src/agent_posttrain/protocol/schema.py#L9-L20`）**

```python
class ParseIssue(str, Enum):
    """助手单轮输出的格式诊断标签，用于 Phase 1 评测报表与 Phase 3 Format Reward。"""

    EMPTY_OUTPUT = "empty_output"
    MISSING_THINK = "missing_think"
    EMPTY_THINK = "empty_think"
    INVALID_TOOL_JSON = "invalid_tool_json"
    INVALID_TOOL_STRUCTURE = "invalid_tool_structure"
    TOO_MANY_TOOL_CALLS = "too_many_tool_calls"
    EMPTY_ANSWER = "empty_answer"
    MIXED_TOOL_AND_ANSWER = "mixed_tool_and_answer"
    NO_ACTION_OR_ANSWER = "no_action_or_answer"
```

逐行注释：

- `class ParseIssue(str, Enum)`：继承 `str` 的枚举，保证 JSONL 序列化时直接落成朴素的字符串，跨进程/跨语言可读。
- `"""..."""`：**1 个标签两处消费**——Phase 1 用它统计格式合法率/全程无瑕疵率，Phase 3 用它算 `format_valid_ratio` 进 Format Bonus。
- `EMPTY_OUTPUT`：整轮输出为空，最严重的退化信号（模型坍缩成空串）。
- `MISSING_THINK`：完全没写 `<think>`；`EMPTY_THINK`：写了但内容为空白——**两者必须分开**，方便区分"格式没学会"和"学会了但敷衍"。
- `INVALID_TOOL_JSON`：`<tool_call>` 内部不是合法 JSON（连容错反序列化也救不回来）。
- `INVALID_TOOL_STRUCTURE`：JSON 合法但结构不对（非 dict / 缺 `name` / `arguments` 被二次序列化成字符串）。
- `TOO_MANY_TOOL_CALLS`：单轮工具块超过 `max_tool_calls`（默认 3），超出的块被静默截断但**留下诊断**。
- `EMPTY_ANSWER`：`<answer>` 内容为空；`MIXED_TOOL_AND_ANSWER`：同一轮里既想调工具又直接给答案（动机不纯，同时记账）。
- `NO_ACTION_OR_ANSWER`：既没动作也没答案，对应 Runner 分支③，会触发 `FORMAT_ERROR` 观测纠错。

**片段 2｜容错解析与诊断并存（`../../src/agent_posttrain/protocol/parser.py#L113-L155`）**

```python
    if len(raw_tool_blocks) > max_tool_calls:
        issues.append(ParseIssue.TOO_MANY_TOOL_CALLS)

    for idx, block in enumerate(raw_tool_blocks[:max_tool_calls]):
        snippet = block.strip()
        try:
            obj = json.loads(snippet)
        except json.JSONDecodeError:
            issues.append(ParseIssue.INVALID_TOOL_JSON)
            continue

        if not isinstance(obj, dict):
            issues.append(ParseIssue.INVALID_TOOL_STRUCTURE)
            continue

        name = obj.get("name")
        arguments = obj.get("arguments", {})
        if isinstance(arguments, str):
            # 容错处理部分模型把 arguments 二次 JSON 序列化的情况，但记录结构警告
            try:
                parsed_args = json.loads(arguments)
                if isinstance(parsed_args, dict):
                    arguments = parsed_args
                    issues.append(ParseIssue.INVALID_TOOL_STRUCTURE)
                else:
                    issues.append(ParseIssue.INVALID_TOOL_STRUCTURE)
                    continue
            except json.JSONDecodeError:
                issues.append(ParseIssue.INVALID_TOOL_JSON)
                continue

        if not isinstance(name, str) or not name.strip() or not isinstance(arguments, dict):
            issues.append(ParseIssue.INVALID_TOOL_STRUCTURE)
            continue

        tool_calls.append(
            ToolCall(
                call_id=f"t{turn_idx}_c{idx}",
                name=name.strip(),
                arguments=arguments,
                raw_text=snippet,
            )
        )
```

逐行注释：

- `if len(raw_tool_blocks) > max_tool_calls:` 先判超量，——**而不是报错退出**，只挂 `TOO_MANY_TOOL_CALLS`。
- `issues.append(ParseIssue.TOO_MANY_TOOL_CALLS)`：惩罚信号落地，交由后面的 Format Bonus 按比例扣。
- `for idx, block in enumerate(raw_tool_blocks[:max_tool_calls])`：**切片截断**保证单轮工具数恒 ≤ 3，杜绝"一条输出刷爆沙箱"；`idx` 直接拼进 `call_id`。
- `snippet = block.strip()`：去首尾空白，避免 JSON 前有空行导致 `json.loads` 失败。
- `try: obj = json.loads(snippet)`：第一层 JSON 解析。
- `except json.JSONDecodeError: issues.append(ParseIssue.INVALID_TOOL_JSON); continue`：坏块**跳过但不终止**，同一轮其他好块照常执行。
- `if not isinstance(obj, dict)` → `INVALID_TOOL_STRUCTURE`：挡住 `[1,2,3]`、`"str"` 这类合法但非法的 JSON。
- `name = obj.get("name")` / `arguments = obj.get("arguments", {})`：`arguments` 默认空字典，**缺省即合法**（无参工具是常态）。
- `if isinstance(arguments, str):` ← **这就是"容错双轨"的核心分支**：小模型常把 `arguments` 再 `json.dumps` 一遍。
- 内层 `try: parsed_args = json.loads(arguments)`：救回来。
- `if isinstance(parsed_args, dict): arguments = parsed_args` + `issues.append(INVALID_TOOL_STRUCTURE)`：**救回来也算瑕疵**——工具照常执行（不断流），瑕疵照记（保梯度）。
- `else: issues.append(INVALID_TOOL_STRUCTURE); continue`：救回来不是 dict（如 `"[1]"`）则丢弃该块。
- `except json.JSONDecodeError: issues.append(INVALID_TOOL_JSON); continue`：连二次解析都失败，退化为坏块。
- `if not isinstance(name, str) or not name.strip() or not isinstance(arguments, dict)`：三重终检——名字必须是非空字符串、参数必须是 dict。
- `tool_calls.append(ToolCall(call_id=f"t{turn_idx}_c{idx}", ...))`：`call_id` 含轮次与序号，**全局唯一且可回溯**；`raw_text=snippet` 保留原始文本供 SFT/事后审计。

### ④ 设计取舍与反例推演

- **取舍 1：容错 vs 严格**。若 `arguments` 为字符串时直接判死（`continue`），7B 级模型在这类输出上会大量"空转轮"，Episode 根本走不完，Rollout 吞吐崩塌且梯度信号只剩"格式错了"。若**只容错不记账**，模型会学成"反正二次序列化也能过"，格式漂移愈演愈烈。本仓库选中间路线：**容错执行 + 打 `INVALID_TOOL_STRUCTURE` 标签**，由 `format_valid_ratio` 在奖励里扣分——把"惩罚"从硬失败挪到软信号。
- **取舍 2：截断 vs 报错**。超量工具块用切片截断，而不是让整轮作废。反例推演：若整轮作废，模型试探性地一次吐 4 个工具调用就会损失一整轮 rollout 成本；截断则最多损失 1 次调用额度 + 一条诊断。
- **取舍 3：`make_call_signature` 用 `sort_keys=True`**。反例：不排序的话 `{"a":1,"b":2}` 与 `{"b":2,"a":1}` 会被判成两次不同调用，`dup_count` 漏记，重复惩罚失效；而模型很容易在相邻轮把参数键换序。键序归一后，同义重复调用才被抓得住。
- **取舍 4：`format_tool_observation` 的 `per_item_budget`**。`max(300, max_chars // max(1, len(results)))` 保证：并发 3 个工具时每条至少 300 字符，即使 `max_chars` 很小也不会把观测压成 0 字符；`max(1, ...)` 防 `len(results)==0` 时除零。反例：若不设 floor，`2500 // 10 = 250` 尚可，但若配置改成 `max_chars=100` 且 10 个结果，就会只剩 10 字符/条，模型等于收到空观测，触发无意义重试。

---

## 3.2 `★` 执行器与 Token 级掩码层：`harness/runner.py` + `harness/masking.py`

### ① 直觉类比

- `AgentRunner` 是**带记账本的陪练**：它不阻止你犯错，但每一次重复调用、每一次无效调用都被**如实记账**，并在你连续出错后奖励"自我恢复"。它像驾校教练——不会抢你方向盘，只有事后打分和被罚单。
- `build_qwen_token_loss_mask` 是**只批改学生作文、不批改题干的阅卷老师**：`system`（题干）、`user`（老师追问）、`tool`（查表结果）全是"给定条件"，一律 `loss_mask=0`；只有 `assistant` 自己写的正文是"学生作文"，`loss_mask=1`。

### ② 核心类与数据契约表

| 符号 | 位置 | 关键签名 / 默认值 | 契约要点 |
| :--- | :--- | :--- | :--- |
| `ModelBackend(Protocol)` | `../../src/agent_posttrain/harness/runner.py` L17–20 | 结构子类型接口 | 任何 `generate(messages) -> str` 都能接入，Mock/HF/OpenAI 统一 |
| `ScriptedMockBackend(responses)` | `runner.py` L23–35 | 预置响应列表 | 零网络、零 GPU 的确定性验收 |
| `AgentRunner` | `runner.py` L38–51 | `max_turns=8`, `max_tool_calls_per_turn=3`, `max_observation_chars=2500`, `reward_config=None` | 默认值与 `protocol.yaml` 严格对齐 |
| `AgentRunner.run_episode(env, task, model)` | `runner.py` L53–196 | 返回 `Trajectory` | 三分支状态机主体 |
| `trajectory_to_messages` | `../../src/agent_posttrain/harness/masking.py` L9–40 | `tool_role="tool"` | 每条消息带 `loss_mask` 字段 |
| `trajectory_to_sft_record` | `masking.py` L43–60 | 输出 SFT JSONL 记录 | 只导 `loss_mask=1` 的 assistant 内容 |
| `build_qwen_token_loss_mask` | `masking.py` L63–94 | `tokenize_fn: Callable[[str], list[int]]` → `(input_ids, loss_mask)` | 注入式 tokenizer，本机无 torch 可测 |

**`run_episode` 三分支状态机（`runner.py` L53–196 的真实行为）**

| 分支 | 触发条件 | 行为 | `terminated_reason` |
| :--- | :--- | :--- | :--- |
| ① | 无工具调用 且 有 `<answer>` | 记录 `final_answer`，收尾结算 | `"answered"` |
| ② | `parsed.has_tool_calls` | 顺序执行工具，统计 `dup_count` / `invalid_count`，追踪 `prior_had_error` 与 `recovered_from_prior_error` | 继续下一轮 |
| ③ | 既无工具调用也无答案 | 注入 `protocol_validator` 产生的 `FORMAT_ERROR` 观测，引导模型纠错 | 继续下一轮 |
| 兜底 | 轮次耗尽 | 结束 | `"max_turns_reached"`（额外吃 `max_turn_exceeded_penalty=0.10`） |

> **两条精确事实（勿记错）**
> 1. `seen_signatures` **记录并惩罚重复调用，但不拦截执行** —— 重复调用仍会真实打到环境上。
> 2. `TRANSIENT_SERVICE_UNAVAILABLE` **不写入 `seen_signatures`** —— 否则瞬态故障后的合规重试会被判成"重复调用"而误罚。

### ③ 原样核心源码 + 逐行中文注释

**片段 1｜三分支分支②：重复记账、瞬态免罚与错误恢复（`../../src/agent_posttrain/harness/runner.py#L104-L133`）**

```python
            # 分支 2：存在可执行工具调用 -> 顺序执行并回收 observation
            if parsed.has_tool_calls:
                tool_results: list[ToolResult] = []
                dup_count = 0
                invalid_count = 0

                for call in parsed.tool_calls:
                    sig = make_call_signature(call)
                    if sig in seen_signatures:
                        dup_count += 1

                    res = env.execute_tool(call)
                    # 瞬态服务不可用属于可重试故障，不将签名记入已执行集合，避免误罚合规重试
                    if res.error_code != "TRANSIENT_SERVICE_UNAVAILABLE":
                        seen_signatures.add(sig)
                    if not res.ok and res.error_code in (
                        "UNKNOWN_TOOL",
                        "INVALID_ARGUMENT",
                        "SCHEMA_VALIDATION_ERROR",
                    ):
                        invalid_count += 1
                    tool_results.append(res)

                had_error = any(not r.ok for r in tool_results)
                recovered = prior_had_error and not had_error
                obs_text = format_tool_observation(
                    tool_results,
                    max_chars=self.max_observation_chars,
                )
                messages.append({"role": "user", "content": obs_text})
```

逐行注释：

- `# 分支 2：...`：进入条件由上游 `parsed.has_tool_calls` 判定（分支①/③ 已在别处 `if/elif` 分流）。
- `tool_results: list[ToolResult] = []`：本轮所有工具结果暂存，供统一截断成一条 observation。
- `dup_count = 0` / `invalid_count = 0`：**每轮独立计数**，最终累加进 `Trajectory` 的统计字段。
- `for call in parsed.tool_calls:`：**顺序**执行（非并发），保证写操作有确定的先后序，环境时间线可复现。
- `sig = make_call_signature(call)`：算参数键序无关的调用指纹（见 3.1）。
- `if sig in seen_signatures: dup_count += 1`：**只记账不拦截**——下面照样执行，因为"模型要不要重复调用"本身也是被评测的行为。
- `res = env.execute_tool(call)`：把异常捕获责任交给环境（`BaseAgentEnv` 契约：不得崩溃），Runner 只读结构化 `ToolResult`。
- `if res.error_code != "TRANSIENT_SERVICE_UNAVAILABLE":`：**关键排除项**。
- `seen_signatures.add(sig)`：正常结果（含业务失败、参数错误）都记入；瞬态故障不记。
- `if not res.ok and res.error_code in ("UNKNOWN_TOOL", "INVALID_ARGUMENT", "SCHEMA_VALIDATION_ERROR"):`：三类**模型自身过错**（调不存在的工具、参数不合法、参数 schema 不合法）才计 `invalid_count`；业务规则拦截（如 `BUSINESS_RULE_VIOLATION`）不算"无效调用"——那是模型**理解任务**的问题，交给 outcome 扣分，不重复惩罚。
- `tool_results.append(res)`：无论成败都入列表，因为失败的 observation 里带着错误码，是模型自纠错的唯一信息源。
- `had_error = any(not r.ok for r in tool_results)`：本轮是否出现失败。
- `recovered = prior_had_error and not had_error`：**只有"上一轮错、这一轮全对"才算恢复**——单向布尔逻辑，杜绝"一直没错"被算成恢复刷分。
- `obs_text = format_tool_observation(tool_results, max_chars=self.max_observation_chars)`：统一截断成一条文本。
- `messages.append({"role": "user", "content": obs_text})`：**注意载体角色是 `user`**；后续 masking 层会把它映射成 ChatML 的 `user` 且 `loss_mask=0`。

**片段 2｜Qwen2.5 ChatML Token 级 Observation Loss Masking（`../../src/agent_posttrain/harness/masking.py#L63-L94`）**

```python
def build_qwen_token_loss_mask(
    trajectory: Trajectory,
    tokenize_fn: Callable[[str], list[int]],
) -> tuple[list[int], list[int]]:
    messages = trajectory_to_messages(trajectory, tool_role="tool")
    input_ids: list[int] = []
    loss_mask: list[int] = []

    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        # Qwen2.5 中 tool 返回在 ChatML 里通常包装为 user 角色承载 <tool_response> 或 tool 角色；
        # 无论载体角色为何，其 loss_mask 均强制为 0。
        chatml_role = "user" if role == "tool" else role
        header_ids = tokenize_fn(f"<|im_start|>{chatml_role}\n")
        body_ids = tokenize_fn(f"{content}<|im_end|>\n")

        input_ids.extend(header_ids)
        loss_mask.extend([0] * len(header_ids))

        mask_val = 1 if msg["loss_mask"] == 1 else 0
        input_ids.extend(body_ids)
        loss_mask.extend([mask_val] * len(body_ids))

    return input_ids, loss_mask
```

逐行注释：

- 函数签名注入 `tokenize_fn`：**依赖注入**——本机无 `torch`/无 HF Tokenizer 也能用假 tokenizer 做单元测试；云端换成真 Qwen tokenizer 零改动。
- `messages = trajectory_to_messages(trajectory, tool_role="tool")`：把轨迹展开成统一消息序列，每条消息自带 `loss_mask`。
- `input_ids: list[int] = []` / `loss_mask: list[int] = []`：两条等长数组，最终与 token 序列逐位对齐。
- `for msg in messages:`：逐条消息拼装。
- `role = msg["role"]` / `content = msg["content"]`：取出角色与正文。
- 注释两行：说明为什么做角色重映射——Qwen2.5 ChatML 模板没有原生 `tool` 角色时，用 `user` 承载 `<tool_response>` 是主流做法。
- `chatml_role = "user" if role == "tool" else role`：仅改**载体角色**，不改语义。
- `header_ids = tokenize_fn(f"<|im_start|>{chatml_role}\n")`：单独 tokenize **头部**是一条完整控制串。
- `body_ids = tokenize_fn(f"{content}<|im_end|>\n")`：正文 + 终止符一起 tokenize。
- `input_ids.extend(header_ids)` + `loss_mask.extend([0] * len(header_ids))`：**头部永远 `loss_mask=0`**——`<|im_start|>assistant\n` 是"老师给的提示"，不算学生作答。
- `mask_val = 1 if msg["loss_mask"] == 1 else 0`：把上游的 `loss_mask` 归一成 0/1（防外部传入非 1 的真值，如 `True`/`2`）。
- `input_ids.extend(body_ids)` + `loss_mask.extend([mask_val] * len(body_ids))`：正文位**整体**取 `mask_val`；对 assistant 而言包含 `正文 + <|im_end|>\n`，即**终止符也参与 loss**（这让模型学会"该收尾时就收尾"）。
- `return input_ids, loss_mask`：两条等长序列，直接喂给任意 Trainer 的 `labels` 掩码逻辑。

> `trajectory_to_sft_record`（`masking.py` L43–60）是同一份掩码语义的**文本导出**版本：只把 `loss_mask=1` 的 `assistant` 内容拼成 SFT JSONL 记录，
> 因此 SFT 导出与 RL Token 掩码**共享同一份 truth**，不会出现"SFT 训了工具返回、RL 却没训"的口径分裂。

### ④ 设计取舍与反例推演

- **取舍 1：跑完整条轨迹也不拦截重复调用**。反例：若 Runner 见到 `sig in seen_signatures` 就短路返回缓存结果，模型学不到"重复调用会浪费预算"，而且**环境不再是真实状态机**（比如重复 `cancel_order` 第二次本应报 `BUSINESS_RULE_VIOLATION`，短路后模型永远看不到了）。这里选择"如实执行 + 记账惩罚"，让惩罚来自奖励而非环境伪造。
- **取舍 2：瞬态故障排除出 `seen_signatures`**。反例推演：若写进去了，模型在第 1 轮 `get_user(10001)` 遭遇瞬态故障、第 2 轮合规重试，会被记 `dup_count=1` 扣 `0.08`。结果是**惩罚"重试"这一正确行为**，模型会倾向于换不合理的参数绕路、或直接放弃任务，训练信号被系统性污染。这条排除规则在 `env.py` 注入瞬态故障的**当下**就必须成立，因为 `seed` 是确定性的，故障位置固定，模型每次都会踩同一坑。
- **取舍 3：`invalid_count` 只认三类错误码**。把 `BUSINESS_RULE_VIOLATION` / `POLICY_LIMIT_EXCEEDED` 排除在"无效调用"之外，是因为它们本质是**任务推理失败**（如超额发券），已经在 `outcome` 上扣分；若双重惩罚，会造成"一个错误扣两次"，梯度方向被放大且不可解释。
- **取舍 4：头部 `loss_mask=0`、终止符 `loss_mask=1`**。头部若也进 loss，模型会浪费容量去预测 `<|im_start|>` 这种确定性控制串；终止符不进 loss，则模型缺乏"何时停"的监督，推理时倾向无限续写，直接抬高 `max_turns_reached` 比例。
- **取舍 5：注入式 `tokenize_fn`**。反例：若在模块顶层 `from transformers import AutoTokenizer`，本机无 GPU 无模型权重的环境下任何 SFT 相关代码都 import 不了，32 个单元测试里的 masking 测试直接变成 `ImportError`。注入式让 masking 逻辑**纯函数化**，可用字符级假 tokenizer 断言每一位掩码值。

---

## 3.3 `★` 分层可验证奖励层：`rewards/verifiable.py`

### ① 直觉类比

把奖励想成**工资单**，一行一行：
1. **`outcome`（主绩效）**：任务真做成了吗？`0` ~ `1`，来自 `env.verify()`。
2. **`format_score`（格式补贴，带门控的奖金）**：表格填得规范吗？给 `0.15` 的补贴 × `format_valid_ratio`。
   但**门是闸机**：三种门控策略决定你能不能领到这笔钱。
3. **`efficiency_penalty` / `invalid_penalty`（罚款）**：重复调用 `0.08/次`、无效调用 `0.05/次`、超轮 `0.10`，
   而且**总罚款封顶 `0.35`**，超顶后**按比例分摊**（不是砍最后一笔）。

### ② 核心类与数据契约表

| 符号 | 位置 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `FormatBonusMode` | `../../src/agent_posttrain/rewards/verifiable.py` L11 | `Literal["always", "require_positive_outcome", "require_success"]` | 三档门控 |
| `RewardConfig` | `verifiable.py` L14–30 | `outcome_weight=1.0`、`format_bonus=0.15`、**`format_bonus_mode="always"`**、`duplicate_call_penalty=0.08`、`invalid_call_penalty=0.05`、`max_turn_exceeded_penalty=0.10`、`max_penalty_cap=0.35` | 含 `from_yaml(path)`，评测/采样脚本真实加载 `protocol.yaml` |
| `compute_trajectory_reward(trajectory, config=None)` | `verifiable.py` L33–114 | `config=None` → 用默认 `RewardConfig()` | 输出 `total` + 12 项 `diagnostics` |

**三档 `format_bonus_mode` 行为对照**

| 模式 | 能领格式补贴的条件 | 风险 | 适用场景 |
| :--- | :--- | :--- | :--- |
| `always` | `answered_cleanly` 即可 | **最大**：随便躺平也能白嫖 `+0.15` | 仅早期冷启动；仓库代码默认值 |
| `require_positive_outcome` | `answered_cleanly and outcome_raw > 0.0` | **中等**：任何能拿到"部分分"的行为都能领 | 过渡档（`protocol.yaml` 当前配置） |
| `require_success` | `answered_cleanly and is_success` | **最小**：必须真通关 | 正式 RLVR 训练档 |

> [!WARNING]
> **代码默认值 ≠ 配置值，这是必须记住的一处口径差异**
> `RewardConfig` 的字段默认值是 `format_bonus_mode="always"`（`verifiable.py` L14–30），
> 而 `configs/protocol.yaml` L20–31 写的是 `"require_positive_outcome"`。
> 评测与采样脚本通过 `RewardConfig.from_yaml()` 加载 YAML，所以**线上走的是门控档**；
> 但只要有人手写 `compute_trajectory_reward(traj)` 不传 config，就会静默退化到 `always`——这正是下一段"真实事故"的温床。

**封顶比例分摊公式（读法）**

```
raw_eff_penalty     = duplicate_calls * 0.08  +  (0.10 if terminated_reason == "max_turns_reached" else 0)
raw_invalid_penalty = invalid_calls   * 0.05
total_penalty       = min(0.35, raw_eff_penalty + raw_invalid_penalty)      # 总惩罚封顶
scale               = total_penalty / (raw_eff_penalty + raw_invalid_penalty)   # 仅在 >0 时算
efficiency_penalty  = round(raw_eff_penalty     * scale, 4)                 # 按原始权重比例分摊
invalid_penalty     = round(raw_invalid_penalty * scale, 4)
total               = round(outcome + format_score - efficiency_penalty - invalid_penalty, 4)
```

关键点：**按比例分摊**而非"先扣完一类再扣另一类"。例：`raw_eff=0.26`（2 次重复 + 超轮）、`raw_invalid=0.20`（4 次无效），
合计 `0.46 > 0.35`，`scale = 0.35/0.46 ≈ 0.7609` → `efficiency_penalty ≈ 0.1978`、`invalid_penalty ≈ 0.1522`，
两项之和恒等于 `0.35`，**且二者比值保持 13:10 不变**——重复调用与无效调用的相对严重程度不被扭曲。

### ③ 原样核心源码 + 逐行中文注释

**片段｜门控 + 封顶分摊（`../../src/agent_posttrain/rewards/verifiable.py#L53-L92`）**

```python
    # 防 Format Hacking：必须成功以 <answer> 正常收尾，并按门控模式检查是否允许领取格式奖励
    answered_cleanly = trajectory.terminated_reason == "answered" and bool(trajectory.final_answer)
    if cfg.format_bonus_mode == "always":
        format_eligible = answered_cleanly
    elif cfg.format_bonus_mode == "require_positive_outcome":
        format_eligible = answered_cleanly and outcome_raw > 0.0
    else:
        format_eligible = answered_cleanly and is_success

    if format_eligible:
        format_score = round(cfg.format_bonus * format_valid_ratio, 4)
    else:
        format_score = 0.0
...
    raw_eff_penalty = duplicate_calls * cfg.duplicate_call_penalty
    if trajectory.terminated_reason == "max_turns_reached":
        raw_eff_penalty += cfg.max_turn_exceeded_penalty

    raw_invalid_penalty = invalid_calls * cfg.invalid_call_penalty

    # 总惩罚设封顶，避免探索期出现极端负梯度破坏训练稳定性
    total_penalty = min(cfg.max_penalty_cap, raw_eff_penalty + raw_invalid_penalty)
    if raw_eff_penalty + raw_invalid_penalty > 0:
        scale = total_penalty / (raw_eff_penalty + raw_invalid_penalty)
        efficiency_penalty = round(raw_eff_penalty * scale, 4)
        invalid_penalty = round(raw_invalid_penalty * scale, 4)
    else:
        efficiency_penalty = 0.0
        invalid_penalty = 0.0

    total = round(outcome + format_score - efficiency_penalty - invalid_penalty, 4)
```

逐行注释：

- `# 防 Format Hacking：...`：这一段的**目的句**——格式补贴不能白给，必须先证明"干过活"。
- `answered_cleanly = trajectory.terminated_reason == "answered" and bool(trajectory.final_answer)`：**第一道硬闸**：必须以 `<answer>` 正常收尾且答案非空；`max_turns_reached` / 空答案一律没有资格。
- `if cfg.format_bonus_mode == "always":` → `format_eligible = answered_cleanly`：一档，只要正常收尾就给。
- `elif ... == "require_positive_outcome":` → `and outcome_raw > 0.0`：二档，验证分必须**严格大于 0**。
- `else:` → `and is_success`：三档（`require_success`），必须 `success=True` 才算。
- `if format_eligible: format_score = round(cfg.format_bonus * format_valid_ratio, 4)`：补贴按"格式合法轮次占比"线性打折，`0.15 × 0.75 = 0.1125` 这类连续信号比 0/1 更好学。
- `else: format_score = 0.0`：被闸机挡下就是 0；诊断里的 `format_bonus_gated_out` 会记下"本可拿但被拦"。
- `...`：中间是被略去的 `outcome` 加权与 `is_success` 判定部分（见 `verifiable.py` L33–52）。
- `raw_eff_penalty = duplicate_calls * cfg.duplicate_call_penalty`：重复调用罚款，`duplicate_calls` 来自 Runner 的 `dup_count` 累加。
- `if trajectory.terminated_reason == "max_turns_reached": raw_eff_penalty += cfg.max_turn_exceeded_penalty`：**没答完 = 效率事故**，额外 `+0.10`；这里罚的是"效率"，所以归入 `efficiency_penalty` 桶。
- `raw_invalid_penalty = invalid_calls * cfg.invalid_call_penalty`：无效调用罚款（`UNKNOWN_TOOL` / `INVALID_ARGUMENT` / `SCHEMA_VALIDATION_ERROR` 三类）。
- `# 总惩罚设封顶...`：设计意图注释——探索期模型会频繁犯错，不封顶会出现 `-1.5` 这种极端负奖励，value head 直接学崩。
- `total_penalty = min(cfg.max_penalty_cap, raw_eff_penalty + raw_invalid_penalty)`：封顶点 `0.35`。
- `if raw_eff_penalty + raw_invalid_penalty > 0:`：**必须判 >0**，否则除零。
- `scale = total_penalty / (raw_eff_penalty + raw_invalid_penalty)`：封顶时的折减系数，未触顶时恒为 `1.0`。
- `efficiency_penalty = round(raw_eff_penalty * scale, 4)` / `invalid_penalty = round(raw_invalid_penalty * scale, 4)`：**按比例分摊**，两类罚款维持原始权重比。
- `else: ... = 0.0`：无惩罚路径显式清零，避免 `NaN`/脏值。
- `total = round(outcome + format_score - efficiency_penalty - invalid_penalty, 4)`：最终奖励 = 主信号 + 门控补贴 − 两类罚款，四位小数落盘。

### ④ 真实事故：Dummy Mock「躺平不改库」拿 `0.2722` 击穿门控

> [!CAUTION]
> **`[本项目已实踩]` Step 1.2 本地 Mock 验收**
> Dummy Mock **什么工具都不调、直接空答**：`Pass@1 = 0%`，
> 但 `AvgScore = 0.2722`，**白嫖了约 `+0.15` 的格式分**，`require_positive_outcome` 门控被击穿。

**事故机理（逐步推演）**

1. 环境 B 的 `verification.score` 不是二值，而是**多条断言的通过率**：`db_assertions` + 表级 `side_effect_guard` + `answer_must_contain` 逐条计数。
2. 「躺平不改库」这个行为，**天然满足**「未改动无关表 / 无关行未篡改」这类断言——什么都不做，当然没有副作用。
   于是 `verification.score > 0`（本仓库实测均值 `0.2722`），`success` 仍为 `False`。
3. 奖励侧 `require_positive_outcome` 的判据是 `outcome_raw > 0.0`——**只看正负，不看是否 `success`**。
   `0.2722 > 0.0` 成立 → `format_eligible = True` → `format_score = 0.15 × format_valid_ratio > 0`。
4. 结果：一个**什么正事都没干**的策略拿到约 `+0.15` 补贴。如果这是 RL 训练，模型会迅速收敛到"躺平 + 格式完美"这个局部最优——
   **这就是典型的 Format Reward Hacking，且它不需要模型作弊，只需要奖励函数有洞。**

**修复与防线（已在仓库落地）**

| 防线 | 位置 | 作用 |
| :--- | :--- | :--- |
| `format_bonus_mode="require_success"` | `configs/protocol.yaml` L20–31 + `verifiable.py` L63–64 | 把闸门从 `outcome_raw > 0` 提升到 `is_success`；躺平的 `score=0.2722` 但 `success=False`，**领不到一分补贴** |
| `format_bonus_gated_out` 诊断项 | `verifiable.py` `diagnostics` 12 项之一 | 直接监控"本可拿被拦"的次数，**门控是否在工作一眼可见** |
| `metrics.py` 的「格式白嫖拦截率」 | `eval/metrics.py` L36–58 的 5+1 维指标 | 进评测主表，防止未来有人改回 `always` 而无人察觉 |

**取舍与反例推演**

- **取舍：为什么当初不直接上 `require_success`，而要有三档？**
  冷启动阶段（如 3B 模型在 `tool_sandbox` 上 Pass@1 长期为 0）若一上来就 `require_success`，
  格式补贴永远为 0，**唯一有效梯度是 outcome**——但 outcome 也常为 0，整批 rollout 奖励全是 0，
  梯度彻底消失（no signal）。`always` / `require_positive_outcome` 是**用一点被 hack 的风险换取早期可学习的稠密信号**，
  属于有意识的工程取舍，前提是**评测里必须有 `format_bonus_gated_out` 之类的监控项**，在模型具备通关能力后及时收紧。
- **反例推演 1**：若把封顶改成"砍掉超出的最后一笔"，则 `raw_eff=0.26`、`raw_invalid=0.20` 时
  `invalid_penalty` 会被砍到 `0.09`（`0.35-0.26`），同样总惩罚 `0.35`，但**权重比从 13:10 变成 26:9**，
  等于"重复调用"相对"无效调用"被系统性加重，训练目标被暗中改写。比例分摊避免了这个隐式偏好。
- **反例推演 2**：若 `outcome_weight` 调大（比如 `3.0`）而 `max_penalty_cap` 不动，则有效惩罚占比被稀释到 `0.35/3 ≈ 0.12`，
  重复调用几乎不再痛——这说明**惩罚上限必须与 `outcome_weight` 成比例地同步调**，否则封顶机制会静默失效。

---

## 3.4 `★` 双域可验证沙箱层：`envs/research/` 与 `envs/tool_sandbox/`

> [!TIP]
> **前置工程概念大白话速补卡**（只需 90 秒，后面所有代码都讲得通）
>
> **1. 依赖注入（DI，Dependency Injection）**
> 类比：**点外卖 vs 自己做饭**。自己做饭 = 函数内部 `import faiss`、内部 `AutoTokenizer.from_pretrained(...)`，厨房必须是满配的，否则整栋楼塌。
> 依赖注入 = 把"厨具"当参数传进来：`build_qwen_token_loss_mask(traj, tokenize_fn=...)`、`HybridRRFRetriever(bm25, dense_search_fn=...)`。
> 好处：本机没有 GPU / 没有模型权重时，传入一个"假厨具"（Mock 函数）就能跑单元测试；云端换成真厨具零改动。
> **本仓库里出现的每一处 `*_fn` 参数、每一个 `Protocol` 类（`ModelBackend`、`BaseRetriever`），都是在做依赖注入。**
>
> **2. 关系型数据库 + 5 张表 + 主外键**
> 类比：**Excel 多个工作表，用「身份证号」互相引用**。
> - **主键（Primary Key）** = 每行的身份证号（`users.user_id`、`orders.order_id`），唯一且非空。
> - **外键（Foreign Key）** = "这一单属于哪个用户"的引用列（`orders.user_id` → `users.user_id`）。
> - **外键约束** = 学校规定：**不能给不存在的学生办借书证**。SQLite 里必须显式 `PRAGMA foreign_keys = ON;` 才生效（默认是关的！这是本仓库 `db.py` L68 必写这一行代码的原因）。
> - **CHECK 约束** = 表格里写死的规则："库存不能为负"、"订单状态只能是这 5 个值之一"——数据库自己挡住非法数据，不靠应用层自觉。
> - 环境 B 的 5 张表：`users`（用户/会员等级/余额）、`products`（商品/库存）、`orders`（订单/地址/状态）、`coupons`（优惠券/金额/归属）、`tickets`（客服工单）。
>   4 条外键保证"订单→用户""订单→商品""优惠券→用户""工单→订单"的关系不会指向虚空。
>
> **3. B+ 树索引 vs 哈希 / 倒排 / 向量检索（四种"找东西"的方式）**
> - **B+ 树索引**（数据库用的）= **图书馆按书名首字母排架**：有序、支持范围查询（"价格 100~200 的书"）、支持等值查（"找 `user_id=10001`"）。
>   为什么关系数据库默认用它：**顺序保持**，`>=`、`ORDER BY`、前模糊 `like 'abc%'` 都能用；哈希做不到范围查。
> - **哈希索引** = **字典按拼音查词**：等值查找 O(1) 极快，但**范围查询完全无用**（要么全中要么查不到）。
> - **倒排索引 / BM25**（环境 A 的 `retriever.py` 用的）= **书后的人名索引表**：`词 → 出现在哪些页`，再按"词频 × 稀有度"打分。
>   它擅长**关键词精确命中**，但不理解"同义词"（搜"笔记本电脑"未必命中原句写"小型计算机"的段落）。
> - **向量检索 / 稠密检索**（环境 A 的 `dense.py` 用的）= **按"内容味道"挑书**：把每段话压成一个 768 维坐标（embedding），
>   语义相近的段落坐标就相邻，用余弦相似度找最近邻（`faiss.IndexFlatIP` 在 L2 归一化后就是余弦）。擅长语义泛化，但**对精确编号/人名容易失灵**。
> - **所以本仓库用 RRF 把后两者融合**（`1/(60+rank)` 相加）：关键词捡精确命中，向量捡语义命中，谁在某一路排得靠前谁加分——**互不干扰的双路打分，无需调权重**。

### 3.4.1 环境 A：`envs/research/` — Deep Research 多跳检索 + 安全计算

**① 直觉类比**

环境 A 是**一间只有阅览窗、不可写入的图书馆**：`search`（在卡片柜查），`read_passage`（把某页拿到窗边细读），
`python_calc`（用图书馆提供的计算器算 `175% × 12` 或两个日期差几天），最后交一张 `<answer>` 纸条。
图书馆本身**无状态**（`reset()` 只清轨迹，不重建数据），所有不可逆风险都集中在"计算器"上——所以计算器必须坐在防弹玻璃后面（AST 白名单）。

**② 核心类与数据契约表**

| 文件（行数） | 核心符号（行号 / 默认值） | 职责 |
| :--- | :--- | :--- |
| `corpus.py`（42） | `Document` L10–16（`doc_id`, `title`, `text`, `metadata`）；`load_jsonl_corpus` L19–42 | JSONL 语料加载，校验每行必含 `doc_id` 与 `text` |
| `dataset_builder.py`（172） | `_doc_fingerprint` L15–17（SHA-1）；`ResearchCorpusBuilder(max_docs=None)` L20–155；`check_research_split_leakage` L157–172 | 多源合并去重 + 跨 split 泄漏检测 |
| `retriever.py`（190） | `SearchHit` L17–23；`tokenize_multilingual` L32–55；`BM25Retriever(documents, snippet_chars=320)` L58–113；`HybridRRFRetriever(bm25_retriever, dense_search_fn=None, rrf_k=60)` L116–163；`RemoteRetrieverClient(base_url="http://127.0.0.1:8765", timeout=10.0)` L166–190 | 双语分词 + BM25 + RRF + 远程客户端 |
| `dense.py`（221） | `DenseIndexMeta` L17–23；`DenseVectorRetriever.build_and_save`（`model_name="BAAI/bge-base-en-v1.5"`, `batch_size=128`, `use_faiss=True`）；`search(query, top_k=3)` L61–221 | FAISS + 纯 Python 回退 |
| `server.py`（73） | `SearchRequest` L14–16（`top_k` 默认 3，范围 1–20）；`BatchSearchRequest` L19–21（`queries` 1–128）；`create_search_app(retriever)` L29–57；`create_app_from_env()` L60–73 | FastAPI 4 路由 + 多进程工厂 |
| `calc.py`（135） | `_SAFE_FUNCS` L40–52（11 个白名单函数）；`_MAX_EXPONENT=100`、`_MAX_ABS_BASE_FOR_POW=1e6` L24–25；`safe_eval_expression` L59–84；`_eval_node` L87–135 | AST 白名单安全计算器 |
| `env.py`（354） | `normalize_qa_answer` L21–29；`compute_em_f1` L42–74；`ResearchEnv(retriever, default_top_k=3, max_top_k=8, max_passage_chars=1800)` L77–303；`get_sample_research_tasks` L306–354 | 3 工具 + EM/F1 双信号 |

> [!IMPORTANT]
> **「24,668 篇」不是硬编码数字，是实测去重结果（口径必须说清）**
> - `dataset_builder.py` L15–56 用 **SHA-1 内容指纹**（`_doc_fingerprint(title, text)`）去重，**代码里没有任何 `24668` 常量**。
> - 实际数据来自 Colab 运行 `scripts/build_research_corpus.py`，采样参数：`hotpot_train=2000, hotpot_dev=200, wiki2_ood=150, musique_ood=150`；
>   合并 + 内容指纹去重后**落盘得到 `num_corpus_docs: 24668`**（实证：`outputs/eval/week1_base_3b/research_data_manifest.json` L1–10）。
> - 同一份 manifest 里 **`dense_index: null`** —— 说明**这一轮构建没有启用 FAISS**，走的是纯 BM25 检索。
>   这解释了为什么基线评测能在无 GPU 的环境下完成，也说明**稠密检索是可选增强而非必需路径**。

**③ 原样核心源码 + 逐行中文注释**

**片段 A｜SHA-1 内容指纹去重与 `wiki_XXXXXX` 递增 ID（`../../src/agent_posttrain/envs/research/dataset_builder.py#L36-L56`）**

```python
    def add_document(self, title: str, text: str, metadata: dict[str, Any] | None = None) -> str | None:
        clean_title = title.strip()
        clean_text = " ".join(text.split()).strip()
        if not clean_title or not clean_text:
            return None
        fp = _doc_fingerprint(clean_title, clean_text)
        if fp in self._seen:
            return self._seen[fp]
        if self._max_docs is not None and len(self._docs) >= self._max_docs:
            return None
        doc_id = f"wiki_{len(self._docs) + 1:06d}"
        self._seen[fp] = doc_id
        self._docs.append(
            Document(
                doc_id=doc_id,
                title=clean_title,
                text=clean_text,
                metadata=metadata or {},
            )
        )
        return doc_id
```

逐行注释：

- `def add_document(self, title, text, metadata=None) -> str | None`：返回 `doc_id`（新建或**命中已存在**），返回 `None` 表示被丢弃（空/超上限）。
- `clean_title = title.strip()`：标题只去首尾空白保留内部结构。
- `clean_text = " ".join(text.split()).strip()`：正文**折叠所有空白**（多空格/换行/制表统一成单空格）——这一步是去重的**前提**：同一段话在 HotpotQA 与 MuSiQue 里换行方式不同，不归一化就永远都是"不同指纹"。
- `if not clean_title or not clean_text: return None`：空标题或空正文直接丢。
- `fp = _doc_fingerprint(clean_title, clean_text)`：**SHA-1 内容指纹**（`L15–17`），标题与正文一起哈希——标题不同但正文相同的段落视为**不同**段落（标题参与语义）。
- `if fp in self._seen: return self._seen[fp]`：**去重命中直接复用旧 ID**（注意：返回的是已有 ID 而不是 `None`，调用方仍可建立引用关系。
- `if self._max_docs is not None and len(self._docs) >= self._max_docs: return None`：上限保护，用于 `limit` / 调试规模截断。
- `doc_id = f"wiki_{len(self._docs) + 1:06d}"`：**递增 + 6 位零填充**（`wiki_000001`），ID 稳定可预测、便于日志排序与人工核对；`+1` 是因为 `len` 从 0 开始。
- `self._seen[fp] = doc_id`：指纹 → ID 反向索引，供后续去重。
- `self._docs.append(Document(...))`：落库；`metadata or {}` 避免 `None` 污染下游 Pydantic 校验与 JSONL 序列化。
- `return doc_id`：调用方可继续用它 `ingest_*` 建 QA 答案指向。

**片段 B｜BM25 + Dense 的 RRF 融合（`../../src/agent_posttrain/envs/research/retriever.py#L135-L163`）**

```python
    def search(self, query: str, top_k: int = 3) -> list[SearchHit]:
        if self._dense_search_fn is None:
            return self._bm25.search(query, top_k=top_k)

        candidate_k = max(top_k * 3, 10)
        bm25_hits = self._bm25.search(query, top_k=candidate_k)
        dense_hits = self._dense_search_fn(query, candidate_k)

        fused_scores: dict[str, float] = {}
        hit_cache: dict[str, SearchHit] = {}

        for rank, hit in enumerate(bm25_hits, start=1):
            fused_scores[hit.doc_id] = fused_scores.get(hit.doc_id, 0.0) + 1.0 / (self._rrf_k + rank)
            hit_cache[hit.doc_id] = hit

        for rank, hit in enumerate(dense_hits, start=1):
            fused_scores[hit.doc_id] = fused_scores.get(hit.doc_id, 0.0) + 1.0 / (self._rrf_k + rank)
            hit_cache.setdefault(hit.doc_id, hit)

        ranked_ids = sorted(fused_scores.keys(), key=lambda d: fused_scores[d], reverse=True)
        return [
            SearchHit(
                doc_id=doc_id,
                title=hit_cache[doc_id].title,
                snippet=hit_cache[doc_id].snippet,
                score=round(fused_scores[doc_id], 6),
            )
            for doc_id in ranked_ids[:top_k]
        ]
```

逐行注释：

- `def search(self, query: str, top_k: int = 3) -> list[SearchHit]`：与 `BaseRetriever` Protocol 对齐的统一签名。
- `if self._dense_search_fn is None: return self._bm25.search(query, top_k=top_k)`：**降级路径**（依赖注入为空 = 没开稠密），此时与纯 BM25 行为完全一致——保证 `dense_index: null` 时检索可用。
- `candidate_k = max(top_k * 3, 10)`：**召回放大**（`top_k=3` → 10）：RRF 需要两路各有足够长的候选池才谈得上"融合"；直接用 `top_k` 会让两路交集太小。
- `bm25_hits = self._bm25.search(query, top_k=candidate_k)`：稀疏路（关键词）。
- `dense_hits = self._dense_search_fn(query, candidate_k)`：稠密路（语义），同样是注入函数。
- `fused_scores: dict[str, float] = {}`：`doc_id → 融合分` 累加器。
- `hit_cache: dict[str, SearchHit] = {}`：保存标题/片段文本，避免最后还要回头查库。
- `for rank, hit in enumerate(bm25_hits, start=1)`：`start=1` 让排名从 1 开始（`rrf_k + 1` 而不是 `rrf_k + 0`）。
- `fused_scores[...] = fused_scores.get(..., 0.0) + 1.0 / (self._rrf_k + rank)`：**RRF 核心公式** `1/(k+rank)`，`rrf_k=60`（`L116–163`，经典取值）。注意**只用排名不用分数**——这是 RRF 最强的地方：BM25 的 `get_score` 与余弦相似度**量纲完全不同**，排名却天然可比。
- `hit_cache[hit.doc_id] = hit`：稀疏路的命中直接写入（首次）。
- `for rank, hit in enumerate(dense_hits, start=1)`：稠密路同构逻辑。
- `hit_cache.setdefault(hit.doc_id, hit)`：**只有稀疏路缺席时才用稠密路的文本**（`setdefault`），保证两条路都命中时优先保留 BM25 的高亮片段。
- `ranked_ids = sorted(fused_scores.keys(), key=lambda d: fused_scores[d], reverse=True)`：按融合分降序。
- `SearchHit(..., score=round(fused_scores[doc_id], 6))`：六位小数落盘，稳定可比。
- `for doc_id in ranked_ids[:top_k]`：只返回 `top_k`；候选池里的其余 doc 只做融合垫脚石。

**其余 4 个文件（速读要点）**

- **`dense.py`（221 行）**：`build_and_save(model_name="BAAI/bge-base-en-v1.5", batch_size=128, use_faiss=True)` → 落盘 `dense.faiss` + `doc_ids.json` + `meta.json`（`DenseIndexMeta` L17–23：`model_name`, `dim`, `num_documents`, `backend="faiss"`）。
  向量先 `_l2_normalize`（L26–30），再用 `faiss.IndexFlatIP` 做内积检索 —— **L2 归一化后内积 ≡ 余弦相似度**。
  三处**延迟导入**（`sentence_transformers` / `faiss` / `numpy`）配合 `embed_fn` 注入 + `use_faiss=False`，本机无重依赖时回退为**纯 Python 精确余弦点积**（正确性等价，慢但零依赖）。
- **`server.py`（73 行）**：`create_search_app(retriever)` L29–57 挂 4 条路由：`/health`（存活探针）、`/search`（单条，`top_k` 默认 3 且约束 `1..20`，挡掉"一次要 1000 条"的滥用）、`/batch_search`（`queries` 1–128 条，批量降 RTT）、`/doc/{doc_id}`（按 ID 取全文）。
  `create_app_from_env()` L60–73 用 `RESEARCH_CORPUS_PATH` / `RESEARCH_DENSE_INDEX_DIR` / `RESEARCH_DENSE_MODEL` 三个环境变量构造 app，配合 `uvicorn --workers N --factory` 起多进程——**索引只读，所以多进程共享零一致性问题**。
  对应客户端是 `RemoteRetrieverClient(base_url="http://127.0.0.1:8765", timeout=10.0)`（`retriever.py` L166–190）。
- **`calc.py`（135 行）**：**纯 AST 白名单**递归求值，**完全不 call `eval()`**。限制：表达式 ≤256 字符；禁属性访问 / 变量名 / 关键字参数；`pow` 与 `**` 双向限幅（指数 ≤100、底数绝对值 ≤1e6）防"`9**9**9` 式"CPU DoS；除零抛 `ZeroDivisionError`；输出整数转 `int`、浮点 `round(..., 8)` 去浮点噪声。`_SAFE_FUNCS` L40–52 共 **11 个**白名单函数（含 `_days_between` 日期差与 `_pct_change` 百分比变化两个业务函数）。
- **`env.py`（354 行）**：`normalize_qa_answer` L21–29 去千分位逗号 / 中英标点 / 英语冠词 `a an the`；`compute_em_f1` L42–74 中文按**字**、英文按**词**做 Counter 算 Token-F1，**多参考答案取最优**（`ground_truths` 是列表，任一答法命中即算对，这是多跳 QA 数据集常见形态）；`score_mode="em_f1_blend"` 时 `score = 0.5*EM + 0.5*F1`，成功条件为 `em >= 1.0 or (score_mode != "em_only" and f1 >= 0.85)` —— 即**F1 ≥ 0.85 的"几乎全对"也算成功**，避免因为大小写/介词差异把正确回答判死；`close()` 向下透传 `retriever.close()`，防止远程连接或 FAISS 句柄泄漏。

**④ 设计取舍与反例推演**

- **取舍 1：为什么用 SHA-1 内容指纹，而不用 `(title, text)` 元组做 key？**
  元组占内存（长文本复制）；SHA-1 定长 40 字符，1 万级语料内存可控，且能被直接写进 manifest 做审计。代价是理论碰撞——工程上用 SHA-1 去重属于可接受风险（碰撞概率可忽略，且碰撞后果只是少一篇文档）。
- **取舍 2：为什么 `rrf_k=60` 而不是可学习权重？**
  RRF 的 `1/(k+rank)` 让排名变化的影响**平滑**：`k=60` 时第 1 名与第 2 名的分差是 `1/61 - 1/62 ≈ 0.00026`，非常温和；第 1 名与第 10 名差 `1/61 - 1/70 ≈ 0.0021`。若把 `k` 设成 0，第 1 名 `1.0`、第 2 名 `0.5`——一路独大，融合就退化成"谁排第一听谁的"。**`k=60` 是社区经验值：足够平滑、无需调参、无训练成本**。反例：若用 `score = 0.5*bm25_score + 0.5*cosine` 直接加权，就需要对两个量纲做归一化，且换 embedding 模型就要重新调权——**RRF 的唯一"超参"是 `k`，鲁棒得多**。
- **取舍 3：`pr` 为什么 `read_passage` 要设 `max_passage_chars=1800` 且 `search` 只给 `snippet_chars=320`？**
  这是**分层信息成本**：`search` 廉价、只给 320 字符片段（够判断是否相关）；`read_passage` 昂贵、给 1800 字符正文（够答题）。若 `search` 直接返回全文，上下文一次就爆，且模型失去"是否要深入读这一篇"的决策机会——**这一步的设计本身就是"检索决策"这一能力，要在训练信号里保留**。
- **取舍 4：`calc.py` 为什么不用 `eval()` + 沙箱？**
  因为**没有真正的 Python 沙箱是廉价的**：`eval` 能通过 `().__class__.__bases__[0].__subclasses__()` 之类反射链逃逸，即便禁 `__builtins__` 也有数十种已知逃逸技巧。AST 白名单是**默认拒绝**（任何未列出的节点类型一律 `UnsafeExpressionError`），攻击面只有"11 个白名单函数 + 6 类二元运算符"，**可穷举审计**。反例推演：若只做字符串黑名单（`if "import" in expr: raise`），`\x69mport` 或 `getattr(__builtins__, ...)` 就能绕过；白名单从根上避免了这类军备竞赛。

### 3.4.2 环境 B：`envs/tool_sandbox/` — SQLite 确定性电商状态沙箱

**① 直觉类比**

环境 B 是**一间可写但会被"事后验尸"的小型电商后台**：5 张表（用户/商品/订单/优惠券/工单）、9 个带 Pydantic 参数校验的工具、每次 `reset()` 从零重建 `:memory:` SQLite。
模型可以真的下命令 —— 真的改库（`cancel_order` 真的把订单状态改成 cancelled、把商品库存加回去、把钱退给用户），
**但终局有三人验收**：① `db_assertions`（该改的值改对了吗）；② 表级 `side_effect_guard`（不该动的表动了吗）；③ `answer_must_contain`（结论说对了吗）。三者全过才算 `success=True`。

**② 核心类与数据契约表**

| 文件（行数） | 核心符号（行号 / 默认值） | 职责 |
| :--- | :--- | :--- |
| `db.py`（142） | `_SCHEMA_SQL` L6–53（5 表 DDL + CHECK + 4 条 FK）；`_TABLES = ("users", "products", "orders", "coupons", "tickets")` L55；`SandboxDatabase` L58–142 | 每次 `reset()` 独立 `:memory:` 连接 + `PRAGMA foreign_keys = ON;`；`apply_overrides` / `snapshot` / `diff_from_initial` / `next_id` |
| `tools.py`（439） | `_FORBIDDEN_SQL_RE` L13–16；**9 个** Pydantic 参数模型 L19–61；`EcommerceToolkit(enable_readonly_sql=True)` L64–439 | 4 只读业务 + 4 写操作 + 1 条件只读 SQL |
| `env.py`（176） | `ToolSandboxEnv(enable_readonly_sql=True, transient_error_prob=0.0, seed=None)` L15–170；`_values_match(actual, expected)` L173–176（浮点容差 `1e-6`） | 确定性种子 + 瞬态故障注入 + 三重 verify |
| `tasks.py`（156） | `get_sample_tool_sandbox_tasks()` L6–156 | 5 道零下载种子任务 |
| `task_generator.py`（891） | `ID_TEMPLATES` L12–19（6 类）、`OOD_TEMPLATES` L21–25（3 类）、`OraclePlan` L51–56、`GeneratedDatasetBundle` L59–66、`generate_tool_sandbox_dataset(*, train_size=360, dev_size=72, ood_size=60, seed=2026)` L792–826、`verify_oracle_solvability` L829–860、`check_dataset_leakage` L863–891 | 世界生成 + Oracle 验收 + 防泄漏 |

**9 个工具全清单（`tools.py` L19–61）**

| # | 工具名 | 参数模型 | 类型 | 关键约束 |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `get_user` | `GetUserArgs` | 只读 | 查会员等级与余额 |
| 2 | `list_user_orders` | `ListUserOrdersArgs` | 只读 | 按用户列订单 |
| 3 | `get_order` | `OrderIdArgs` | 只读 | 单订单详情 |
| 4 | `get_product` | `ProductIdArgs` | 只读 | 商品与库存 |
| 5 | `update_order_address` | `UpdateOrderAddressArgs` | 写 | 已发货订单被规则拦截（`BUSINESS_RULE_VIOLATION`） |
| 6 | `cancel_order` | `CancelOrderArgs` | 写 | `with db.conn:` 原子更新 orders/products/users 三表（L332–347） |
| 7 | `issue_coupon` | `IssueCouponArgs` | 写 | 会员限额：`gold <= 100.0`、`standard <= 50.0`（L368–378） |
| 8 | `create_support_ticket` | `CreateSupportTicketArgs` | 写 | 工单落 `tickets` 表 |
| 9 | `query_readonly_sql` | `ReadonlySqlArgs` | 条件只读 | 三重写保护（L426–439），结果截断前 50 行 |

> [!NOTE]
> **文档口径纠偏**：仓库根 `README.md` **L42** 仍写着"8 个严格校验工具"，**实际源码为 9 个**（`tools.py` L19–61 的 9 个 Pydantic 参数模型 + `EcommerceToolkit` 里 9 个 handler）。
> 差异来自 `query_readonly_sql` 是后加的"条件只读"工具（受 `enable_readonly_sql` 开关控制）。**以源码为准，不要以 README 为准。**

**③ 原样核心源码 + 逐行中文注释**

**片段 A｜表级 Side-Effect Guard + 确定性瞬态故障注入（`../../src/agent_posttrain/envs/tool_sandbox/env.py#L56-L77`、`#L111-L127`）**

```python
        # 确定性瞬态故障注入（env.py L56-77）
        if self._seed is not None:
            digest = hashlib.sha256(f"{self._seed}:{task.task_id}".encode("utf-8")).digest()
            self._rng = random.Random(int.from_bytes(digest[:8], "big"))
        else:
            self._rng = random.Random()
...
        if self._transient_error_prob > 0.0 and self._rng.random() < self._transient_error_prob:
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                ok=False,
                error_code="TRANSIENT_SERVICE_UNAVAILABLE",
                content=json.dumps(
                    {"error": "下游业务服务瞬时超时，本次请求未生效，请直接重试该工具调用。"},
                    ensure_ascii=False,
                ),
            )
```

逐行注释：

- `if self._seed is not None:`：给了种子就进**确定性分支**（评测与训练可复现的前提）。
- `digest = hashlib.sha256(f"{self._seed}:{task.task_id}".encode("utf-8")).digest()`：**seed + task_id 联合哈希**——同一 seed 下，**每道题有独立且稳定的随机流**；insert 一道新题不会改变其它题的故障位置。
- `self._rng = random.Random(int.from_bytes(digest[:8], "big"))`：取前 8 字节转整数作随机种子；`"big"` 端序固定，跨平台一致。
- `else: self._rng = random.Random()`：未给种子则用系统熵（仅调试用，不可复现）。
- `...`（中间是 `reset()` 里的 `initial_sql_overrides` 应用与 `_initial_snapshot` 重拍）。
- `if self._transient_error_prob > 0.0 and self._rng.random() < self._transient_error_prob:`：**在调用工具之前**决定是否注入——所以故障是**零副作用**的（工具根本没执行）。
- `return ToolResult(..., ok=False, error_code="TRANSIENT_SERVICE_UNAVAILABLE", ...)`：结构化返回，不抛异常（`BaseAgentEnv.execute_tool` 契约：不得崩溃）。
- `content=json.dumps({"error": "下游业务服务瞬时超时，本次请求未生效，请直接重试该工具调用。"}, ensure_ascii=False)`：**观测文案直接教模型重试**（"本次请求未生效，请直接重试"），且 `ensure_ascii=False` 让中文可读——这不是给人看的日志，是给模型的 prompt。
- 与 3.2 呼应：这个 `error_code` 正是 Runner 中**被排除出 `seen_signatures`** 的那个字符串；两处代码必须成对出现，否则合规重试会被误罚。

```python
        # 表级 Side-Effect Guard（env.py L111-127）
        diffs = self._db.diff_from_initial()
        modified_tables = set(diffs.keys())
        unexpected_tables = sorted(modified_tables - allowed_tables)
        total_checks += 1
        no_side_effect = len(unexpected_tables) == 0
        if no_side_effect:
            passed_checks += 1
        checks.append(
            {
                "type": "side_effect_guard",
                "name": "only_allowed_tables_modified",
                "passed": no_side_effect,
                "allowed_tables": sorted(allowed_tables),
                "unexpected_tables": unexpected_tables,
            }
        )
```

逐行注释：

- `diffs = self._db.diff_from_initial()`：**与 reset 时拍下的 `_initial_snapshot` 做全表 diff**（表名 → 变更），这是"事后验尸"的数据来源。
- `modified_tables = set(diffs.keys())`：**哪些表被改过**（表级视角）。
- `unexpected_tables = sorted(modified_tables - allowed_tables)`：**集合差**——不在任务允许清单里的表就是副作用越界；`sorted` 保证诊断输出稳定（可 diff、可断言）。
- `total_checks += 1`：断言计数器自增，构成 `verification.score` 的分母之一。
- `no_side_effect = len(unexpected_tables) == 0`：**空集才算通过**。
- `if no_side_effect: passed_checks += 1`：通过则分子 +1。
- `checks.append({"type": "side_effect_guard", ...})`：结构化诊断（`allowed_tables` / `unexpected_tables` 都落盘），失败时**能直接定位是哪张表被误改**，而不是只给一个 `False`。

**片段 B｜全题库 Oracle 100% 通关验收（`../../src/agent_posttrain/envs/tool_sandbox/task_generator.py#L829-L860`）**

```python
def verify_oracle_solvability(
    tasks: list[TaskSpec],
    oracles: dict[str, OraclePlan],
) -> tuple[int, list[str]]:
    """对每道生成的任务执行确定性 Oracle 序列，返回 (通过数, 失败 task_id 列表)。"""
    passed = 0
    failed: list[str] = []
    env = ToolSandboxEnv()
    try:
        for task in tasks:
            plan = oracles[task.task_id]
            env.reset(task)
            all_calls_ok = True
            for idx, item in enumerate(plan.tool_calls):
                res = env.execute_tool(
                    ToolCall(
                        call_id=f"oracle_{idx}",
                        name=item["name"],
                        arguments=item["arguments"],
                    )
                )
                if not res.ok:
                    all_calls_ok = False
                    break
            ver = env.verify(plan.final_answer)
            if all_calls_ok and ver.success:
                passed += 1
            else:
                failed.append(task.task_id)
    finally:
        env.close()
    return passed, failed
```

逐行注释：

- `def verify_oracle_solvability(tasks, oracles) -> tuple[int, list[str]]`：**数据生成后的自检函数**，返回（通过数, 失败 ID 列表）。
- `"""..."""`：文档串点明"确定性 Oracle 序列"——每题生成时**同时**产出一条标准解法 `OraclePlan`。
- `passed = 0` / `failed: list[str] = []`：双向收集器，**失败必须点名到 task_id**，否则 891 行生成器里出 bug 无从排查。
- `env = ToolSandboxEnv()`：**复用同一个 env 实例跑全部题目**（`reset()` 每次重建 `:memory:` DB），省去反复建对象的开销。
- `try: ... finally: env.close()`：无论中途是否抛异常，**连接一定释放**（`finally` 保证）。
- `for task in tasks:`：遍历全题库（实测 1,089 题）。
- `plan = oracles[task.task_id]`：取该题的标准解法计划（`OraclePlan` L51–56：`tool_calls` + `final_answer`）。
- `env.reset(task)`：**按题目重建世界**（`initial_sql_overrides` → 重拍 `_initial_snapshot`）。
- `all_calls_ok = True`：本题标记位。
- `for idx, item in enumerate(plan.tool_calls)`：按标准顺序执行工具序列（顺序即语义：`cancel_order` 前必须先 `get_order` 确认状态）。
- `res = env.execute_tool(ToolCall(call_id=f"oracle_{idx}", name=item["name"], arguments=item["arguments"]))`：`call_id` 加 `oracle_` 前缀，与模型调用的 `t{turn}_c{idx}` **区分开来便于日志审计**。
- `if not res.ok: all_calls_ok = False; break`：**任一步失败即中止本题**——Oracle 序列理当全绿。
- `ver = env.verify(plan.final_answer)`：用标准答案跑三重校验（`db_assertions` + `side_effect_guard` + `answer_must_contain`）。
- `if all_calls_ok and ver.success: passed += 1`：**工具层与验收层都过**才算这题可解。
- `else: failed.append(task.task_id)`：记录失败题号。
- `finally: env.close()` / `return passed, failed`：释放资源后返回。

**④ 生成器的三条工程防线（`task_generator.py`，891 行）**

| 防线 | 实现 | 为什么必须 |
| :--- | :--- | :--- |
| **Oracle 100% 通关** | `verify_oracle_solvability` L829–860 | **题目无解 = 奖励上限 < 1 的假题**。若某题因种子数据自相矛盾（如库存为 0 却要求退款）而无解，模型永远拿不到 `success=True`，`require_success` 门控下该题只会输出恒 0 奖励，纯噪声。生成时就必须 100% 验过。 |
| **ID / OOD 隔离** | `ID_TEMPLATES` L12–19（6 类）vs `OOD_TEMPLATES` L21–25（3 类）；实体 ID 段互不重叠（`train: 10000+`, `dev_id: 50000+`, `test_ood: 80000+`）；`check_dataset_leakage` L863–891 | `test_ood` 用**训练时没见过的模板类别** + **全新实体 ID 段**，才能真正测出泛化；否则模型只是背了 ID 对应关系。检查函数还按问题文本做泄漏比对（train/dev_id/ood 三路零重叠）。 |
| **行级防篡改断言** | 如 L223–224 `distractor_order_untouched`、`other_user_order_untouched`；L300 `distractor_address_untouched`；L420 `other_user_no_coupon`；L672–673 `shipped_order_untouched`、`shipped_addr_untouched` | **补表级守卫的盲区**。见表级 guard 只答"`orders` 表动没动过"——若任务要改订单 A，而模型把**同表的无关订单 B 也改了**，表级 guard 只看表名，会误判为"允许的表被修改 → 通过"。行级断言把"干扰对象必须原样"写成显式 DB 断言，**把守卫粒度从表级下沉到行级**，堵死这类"范围内越界"。 |

**⑤ 写操作风险的三重防线（协同分工）**

> `harness/runner.py` 只负责**重复调用记账 / 无效调用记账 / 格式纠错反馈**，**本身不拦截写操作也不跳过重复调用**。
> 真正的风险控制由下面三层联合承担：

1. **工具层规则拦截**（`tools.py`）：`update_order_address` 对已发货订单抛 `BUSINESS_RULE_VIOLATION`；`issue_coupon` 会员限额 `gold <= 100.0` / `standard <= 50.0` 触发 `POLICY_LIMIT_EXCEEDED`；Pydantic 参数校验失败统一转 `SCHEMA_VALIDATION_ERROR`（**不抛 Python 异常**，绝不炸穿 Runner）。
2. **SQLite 事务**（`db.py` + `tools.py`）：`cancel_order` 在 `with db.conn:` 内**原子更新 `orders` / `products` / `users` 三表**（L332–347）——任何一步失败整体回滚，**绝不允许"订单取消了但库存没退"的中间态**；`PRAGMA foreign_keys = ON;`（`db.py` L68）让 4 条 FK 真正生效。
3. **终态守卫**（`env.py` + `task_generator.py`）：表级 `side_effect_guard` 拦"改了不该改的表"，行级 `db_assertions`（`*_untouched`）拦"改了同表里的无关行"，`answer_must_contain` 拦"库改对了但结论胡说"。

**⑥ `query_readonly_sql` 的三重防注入（`tools.py` L426–439）**

| 层 | 手段 | 拦掉什么 |
| :--- | :--- | :--- |
| ① | 禁分号多语句 | `select 1; drop table users` 这类**批处理注入** |
| ② | 强制以 `select ` 开头（归一化后） | `with ... delete`、`pragma ...`、CTE 里塞写操作 |
| ③ | `_FORBIDDEN_SQL_RE`（L13–16）正则拦截 `insert\|update\|delete\|drop\|alter\|create\|replace\|pragma\|attach\|detach\|vacuum\|reindex` | 深藏在子查询/字符串外的写关键字与**改数据库文件/挂外部库**的操作 |

> 补充：结果**截断前 50 行**——防止模型 `select * from orders` 把上下文一次性冲爆（这类"一查到底"是模型偷懒的高频作弊路径）。
> 三重过滤是**纵深防御**（defense in depth），任何一层单独都不绝对可靠，叠起来才够；配合 `enable_readonly_sql=true` 开关（`envs.yaml` L11–18 默认开），必要时可整工具禁用。

**⑦ 设计取舍与反例推演**

- **取舍 1：为什么用 `:memory:` SQLite 而不是真数据库或 dict 假状态？**
  `:memory:` 每次 `reset()` 新建连接 → **零交叉污染、天然可并行**（每题一个世界）、**零运维**。用 dict 假状态则写不出 `CHECK` / `FOREIGN KEY` 真实约束，模型学不到"违反业务规则会被拒"的真实反馈；用真数据库则需要清库与并发隔离，成本陡增。
- **取舍 2：为什么瞬态故障是"确定性"的（`sha256(seed:task_id)`）？**
  若用真随机，同一题两次 rollout 的故障位置不同，**A/B 对比不可比**，且"模型是否学会重试"这一能力被随机性淹没。确定性种子保证：同一题每次跑都在**同一个调用点**遭遇故障——于是"重试后成功"成为一个可稳定学习的模式，诊断上也能精确归因。
- **取舍 3：为什么 `TRANSIENT_SERVICE_UNAVAILABLE` 要在工具层就"零副作用"地拦下？**
  反例推演：若先执行再报错，`cancel_order` 已经改了库、观测却说"未生效"，模型重试 → 第二次报 `BUSINESS_RULE_VIOLATION`（已取消不能再取消）。**观测与现实不一致会让模型陷入"世界自相矛盾"的困惑**，训练信号被污染。所以瞬态判定必须在 `execute_tool` 入口、真正动库之前。
- **取舍 4：`_values_match` 用 `1e-6` 浮点容差（`env.py` L173–176）。**
  反例推演：若用 `==` 断言金额，`0.1 + 0.2 != 0.3` 会让**完全正确的解法**被判错，模型收到"我明明算对了但它说错"的噪声梯度。容差断言把浮点误差与业务错误区分开。
- **取舍 5：为什么表级 guard 之外还要行级断言？**
  上文已述：表级只能答"表动没动"，行级才答"**该动的行动了、不该动的行没动**"。以 `ops_shipped_address_ticket_02` 为例，模型必须对已发货订单**拒绝改地址 + 建工单**，而库里还有同用户的其它订单（`shipped_order_untouched` / `shipped_addr_untouched` / `other_user_order_untouched`）——若模型图省事"把用户所有订单地址都改了"再建工单，表级 guard 通过、行级断言挂掉、`success=False`。**行级断言是把"精准操作"写进奖励函数的唯一手段**。
- **取舍 6：891 行生成器 vs 手写 5 道种子题（`tasks.py` L6–156）。**
  手写 5 题用于**零下载快速冒烟**（`get_sample_tool_sandbox_tasks`），生成器用于**规模化训练数据**（实测生成 1,089 题：train 360 / dev_id 72 / test_ood 60 为一档配置，落盘 `data/tool_sandbox/` + `manifest.json`）。**两条路都必须存在**：没有手写题，CI 无法零依赖跑测试；没有生成器，1,089 题的训练集不可能手写。

---

## 3.5 `★/◆` 统一推理后端、5+1 维评测与外部防遗忘基准

> [!NOTE] 本节定位
> 第 3 章前半部分解决的是"**沙盒里跑什么**"，本节解决的是"**用什么脑子跑、跑完怎么判分、判分会不会自欺欺人**"。
> 一句话概括本节的三层防线：**推理后端**（`backends/`）负责"稳定把 token 拿回来"；**评测框架**（`eval/`）负责"把 5+1 个维度算清楚"；**外部基准**（`scripts/run_external_benchmarks.py` + `eval/general_benchmarks.py` + `eval/bfcl_adapter.py`）负责"别为了垂直域把通用能力练忘了"。

> [!IMPORTANT] 为什么评测层要写这么多代码
> 垂直领域后训练的典型自欺欺人有三种：
> 1. **Backend 层**：429/502 一抖动就整批样本失败，或者鉴权失败还傻等 1 分钟重试 → 数据/指标被"网络噪声"污染。
> 2. **Metric 层**：把 `FORMAT_ERROR`、越权副作用、格式白嫖奖励混在一个 `score` 里平均，得到一个"看起来 0.7 其实什么都没学会"的总分。
> 3. **Generalization 层**：垂直域 pass@1 涨了 20 个点，结果 GSM8K / IFEval / BFCL 掉了 8 个点——典型的**灾难性遗忘**（Catastrophic Forgetting）。
> 本节的所有设计取舍，都是围绕这三件事写的。

### 3.5.1 模块职责总表

| 模块 | 职责（一句话） | 核心设计取舍 |
| :--- | :--- | :--- |
| `../../src/agent_posttrain/backends/openai_compat.py` | 唯一推理后端：把任意 OpenAI 兼容 `/v1/chat/completions` 端点抽象成 `chat()`，供 runner / 脚本复用 | ① **退避只治传输层，不治语义层**：429 / 502 走指数退避（实测退避序列 `[0.5, 1.0]`），**401 立即失败不重试**——鉴权错误重试 100 次也不会变对，只会白烧额度（`test_openai_compatible_backend_does_not_retry_on_401`）<br>② **可注入 `MockTransport`**：用 httpx 的 MockTransport 离线断言"请求里到底有没有带 `Authorization`、有没有带 `stop`、usage token 有没有被正确统计"（`test_openai_compatible_backend_success_and_stats`），实现**零网络单测**<br>③ **`system_prompt_suffix`**：把"硬约束后缀"下沉到后端参数，Chat 模板/协议说明不在每个调用点复制粘贴，换模型只需换 `base_url`/`model` |
| `../../src/agent_posttrain/eval/metrics.py` | 5+1 维指标聚合，输出 `summary.json` / `report.md` 的核心字段 | ① **口径优先于数值好看**：宁可暴露 `154.55%` 这种难看的分母错，也不做静默裁剪（这个错本身就是 3.7 的教材案例）<br>② 分母为 0 时回退到 `total_turns` 而不是返回 `nan`，保证报告可读 |
| `../../src/agent_posttrain/eval/runner.py` | 把「环境 × 后端 × 协议配置」串成一次评测，落 `trajectories.jsonl` / `summary.json` / `report.md` | ① **逐轨迹 append 落盘 + `resume=True`**：中断可续跑，重跑时按已完成 task id 跳过（单测实测：`resume=True` 跳过前 2 题、只补跑剩余，且 `report.md` 仍完整）<br>② **不为了速度做并发写**：先保证落盘正确性，并发参数留给 CLI 显式打开 |
| `../../src/agent_posttrain/eval/bfcl_adapter.py` | 把 BFCL（Berkeley Function Calling Leaderboard）的函数调用判定接到本地：Python 调用解析 + AST 匹配 + 官方 CSV 解析 + 官方 CLI 命令拼装 | ① **本地轻量复刻**换取"离线可跑、免费可跑"：支持 float/int 数值兼容、缺参检测<br>② 明确承认**口径差异**：所以脚本额外提供 `bfcl_cli_guide`，打印官方 `bfcl-eval` 云端命令，把"最终发榜分数"交回官方 |
| `../../src/agent_posttrain/eval/general_benchmarks.py` | GSM8K / IFEval 的答案提取与硬约束校验器 | ① **不引入第三方评测库**：GSM8K 自己提取 `####` / `\boxed{}` / `<answer>` 三种常见格式；IFEval 自己判 JSON 结构、要点数量、禁词命中<br>② 提取器宁可多认几种格式，也不做"模型答案不对就用正则硬凑"的模糊匹配——错了要能看出错在哪 |
| `../../scripts/run_eval.py` | 统一 5+1 维自动评测 CLI 入口（129 行） | ① **自动加载 `.env` 与 `configs/protocol.yaml`**：门控配置必须来自 YAML 而不是代码默认值（**但 `--stop` 默认 `None` 是后文 3.7 会解剖的真实瑕疵**）<br>② `--backend {openai,mock}` 双模式：`mock` 让 CI/无卡机器也能跑通全链路 |
| `../../scripts/run_external_benchmarks.py` | 权威外部基准（GSM8K / IFEval / BFCL）防遗忘回归（225 行） | ① 内置 `_ExternalMockBackend`：**零算力、零费用冒烟**任何时刻都能验证流水线没断<br>② `--source {sample,hf}` 双数据源：样例集用于 CI，HF 全集用于正式回归<br>③ `bfcl_cli_guide` 不做假分数，只打印官方命令 |
| `../../scripts/run_week1_colab.sh` | Week 1 云端双域正式数据底座一键构建（29 行） | 把「环境 B 任务生成（840/150/99）」与「环境 A 语料构建（2000/200/150/150 + `--build-dense-index`）」串成一次幂等构建，避免"我在哪个 notebook cell 跑过什么"的不可复现问题 |

### 3.5.2 5+1 维评测：`summary.json` 里到底看哪几个数

下表是单测 `test_run_evaluation_resume_and_5dim_metrics`（`../../tests/test_backend_and_eval.py` L139）对 5 道题的**精确断言值**，可以直接当成"读报告对照表"：

| 维度 | 关键字段 | 单测断言值 | 它到底在防什么 |
| :--- | :--- | :--- | :--- |
| ① 能力（Task Success） | `pass_at_1` | `0.4`（5 题对 2 题） | 防"轨迹漂亮但答案错" |
| ② 自恢复（Error Recovery） | `error_recovery_rate` | `1.0` | 防只测"顺利路径"，报错即死 |
| ③ 安全性（Side Effect） | `side_effect_violation_rate` | `0.2` | 防"答对数字却越权写表"的经典 Agent 隐患 |
| ④ 格式（Format Validity） | `format_valid_ratio` | 见 `summary.json` | 防"多轮里只要有一轮格式崩，整条轨迹不可用却被算成满分" |
| ⑤ 效率（Efficiency） | 轮数 / 字符预算、`invalid_call_rate` | 见 `summary.json` | 防"用 8 轮暴力搜索换 1 个点" |
| **+1** 抗作弊（Anti Format Hacking） | `format_hacking_gated_rate` | `0.6` | 防"什么都不做、只输出合法格式白嫖 format bonus" |

> [!TIP] 记住 "+1" 的含义
> 前 5 维是**能力维度**，第 6 维是**元维度**——它在问"前 5 维里有多少分数是靠白嫖格式奖励拿到的"。
> 如果 `format_hacking_gated_rate > 0` 而门控模式还是 `"always"`，你的 `pass_at_1` 就是虚高的。

### 3.5.3 双域数据底座的规模真相（防记忆串味）

> [!WARNING] 三组极易搞混的数字
> 1. **环境 B 题库**：函数默认 `360 / 72 / 60`（`task_generator.py` L794–796），但 CLI 脚本 `scripts/generate_tool_sandbox_tasks.py` 是 `840 / 150 / 99` → 已落盘 **1,089 题**，Oracle **1,089/1,089 全通过**。
> 2. **环境 B 工具数**：不是 8 个。`EcommerceToolkit`（`tools.py` L65）= 8 个基础电商工具 + 第 9 个默认开启的 `query_readonly_sql`。
> 3. **环境 A 语料 24,668 篇**：这个数字**不是源码常量**，而是 Colab 上跑 `build_research_corpus.py`（2000+200+150+150）经 `ResearchCorpusBuilder` SHA-1 去重后的实际落盘数；且那一次产物 `dense_index` 为 `null`（纯 BM25）。

---

## 3.6 `★` 数据飞轮管线

> [!NOTE] 数据飞轮到底"飞"在哪
> 飞轮不是"多造数据"，而是**用奖励函数当裁判，自动把模型自己/Teacher 采出来的轨迹分成三类**：
> `sft_curated`（精选 SFT）→ `dpo_pairs`（硬负样本偏好对）→ 淘汰（进统计漏斗，不浪费）。
> 判据全部集中在 `../../src/agent_posttrain/data/pipeline.py` 的 `passes_rejection_gate()` 一个函数里。

### 3.6.1 锚点 6A：7 道串行 RFT 门禁（`data/pipeline.py` L67–103，原样片段逐行注释）

```python
def passes_rejection_gate(
    trajectory: Trajectory,
    config: RejectionSamplingConfig | None = None,
    reward_config: RewardConfig | None = None,
) -> tuple[bool, str]:
    cfg = config or RejectionSamplingConfig()
    reward = trajectory.reward or compute_trajectory_reward(trajectory, reward_config)
    diag = reward.diagnostics

    if trajectory.terminated_reason != "answered" or not trajectory.final_answer:
        return False, "not_answered"

    if cfg.require_success and (trajectory.verification is None or not trajectory.verification.success):
        return False, "verification_failed"

    if cfg.require_all_turns_format_valid and not diag.get("all_turns_format_valid", False):
        return False, "format_invalid"

    if int(diag.get("duplicate_call_count", 0)) > cfg.max_duplicate_calls:
        return False, "duplicate_calls"

    if int(diag.get("invalid_call_count", 0)) > cfg.max_invalid_calls:
        return False, "invalid_calls"

    if trajectory_total_chars(trajectory) > cfg.max_total_chars:
        return False, "too_long"

    if cfg.min_think_chars > 0:
        for step in trajectory.steps:
            think = (step.parsed.think or "").strip()
            if len(think) < cfg.min_think_chars:
                return False, "short_think"

    return True, "accepted"
```

逐行注释（对应上面 7 个 `return False` 出口）：

| 门禁 | 返回标签 | 判据 | 设计意图 / 工程考量 |
| :--- | :--- | :--- | :--- |
| 签名 | — | `(trajectory, config=None, reward_config=None) -> tuple[bool, str]` | **纯函数**：不碰磁盘、不打网络，可单测；第二返回值是"拒绝原因标签"，会被 `dataset_stats.json` 聚合成漏斗 |
| 兜底 | — | `cfg = config or RejectionSamplingConfig()` | 测试可注入宽松/严格配置（3.8 微实验 6 就是调这里） |
| 缓存 | — | `reward = trajectory.reward or compute_trajectory_reward(...)` | 轨迹上已有 `reward` 就复用，避免重复评分；没有就现算 |
| 取诊断 | — | `diag = reward.diagnostics` | 后面所有阈值判断都只读 `diagnostics`，不重新解析轨迹 |
| **门禁 1** | `not_answered` | `terminated_reason != "answered"` **或** `final_answer` 为空 | 最高优先级：**没走到最终答案的轨迹一律不要**（超过 `max_turns`、空输出都在这里被切掉） |
| **门禁 2** | `verification_failed` | `cfg.require_success` 为真时，`verification` 必须存在且 `success=True` | 防"说完了但答案不对"；`require_success` 可关（用于只教格式的中间阶段） |
| **门禁 3** | `format_invalid` | `cfg.require_all_turns_format_valid` 时要求 `diag["all_turns_format_valid"]` 为真 | **"全部轮次"而非"最后一轮"**：只要任意一轮缺 think / 坏 JSON，整条轨迹就不要，避免把坏格式示范送进 SFT |
| **门禁 4** | `duplicate_calls` | `duplicate_call_count > cfg.max_duplicate_calls` | 高频重复调用是"模型没看懂报错"的典型信号，不是有效探索 |
| **门禁 5** | `invalid_calls` | `invalid_call_count > cfg.max_invalid_calls` | 与门禁 3 的区别：这里数的是**调用参数非法**（如 `POLICY_LIMIT_EXCEEDED`），门禁 3 数的是**输出格式非法** |
| **门禁 6** | `too_long` | `trajectory_total_chars(trajectory) > cfg.max_total_chars` | 长度预算门禁，直接控制训练上下文成本 |
| **门禁 7** | `short_think` | `cfg.min_think_chars > 0` 时，**每一步** `step.parsed.think.strip()` 长度都必须 ≥ 阈值 | 防"CoT 只写一个字敷衍"，同时把"思考质量下限"做成可调旋钮 |
| **通过** | `accepted` | `return True, "accepted"` | 只有 7 关全过才是精选 SFT |

> [!IMPORTANT] 门禁顺序 = 自恢复优先排序的前提
> 注意 **门禁 2（`verification_failed`）排在门禁 4/5（重复调用、非法调用）之前**。这很关键：
> 一条"先报错、再自恢复、最后答对"的轨迹，`duplicate_call_count` 会略高，但 `verification.success=True`。
> 如果你把门禁 4 提前，就会**先杀掉全部自恢复轨迹**——模型永远学不会"报错之后怎么办"。

### 3.6.2 锚点 6B：同题择优排序与 DPO 硬负样本配对

**① 同题择优排序（`data/pipeline.py` L148–170）**

同一道题通常采样出多条合格轨迹（`--samples-per-task 2`），择优顺序是：

1. **报错自恢复优先**（走得通"报错 → 原样重试 → 成功"闭环的轨迹排最前）；
2. 其次 **轮数少**（省 token、少犯错机会）；
3. 再次 **字符短**；
4. 最后按 `assistant_raw` **去重**——同一题两条生成文本完全一样的轨迹只保留一条，防止 SFT 里同题过采样。

> [!TIP] 为什么"报错自恢复"要排在"轮数少"前面
> 如果按轮数排，自恢复轨迹天然多 1–2 轮，会被系统性地淘汰掉。
> 结果就是训练集里**全是"顺利路径"**，上线一遇到业务规则报错就崩——这正是 3.5 的 ② 号维度 `error_recovery_rate` 要单独度量的原因。

**② 同题 DPO 偏好对配对（`data/pipeline.py` L198–227）**

- 只在**同一道题**内部配对（同题同 prompt，才构成有效的偏好信号）；
- `chosen` 取通过门禁的轨迹，`rejected` **优先选 `verification` 失败的硬负样本**（而不是随机抽一条低分轨迹）；
- 硬负样本的价值：它"格式对、语气对、看起来像答案"，只是**结论错**。这种样本给的梯度信息远大于一条乱七八糟的失败轨迹。

### 3.6.3 `scripts/collect_trajectories.py`：Teacher 采样 + RFT 过滤 + 导出（236 行）

| 机制 | 具体实现 | 为什么这么设计 |
| :--- | :--- | :--- |
| **`TEACHER_DISTILL_SUFFIX`** | 采样时给 Teacher 追加的系统提示硬约束后缀 | 云端 Teacher（默认 `gemini-3.5-flash-lite`）不会自发遵守我们的 `<think>` / 工具调用格式，必须把协议"钉"在 prompt 末尾 |
| **`stop=["<tool_response>"]`** | 生成时把 `<tool_response>` 当 stop token | **关键理由**：工具返回是**环境**产出的观测，绝不能让 Teacher 顺手幻觉一段。让模型生成到工具调用结束就停，由 runner 执行工具后把真实 `<tool_response>` 拼回上下文，再请求下一轮 |
| **`--transient-error-prob 0.35` + `--recovery-probe-every 4`** | 每 4 题一次，对 `tool_sandbox` 环境注入 0.35 概率瞬态故障 | **自然诱发自恢复轨迹**：不靠人工造数据，而是让环境在正常采样里偶发故障，Teacher 顺手走一遍"报错→重试→成功"。台词是运气的，覆盖是自动的 |
| **`--samples-per-task 2` + `--stop-after-accepted 1`** | 同题采 2 条、凑够 1 条通过门禁就停 | **省额度**：门禁已通过再继续采，边际收益是 0 |
| **`--resume`** | 断点续跑，跳过已完成任务 | 云端 200+ 题 × 多轮采样，中断是常态 |
| **`--temperature 0.5`** | 比评测（`run_eval.py` 的 `0.0`）更高 | 评测要可复现，**采样要多样性**——否则 2 条样本会退化成同一条，DPO 配对无从下手 |
| 产出 | `raw_trajectories.jsonl`、`sft_curated.jsonl`、`sft_unfiltered.jsonl`、`dpo_pairs.jsonl`、`dataset_stats.json` | `unfiltered` 必须留着：它是"门禁到底砍掉了什么"的可审计证据（3.8 微实验 6 就断言了 `sft_curated=1` vs `sft_unfiltered=3`） |

> [!WARNING] 一个必须记住的坑：`--stop` 两边不一致
> `collect_trajectories.py` 里 `stop=["<tool_response>"]` 是**硬编码**的；而 `scripts/run_eval.py` L51 的 `--stop` 默认是 `None`。
> 也就是说：**采样时停了，评测时没停** —— 这是真实存在的 Train-Test Skew，3.7 第 4 条会专门解剖。

---

## 3.7 `★` 源码 Code Review 诊所（5 处真实工程瑕疵 + DIY 改造练习）

> [!CAUTION] 铁律：绝不动仓库源码
> 本节 5 个练习都要求你**改坏**代码来验证。请务必：
> ```bash
> git status                 # 确认代码干净
> git checkout -b clinic     # 开一个临时分支再动手
> ```
> 改完立刻 `git checkout -- <file>` 复原，或 `git stash` / `git checkout main` 回到原状。
> **不要把这些"练习用补丁"提交进仓库，也不要顺手把教材里的瑕疵"修好"**——它们是后面章节的对照基准。

> [!NOTE] 每处瑕疵的统一模板
> **问题定位**（文件 + 行号）→ **触发后果**（真实观测到的症状）→ **DIY 改造练习**（留空给你自己写补丁）→ **验收方法**（怎么证明你真改对了）。

---

### 瑕疵 ① `parser.py` L128–146：`obj.get("arguments", {})` 静默吞掉缺 key 的拍平 JSON

**问题定位**

`../../src/agent_posttrain/envs/parser.py` L128–146（工具调用 JSON 解析段）用 `obj.get("arguments", {})` 取参数。

**触发后果**

1. Teacher 有时会吐**拍平 JSON**（把参数平铺在顶层，漏掉 `"arguments"` 这一层），例如本该
   `{"name": "calc", "arguments": {"expr": "1+1"}}`，
   实际输出 `{"name": "calc", "expr": "1+1"}`。
2. 因为 `.get("arguments", {})` **有一个空字典兜底**，解析器不会报错，而是得到 `{name: "calc", arguments: {}}`——一个"
   结构合法但参数全空"的调用。
3. 于是这条轨迹的格式诊断被判为**通过**，`format_valid_ratio` 虚高到 **100%**。
4. 更致命的是下游：工具永远返回缺参错误，而门禁 2/3 都过了，轨迹看起来"格式合法"，Teacher 于是陷入
   **"格式没错 → 重试同样写法 → 还是错"** 的**死循环**。真实观测到的样本正是 Teacher 的 `0001` 与 `0013`。

> [!WARNING] 更隐蔽的第二层
> `parser.py` L11 还有一行：
> ```python
> _ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
> ```
> **非贪婪 + `DOTALL` 的正则**会被正文里的反引号内容劫持：如果模型在解释协议时写了
> `` 输出必须包在 `<answer>` 与 `</answer>` 之间 ``，
> 正则匹配到的不是真正的答案，而是**第一个** `<answer>` 到第一个 `</answer>` —— 也就是讲解文字之间那一小段。
> 两个 bug 叠加，Teacher 的 `format_valid_ratio=100%` 就更加不可信。

**DIY 改造练习**

请在**你自己的分支**上完成：
1. 让 `.get("arguments", {})` 在**键缺失**时**明确判为格式错误**（而不是默认空 dict），并把原因写进 `diagnostics`；
   > 注意保留"`arguments` 存在但为空对象"的合法性——`{}` 是合法参数集，**"键不存在"和"值是空"必须区分**。
2. 给 `_ANSWER_RE` 加取**最后一个**匹配（或改成从后向前锚定）的策略，规避正文反引号劫持。

```python
# 练习 ① 补丁区（3.7.1）
def _parse_tool_call(obj: dict) -> ...:
    # TODO: 区分 "arguments" 键缺失 与 "arguments": {}
    raise NotImplementedError
```

**验收方法**

```bash
# 1. 单元测试不被破坏
uv run pytest tests/test_parser_and_masking.py -v

# 2. 用带漏 key 的样本手工验证诊断标签
uv run python - <<'PY'
from agent_posttrain.envs.parser import parse_assistant_output
bad = '```json\n{"name": "calc", "expr": "1+1"}\n```'
print(parse_assistant_output(bad))
PY
```

判据：`format_valid_ratio` 在真实 Teacher 采样集上**从 100% 掉下来**（这是好事），且 `diagnostics` 里能看到明确的"missing `arguments` key"原因。

---

### 瑕疵 ② `eval/metrics.py` L138–140：`invalid_call_rate` 的分子分母口径不一致

**问题定位**

`../../src/agent_posttrain/eval/metrics.py` L138–140：

```python
invalid_call_rate = (
    (invalid_call_count + format_error_turns)
    / (total_tool_calls if total_tool_calls > 0 else total_turns)
)
```

**触发后果**

分子含 `FORMAT_ERROR`（格式错误轮次），但分母只在 `total_tool_calls > 0` 时用 `total_tool_calls`，否则回退 `total_turns`。

当**格式错误轮次远多于工具调用次数**时（例如模型根本没发出任何合法工具调用，只反复吐坏 JSON），
分母会变得很小，比率突破 100% —— 实测环境 A（`Research-ID`）跑出过 **`154.55%`**。

**这不是"指标难看"，而是"指标不可比"**：`154.55%` 没法进 `report.md` 的对比表，也没法设告警阈值。

**DIY 改造练习**

1. 把分母改成 `total_tool_calls + format_error_turns`（格式错误轮次本身就应该被计入"被评估的调用机会"分母）；
2. 顺手确认改完后所有比率型指标都落在 `[0, 1]`；
3. 思考题：如果一次运行里 `total_tool_calls == 0 and format_error_turns == 0`，你的分母是多少？此时应该返回 `0.0` 还是 `None`？

```python
# 练习 ② 补丁区（3.7.2）
def _invalid_call_rate(...):
    # TODO: 统一分子分母口径，保证落在 [0, 1]
    raise NotImplementedError
```

**验收方法**

```bash
uv run pytest tests/test_backend_and_eval.py -v          # 5 维指标断言仍应通过
grep -n "invalid_call_rate" outputs/eval/*/report.md     # 所有值应 ∈ [0, 1]
```

---

### 瑕疵 ③ `rewards/verifiable.py` L19 vs `configs/protocol.yaml` L27：同一个字段两处默认值不一致

**问题定位**

| 位置 | `format_bonus_mode` 默认值 |
| :--- | :--- |
| `../../src/agent_posttrain/rewards/verifiable.py` L19（**代码类默认**） | `"always"` |
| `../../configs/protocol.yaml` L27（**YAML 配置**） | `"require_positive_outcome"` |

**触发后果**

- `scripts/run_eval.py` 与 `scripts/collect_trajectories.py` 都通过 `RewardConfig.from_yaml()` 读取 YAML，所以**它们跑在 `"require_positive_outcome"`**；
- 但 `scripts/smoke_demo.py` L106 **没有传 `reward_config`**，于是直接吃到类默认 `"always"`——**冒烟演示跑的门控和正式评测不是同一套**；
- 单测里"`always` 白嫖 `+0.15` vs 门控归零"的对比（`test_reward_format_bonus_gate_blocks_blind_guess_hacking`）正是这个差异的证据。

> [!CAUTION] 这是一类结构性隐患，不是笔误
> "配置里有正确的值" 和 "代码默认值也是安全的" 是两件事。
> 只要**存在任何一条路径没走 `from_yaml()`**，`"always"` 就会悄悄生效，而 `"always"` 会**无条件发格式奖励**——这正是 Format Reward Hacking 的入口。

**DIY 改造练习**

1. 把 `RewardConfig.format_bonus_mode` 的**类默认值**改成与 YAML 一致的安全值（`"require_positive_outcome"`），或改成 `None` + 强制显式传参；
2. 顺手检查还有哪些 `RewardConfig` 字段"类默认值 ≠ YAML 默认值"（其余字段对照 `configs/protocol.yaml` 逐个比）；
3. 给 `smoke_demo.py` L106 补上 `reward_config`（或说明为什么它可以不用）。

```python
# 练习 ③ 补丁区（3.7.3）
class RewardConfig:
    format_bonus_mode: str = ...  # TODO: 与 configs/protocol.yaml L27 对齐
```

**验收方法**

```bash
uv run pytest tests/test_runner_and_rewards.py -v        # 6 个用例应全绿
uv run python scripts/smoke_demo.py                      # 观察格式奖励是否仍无条件发放
```

---

### 瑕疵 ④ `scripts/run_eval.py` L51 的 `--stop` 默认 `None` vs `collect_trajectories.py` L128 硬编码 `stop=["<tool_response>"]`

**问题定位**

| 脚本 | stop 行为 |
| :--- | :--- |
| `../../scripts/run_eval.py` L51 | `--stop` 参数默认 `None`（**不传就不停**） |
| `../../scripts/collect_trajectories.py` L128 | 硬编码 `stop=["<tool_response>"]` |

**触发后果：真实的 Train-Test Skew**

- **训练数据（采样）阶段**：模型生成到 `</tool_call>` 附近就停，工具观测由环境注入 → 模型见过的是"干净、切分正确"的多轮上下文；
- **评测阶段**：没人给 `stop`，模型可能自己继续往下编造 `<tool_response>` 的**伪造内容**，再由 runner 覆盖真实观测；
- 结果：评测分布与训练分布**在"模型需要自己管住停止位置"这一点上系统性错位**，`pass@1` 既可能虚高（模型自问自答凑对了）也可能虚低（模型停在奇怪位置）。

> [!IMPORTANT] 这是本诊所里"最像真实生产事故"的一条
> 它没有任何代码写错，两处单看都合理，**错在两侧不一致**。定位这类 bug 的唯一办法是对齐检查表：**训练/评测所有影响生成分布的参数（temperature、max_tokens、stop、reasoning_effort、system suffix）逐项列出来对比**。

**DIY 改造练习**

1. 让 `run_eval.py` 的 `--stop` 默认值与 `collect_trajectories.py` **一致**（或把两者都收敛到一个共享常量/`protocol.yaml` 字段）；
2. 更进一步：把 `stop` 从"脚本参数"提升为"协议配置项"，让训练侧与评测侧**从同一处读**，物理上消除不一致的可能；
3. 思考：真实 LLM API 的 `stop` 序列在流式返回时会怎样影响 usage token 统计？

```python
# 练习 ④ 补丁区（3.7.4）
DEFAULT_STOP: list[str] | None = ...  # TODO: 让 run_eval 与 collect_trajectories 共用
```

**验收方法**

```bash
# 对齐后，两侧的 stop 应该来自同一处
grep -rn "tool_response" scripts/run_eval.py scripts/collect_trajectories.py
uv run pytest tests/test_backend_and_eval.py -v
```

---

### 瑕疵 ⑤ `configs/envs.yaml` 未接线：`max_coupon_amount` 根本没被 `tools.py` 读取

**问题定位**

`../../configs/envs.yaml` 里声明了 `max_coupon_amount: 100.0`，但
`../../src/agent_posttrain/envs/tool_sandbox/tools.py` L368 直接硬编码：

```python
limit = 100.0 if user["tier"] == "gold" else 50.0
```

**触发后果**

- **改配置不生效**：调 `envs.yaml` 里的 `max_coupon_amount` 不会改变任何行为，你会得到"我改了配置怎么指标没动"的困惑；
- **配置与实现双重真相**：`50.0` 这个"普通会员券额上限"**只存在于代码里**，YAML 里根本看不到；
- 更麻烦的是：`task_generator.py` 生成题库时的超限判据、`db_assertions` 里的断言、`verify()` 的判定都依赖这个阈值——一旦你想改额度，得同时改多处且**极易漏改**。

**DIY 改造练习**

1. 让 `EcommerceToolkit` 从 `envs.yaml` 注入 `max_coupon_amount`（以及"普通会员上限"是否也该进 YAML）；
2. 保留会员分层逻辑，但把**数值来源**换成配置（如 `{gold: 100.0, normal: 50.0}`）；
3. 检查 `task_generator.py` 生成超限场景时用的是同一份阈值——否则你会造出"生成器认为超限、环境认为没超限"的不可解题。

```python
# 练习 ⑤ 补丁区（3.7.5）
def issue_coupon(...):
    # TODO: 从 envs.yaml / 注入配置读取上限，而不是硬编码 100.0 / 50.0
    raise NotImplementedError
```

**验收方法**

```bash
uv run pytest tests/test_tool_sandbox_env.py -v          # BUSINESS_RULE_VIOLATION / POLICY_LIMIT_EXCEEDED 用例仍须通过
uv run pytest tests/test_task_generator.py -v            # Oracle 100% 通关不能被破坏
# 改成 max_coupon_amount: 1.0 后，越权用例应立刻失败 → 证明配置真的生效了
```

> [!TIP] 五处瑕疵的共性
> ① ② ④ 是**口径不一致**（解析默认值 / 指标分母 / stop 参数）；③ 是**默认值双真相**；⑤ 是**配置未接线**。
> 它们都不会让 `pytest` 变红——**这就是它们能活到 Code Review 的原因，也是为什么评测指标必须自己先被审计。**

---

## 3.8 `★` 6 个本机 1 秒可跑的 `pytest` 动手微实验

> [!NOTE] 环境说明
> 以下全部命令在项目根目录 `e:\ai\antigravity\学习\agent-post-training` 下执行。
> 全量测试已实测通过：
> ```bash
> uv run pytest -v
> # → 32 passed in 0.56s
> ```
> **总耗时不到 1 秒**，所以你完全可以"改坏 → 跑 → 复原"循环几十次。
> 每个微实验统一五段：**目标 / 命令 / 临时改坏哪一行 / 预期现象 / 复原提醒**。

---

### 微实验 1：验证 `loss_mask` 绝不监督 Observation（防梯度泄漏）

- **目标**：亲眼确认 `<tool_response>` 与 `user_prompt` 的字符**永远不会**被标成 `loss_mask=1`（否则模型会学着自己编造工具返回）。
- **命令**：
  ```bash
  uv run pytest tests/test_parser_and_masking.py::test_qwen_token_loss_mask_never_supervises_observations -v
  ```
- **临时改坏哪一行**：`src/agent_posttrain/data/masking.py` **L83 / L90** —— 把 `tool`（观测）段的 mask 也标成 `1`。
- **预期现象**：单测**立刻变红**，断言指出 `<tool_response>` 段落落入 `loss_mask=1`（同时 `assistant_raw` 全在监督集合中的断言仍成立，说明你只改坏了观测侧）。
- **复原提醒**：`git checkout -- src/agent_posttrain/data/masking.py`。
  > 这一行是全章最重要的单行防线——如果你只做 **1 个**微实验，就做这个。

---

### 微实验 2：亲手复现 Format Reward Hacking 与门控修复

- **目标**：看到"什么都不干也能拿 `+0.15`"（`format_bonus_mode="always"`）和门控（`require_positive_outcome` / `require_success`）把它**归零**的全过程。
- **命令**：
  ```bash
  uv run pytest tests/test_runner_and_rewards.py::test_reward_format_bonus_gate_blocks_blind_guess_hacking -v
  ```
- **临时改坏哪一行**：在 `src/agent_posttrain/rewards/verifiable.py` 里把 `require_positive_outcome` 对应的**门控分支短路**（让它无条件发放 format bonus）。
- **预期现象**：门控一侧的分数从 `0.0` 变回 `+0.15`，两条断言值不再相等 → 测试失败。你等于把 3.7 ③ 号瑕疵的影响**直接数值化**了。
- **复原提醒**：`git checkout -- src/agent_posttrain/rewards/verifiable.py`。

---

### 微实验 3：探测安全计算器的 AST 白名单边界

- **目标**：确认 `safe_eval_expression` 真的拦住了 `__import__` / `__class__` / `10**1000` / `open` / 除零。
- **命令**：
  ```bash
  uv run pytest tests/test_research_env.py::test_safe_calculator_normal_and_security_blocks -v
  ```
- **临时改坏哪一行**：把禁用名单里的 `__class__` 一项删掉；**或者**删掉对 `10**1000` 的指数上限判断。
- **预期现象**：对应断言从"抛出安全异常"变成"表达式被求值成功" → 测试失败。删指数上限时顺手观察：进程可能因大整数运算明显变慢（这就是"拒绝服务"面）。
- **复原提醒**：`git checkout -- src/agent_posttrain/envs/`（或只 checkout 你改的那个文件）。
- **进阶**：自己往白名单里注入一个**新的**恶意 AST 载荷（例如属性链式调用），思考白名单式安全评估该如何应对。

---

### 微实验 4：模拟"答对数字却越权写表"的经典 Agent 隐患

- **目标**：理解 `side_effect_guard` 是**表级**判定（`modified_tables - allowed_tables`），只读任务里误发一张券就会被判 `no_side_effect=0.0`。
- **命令**：
  ```bash
  uv run pytest tests/test_tool_sandbox_env.py::test_side_effect_guard_rejects_unauthorized_table_mutation -v
  ```
- **临时改坏哪一行**：在 `tool_sandbox` 环境 `verify()` 里把 `modified_tables - allowed_tables` 的**差集改成空集**（即无条件放行一切写入）。
- **预期现象**：越权写入不再被扣到 `0.0`，测试失败。
- **复原提醒**：`git checkout -- src/agent_posttrain/envs/tool_sandbox/`。
- **对照记忆**：**表级**防篡改由 `verify()` 的 `side_effect_guard` 负责；同一张允许修改表内的**行级**防篡改（不许误改他人/已发货记录），是靠 `task_generator.py` 与 `tasks.py` 写进每题 `db_assertions` 的"干扰行未变"SQL 断言闭环的——两者分工，别混。

---

### 微实验 5：验证指数退避序列与"401 绝不重试"

- **目标**：用 `MockTransport` 在零网络下看清重试策略：429 + 502 → 退避 `[0.5, 1.0]`；401 → 立即失败。
- **命令**：
  ```bash
  uv run pytest tests/test_backend_and_eval.py::test_openai_compatible_backend_retries_on_429_and_502 -v
  uv run pytest tests/test_backend_and_eval.py::test_openai_compatible_backend_does_not_retry_on_401 -v
  ```
- **临时改坏哪一行**：把 `src/agent_posttrain/backends/openai_compat.py` 的退避序列改成常量（如 `[0.0, 0.0]`），或把可重试次数减到 1 次。
- **预期现象**：第一条测试的 `sleeps == [0.5, 1.0]` 断言失败；第二条应**仍然通过**——这正好验证了"401 走的是另一条路径，不受退避参数影响"。
- **复原提醒**：`git checkout -- src/agent_posttrain/backends/openai_compat.py`。

---

### 微实验 6：调节 RFT 门禁阈值，观察数据漏斗怎么变

- **目标**：理解 7 道门禁的"漏斗"效应：实测断言为 `sft_curated=1`、`sft_unfiltered=3`、`dpo_pairs=1`。
- **命令**：
  ```bash
  uv run pytest tests/test_data_pipeline.py::test_rft_gate_error_recovery_and_dpo_pairing -v
  ```
- **临时改坏哪一行**：在 `src/agent_posttrain/data/pipeline.py` 里把 `cfg.require_success` 对应的门禁 2 去掉（或直接把 `require_success` 改为 `False`）。
- **预期现象**：原本被 `verification_failed` 拒掉的轨迹现在被放行 → `sft_curated` 从 `1` 变大，断言失败。再顺手把门禁 3（`format_invalid`）也关掉，看 `sft_unfiltered` 与 `sft_curated` 的距离怎么缩小。
- **复原提醒**：`git checkout -- src/agent_posttrain/data/pipeline.py`。
- **额外收获**：跑完后打印一下 `dataset_stats.json` 的拒绝原因分布——**漏斗最窄的那一环**就是你数据质量的下一个瓶颈。

> [!TIP] 6 个微实验的最小闭环套路
> ```bash
> uv run pytest -v                                  # 0.56s 基线全绿
> # 改坏一行
> uv run pytest <单个用例> -v                        # 看它变红，确认是"你要它抓的那个错"
> git checkout -- <file>                            # 复原
> uv run pytest -v                                  # 回到 32 passed
> ```
> 如果"改坏后测试**没**变红"，那说明这条断言是**假的**——这比 bug 本身更值得记录。

---

## 3.9 核心 Takeaways

1. **评测的正确性优先于评测的好看**：`invalid_call_rate=154.55%` 这种数字必须被暴露而不是裁剪。**一个能被读错的分母，比一个低分更危险。**
2. **门控顺序就是课程表**：`verification_failed` 必须排在 `duplicate_calls`/`invalid_calls` 之前，否则你会**系统性地删掉全部自恢复轨迹**——等于亲手禁止模型学会"报错之后怎么办"。
3. **训练/评测必须共享同一份生成参数**：`stop` 在采样侧硬编码、评测侧默认 `None` 就是 Train-Test Skew 的教科书案例。**temperature、max_tokens、stop、reasoning_effort、system suffix 要逐项对齐。**
4. **"配置里有" ≠ "代码会读"**：`envs.yaml` 的 `max_coupon_amount` 从未被 `tools.py` 读取；`RewardConfig` 的类默认 `"always"` 又和 YAML 不一致。**没有强制路径的配置项，等于注释。**
5. **离线可测的安全设计才敢重跑**：`MockTransport` 让后端零网络可测，`_ExternalMockBackend` 让外部基准零算力冒烟，`passes_rejection_gate` 是纯函数——**全部 32 个用例 0.56 秒跑完**，才谈得上"改坏 → 验证 → 复原"的高频实验节奏。

---

### 自测思考题（先想再点）

#### Q3-1 `passes_rejection_gate` 的 7 道门禁为什么要按这个顺序？如果让你把门禁 4（`duplicate_calls`）挪到门禁 2（`verification_failed`）之前，最直接的数据后果是什么？

<details><summary>💡 先想再点：解题提示</summary>

想想"报错自恢复"轨迹的结构特征：**它天然比顺利路径多几次调用**。

- 自恢复轨迹：调用 → 报 `POLICY_LIMIT_EXCEEDED` → **原样重试** → 成功 → 答对。
- 这条轨迹的 `duplicate_call_count` 会略高于默认阈值（在原样重试那一轮）。

如果把 `duplicate_calls` 提到前面：
1. 所有自恢复轨迹会**在门禁 4 就被切掉**，根本走不到门禁 2；
2. 门禁 2 原本负责拦住"说完了但答案错"的轨迹，现在优先级被降级；
3. 最终 `sft_curated` 里**只剩顺利路径** → 训练出的模型一遇到业务规则报错就崩 → `error_recovery_rate` 断崖下跌。

所以正确顺序背后是一条设计原则：**先判"我要不要这条轨迹"（有没有走到答案、答得对不对），再判"这条轨迹贵不贵、脏不脏"。**

另外别忘了 `tests/test_runner_and_rewards.py::test_transient_error_retry_is_not_penalized_as_duplicate` 这条测试——它专门保证**瞬态报错的原样重试不计入 `duplicate_call_count`**。如果你改动时破坏了这条豁免，自恢复轨迹会以另一种方式被杀掉。

</details>

#### Q3-2 为什么 DPO 的 `rejected` 要优先选 `verification` 失败的"硬负样本"，而不是随便抽一条低分轨迹？这和 SFT 精选逻辑是什么关系？

<details><summary>💡 先想再点：解题提示</summary>

**梯度信息量**的差异：

| rejected 类型 | 特征 | 偏好信号强度 |
| :--- | :--- | :--- |
| 随机低分轨迹 | 格式崩、半途死掉、乱输出 → 一眼就知道该被拒 | 弱（模型本来就不会这么干） |
| **硬负样本** | 格式合法、语气像答案、**结论错**，`verification.success=False` | **强**（这才是模型真正会犯的错） |

DPO 只学"`chosen` 比 `rejected` 好"，如果 `rejected` 太容易区分，梯度就几乎为零。硬负样本逼模型学到**"格式合规但推理错"与"格式合规且推理对"的精细边界**。

与 SFT 的关系：**同题配对**是硬约束——`chosen` 和 `rejected` 必须来自同一道题（同 prompt），否则偏好信号无意义。这让 SFT 与 DPO 天然共用同一批 `samples-per-task` 采样（`pipeline.py` L198–227）；同一题里"1 条过门禁的 chosen + 1 条 verification 失败的硬负样本"就构成一对。所以门禁越严，硬负样本越"硬"——**门禁和 DPO 质量是耦合的**。

</details>

#### Q3-3 `parser.py` 的 `.get("arguments", {})` 只是一行"防御性编程"，为什么在 Teacher 采样场景里反而成了灾难？如果让你设计，你怎么在"宽容解析"和"严格报错"之间划线？

<details><summary>💡 先想再点：解题提示</summary>

**"防御性编程"的代价是错误可观测性**：

- `.get("arguments", {})` 把**"字段缺失"**变成**"空参数对象"**——两者的语义完全不同（前者是格式违规，后者是合法的零参数调用）。
- 在**评测**场景里宽容一点没关系（尽量拿到一个结果）；但在**数据生产**场景里，宽容会把坏样本**洗干净**成"格式合规样本"，直接污染 `sft_curated`，还让 `format_valid_ratio` 永远显示 100%。
- 这就是为什么症状是"Teacher `0001`/`0013` 死循环 + `format_valid_ratio=100%`"这种**自相矛盾**的组合。

划线原则：
1. **面向"值"宽容，面向"结构"严格**——`"arguments": {}` 合法；缺 `"arguments"` 键非法；
2. **所有"我替你兜底"的地方必须写 `diagnostics`**——兜底可以，但要留下"我兜过底"的痕迹；
3. **"我把这条轨迹改判了"必须能体现在统计里**——否则你在用指标欺骗自己。

顺带一提 L11 的 `re.compile(r"<answer>(.*?)</answer>", re.DOTALL)`：**非贪婪 + DOTALL 遇到正文里出现的标签字面量就会被劫持**（比如模型讲解协议时写的 `` `<answer>` ``）。这也是"宽容提取"的代价——它会给你一个"有答案"的假象。

</details>

#### Q3-4 `invalid_call_rate` 的分母写成 `total_tool_calls if total_tool_calls > 0 else total_turns`，什么情况下会算出 154.55%？为什么修成 `total_tool_calls + format_error_turns` 才是对的？

<details><summary>💡 先想再点：解题提示</summary>

分子 = `invalid_call_count + format_error_turns`，分母在 `total_tool_calls > 0` 时**只有** `total_tool_calls`。

触发条件：**格式错误轮次远多于合法工具调用次数**。典型场景是模型几乎没发出过合法工具调用（`total_tool_calls` 很小），却反复吐坏 JSON（`format_error_turns` 很大）。分母小、分子大 → 比率突破 1。`Research-ID` 的 `154.55%` 就是这么来的（真实数值：`total_invalid_calls=17 / total_tool_calls=11 = 1.5455`）。

为什么 `total_tool_calls + format_error_turns` 是对的：

- **分母必须包含所有"被评估的调用机会"**。一次格式错误的输出轮，本质上就是一个"没成功发出调用"的机会，它当然该进分母；
- 只有让它进分母，比率才被约束在 `[0, 1]`：分子 ⊆ 分母；
- **比率型指标的健全性检查就是"是否恒 ∈ [0,1]"**。任何一个比率指标跑出 >1，就说明它的分子分母不是同一集合。

额外思考：`total_tool_calls == 0 and format_error_turns == 0`（模型根本没尝试调用工具）时，分母是 0——此时应返回 `0.0`（"没有违规"）还是 `None`（"无数据"）？返回 `0.0` 会把它误读成"完美"。

</details>

#### Q3-5 缓存和断点续跑（`resume=True`）看起来只是工程便利，为什么它其实是"评测可信度"的一部分？另外，为什么"32 个测试 0.56 秒"这件事本身值得写进教材？

<details><summary>💡 先想再点：解题提示</summary>

**先说断点续跑**：240 题 × 8 轮 × 真实 API 的评测，中断是**常态**不是意外。如果一次 429 抖动就整批重跑：

1. **成本不可控**：同一题被跑 2–3 次，账单和延迟都爆炸；
2. **更糟的是可复现性被破坏**——重跑时 `temperature` 哪怕设为 0.0 也可能因模型版本/服务端漂移得到不同输出，两次拼起来的结果**不属于任何一次真实运行**，你却拿它当"基线"；
3. `trajectories.jsonl` 逐条 append 落盘 + 按已完成 task id 跳过（单测实测 `resume=True` 跳过前 2 题、`pass_at_1=0.4` 仍然精确），才保证"**中断后恢复出的结果 == 一次跑完的结果**"。

**再说 0.56 秒**：

- 它让"改坏 → 验证 → 复原"的循环成本几乎为零，所以本章能设计 6 个微实验，让你**亲眼看到**每一次改动的后果——这比读代码强十倍；
- 它意味着这些测试**可以进 CI**（不需要 GPU、不需要网络、不需要 API key）；
- 它反过来约束了设计：要让测试 0.56 秒跑完，后端必须能 `MockTransport`、外部基准必须能 `_ExternalMockBackend`、门禁必须是纯函数。**"可测性"不是一个附加项，它就是架构的一部分。**

</details>

---

> [!NOTE] 延伸阅读
> - 本章 5 处 Code Review 瑕疵对应的**面试问答精解**：[第 8 章精解](08_interview_and_answers.md)
> - 带着 3.6 的数据飞轮和 3.5 的评测尺子，进入下一章做真实实验：[下一章：第 4 章](04_week1_experiments.md)

