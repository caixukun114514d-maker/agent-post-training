# 05｜评测体系、离线检索与 verl 工程架构

> **一句话直觉**：**三层评测 + 5 维诊断**自证模型不是过拟合自家模板；**5w–15w 本地离线语料 + RRF 微服务**把 30 万次 RL 检索从数千元降到 0 元且 < 5ms 延迟；**`verl` HybridFlow** 让同一批 GPU 在 vLLM 异步多轮采样和 FSDP 训练间毫秒级分时切换，把几百元算力压榨到极致。

---

## 一、三层评测体系 + 5 维诊断：简历的分水岭

90% 的候选人只报一句“在自建工具集上准确率从 45% 涨到 80%”，面试官第一反应必是：**“你是不是过拟合了自己的模板？”** 本项目建立 **3 道评测防线** 彻底封死质疑：

1. **ID（域内）验证**：HotpotQA Dev（200 题）+ SQLite 同分布验证集（80 题）→ 测学习效率与上限。
2. **OOD（域外）验证**：2WikiMultiHopQA（100 题）+ MuSiQue（100 题，更深多跳链、不同语料风格）+ SQLite Held-out 规则/审计组合（50 题，训练期完全隔离）→ 测**真泛化还是背模板**。
3. **第三方权威基准（BFCL v3 Multi-Turn）**：完全独立于自建沙箱的开源多轮可执行环境（文件系统、车机控制、交易 API）→ 证明学到的是**通用多轮规划与工具调用能力**。

### 5+1 维诊断显微镜（不只看一个总分）

1. **任务成功率 / EM / F1 / DB 终态 Pass@1**（主结果）
2. **格式与 Schema 合法率**（`format_valid_ratio`，通常 SFT 阶段暴涨）
3. **工具幻觉与无效调用率**（`invalid_call_count / total_tool_calls`）
4. **错误自恢复率**（`error_recovery_rate`：报错后下一轮成功修正的比例，直观呈现自纠错数据 + GRPO 威力）
5. **重复冗余调用率 & 平均交互轮数**（防死循环硬磨）
6. **副作用违规率**（环境 B 专属：是否误改无关表数据）

---

## 二、RL 阶段 30 万次检索请求账本与离线语料架构

### 1. 这 30 万次检索请求到底在干嘛？

训练 Deep Research Agent 时，模型脑中并未背过所有冷门事实，每一次输出 `<tool_call>` 调用 `search(query=...)`，环境都必须**真的去查文档库并把结果塞回 `<tool_response>`**，模型读完后才能决定下一跳搜什么（如：`Aurora Observatory` → `Dr. Elena Vance` → `Solaris Mirror Lab` → `Crestfall`，1 条轨迹约 3 次检索）。

GRPO 靠同题多试刷题进化，请求量呈乘法级滚雪球：
- 1 条轨迹 ≈ **3 次**检索；
- 同题组采样 $G = 8$ → `8 × 3 = 24 次`；
- 1 个训练 Step（Batch 64 题）→ **几十秒内并发砸出 `64 × 24 = 1,536 次` 检索**；
- 训 200 步 → `200 × 1,536 ≈` **30.7 万次检索请求！**

### 2. 为什么既不能调公网 API，也不硬拉 2100 万全量维基？

| 方案 | 费用 | 并发与延迟 | 资源占用与复现性 | 结论 |
| :--- | :--- | :--- | :--- | :--- |
| **直连公网搜索 API**（Tavily / Serper） | 30 万次动辄烧掉数千元 | 几十秒 1,500 次立刻触发 `HTTP 429` 限流；单次 1–2s 拖垮 80G GPU | 网页每天在变，**完全不可复现** | ❌ 训练严禁使用 |
| **2,100 万全量英文维基向量库** | 0 API 费 | 索引庞大，单机查询与加载重 | 768 维向量常驻内存 32GB–100GB+ | ❌ 个人租卡扛不住 |
| **本项目：5w–15w 高密度本地离线语料池** | **0 元**（随便跑几十次消融） | 内存 BM25 单次 **< 5 毫秒**，轻松抗千级并发 | 磁盘仅 **50–150MB**，常驻内存 **~1GB**，**100% 确定性复现** | ✅ **个人预算最优甜点** |

### 3. 本地语料怎么建？BM25 + Dense RRF 怎么融合？上线能迁公网吗？

- **语料构造**：
  - Phase 0 调试期：[mini_wiki_corpus.jsonl](../../data/sample/mini_wiki_corpus.jsonl)（14 条自包含中英多跳文档，秒跑单测）。
  - Phase 1–3 正式期：从 **HotpotQA + 2WikiMultiHopQA + MuSiQue** 提取全部自带支持段落与高相似干扰段落，去重合并成约 **5 万–15 万条** `wiki_corpus.jsonl`，通过 [run_search_server.py](../../scripts/run_search_server.py) 启动独立常驻 FastAPI 服务（[server.py](../../src/agent_posttrain/envs/research/server.py)），供多进程 RL Worker 共享内存。
- **BM25 + Dense 的 RRF（倒数排名融合）**：
  - BM25 对人名、专有名词、订单号、年份精确匹配极强且 CPU 极快；Dense 擅长语义同义召回；
  - 已预置在 [retriever.py#L116-L160](../../src/agent_posttrain/envs/research/retriever.py#L116-L160) 的 **RRF 公式** 无需校准两种分数量纲，只按排名倒数相加：
    $$\text{RRF}(d) = \frac{1}{k + \text{rank}_{\text{BM25}}(d)} + \frac{1}{k + \text{rank}_{\text{Dense}}(d)} \quad (k = 60)$$
- **关键疑问：用本地语料训出的模型，上线接公网搜索能用吗？**  
  **完全能用！** 因为我们全程开启 Observation Loss Masking，模型学的不是“背本地维基”，而是**通用的多跳检索推理策略**（拆子问题、提炼关键词、搜偏换词重搜），OOD 集专门检验这种泛化；上线做 Demo 时把 `search` 底层换成 Tavily/Serper 即可直接迁移。

---

## 三、`verl` HybridFlow 架构：为什么比手写循环快 5–10 倍？

直接用 HuggingFace `model.generate()` 跑 RL，90% 的卡费全烧在串行吐字和等环境上。字节开源的 **`verl`**（工业界与面试认可度最高）靠 **Rollout 引擎与训练引擎解耦 + 同卡分时复用（Colocated HybridFlow）** 彻底打通吞吐：

```text
  ┌─────────────────────────────────────────────────────────────────────┐
  │                 同一批 GPU（如 2×A800 80G）分时复用                    │
  │                                                                     │
  │  ① Rollout 采样阶段（切给 vLLM / SGLang + Prefix Caching）            │
  │     · Continuous Batching 并行生成几百条轨迹                           │
  │     · 某条遇到 </tool_call> → 异步发给本地 FastAPI 检索 / 内存 SQLite   │
  │     · 拿到 <tool_response> 增量 Prefill 塞回 KV Cache 续写，互不阻塞    │
  │                                 │                                   │
  │                                 ▼（释放 vLLM KV-Cache 显存）          │
  │  ② Verifier 算分 + GRPO 优势广播 + 套用 Observation Loss Mask         │
  │                                 │                                   │
  │                                 ▼（切给 FSDP 训练引擎）               │
  │  ③ Actor 反向传播更新权重（Clip-Higher + Token-Level Loss）            │
  │                                 │                                   │
  │                                 ▼（更新后权重同步回 vLLM，进下一轮）    │
  └─────────────────────────────────────────────────────────────────────┘
```

正因 Phase 0 已将 FastAPI 检索服务、内存隔离 SQLite 沙箱与分层 Verifier 全部做成了毫秒级解耦组件，Phase 3 只需薄薄一层胶水即可无缝挂载进 `verl`。

---

## 四、本地 RTX 5070 12GB + 云端按需租卡省钱 SOP（控在 300–550 元）

| 阶段 | 执行环境 | 建议规格与耗时 | 预估成本 | 省钱铁律 |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 0（底座与单测）** | **本地** | CPU + Python 3.12 | **0 元** | 已完成 |
| **Phase 1（评测基线）** | **本地 RTX 5070 + 少量 API** | 本地跑 3B 基线；Teacher API 跑 300–400 题 Dev 集 | **20–50 元** | 选高性价比 API（DeepSeek / Qwen），控 `max_tokens` |
| **Phase 2（采样 + SFT）** | **API 采样 + 云端单卡** | 采 2k–3k 题；租 `1×4090` 或 `1×A800` 跑 3–6h | **60–120 元** | 本地先用 50 条样本验通格式与掩码脚本再上云 |
| **Phase 3（Multi-Turn GRPO）** | **云端按需租卡** | 3B 调参与消融：`1×A800` / `2×4090`（10–15h）；7B 主实验：`2×A800/H100 80G`（8–12h） | **220–380 元** | **绝不开着 80G 卡写代码！** 上云先跑 3 step Dry-run 查吞吐、掩码与显存峰值，挂自动关机脚本 |
| **合计** | 本地 + 按需云卡 | 业余时间 2–4 周 | **300–550 元** | 比盲目租卡省下 70%+ 费用 |

### 上云防烧冤枉钱 5 条军规
1. 代码先在本地 100% 过单测再 `git push` 到云机拉取；
2. 长训练一律放 `tmux`，每 25–50 step 持久化 Checkpoint 与验证日志；
3. 开正式 GRPO 前必做 `total_steps=3` Dry-run，盯紧 GPU 利用率、`loss_mask` 0/1 占比与显存余量（留 15% 防长轨迹 OOM）；
4. 挂训完延迟自动关机命令（`python train.py && sleep 600 && shutdown -h now`），防半夜空烧卡费；
5. 评测绘图、Badcase 复盘统一下载轨迹 JSONL 回本地做，绝不占训练卡分析数据。

---

## 五、面试压轴快问快答

1. **面试官问：“你们离线沙箱训出来的检索和工具调用 Agent，迁移到线上公网搜索和企业真实 API 靠谱吗？”**
   - **参考要点**：① 训练期靠 Observation Masking 学的是“问题拆解 → 关键词提炼 → 读报错自修正”的元策略而非背语料；② 评测期刻意用完全隔离的 OOD 集（2Wiki / MuSiQue / Held-out 工具规则）和第三方 **BFCL v3 Multi-Turn** 量化证明了跨环境迁移力；③ 线上落地时需额外补齐公网长尾噪声截断、单工具超时熔断、幂等重试与高危写操作二次确认护栏。
2. **面试官问：“多轮 RL 里环境检索变成吞吐瓶颈怎么办？”**
   - **参考要点**：将检索拆成独立多进程异步服务（支持 `/batch_search`），内存级 BM25/混合索引压到 < 5ms；配合 `verl` 异步多轮 Rollout（不让个别长尾巴轨迹阻塞整批同步）+ vLLM Prefix Caching 复用公共前缀与历史轮次 KV Cache。

---

- **上一篇**：[04-多轮RL核心-GRPO与RLVR奖励及PyTorch源码.md](./04-多轮RL核心-GRPO与RLVR奖励及PyTorch源码.md)
- **返回总索引**：[README.md](./README.md)
