# Agent Post-Training: `Qwen3-4B-Instruct-2507` Multi-Turn Tool-Use & Deep Research

[![Model](https://img.shields.io/badge/Base%20Model-Qwen3--4B--Instruct--2507-2B6CB0)]()
[![Eval](https://img.shields.io/badge/Unified%20Eval-10%20Models%20%C3%97%207%20Benchmarks-2F855A)]()
[![RLVR](https://img.shields.io/badge/RLVR-GRPO%20%7C%20Dr.GRPO%20%7C%20DAPO%20%7C%20GSPO%20%7C%20GiGPO-DD6B20)]()
[![Tests](https://img.shields.io/badge/Pytest-50%2F50%20Passing-319795)]()

基于 **`Qwen/Qwen3-4B-Instruct-2507`** 的端到端多轮 Agent 后训练实战与受控消融研究仓库，完整覆盖 **双域可验证沙箱环境（SQLite 电商售后沙箱 + 24,668 篇多跳 Deep Research 混合检索）**、**RFT 数据飞轮与掩码验尸**、**SFT / SimPO / 五大现代在线 RLVR 算法（GRPO / Dr.GRPO / DAPO / GSPO / GiGPO）同源横评**，以及 **单卡 12GB 显存分块反向与 Colab Pro L4 批推理云端迁移**。

> 所有实验结论、指标、显存数值与轨迹取证均来自真实本地 RTX 5070 12GB 与 Google Colab Pro L4 22.5GB 实测落盘，统一采用 **`Greedy T=0.0`、`max_tokens=768`、`max_turns=8`、零 prefill** 公平标尺，严禁任何数据编造。

---

## 系统架构与闭环流水线

```mermaid
flowchart LR
    subgraph Env["1. 双域可验证环境与统一协议"]
        E1["ToolSandbox<br/>内存 SQLite 8工具 + 副作用守卫 + 瞬态故障"]
        E2["Deep Research<br/>24,668 语料 BM25+FAISS RRF + AST 计算器"]
    end

    subgraph Data["2. RFT 数据飞轮与验尸"]
        D1["多轮 Rollout 采样<br/>(ToolSandbox + Research)"]
        D2["质量门控 + 错误自恢复筛选<br/>128 条 SFT / 38 对偏好 (0 泄露)"]
        D3["Mask Autopsy 验尸<br/>禁双重 tool_response / 校验 0 截断撕裂"]
    end

    subgraph Train["3. 后训练方法谱系 (Chunked 151K lm_head)"]
        T1["SFT 消融<br/>Raw / Main(Mask) / NoMask"]
        T2["离线偏好对齐<br/>SimPO (20 steps)"]
        T3["五大现代在线 RLVR (seed=2026)<br/>GRPO / Dr.GRPO / DAPO / GSPO / GiGPO"]
    end

    subgraph Eval["4. 统一 7 项基准与云端加速"]
        V1["6.48x 无损适配器瘦身<br/>(8.62 GB -> 1.41 GiB, diff=0.0)"]
        V2["同步多轮批推理 (bs=12)<br/>Colab L4 103+ tok/s (~4.7x)"]
        V3["10 模型总报告 + 300dpi 图表<br/>5+1 维诊断 + GSM8K/IFEval/BFCL"]
    end

    E1 --> D1
    E2 --> D1
    D1 --> D2 --> D3 --> T1
    T1 --> T2
    T1 --> T3
    T1 --> V2
    T2 --> V2
    T3 --> V1 --> V2 --> V3
```

---

## 10 模型统一 7 项基准实测总榜（`Greedy T=0.0`，零 Prefill）

> **评测标尺与数据血缘说明**：
> - **统一协议**：`temperature=0.0`（Strict Greedy）、`max_tokens=768`、`max_turns=8`、`stop=["<tool_response>"]`、无任何 `<think>` 推理预填；Research 域统一使用 24,668 篇语料 `BM25 + BAAI/bge-base-en-v1.5 FAISS RRF` 混合检索。
> - **硬件血缘**：Phase 2 五组模型（`base` / `sft_raw` / `sft_main` / `sft_nomask` / `simpo`）实测于本机 RTX 5070 12GB（`bf16`）；Stage 5B 五大 RLVR 算法实测于 Google Colab Pro L4 22.5GB（`bf16 + sdpa + dense_device=cuda + bs=12`，经 CPU `bf16` 验证与瘦身/解绑前权重与 logits 差异严格为 `0.0`，全部 5 套 RLVR 在完全同构云端环境公平横评）。

| 模型版本 | 评测环境 | TS-ID (60) | TS-OOD (45) | Res-ID (30) | Res-OOD (30) | **4 域均值** | Res-ID 重复率 | Res-OOD 重复率 | 副作用违规 | GSM8K (40) | IFEval (2) | BFCL (2) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen3_4b_base` | RTX 5070 | `80.00%` | `46.67%` | `16.67%` | `13.33%` | `39.17%` | `0.00%` | `0.00%` | `0.00%` | `97.50%` | `50.00%` | `50.00%` |
| `qwen3_4b_sft_raw` | RTX 5070 | `90.00%` | `55.56%` | `53.33%` | `60.00%` | `64.72%` | `3.12%` | `3.96%` | `0.00%` | `97.50%` | `100.00%` | `50.00%` |
| `qwen3_4b_sft_main` | RTX 5070 | `100.00%` | `77.78%` | `30.00%` | `40.00%` | `61.94%` | `35.54%` | `16.05%` | `0.00%` | `95.00%` | `100.00%` | `50.00%` |
| **`qwen3_4b_sft_nomask`** | RTX 5070 | **`100.00%`** | **`100.00%`** | `50.00%` | **`66.67%`** | **`79.17%`** | `2.94%` | `1.69%` | `0.00%` | `97.50%` | `50.00%` | `50.00%` |
| `qwen3_4b_simpo` | RTX 5070 | `98.33%` | `57.78%` | `50.00%` | `63.33%` | `67.36%` | `0.00%` | `0.00%` | `0.00%` | `97.50%` | `100.00%` | `50.00%` |
| `qwen3_4b_rl_grpo` | Colab L4 | `100.00%` | `71.11%` | `46.67%` | `50.00%` | `66.94%` | `20.31%` | `9.02%` | `0.00%` | `95.00%` | `100.00%` | `50.00%` |
| **`qwen3_4b_rl_dr_grpo`** 🏆 | Colab L4 | **`100.00%`** | `66.67%` | **`50.00%`** | **`63.33%`** | **`70.00%`** | **`0.00%`** | **`0.00%`** | `0.00%` | **`97.50%`** | `100.00%` | `50.00%` |
| `qwen3_4b_rl_dapo` | Colab L4 | `100.00%` | `51.11%` | `46.67%` | `56.67%` | `63.61%` | `18.18%` | `14.37%` | `0.00%` | `97.50%` | `100.00%` | `50.00%` |
| **`qwen3_4b_rl_gspo`** 🥈 | Colab L4 | `98.33%` | **`77.78%`** | **`50.00%`** | `53.33%` | **`69.86%`** | `13.01%` | `11.68%` | `0.00%` | `97.50%` | `100.00%` | `50.00%` |
| **`qwen3_4b_rl_gigpo`** 🥉 | Colab L4 | **`100.00%`** | `68.89%` | **`50.00%`** | `53.33%` | **`68.06%`** | **`0.98%`** | **`2.48%`** | `0.00%` | `97.50%` | `100.00%` | `50.00%` |

---

## 实测可视化图表（300dpi）

### 1. 10 模型统一 7 项基准横向对比
![10 模型统一基准对比](docs/figures/qwen3_4b_benchmark_comparison.png)

### 2. SFT（分块 `lm_head`）与 SimPO 离线偏好训练动力学
![SFT 与 SimPO 训练曲线](docs/figures/qwen3_4b_sft_curves.png)

### 3. 五大现代 RLVR 算法同源在线训练动力学
![五大 RLVR 算法训练曲线](docs/figures/qwen3_4b_rl_curves.png)

---

## 五大核心科学发现与工程突破

1. **破解 Non-Thinking 基座 `<think>` 强抑制与 `lm_head` 共线性（`10.0% → 100.0%`）**：
   发现 `Qwen3-4B-Instruct-2507` 中 `<think>` 与 `<tool_call>` 单 token 输出向量余弦高达 **`0.9119`**、首 token 净差 **`-11.57`**，冻结 `lm_head` 导致 SFT 考场崩盘至 `10.0%`。采用 `lm_head` `3×LR` LoRA + `<think>` 边界 `15×` 加权后，首 token Margin 逆转至 **`+14.10`**，ToolSandbox-ID 零 prefill 达 **`100.0%`**。详见 [排障复盘手册](docs/debug_postmortem.md)。
2. **151K 词表分块反向彻底消除显存爆炸（`11.87 GB → 6.42 GB`）**：
   在 [`memory_efficient_loss.py`](src/agent_posttrain/harness/memory_efficient_loss.py) 中按 `chunk_size=256` 分块计算 `lm_head` 交叉熵与 RL token logprobs（梯度误差 `<1e-5`），在不截断 `max_length=3584` 长多轮轨迹的前提下将 12GB 显卡峰值显存压降 **`45.9%`**，训练从 WDDM 换页 `579s/step` 提速至 `10.6s/step`。
3. **小样本观察掩码悖论与 `python_calc(0)` 死循环取证**：
   受控消融揭示小样本 SFT 下 `sft_nomask` 通过对观察区 JSON 建模完成 **隐式 Schema 世界模型接地**（TS-OOD `100.0%`，4 域均值 `79.17%`），而 `sft_main` 在 `23.11%` 掩码 `4.3×` 有效梯度下于多跳问答诱发 `python_calc(0)` 死循环（重复率 `35.54%`）。详见 [多轮轨迹 Case Studies](docs/case_studies.md)。
4. **五大现代 RLVR 算法同源横评：Dr.GRPO 综合夺冠、GSPO OOD 零漂移、GiGPO 抑制重复、DAPO 省算力**：
   从同一 `sft_main`（`61.94%`）出发，离线 SimPO 虽消除重复调用但引发 OOD 漂移（TS-OOD `-20.0pp`）；在线 RLVR 中 **`Dr.GRPO`** 去除 `/std` 难度偏置（梯度范数降 `5×`）取得 **`70.00%`**（+8.06pp）且 Research 重复率 **`0.00%`**；**`GSPO`** 凭 `[3e-4, 4e-4]` 序列级信任域以 **`77.78%`** 守住 RLVR 最高 TS-OOD 零漂移（`69.86%`）；**`GiGPO`** 锚点步级优势压低 Research 重复率至 **`0.98% / 2.48%`**（`68.06%`）；**`DAPO`** 实测触发 Dynamic Sampling 省算力 **`22.7%`**。全系 GSM8K 保持 `95.0%–97.5%`，零通用能力遗忘。
5. **`6.48×` bit-exact 适配器瘦身与 `bs=12` 同步多轮批推理（Colab L4 `~4.7×` 加速）**：
   剥离 PEFT 冗余保存的未训练 `lm_head.base_layer.weight`，将 5 套 RLVR 适配器从 `8.62 GB` 无损压缩至 **`1.41 GiB`**（`max_logits_diff = 0.0`）；实现带递归 CUDA OOM 折半回退的左填充批推理（`generate_batch` + `run_episodes_batch`），将 L4 解码吞吐从 `~22 tok/s` 提速至 **`103+ tok/s`**，134.6 分钟零报错跑完 5 模型全量 7 项评测。

---

## 核心文档导航

| 文档 | 内容说明 |
| :--- | :--- |
| [实验总报告 (`EXPERIMENT_MASTER_REPORT.md`)](docs/EXPERIMENT_MASTER_REPORT.md) | 自动生成的 10 模型全量成绩单、消融对比表与完整图表汇总 |
| [实战排障复盘手册 (`debug_postmortem.md`)](docs/debug_postmortem.md) | 6 大真实工程深坑 STAR 复盘（151K 显存、`<think>` 共线性、观察掩码悖论、RL 陷阱、跨平台与 Colab L4 迁移） |
| [真实轨迹反差案例 (`case_studies.md`)](docs/case_studies.md) | 4 组原始多轮轨迹对照（报错自恢复、OOD Schema 接地、`python_calc(0)` 死循环消除、跨数据集多跳推理） |
| [简历模板与面试追问手册 (`resume_and_interview_pack.md`)](docs/resume_and_interview_pack.md) | 后训练算法 / AI Agent 双赛道简历 STAR 写法 + 12 道资深面试官硬核 QA + 3 分钟口述讲稿 |
| [Colab Pro 云端运行指南 (`colab/README.md`)](colab/README.md) | 3 步一键在 Colab A100 / L4 / T4 上复现 Stage 5B 批推理评测与 10 模型图表生成 |
| [后训练知识体系笔记 (`docs/notes/README.md`)](docs/notes/README.md) | 5 篇前置原理笔记（交互协议、Loss Mask、LoRA/SFT、GRPO/RLVR 公式源码、`verl` 架构） |
| [执行路线图 (`docs/execution-roadmap.md`)](docs/execution-roadmap.md) | 分阶段工程执行 SOP 与算力成本规划 |

---

## 快速复现与验证

### 1. 本机 CPU 单元测试（零 GPU 依赖）

> **Windows 重要提示**：本机 `.venv` 已预装适配 CUDA 的 PyTorch，请始终使用 `.\.venv\Scripts\python.exe` 运行命令，**切勿**直接运行 `uv run`（可能覆盖虚拟环境中的 CUDA 版 PyTorch）。

```powershell
# 运行全套 50 项单元测试（涵盖协议、沙箱、混合检索、分块损失、5 大 RL 算法与左填充批推理等价性）
.\.venv\Scripts\python.exe -m pytest -v

# 端到端 Mock Agent 冒烟演示（零算力验证双域闭环）
.\.venv\Scripts\python.exe scripts/smoke_demo.py

# 重新汇总生成 10 模型 300dpi 图表与总报告
.\.venv\Scripts\python.exe scripts/generate_experiment_report.py --tags `
  qwen3_4b_base qwen3_4b_sft_raw qwen3_4b_sft_main qwen3_4b_sft_nomask qwen3_4b_simpo `
  qwen3_4b_rl_grpo qwen3_4b_rl_dr_grpo qwen3_4b_rl_dapo qwen3_4b_rl_gspo qwen3_4b_rl_gigpo
```

### 2. Google Colab Pro（A100 / L4 / T4）一键云端复现

直接打开 Notebook：[colab/run_agent_posttrain_colab.ipynb](colab/run_agent_posttrain_colab.ipynb)（详见 [colab/README.md](colab/README.md)），支持自动识别 GPU 规格并按档位配置 `bf16/fp16`、`--dense-device auto` 与 `--batch-size`（A100=`24` / L4=`12` / T4=`4`）：

```bash
# 单模型统一 7 项基准批量评测示例（Colab L4 24GB）
python scripts/run_model_eval_suite.py \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --adapter-path outputs/checkpoints/qwen3_4b_rl_dr_grpo/final \
  --tag qwen3_4b_rl_dr_grpo \
  --max-tokens 768 --max-turns 8 \
  --batch-size 12 --dense-device auto \
  --torch-dtype auto --attn-implementation auto \
  --resume --skip-if-done
```

### 3. 本地打包无损瘦身迁移包（供 Colab / 远程 GPU）

```powershell
# 仅预览打包清单与瘦身前后体积（不写磁盘）
.\.venv\Scripts\python.exe scripts/pack_for_colab.py --mode eval-only --dry-run

# 构建 1.41 GiB 无损瘦身评测包（5 套 RLVR 适配器 + Phase 2 基线 + 评测集 + FAISS 索引）
.\.venv\Scripts\python.exe scripts/pack_for_colab.py --mode eval-only
```

---

## 仓库目录结构

```text
configs/                             统一多轮协议与 Reward 配置 (protocol.yaml)
colab/                               Colab Pro 一键批推理评测 Notebook 与运行指南
data/
  sample/                            自包含多跳示例语料（零下载跑单测与冒烟）
  eval_subsets/                      统一 4 域评测子集 (TS-ID 60 / TS-OOD 45 / Res-ID 30 / Res-OOD 30)
  research/                          24,668 篇多跳语料与 FAISS Dense 索引
  processed/                         RFT 清洗后的双域 SFT (128)、偏好对 (38) 与 RL 黄金题池 (24)
docs/
  EXPERIMENT_MASTER_REPORT.md        10 模型全量实测总报告与 300dpi 图表汇总
  figures/                           300dpi 科研级实验对比图与训练曲线 PNG
  debug_postmortem.md                6 大真实工程排障 STAR 复盘手册
  case_studies.md                    4 组真实多轮轨迹对照案例分析
  resume_and_interview_pack.md       双赛道简历模板与 12 道资深面试深度追问
  notes/                             5 篇后训练原理与源码推演笔记
src/agent_posttrain/
  protocol/                          统一标签协议、解析器与 ChatML 系统提示词渲染
  backends/                          OpenAI 兼容后端与本地/Colab HF 后端 (SDPA / T4 fp16 / 左填充批推理 / OOM 折半)
  envs/research/                     环境 A：BM25 + FAISS Dense RRF 混合检索、AST 安全计算器、FastAPI 服务
  envs/tool_sandbox/                 环境 B：内存 SQLite 电商售后沙箱、8 工具、副作用守卫与瞬态故障注入
  rewards/                           防作弊门控可验证奖励函数 (Outcome + Gated Format + Penalty Cap)
  harness/                           单条/同步多轮批推理 AgentRunner、Mask Autopsy、151K 分块损失反向
  eval/                              统一评测执行器（支持 batch_size 与 --resume）、5+1 维指标与外部基准适配
  rl/                                五大现代 RLVR 算法实现 (GRPO/Dr.GRPO/DAPO/GSPO/GiGPO)、collapse monitor、verl 适配
scripts/                             SFT/SimPO/RL 训练、批量统一评测、无损打包与 10 模型总报告生成脚本
tests/                               50 项 CPU 自动化单元测试（含分块反向、掩码验尸、5 大 RL 算法与批推理等价性）
```
