# Phase 2 训练配置模板说明（学生模型：`Qwen/Qwen3-4B-Instruct-2507`）

## 1. 为什么选用 `template: qwen3_nothink` + `--sft-tool-role user`？

1. **`Qwen/Qwen3-4B-Instruct-2507` 是 Non-Thinking 变体**：
   - 若在 LLaMA-Factory 中误用 `template: qwen3`，模板可能会在多轮历史中自动剥离或强插空 `<think></think>`，破坏我们统一协议中显式构造的 `<think>...</think><tool_call>...</tool_call>` 轨迹；
   - 使用 **`template: qwen3_nothink`** 时，助手正文按原始文本原样进入 ChatML，并完整保留每一轮 `<think>` + `<tool_call>` + `<answer>` 监督信号。
2. **避免双重 `<tool_response>` 嵌套暗雷**：
   - 本仓库 `format_tool_observation()` 输出的观测正文已显式包裹 `<tool_response>...</tool_response>`；
   - 若数据集中继续标为 `role="tool"`，Qwen2.5 / Qwen3 的 HF Jinja Chat Template 会再自动包一层 `<tool_response>`；
   - 导出数据时统一使用 `collect_trajectories.py --sft-tool-role user`，配合 `mask_history: false` 与 `train_on_prompt: false`，即可同时实现：**零标签双重嵌套 + 全部观测 100% 掩码（`-100`）+ 全部中间/末轮 assistant 100% 参与 Loss**。

## 2. 上云开训前必跑验尸（闸门 2）

```powershell
# 对导出的 SFT 数据集做真实 Qwen3-4B-Instruct-2507 Tokenizer 验尸
uv run python scripts/verify_sft_mask.py `
  --model Qwen/Qwen3-4B-Instruct-2507 `
  --input data/processed/tool_sandbox_sft/sft_curated.jsonl `
  --mode both `
  --normalize-tool-role user `
  --report-out outputs/eval/sft_mask_autopsy.md
```

## 3. 配置清单

| 配置文件 | 实验角色 | 核心受控变量 |
| :--- | :--- | :--- |
| `llamafactory_sft_main.yaml` | 主线冷启动 SFT | `agent_sft_curated` + `mask_history: false` + `train_on_prompt: false` + `2 Epoch` |
| `llamafactory_sft_nomask.yaml` | 消融 2A（Search-R1） | `train_on_prompt: true`（观测参与梯度） |
| `llamafactory_sft_raw.yaml` | 消融 2B（LIMO） | `dataset: agent_sft_unfiltered`（未过滤大池） |
| `llamafactory_dpo.yaml` | 消融 2C（离线对齐） | `stage: dpo` + `agent_dpo_pairs`（可切 `simpo`） |
| `msswift_sft_main.sh` | 备选框架主线 | `ms-swift` 等价 LoRA 配置 |

## 4. 合并 LoRA 权重（供本地 `T=1.0, G=8` 多样性体检与 Phase 3 `verl` GRPO）

```bash
llamafactory-cli export \
  --model_name_or_path Qwen/Qwen3-4B-Instruct-2507 \
  --adapter_name_or_path outputs/checkpoints/qwen3_4b_sft_main \
  --template qwen3_nothink \
  --finetuning_type lora \
  --export_dir outputs/checkpoints/qwen3_4b_sft_main_merged \
  --export_size 4 \
  --export_legacy_format false
```
