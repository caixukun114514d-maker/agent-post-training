"""
本机单卡（如 RTX 5070 12GB）零黑盒多轮 Agent QLoRA/LoRA SFT 训练脚本：
- 直接复用仓库 `messages_to_qwen_token_loss_mask` 构造逐 Token `labels`
- 原生支持受控消融开关 `--mask-observations`（true=主线 Observation Loss Masking; false=消融 2A 关闭掩码）
- 自动落盘首条样本真实掩码比例、每步 Loss/LR/GradNorm/VRAM 曲线，并按 Epoch 保存 LoRA Adapter
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup

from agent_posttrain.harness.masking import messages_to_qwen_token_loss_mask
from agent_posttrain.harness.memory_efficient_loss import chunked_masked_ce_backward


def _load_sft_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            rows.append(json.loads(s))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def _encode_sft_records(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    *,
    max_length: int,
    mask_observations: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    encoded: list[dict[str, Any]] = []
    dropped_overlong = 0
    total_tok = 0
    sup_tok = 0

    def _tok_fn(s: str) -> list[int]:
        return list(tokenizer.encode(s, add_special_tokens=False))

    for row in rows:
        msgs = row["messages"]
        input_ids, loss_mask = messages_to_qwen_token_loss_mask(msgs, _tok_fn)
        if len(input_ids) > max_length:
            dropped_overlong += 1
            continue
        if mask_observations:
            labels = [tid if m == 1 else -100 for tid, m in zip(input_ids, loss_mask)]
        else:
            # 消融 2A：关闭 Observation Masking，使所有 Token（含 <tool_response>）均参与交叉熵梯度
            labels = list(input_ids)

        active = sum(1 for x in labels if x != -100)
        if active == 0:
            continue
        total_tok += len(input_ids)
        sup_tok += active
        encoded.append(
            {
                "task_id": row.get("task_id", "unknown"),
                "input_ids": input_ids,
                "labels": labels,
                "supervised_tokens": active,
            }
        )

    meta = {
        "input_records": len(rows),
        "kept_records": len(encoded),
        "dropped_overlong": dropped_overlong,
        "mask_observations": mask_observations,
        "total_tokens": total_tok,
        "supervised_tokens": sup_tok,
        "supervised_ratio": round(sup_tok / total_tok, 4) if total_tok else 0.0,
        "max_token_len": max((len(x["input_ids"]) for x in encoded), default=0),
    }
    return encoded, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="本机 RTX 5070 多轮 Agent QLoRA/LoRA SFT 实训脚本")
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--dataset", required=True, help="SFT JSONL 路径（含 messages 字段）")
    parser.add_argument("--output-dir", required=True, help="Adapter 与训练日志输出目录")
    parser.add_argument("--mask-observations", choices=["true", "false"], default="true")
    parser.add_argument("--load-in-4bit", action="store_true", help="使用 4-bit NF4 QLoRA（12GB 显存强推荐）")
    parser.add_argument("--max-length", type=int, default=3584)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--include-lm-head",
        choices=["true", "false"],
        default="true",
        help="将 lm_head 纳入 LoRA 目标模块，打破 Non-Thinking 基座中 <think> 与 <tool_call> 高共线性(cos=0.912)与 logit 强抑制",
    )
    parser.add_argument(
        "--think-tag-weight",
        type=float,
        default=15.0,
        help="对 <think> / </think> 协议标签施加的局部交叉熵权重（默认 15.0，1.0 表示关闭加权）",
    )
    parser.add_argument(
        "--lm-head-lr-mult",
        type=float,
        default=3.0,
        help="当 --include-lm-head true 时，为 lm_head LoRA 施加的差分学习率倍数（加速打破非思考基座 -11.6 logit 抑制）",
    )
    parser.add_argument("--max-steps", type=int, default=0, help=">0 时提前截断最大优化步数（冒烟调试用）")
    parser.add_argument("--limit", type=int, default=None, help="仅读取前 N 条样本")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    mask_obs = args.mask_observations == "true"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print(f"[SFT] 加载 Tokenizer: {args.model}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_rows = _load_sft_jsonl(Path(args.dataset), limit=args.limit)
    samples, data_meta = _encode_sft_records(
        raw_rows, tokenizer, max_length=args.max_length, mask_observations=mask_obs
    )
    if not samples:
        raise SystemExit("[ERROR] 编码后无可用训练样本，请检查数据集或 max_length。")

    print("[SFT] 数据编码统计:", json.dumps(data_meta, ensure_ascii=False), flush=True)

    import transformers

    tf_major = int(str(transformers.__version__).split(".")[0])
    compute_dtype = (
        torch.bfloat16
        if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    model_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if tf_major >= 5:
        model_kwargs["use_kernels"] = False
    if args.load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model_kwargs["device_map"] = "auto"
    else:
        model_kwargs["dtype" if tf_major >= 5 else "torch_dtype"] = compute_dtype
        model_kwargs["device_map"] = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[SFT] 加载基座权重 (4bit={args.load_in_4bit})...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    model.config.use_cache = False
    if args.load_in_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable()

    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    if args.include_lm_head == "true":
        target_modules.append("lm_head")

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    token_weight_map: dict[int, float] | None = None
    if args.think_tag_weight > 1.0:
        token_weight_map = {}
        for tag in ("<think>", "</think>"):
            ids = tokenizer.encode(tag, add_special_tokens=False)
            if len(ids) == 1:
                token_weight_map[int(ids[0])] = float(args.think_tag_weight)
        print(f"[SFT] 控制标签局部加权已开启: {token_weight_map}", flush=True)

    backbone_params = []
    lm_head_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "lm_head" in name:
            lm_head_params.append(p)
        else:
            backbone_params.append(p)
    trainable_params = backbone_params + lm_head_params
    param_groups = [{"params": backbone_params, "lr": args.lr}]
    if lm_head_params:
        param_groups.append({"params": lm_head_params, "lr": args.lr * args.lm_head_lr_mult})
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=0.01)

    steps_per_epoch = max(1, math.ceil(len(samples) / args.grad_accum))
    total_opt_steps = steps_per_epoch * args.epochs
    if args.max_steps > 0:
        total_opt_steps = min(total_opt_steps, args.max_steps)
    warmup_steps = max(1, int(total_opt_steps * args.warmup_ratio))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    history_path = out_dir / "train_history.jsonl"
    if history_path.exists():
        history_path.unlink()

    device = next(model.parameters()).device
    model.train()
    global_step = 0
    t_start = time.perf_counter()
    rng = random.Random(args.seed)

    stop_training = False
    for epoch in range(1, args.epochs + 1):
        epoch_samples = list(samples)
        rng.shuffle(epoch_samples)
        optimizer.zero_grad(set_to_none=True)

        accum_loss = 0.0
        accum_count = 0
        accum_sup_tokens = 0

        num_full_batches = (len(epoch_samples) // args.grad_accum) * args.grad_accum
        for idx, sample in enumerate(epoch_samples, start=1):
            input_ids = torch.tensor([sample["input_ids"]], dtype=torch.long, device=device)
            labels = torch.tensor([sample["labels"]], dtype=torch.long, device=device)

            # 按当前累积窗口真实样本数缩放，确保满批与尾批梯度尺度完全一致；
            # 使用分块 lm_head 交叉熵，将 Qwen3 151K 词表峰值显存从 ~7GB 压降至 ~155MB（消除 12GB WDDM 换页降速）
            denom = args.grad_accum if idx <= num_full_batches else (len(epoch_samples) - num_full_batches)
            loss_val = chunked_masked_ce_backward(
                model,
                input_ids,
                labels,
                loss_scale=1.0 / float(denom),
                chunk_size=256,
                token_weight_map=token_weight_map,
            )

            accum_loss += loss_val
            accum_count += 1
            accum_sup_tokens += int(sample["supervised_tokens"])

            is_step_boundary = (idx % args.grad_accum == 0) or (idx == len(epoch_samples))
            if is_step_boundary:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0).item())
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                avg_loss = accum_loss / max(1, accum_count)
                cur_lr = float(scheduler.get_last_lr()[0])
                vram_gb = (
                    round(torch.cuda.max_memory_allocated() / (1024**3), 2)
                    if torch.cuda.is_available()
                    else 0.0
                )
                rec = {
                    "step": global_step,
                    "epoch": epoch,
                    "loss": round(avg_loss, 4),
                    "lr": round(cur_lr, 8),
                    "grad_norm": round(grad_norm, 4),
                    "supervised_tokens": accum_sup_tokens,
                    "peak_vram_gb": vram_gb,
                    "elapsed_sec": round(time.perf_counter() - t_start, 1),
                }
                with history_path.open("a", encoding="utf-8") as hf:
                    hf.write(json.dumps(rec) + "\n")
                if global_step == 1 or global_step % 5 == 0 or global_step == total_opt_steps:
                    print(
                        f"[SFT] step={global_step}/{total_opt_steps} ep={epoch} | "
                        f"loss={rec['loss']:.4f} | lr={cur_lr:.2e} | gnorm={grad_norm:.3f} | vram={vram_gb}GB",
                        flush=True,
                    )

                accum_loss = 0.0
                accum_count = 0
                accum_sup_tokens = 0

                if args.max_steps > 0 and global_step >= args.max_steps:
                    stop_training = True
                    break

        ep_dir = out_dir / f"epoch_{epoch}"
        model.save_pretrained(ep_dir, save_embedding_layers=False)
        tokenizer.save_pretrained(ep_dir)
        print(f"[SFT] Saved Epoch {epoch} adapter -> {ep_dir}", flush=True)
        if stop_training:
            break

    final_dir = out_dir / "final"
    model.save_pretrained(final_dir, save_embedding_layers=False)
    tokenizer.save_pretrained(final_dir)

    meta_out = {
        "model": args.model,
        "dataset": str(args.dataset),
        "args": vars(args),
        "data_meta": data_meta,
        "total_steps": global_step,
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0,
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SFT] 训练完成 -> {out_dir} (耗时 {meta_out['elapsed_sec']}s)", flush=True)

    del model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
