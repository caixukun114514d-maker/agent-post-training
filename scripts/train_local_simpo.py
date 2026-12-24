"""
本机 RTX 5070 12GB 离线多轮偏好对齐脚本（SimPO, arXiv:2405.14734）：
- Reference-Free：无需双份大模型显存，在单张 12GB 卡上即可接在 SFT Adapter 之上跑完消融 2C
- 严格遵守 Observation Loss Masking：仅累加 assistant 回复 Token 的平均对数概率
  r_SimPO(x, y) = (beta / |y_asst|) * sum_{t in asst} log pi_theta(y_t | x, y_{<t})
  L_SimPO = -log sigma(r_SimPO(x, y_w) - r_SimPO(x, y_l) - gamma)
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
import torch.nn.functional as F
from peft import PeftModel, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup

from agent_posttrain.harness.masking import messages_to_qwen_token_loss_mask


def _load_dpo_pairs(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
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


def _avg_assistant_logprob(
    model: Any,
    input_ids: list[int],
    loss_mask: list[int],
    device: torch.device,
) -> torch.Tensor:
    ids_t = torch.tensor([input_ids], dtype=torch.long, device=device)
    mask_t = torch.tensor([loss_mask], dtype=torch.float32, device=device)
    outputs = model(input_ids=ids_t, attention_mask=torch.ones_like(ids_t))
    logits = outputs.logits[:, :-1, :]
    target = ids_t[:, 1:]
    shift_mask = mask_t[:, 1:]

    log_probs = F.log_softmax(logits.float(), dim=-1)
    tok_lp = log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    denom = shift_mask.sum().clamp_min(1.0)
    return (tok_lp * shift_mask).sum() / denom


def main() -> None:
    parser = argparse.ArgumentParser(description="本机多轮 SimPO 离线偏好对齐脚本（消融 2C）")
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--sft-adapter", required=True, help="前置 SFT LoRA Adapter 路径")
    parser.add_argument("--dataset", required=True, help="dpo_pairs.jsonl 路径")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--max-length", type=int, default=3584)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--beta", type=float, default=2.0)
    parser.add_argument("--gamma", type=float, default=0.5, help="SimPO 目标奖励边际 gamma")
    parser.add_argument("--sft-nll-coef", type=float, default=0.1, help="轻量 chosen NLL 锚定防漂移")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    def _tok_fn(s: str) -> list[int]:
        return list(tokenizer.encode(s, add_special_tokens=False))

    raw_pairs = _load_dpo_pairs(Path(args.dataset))
    pairs: list[dict[str, Any]] = []
    for p in raw_pairs:
        chosen_msgs = list(p["prompt"]) + list(p["chosen"])
        rejected_msgs = list(p["prompt"]) + list(p["rejected"])
        c_ids, c_mask = messages_to_qwen_token_loss_mask(chosen_msgs, _tok_fn)
        r_ids, r_mask = messages_to_qwen_token_loss_mask(rejected_msgs, _tok_fn)
        if len(c_ids) > args.max_length or len(r_ids) > args.max_length:
            continue
        if sum(c_mask) == 0 or sum(r_mask) == 0:
            continue
        pairs.append(
            {
                "task_id": p.get("task_id", "unknown"),
                "c_ids": c_ids,
                "c_mask": c_mask,
                "r_ids": r_ids,
                "r_mask": r_mask,
            }
        )

    if not pairs:
        raise SystemExit("[ERROR] 未加载到有效 SimPO 偏好对。")
    print(f"[SimPO] 有效多轮偏好对: {len(pairs)} / {len(raw_pairs)}", flush=True)

    model_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
        "use_kernels": False,
    }
    if args.load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model_kwargs["device_map"] = "auto"
    else:
        model_kwargs["dtype"] = torch.bfloat16
        model_kwargs["device_map"] = "cuda" if torch.cuda.is_available() else "cpu"

    base = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    base.config.use_cache = False
    if args.load_in_4bit:
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    else:
        base.gradient_checkpointing_enable()

    model = PeftModel.from_pretrained(base, args.sft_adapter, is_trainable=True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    total_steps = max(1, math.ceil(len(pairs) / args.grad_accum) * args.epochs)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, total_steps // 10), total_steps)

    device = next(model.parameters()).device
    model.train()
    history_path = out_dir / "simpo_history.jsonl"
    if history_path.exists():
        history_path.unlink()

    t0 = time.perf_counter()
    step = 0
    rng = random.Random(args.seed)

    for ep in range(1, args.epochs + 1):
        ep_pairs = list(pairs)
        rng.shuffle(ep_pairs)
        optimizer.zero_grad(set_to_none=True)
        acc_loss = 0.0
        acc_margin = 0.0
        acc_win = 0
        acc_n = 0

        num_full_batches = (len(ep_pairs) // args.grad_accum) * args.grad_accum
        for idx, item in enumerate(ep_pairs, start=1):
            c_lp = _avg_assistant_logprob(model, item["c_ids"], item["c_mask"], device)
            r_lp = _avg_assistant_logprob(model, item["r_ids"], item["r_mask"], device)
            margin = c_lp - r_lp
            simpo_loss = -F.logsigmoid(args.beta * margin - args.gamma)
            loss = simpo_loss + args.sft_nll_coef * (-c_lp)

            denom = args.grad_accum if idx <= num_full_batches else (len(ep_pairs) - num_full_batches)
            (loss / float(denom)).backward()

            acc_loss += float(loss.detach().item())
            acc_margin += float(margin.detach().item())
            acc_win += 1 if float(margin.detach().item()) > 0 else 0
            acc_n += 1

            if (idx % args.grad_accum == 0) or (idx == len(ep_pairs)):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                rec = {
                    "step": step,
                    "epoch": ep,
                    "loss": round(acc_loss / acc_n, 4),
                    "margin": round(acc_margin / acc_n, 4),
                    "pref_acc": round(acc_win / acc_n, 4),
                    "elapsed_sec": round(time.perf_counter() - t0, 1),
                }
                with history_path.open("a", encoding="utf-8") as hf:
                    hf.write(json.dumps(rec) + "\n")
                print(
                    f"[SimPO] step={step}/{total_steps} ep={ep} | loss={rec['loss']:.4f} | "
                    f"margin={rec['margin']:.4f} | pref_acc={rec['pref_acc']*100:.1f}%",
                    flush=True,
                )
                acc_loss = 0.0
                acc_margin = 0.0
                acc_win = 0
                acc_n = 0

    final_dir = out_dir / "final"
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"[SimPO] 完成 -> {final_dir} (耗时 {time.perf_counter() - t0:.1f}s)", flush=True)

    del model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
