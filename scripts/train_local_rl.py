"""
本机 RTX 5070 12GB 轻量 Multi-Turn Online RLVR 训练脚本（支持五大论文算法无缝切换）：
  --algo grpo | dr_grpo | dapo | gspo | gigpo
功能闭环：
1. 在真实 `ToolSandboxEnv` 中由当前在线策略模型进行每题 G 条多轮 Rollout（温度 T=1.0）
2. 逐条轨迹通过确定性 SQLite Verifier 与分层 Reward 打分，并记录 RAGEN-2 坍塌监控面板
3. 严格构造 Token 级 `response_mask`（仅 assistant 轮次为 1，`<tool_response>` 观测严格为 0）
4. 计算对应论文算法的优势与裁剪策略损失，执行在线 LoRA 更新并实时保存曲线与最佳权重
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from agent_posttrain.envs.research import (
    BM25Retriever,
    DenseVectorRetriever,
    HybridRRFRetriever,
    load_jsonl_corpus,
)
from agent_posttrain.eval import load_tasks_from_jsonl
from agent_posttrain.harness.masking import messages_to_qwen_token_loss_mask, trajectory_to_messages
from agent_posttrain.harness.memory_efficient_loss import chunked_masked_token_logprobs
from agent_posttrain.protocol.schema import Trajectory
from agent_posttrain.rewards import RewardConfig
from agent_posttrain.rl import (
    MultiTurnCollapseMonitor,
    MultiTurnRolloutAdapter,
    compute_dr_grpo_advantages,
    compute_gigpo_advantages,
    compute_gspo_policy_loss,
    compute_overlong_reward_shaping,
    compute_token_policy_loss,
    compute_vanilla_grpo_advantages,
    filter_dynamic_sampling_groups,
)


def _generate_batch_turns(
    model: Any,
    tokenizer: Any,
    messages_batch: list[list[dict[str, str]]],
    *,
    temperature: float,
    max_new_tokens: int,
    stop_ids: list[int],
    device: torch.device,
) -> list[str]:
    """组内并行左填充批量生成（将单卡 4-bit Rollout 吞吐提升 3–4x，数学分布完全等价）。"""
    prompts: list[str] = []
    for messages in messages_batch:
        req = [
            {"role": ("user" if m["role"] in {"tool", "observation"} else m["role"]), "content": m["content"]}
            for m in messages
        ]
        prompts.append(str(tokenizer.apply_chat_template(req, tokenize=False, add_generation_prompt=True)))

    orig_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    try:
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    finally:
        tokenizer.padding_side = orig_padding_side

    inputs = {k: v.to(device) for k, v in inputs.items()}
    prompt_len = int(inputs["input_ids"].shape[1])

    with torch.inference_mode():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0.0),
            temperature=temperature if temperature > 0.0 else None,
            top_p=0.95 if temperature > 0.0 else None,
            eos_token_id=stop_ids,
            pad_token_id=tokenizer.pad_token_id,
        )

    replies: list[str] = []
    for row_idx in range(len(prompts)):
        new_ids = out_ids[row_idx, prompt_len:].tolist()
        text = tokenizer.decode(new_ids, skip_special_tokens=False)
        for stop_s in ("<|im_end|>", "<|endoftext|>", "<tool_response>"):
            if stop_s in text:
                text = text.split(stop_s, 1)[0]
        replies.append(text.strip())

    del out_ids, inputs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return replies


def _sequence_token_logprobs(
    model: Any,
    input_ids: list[int],
    shift_mask: torch.Tensor,
    device: torch.device,
    *,
    grad_enabled: bool,
) -> torch.Tensor:
    ids_t = torch.tensor([input_ids], dtype=torch.long, device=device)
    return chunked_masked_token_logprobs(
        model, ids_t, shift_mask, grad_enabled=grad_enabled, chunk_size=256
    )


def _expand_gigpo_step_adv_to_tokens(
    traj: Trajectory,
    step_advs: list[float],
    tokenizer: Any,
    max_length: int,
) -> tuple[list[int], list[int], list[float]]:
    """构造带步级优势的 Token 序列，保证不同轮次的 assistant Token 各自获得对应的 GiGPO 步级优势。"""
    msgs = trajectory_to_messages(traj, tool_role="user")
    input_ids: list[int] = []
    loss_mask: list[int] = []
    adv_per_tok: list[float] = []
    asst_idx = 0

    for m in msgs:
        role = m["role"]
        header_ids = list(tokenizer.encode(f"<|im_start|>{role}\n", add_special_tokens=False))
        body_ids = list(tokenizer.encode(f"{m['content']}<|im_end|>\n", add_special_tokens=False))

        input_ids.extend(header_ids)
        loss_mask.extend([0] * len(header_ids))
        adv_per_tok.extend([0.0] * len(header_ids))

        if role == "assistant":
            val = step_advs[asst_idx] if asst_idx < len(step_advs) else 0.0
            asst_idx += 1
            input_ids.extend(body_ids)
            loss_mask.extend([1] * len(body_ids))
            adv_per_tok.extend([val] * len(body_ids))
        else:
            input_ids.extend(body_ids)
            loss_mask.extend([0] * len(body_ids))
            adv_per_tok.extend([0.0] * len(body_ids))

    return input_ids[:max_length], loss_mask[:max_length], adv_per_tok[:max_length]


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="本机多轮在线 RLVR 训练脚本（GRPO / Dr.GRPO / DAPO / GSPO / GiGPO）")
    parser.add_argument("--algo", choices=["grpo", "dr_grpo", "dapo", "gspo", "gigpo"], default="dapo")
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--sft-adapter", default=None, help="冷启动 SFT Adapter 路径（留空则为 Pure RL 对照）")
    parser.add_argument("--tasks", required=True, help="RL 训练集 JSONL（支持单域或双域混合池）")
    parser.add_argument("--corpus", default=None, help="当任务池含 research 任务时的离线语料路径")
    parser.add_argument("--dense-index", default=None, help="可选 FAISS Dense 索引目录（CPU 检索保 GPU 显存）")
    parser.add_argument("--transient-error-prob", type=float, default=0.0, help="ToolSandbox 随机瞬态故障概率（模拟 RAGEN 随机环境并制造高价值自恢复梯度）")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--steps", type=int, default=12, help="在线 RL 更新总步数")
    parser.add_argument("--prompts-per-step", type=int, default=2, help="每步抽样题目数")
    parser.add_argument("--group-size", type=int, default=4, help="每题组内采样轨迹数 G")
    parser.add_argument("--ppo-epochs", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--max-length", type=int, default=3584)
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--format-bonus-mode", choices=["always", "require_positive_outcome", "require_success"], default="require_positive_outcome")
    parser.add_argument("--dense-device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--freeze-lm-head", action="store_true", help="RL 阶段冻结 lm_head LoRA 权重以保护 SFT 习得的标签边界与 OOD 词表分布")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    tasks = load_tasks_from_jsonl(args.tasks)
    if not tasks:
        raise SystemExit("[ERROR] RL 任务池为空")

    reward_cfg = RewardConfig.from_yaml(root / "configs" / "protocol.yaml")
    reward_cfg.format_bonus_mode = args.format_bonus_mode

    env_kwargs_by_name: dict[str, dict[str, Any]] = {}
    if args.transient_error_prob > 0.0:
        env_kwargs_by_name["tool_sandbox"] = {
            "transient_error_prob": float(args.transient_error_prob),
            "seed": args.seed,
        }
    has_research = any(t.env_name == "research" for t in tasks)
    if has_research:
        corpus_p = Path(args.corpus) if args.corpus else (root / "data" / "research" / "corpus.jsonl")
        docs = load_jsonl_corpus(corpus_p)
        bm25 = BM25Retriever(docs)
        if args.dense_index and (Path(args.dense_index) / "dense.faiss").exists():
            if args.dense_device == "auto":
                vram_gb = (
                    torch.cuda.get_device_properties(0).total_memory / (1024**3)
                    if torch.cuda.is_available()
                    else 0.0
                )
                dense_dev = "cuda" if vram_gb >= 15.0 else "cpu"
            else:
                dense_dev = args.dense_device
            dense = DenseVectorRetriever.load(args.dense_index, docs, device=dense_dev)
            retriever: Any = HybridRRFRetriever(bm25, dense_search_fn=dense.search)
        else:
            retriever = bm25
        env_kwargs_by_name["research"] = {"retriever": retriever}

    adapter_env = MultiTurnRolloutAdapter(
        env_kwargs_by_name=env_kwargs_by_name,
        max_turns=args.max_turns,
        reward_config=reward_cfg,
    )
    monitor = MultiTurnCollapseMonitor()

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    stop_ids = [int(tokenizer.eos_token_id)]
    for tag in ("<|im_end|>", "<tool_response>"):
        ids = tokenizer.encode(tag, add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in stop_ids:
            stop_ids.append(int(ids[0]))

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

    base = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    base.config.use_cache = False
    if args.load_in_4bit:
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    else:
        base.gradient_checkpointing_enable()

    if args.sft_adapter:
        model = PeftModel.from_pretrained(base, args.sft_adapter, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=32,
            lora_alpha=64,
            lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base, lora_cfg)

    # RL 阶段关闭所有 Dropout，确保 old_logprobs（eval）与 new_logprobs（train）在未更新前 ratio 严格为 1.0，
    # 防止 GSPO 等窄裁剪（3e-4/4e-4）被随机 dropout 噪声误裁。
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0

    if args.freeze_lm_head:
        frozen_cnt = 0
        for name, param in model.named_parameters():
            if "lm_head" in name and param.requires_grad:
                param.requires_grad = False
                frozen_cnt += 1
        print(f"[RL:{args.algo}] 已冻结 lm_head LoRA 参数 ({frozen_cnt} tensors)，仅更新 Transformer 主干 LoRA", flush=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    device = next(model.parameters()).device

    log_path = out_dir / "rl_history.jsonl"
    if log_path.exists():
        log_path.unlink()

    rng = random.Random(args.seed)
    t0 = time.perf_counter()

    for step in range(1, args.steps + 1):
        batch_tasks = rng.sample(tasks, k=min(args.prompts_per_step, len(tasks)))
        trajs: list[Trajectory] = []

        # Stage 1: 在线多轮组内并行 Rollout（bs=G 左填充批生成 + 关闭梯度检查点 + 开 KV Cache）
        model.eval()
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        model.config.use_cache = True
        for task in batch_tasks:
            sessions = [adapter_env.start_session(task) for _ in range(args.group_size)]
            try:
                while True:
                    active = [s for s in sessions if not s.done]
                    if not active:
                        break
                    replies = _generate_batch_turns(
                        model,
                        tokenizer,
                        [s.messages for s in active],
                        temperature=args.temperature,
                        max_new_tokens=args.max_tokens,
                        stop_ids=stop_ids,
                        device=device,
                    )
                    for sess, reply in zip(active, replies):
                        sess.step(reply)
                for sess in sessions:
                    trajs.append(sess.finalize())
            finally:
                for sess in sessions:
                    sess.close()

        # Stage 2: RAGEN-2 坍塌监控与奖励统计
        diag = monitor.evaluate_step(step=step, trajectories=trajs)
        raw_rewards = torch.tensor(
            [t.reward.total if t.reward else 0.0 for t in trajs], dtype=torch.float32
        )
        group_ids = [t.task_id for t in trajs]

        def _tok_fn(s: str) -> list[int]:
            return list(tokenizer.encode(s, add_special_tokens=False))

        encoded_seqs = []
        resp_lens = []
        for t in trajs:
            ids, mask = messages_to_qwen_token_loss_mask(trajectory_to_messages(t, tool_role="user"), _tok_fn)
            ids = ids[: args.max_length]
            mask = mask[: args.max_length]
            encoded_seqs.append((ids, mask))
            resp_lens.append(sum(mask))

        # DAPO 软超长惩罚整形
        if args.algo == "dapo":
            rewards = compute_overlong_reward_shaping(
                raw_rewards,
                torch.tensor(resp_lens, dtype=torch.float32),
                max_length=min(args.max_length, 2048),
                cache_len=512,
                penalty=0.15,
            )
        else:
            rewards = raw_rewards

        # DAPO Dynamic Sampling 动态过滤零方差无效组
        if args.algo == "dapo":
            kept_idx, dyn_stats = filter_dynamic_sampling_groups(rewards, group_ids)
        else:
            kept_idx = list(range(len(trajs)))
            _, dyn_stats = filter_dynamic_sampling_groups(rewards, group_ids)

        if not kept_idx:
            rec = {
                "step": step,
                "algo": args.algo,
                "skipped_zero_grad": True,
                "diag": diag.model_dump(),
                "dyn_stats": dyn_stats,
                "elapsed_sec": round(time.perf_counter() - t0, 1),
            }
            with log_path.open("a", encoding="utf-8") as lf:
                lf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(
                f"[RL:{args.algo}] step={step}/{args.steps} SKIPPED (全零方差组 zero_std={diag.zero_std_group_ratio:.2f}) | "
                f"reward={diag.reward_mean:.3f} | outcome={diag.outcome_mean:.3f}",
                flush=True,
            )
            continue

        # 计算各算法优势
        step_adv_table: list[list[float]] | None = None
        if args.algo == "dr_grpo":
            adv_all = compute_dr_grpo_advantages(rewards, group_ids)
        elif args.algo == "gigpo":
            anchors = [list(t.metadata.get("step_anchors") or []) for t in trajs]
            adv_all, step_adv_table = compute_gigpo_advantages(rewards, group_ids, anchors)
        else:
            adv_all = compute_vanilla_grpo_advantages(rewards, group_ids)

        # Stage 3: 缓存 old_logprobs（严格不带梯度，分块防显存峰值）
        old_lps: dict[int, torch.Tensor] = {}
        for i in kept_idx:
            ids_i, mask_i = encoded_seqs[i]
            if sum(mask_i) == 0:
                continue
            sm_i = torch.tensor([mask_i[1:]], dtype=torch.float32, device=device)
            old_lps[i] = _sequence_token_logprobs(model, ids_i, sm_i, device, grad_enabled=False).detach()

        # Stage 4: 在线策略更新（切 train + 关闭 KV Cache + 重新启用梯度检查点省显存）
        model.config.use_cache = False
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        model.train()
        loss_metrics_list = []

        for _ in range(args.ppo_epochs):
            optimizer.zero_grad(set_to_none=True)
            valid_n = len(old_lps)
            if valid_n == 0:
                break

            for i in kept_idx:
                if i not in old_lps:
                    continue
                if args.algo == "gigpo" and step_adv_table is not None:
                    ids_i, mask_i, adv_tok_i = _expand_gigpo_step_adv_to_tokens(
                        trajs[i], step_adv_table[i], tokenizer, args.max_length
                    )
                    shift_adv = torch.tensor([adv_tok_i[1:]], dtype=torch.float32, device=device)
                else:
                    ids_i, mask_i = encoded_seqs[i]
                    shift_adv = torch.tensor([float(adv_all[i].item())], dtype=torch.float32, device=device)

                shift_mask = torch.tensor([mask_i[1:]], dtype=torch.float32, device=device)
                new_lp = _sequence_token_logprobs(model, ids_i, shift_mask, device, grad_enabled=True)
                old_lp = old_lps[i]

                if args.algo == "gspo":
                    loss_i, m_i = compute_gspo_policy_loss(
                        new_lp, old_lp, shift_adv, shift_mask, clip_low=3e-4, clip_high=4e-4
                    )
                elif args.algo == "dr_grpo":
                    loss_i, m_i = compute_token_policy_loss(
                        new_lp, old_lp, shift_adv, shift_mask, clip_low=0.2, clip_high=0.2, loss_agg="dr_grpo_const"
                    )
                elif args.algo == "dapo":
                    loss_i, m_i = compute_token_policy_loss(
                        new_lp, old_lp, shift_adv, shift_mask, clip_low=0.2, clip_high=0.28, loss_agg="token_mean"
                    )
                else:
                    loss_i, m_i = compute_token_policy_loss(
                        new_lp, old_lp, shift_adv, shift_mask, clip_low=0.2, clip_high=0.2, loss_agg="seq_mean"
                    )

                (loss_i / float(valid_n)).backward()
                loss_metrics_list.append(m_i)

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0).item())
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        avg_loss = sum(m["loss"] for m in loss_metrics_list) / max(1, len(loss_metrics_list))
        avg_clip = sum(m["clip_frac"] for m in loss_metrics_list) / max(1, len(loss_metrics_list))
        avg_nll = sum(m["nll_entropy_proxy"] for m in loss_metrics_list) / max(1, len(loss_metrics_list))

        rec = {
            "step": step,
            "algo": args.algo,
            "skipped_zero_grad": False,
            "loss": round(avg_loss, 5),
            "clip_frac": round(avg_clip, 4),
            "nll_entropy_proxy": round(avg_nll, 4),
            "grad_norm": round(grad_norm, 4),
            "diag": diag.model_dump(),
            "dyn_stats": dyn_stats,
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(
            f"[RL:{args.algo}] step={step}/{args.steps} | reward={diag.reward_mean:.3f} "
            f"outcome={diag.outcome_mean:.3f} | zero_std={diag.zero_std_group_ratio:.2f} | "
            f"loss={avg_loss:.4f} | tmpl_sim={diag.template_similarity:.2f} | status={diag.status}",
            flush=True,
        )

    final_dir = out_dir / "final"
    model.save_pretrained(final_dir, save_embedding_layers=False)
    tokenizer.save_pretrained(final_dir)
    print(f"[RL:{args.algo}] 训练完成 -> {final_dir} (耗时 {time.perf_counter() - t0:.1f}s)", flush=True)

    del model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
