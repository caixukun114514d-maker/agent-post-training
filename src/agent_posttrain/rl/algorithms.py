"""
Phase 3-4 五大现代 RLVR / Agentic RL 算法核心 PyTorch 实现：
1. Vanilla GRPO (DeepSeekMath / DeepSeek-R1, Nature 2025)
2. Dr.GRPO (Understanding R1-Zero-Like Training, 2503.20783) - 去除标准差难度偏置与长度归一化偏置
3. DAPO (NeurIPS 2025, 2503.14476) - Clip-Higher + Dynamic Sampling + Token-Level PG Loss + Overlong Reward Shaping
4. GSPO (Qwen Team, 2507.18071) - Sequence-Level log 空间几何平均重要性比率与裁剪
5. GiGPO (NeurIPS 2025, 2505.10978) - Episode-Level + Step-Level(锚点状态分组) 双层无 Critic 组内相对优势

所有策略损失均严格遵守 `response_mask`（工具返回 `<tool_response>` 等 Observation Token 必须为 0，零梯度反传）。
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Literal

import torch
from pydantic import BaseModel


class RLAlgorithmConfig(BaseModel):
    algo: Literal["grpo", "dr_grpo", "dapo", "gspo", "gigpo"] = "dapo"
    clip_low: float = 0.2
    clip_high: float = 0.28
    kl_coef: float = 0.001
    eps: float = 1e-6
    dr_grpo_const_len: float = 1024.0
    use_dynamic_sampling: bool = True
    overlong_max_len: int = 2048
    overlong_cache_len: int = 512
    overlong_penalty: float = 0.2
    gigpo_episode_weight: float = 1.0
    gigpo_step_weight: float = 0.5


def compute_vanilla_grpo_advantages(
    rewards: torch.Tensor,
    group_ids: list[str] | torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    标准 GRPO 组内相对优势：A_i = (r_i - mean_g) / (std_g + eps)。
    组内样本方差接近 0 时返回 0，避免数值放大噪声。
    """
    keys = group_ids.tolist() if isinstance(group_ids, torch.Tensor) else list(group_ids)
    adv = torch.zeros_like(rewards, dtype=torch.float32)
    buckets: dict[Any, list[int]] = defaultdict(list)
    for idx, k in enumerate(keys):
        buckets[k].append(idx)

    r_f = rewards.to(dtype=torch.float32)
    for idxs in buckets.values():
        idx_t = torch.tensor(idxs, device=rewards.device, dtype=torch.long)
        vals = r_f[idx_t]
        if vals.numel() <= 1:
            continue
        mean = vals.mean()
        std = vals.std(unbiased=False)
        if float(std.item()) <= eps:
            adv[idx_t] = 0.0
        else:
            adv[idx_t] = (vals - mean) / (std + eps)
    return adv


def compute_dr_grpo_advantages(
    rewards: torch.Tensor,
    group_ids: list[str] | torch.Tensor,
) -> torch.Tensor:
    """
    Dr.GRPO (arXiv:2503.20783) 无偏优势：仅减去组内均值 `A_i = r_i - mean_g`，
    去除 `/ std_g` 带来的题目难度加权偏置（防止极易/极难题目微小方差导致梯度暴冲）。
    """
    keys = group_ids.tolist() if isinstance(group_ids, torch.Tensor) else list(group_ids)
    adv = torch.zeros_like(rewards, dtype=torch.float32)
    buckets: dict[Any, list[int]] = defaultdict(list)
    for idx, k in enumerate(keys):
        buckets[k].append(idx)

    r_f = rewards.to(dtype=torch.float32)
    for idxs in buckets.values():
        idx_t = torch.tensor(idxs, device=rewards.device, dtype=torch.long)
        vals = r_f[idx_t]
        if vals.numel() <= 1:
            continue
        adv[idx_t] = vals - vals.mean()
    return adv


def filter_dynamic_sampling_groups(
    rewards: torch.Tensor,
    group_ids: list[str] | torch.Tensor,
    *,
    min_std: float = 1e-6,
) -> tuple[list[int], dict[str, float]]:
    """
    DAPO (NeurIPS 2025, arXiv:2503.14476) Dynamic Sampling：
    过滤掉组内奖励完全一致（std <= min_std，即全对或全错、梯度为 0）的无效组，
    返回保留样本下标与诊断统计（zero_std_group_ratio / kept_ratio）。
    """
    keys = group_ids.tolist() if isinstance(group_ids, torch.Tensor) else list(group_ids)
    buckets: dict[Any, list[int]] = defaultdict(list)
    for idx, k in enumerate(keys):
        buckets[k].append(idx)

    kept: list[int] = []
    zero_std_groups = 0
    total_groups = len(buckets)
    r_f = rewards.detach().to(dtype=torch.float32)

    for idxs in buckets.values():
        vals = r_f[idxs]
        if vals.numel() <= 1 or float(vals.std(unbiased=False).item()) <= min_std:
            zero_std_groups += 1
        else:
            kept.extend(idxs)

    kept.sort()
    stats = {
        "total_groups": float(total_groups),
        "zero_std_groups": float(zero_std_groups),
        "zero_std_group_ratio": round(zero_std_groups / total_groups, 4) if total_groups else 0.0,
        "kept_sample_ratio": round(len(kept) / len(keys), 4) if keys else 0.0,
    }
    return kept, stats


def compute_overlong_reward_shaping(
    rewards: torch.Tensor,
    response_lengths: torch.Tensor,
    *,
    max_length: int = 2048,
    cache_len: int = 512,
    penalty: float = 0.2,
) -> torch.Tensor:
    """
    DAPO Soft Overlong Punishment：
    - 长度 <= max_length - cache_len：不扣分
    - 落在缓冲区间 (max_length - cache_len, max_length]：线性递增软惩罚
    - 超过 max_length：满额惩罚 `-penalty`
    """
    r_out = rewards.to(dtype=torch.float32).clone()
    lens = response_lengths.to(device=rewards.device, dtype=torch.float32)
    threshold = max(1.0, float(max_length - cache_len))
    denom = max(1.0, float(cache_len))

    over = torch.clamp((lens - threshold) / denom, min=0.0, max=1.0)
    return r_out - over * float(penalty)


def compute_gigpo_advantages(
    episode_rewards: torch.Tensor,
    group_ids: list[str] | torch.Tensor,
    step_anchor_keys: list[list[str]],
    *,
    step_rewards: list[list[float]] | None = None,
    episode_weight: float = 1.0,
    step_weight: float = 0.5,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, list[list[float]]]:
    """
    GiGPO (NeurIPS 2025, arXiv:2505.10978) 双层无 Critic 组内相对优势：
    - 宏观层（Episode-level）：同任务组内标准 GRPO 优势 A_ep(i)
    - 微观层（Step-level Anchor Grouping）：按 `(group_id, step_anchor_key)` 将同任务不同轨迹中
      进入相同环境锚点状态的动作归入同一微观组，用后续回报/步级分计算组内相对优势 A_step(i, t)
    - 合成第 i 条轨迹第 t 步总优势：A(i, t) = episode_weight * A_ep(i) + step_weight * A_step(i, t)
    """
    keys = group_ids.tolist() if isinstance(group_ids, torch.Tensor) else list(group_ids)
    ep_adv = compute_vanilla_grpo_advantages(episode_rewards, keys, eps=eps)

    # 若未显式提供 step_rewards，默认用该轨迹终局回报作为从该锚点出发的蒙特卡洛回报
    ep_list = episode_rewards.detach().to(dtype=torch.float32).tolist()
    anchor_buckets: dict[tuple[Any, str], list[tuple[int, int, float]]] = defaultdict(list)

    for traj_i, anchors in enumerate(step_anchor_keys):
        for step_t, anchor in enumerate(anchors):
            val = (
                float(step_rewards[traj_i][step_t])
                if step_rewards is not None and step_t < len(step_rewards[traj_i])
                else float(ep_list[traj_i])
            )
            anchor_buckets[(keys[traj_i], anchor)].append((traj_i, step_t, val))

    step_adv_table: list[list[float]] = [
        [float(episode_weight * ep_adv[i].item()) for _ in anchors]
        for i, anchors in enumerate(step_anchor_keys)
    ]

    for entries in anchor_buckets.values():
        if len(entries) <= 1:
            continue
        vals = torch.tensor([e[2] for e in entries], dtype=torch.float32)
        mean = float(vals.mean().item())
        std = float(vals.std(unbiased=False).item())
        if std <= eps:
            continue
        for traj_i, step_t, v in entries:
            micro_adv = (v - mean) / (std + eps)
            step_adv_table[traj_i][step_t] += float(step_weight * micro_adv)

    return ep_adv, step_adv_table


def compute_token_policy_loss(
    new_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    loss_agg: Literal["token_mean", "seq_mean", "dr_grpo_const"] = "token_mean",
    dr_grpo_const_len: float = 1024.0,
    ref_logprobs: torch.Tensor | None = None,
    kl_coef: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    统一 Token 级裁剪策略梯度损失（严格使用 `response_mask` 屏蔽 `<tool_response>` 等观测 Token）：
    - `loss_agg="seq_mean"` + `clip_low=clip_high=0.2` -> Vanilla GRPO
    - `loss_agg="token_mean"` + `clip_low=0.2, clip_high=0.28` -> DAPO (Token-Level PG Loss + Clip-Higher)
    - `loss_agg="dr_grpo_const"` -> Dr.GRPO (消除单条序列长度倒数偏置)
    - `advantages` 支持 `[B]`（广播到全部有效 Token）或 `[B, T]`（如 GiGPO 步级优势按 Token 展开）
    """
    mask = response_mask.to(dtype=torch.float32)
    adv = advantages.to(device=new_logprobs.device, dtype=torch.float32)
    if adv.ndim == 1:
        adv = adv.unsqueeze(-1).expand_as(new_logprobs)

    log_ratio = torch.clamp((new_logprobs - old_logprobs) * mask, min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)

    surr1 = ratio * adv
    surr2 = clipped_ratio * adv
    pg_loss_tok = -torch.minimum(surr1, surr2) * mask

    kl_tok = torch.zeros_like(pg_loss_tok)
    if ref_logprobs is not None and kl_coef > 0.0:
        # Schulman k3 无偏非负 KL 近似：exp(ref - new) - (ref - new) - 1
        diff = torch.clamp((ref_logprobs - new_logprobs) * mask, min=-20.0, max=20.0)
        kl_tok = (torch.exp(diff) - diff - 1.0) * mask

    total_tok = pg_loss_tok + kl_coef * kl_tok
    mask_sum = mask.sum().clamp_min(1.0)

    if loss_agg == "token_mean":
        loss = total_tok.sum() / mask_sum
    elif loss_agg == "seq_mean":
        per_seq_denom = mask.sum(dim=-1).clamp_min(1.0)
        valid_seqs = (mask.sum(dim=-1) > 0).to(dtype=torch.float32)
        loss = ((total_tok.sum(dim=-1) / per_seq_denom) * valid_seqs).sum() / valid_seqs.sum().clamp_min(1.0)
    elif loss_agg == "dr_grpo_const":
        valid_seqs = (mask.sum(dim=-1) > 0).to(dtype=torch.float32)
        loss = (total_tok.sum(dim=-1) * valid_seqs).sum() / (
            valid_seqs.sum().clamp_min(1.0) * float(dr_grpo_const_len)
        )
    else:
        raise ValueError(f"未知 loss_agg 模式: {loss_agg}")

    with torch.no_grad():
        clipped = (((ratio < 1.0 - clip_low) | (ratio > 1.0 + clip_high)).to(torch.float32) * mask).sum()
        clip_frac = float((clipped / mask_sum).item())
        approx_kl = float((0.5 * (log_ratio**2) * mask).sum().item() / mask_sum.item())
        mean_kl_ref = float((kl_tok.sum() / mask_sum).item()) if ref_logprobs is not None else 0.0
        # 策略负对数似然可作为无完整 logits 时的采样熵代理
        entropy_proxy = float(((-new_logprobs * mask).sum() / mask_sum).item())

    metrics = {
        "loss": float(loss.detach().item()),
        "clip_frac": round(clip_frac, 4),
        "approx_kl": round(approx_kl, 6),
        "ref_kl": round(mean_kl_ref, 6),
        "nll_entropy_proxy": round(entropy_proxy, 4),
        "active_tokens": float(mask.sum().item()),
    }
    return loss, metrics


def compute_gspo_policy_loss(
    new_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    clip_low: float = 3e-4,
    clip_high: float = 4e-4,
    ref_logprobs: torch.Tensor | None = None,
    kl_coef: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    GSPO (Qwen Team, arXiv:2507.18071) Group Sequence Policy Optimization：
    在 log 空间计算序列级几何平均重要性比率（长多轮序列不发生下溢）：
        log s_i(theta) = (1 / |y_i|) * sum_{t in mask_i} (log pi_theta(y_{i,t}) - log pi_old(y_{i,t}))
        s_i(theta) = exp(log s_i(theta))
    并对序列级比率做非对称裁剪（GSPO 论文默认序列级 clip 显著小于 token 级 clip）。
    """
    mask = response_mask.to(dtype=torch.float32)
    seq_lens = mask.sum(dim=-1)
    valid_seq = (seq_lens > 0).to(dtype=torch.float32)
    denom = seq_lens.clamp_min(1.0)

    # 仅累加 mask == 1 的 assistant token，观测 token 严格零梯度
    seq_log_ratio = ((new_logprobs - old_logprobs) * mask).sum(dim=-1) / denom
    seq_log_ratio = torch.clamp(seq_log_ratio, min=-10.0, max=10.0)
    seq_ratio = torch.exp(seq_log_ratio)
    seq_ratio_clipped = torch.clamp(seq_ratio, 1.0 - clip_low, 1.0 + clip_high)

    adv = advantages.to(device=new_logprobs.device, dtype=torch.float32)
    if adv.ndim > 1:
        adv = (adv * mask).sum(dim=-1) / denom

    surr1 = seq_ratio * adv
    surr2 = seq_ratio_clipped * adv
    pg_loss_seq = -torch.minimum(surr1, surr2) * valid_seq

    kl_seq = torch.zeros_like(pg_loss_seq)
    if ref_logprobs is not None and kl_coef > 0.0:
        diff = torch.clamp((ref_logprobs - new_logprobs) * mask, min=-20.0, max=20.0)
        kl_seq = ((torch.exp(diff) - diff - 1.0) * mask).sum(dim=-1) / denom * valid_seq

    loss = (pg_loss_seq + kl_coef * kl_seq).sum() / valid_seq.sum().clamp_min(1.0)

    with torch.no_grad():
        clipped = (
            ((seq_ratio < 1.0 - clip_low) | (seq_ratio > 1.0 + clip_high)).to(torch.float32) * valid_seq
        ).sum()
        clip_frac = float((clipped / valid_seq.sum().clamp_min(1.0)).item())
        seq_ratio_std = float(seq_ratio[valid_seq > 0].std(unbiased=False).item()) if valid_seq.sum() > 1 else 0.0
        nll_proxy = float(((-new_logprobs * mask).sum() / mask.sum().clamp_min(1.0)).item())

    metrics = {
        "loss": float(loss.detach().item()),
        "clip_frac": round(clip_frac, 4),
        "seq_ratio_mean": round(float(seq_ratio.mean().item()), 6),
        "seq_ratio_std": round(seq_ratio_std, 6),
        "nll_entropy_proxy": round(nll_proxy, 4),
        "active_tokens": float(mask.sum().item()),
    }
    return loss, metrics
