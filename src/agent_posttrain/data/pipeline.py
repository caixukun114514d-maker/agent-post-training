from __future__ import annotations

import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from agent_posttrain.harness.masking import trajectory_to_messages, trajectory_to_sft_record
from agent_posttrain.protocol.schema import Trajectory
from agent_posttrain.rewards.verifiable import RewardConfig, compute_trajectory_reward


def load_dotenv_file(path: str | Path = ".env", *, override: bool = False) -> list[str]:
    """轻量加载 .env 文件到 os.environ（绝不打印任何密钥值，返回加载的键名列表）。"""
    env_path = Path(path)
    loaded_keys: list[str] = []
    if not env_path.exists():
        return loaded_keys
    for line in env_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        key, val = s.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if not key:
            continue
        if override or key not in os.environ or not os.environ[key]:
            os.environ[key] = val
            loaded_keys.append(key)
    return loaded_keys


class RejectionSamplingConfig(BaseModel):
    """Phase 2 拒绝采样（RFT）质量门禁配置。"""

    require_success: bool = True
    require_all_turns_format_valid: bool = True
    max_duplicate_calls: int = 0
    max_invalid_calls: int = 0
    max_total_chars: int = 16000
    min_think_chars: int = 6
    max_kept_per_task: int = 2


def trajectory_total_chars(trajectory: Trajectory) -> int:
    msgs = trajectory_to_messages(trajectory)
    return sum(len(m["content"]) for m in msgs)


def is_error_recovery_trajectory(
    trajectory: Trajectory,
    reward_config: RewardConfig | None = None,
) -> bool:
    """判定轨迹是否为高价值“遇错自恢复并最终通关”样本。"""
    if trajectory.verification is None or not trajectory.verification.success:
        return False
    reward = trajectory.reward or compute_trajectory_reward(trajectory, reward_config)
    diag = reward.diagnostics
    return int(diag.get("tool_error_turns", 0)) >= 1 and int(diag.get("error_recovered_turns", 0)) >= 1


def passes_rejection_gate(
    trajectory: Trajectory,
    config: RejectionSamplingConfig | None = None,
    reward_config: RewardConfig | None = None,
) -> tuple[bool, str]:
    """
    对单条多轮轨迹执行严格 RFT 质量门禁，返回 (是否通过, 原因标签)。
    """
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


def _to_dpo_messages(trajectory: Trajectory) -> list[dict[str, str]]:
    """导出不包含 system/user 首轮提示的交互回复部分，用于 DPO chosen/rejected。"""
    full = trajectory_to_messages(trajectory, tool_role="tool")
    return [{"role": m["role"], "content": m["content"]} for m in full[2:]]


def _percentile(values: list[int], pct: float) -> int:
    if not values:
        return 0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * pct))))
    return s[idx]


def build_sft_and_dpo_exports(
    raw_trajectories: list[Trajectory],
    *,
    config: RejectionSamplingConfig | None = None,
    reward_config: RewardConfig | None = None,
    seed: int = 2026,
    sft_tool_role: str = "tool",
) -> dict[str, Any]:
    """
    从原始 Teacher 采样轨迹池构建三套训练资产及漏斗统计：
    - sft_curated: 经严格 RFT 过滤、按同题去重择优的高纯度精品 SFT 轨迹（标明是否自恢复）
    - sft_unfiltered: 未经 RFT 质量过滤的普通合成轨迹（用于 LIMO 质/量消融）
    - dpo_pairs: 同题“通过 RFT 的 chosen vs 失败/低质量 rejected”离线偏好对
    - stats: 漏斗统计、模板覆盖率、自恢复占比与长度分位数
    """
    cfg = config or RejectionSamplingConfig()
    funnel = Counter()
    accepted_by_task: dict[str, list[Trajectory]] = defaultdict(list)
    rejected_by_task: dict[str, list[Trajectory]] = defaultdict(list)

    for traj in raw_trajectories:
        ok, reason = passes_rejection_gate(traj, config=cfg, reward_config=reward_config)
        funnel[reason] += 1
        if ok:
            accepted_by_task[traj.task_id].append(traj)
        else:
            rejected_by_task[traj.task_id].append(traj)

    # 同题去重择优：优先保留报错自恢复轨迹，其次选轮数少、字符简洁的轨迹
    curated_trajs: list[Trajectory] = []
    seen_assistant_blobs: set[str] = set()
    for task_id in sorted(accepted_by_task.keys()):
        candidates = accepted_by_task[task_id]
        candidates.sort(
            key=lambda t: (
                0 if is_error_recovery_trajectory(t, reward_config) else 1,
                len(t.steps),
                trajectory_total_chars(t),
            )
        )
        kept_for_task = 0
        for cand in candidates:
            blob = "\n---\n".join(s.assistant_raw.strip() for s in cand.steps)
            key = f"{task_id}::{blob}"
            if key in seen_assistant_blobs:
                continue
            seen_assistant_blobs.add(key)
            curated_trajs.append(cand)
            kept_for_task += 1
            if kept_for_task >= cfg.max_kept_per_task:
                break

    rng = random.Random(seed)
    rng.shuffle(curated_trajs)

    sft_curated: list[dict[str, Any]] = []
    curated_lengths: list[int] = []
    recovery_count = 0
    template_counts: Counter[str] = Counter()
    for t in curated_trajs:
        rec = trajectory_to_sft_record(t, tool_role=sft_tool_role)
        is_rec = is_error_recovery_trajectory(t, reward_config)
        if is_rec:
            recovery_count += 1
        tmpl = str(t.metadata.get("template") or t.metadata.get("source") or "unknown")
        template_counts[tmpl] += 1
        rec["has_error_recovery"] = is_rec
        rec["template"] = tmpl
        sft_curated.append(rec)
        curated_lengths.append(trajectory_total_chars(t))

    # 未过滤对照组（仅要求非空轨迹）
    sft_unfiltered = [
        trajectory_to_sft_record(t, tool_role=sft_tool_role)
        for t in raw_trajectories
        if t.steps and trajectory_total_chars(t) <= cfg.max_total_chars
    ]

    # 构造同题 DPO 偏好对（chosen 必须通过 RFT，rejected 优先选未通过验证的真实失败轨迹）
    dpo_pairs: list[dict[str, Any]] = []
    for task_id in sorted(accepted_by_task.keys()):
        rejs = rejected_by_task.get(task_id)
        if not rejs:
            continue
        chosen = accepted_by_task[task_id][0]
        # 优先选 verification 失败的硬负样本
        rejs_sorted = sorted(
            rejs,
            key=lambda r: (
                0 if (r.verification is None or not r.verification.success) else 1,
                r.reward.total if r.reward else 0.0,
            ),
        )
        rejected = rejs_sorted[0]
        dpo_pairs.append(
            {
                "task_id": task_id,
                "env_name": chosen.env_name,
                "domain": chosen.domain,
                "prompt": [
                    {"role": "system", "content": chosen.system_prompt},
                    {"role": "user", "content": chosen.user_prompt},
                ],
                "chosen": _to_dpo_messages(chosen),
                "rejected": _to_dpo_messages(rejected),
                "chosen_reward": chosen.reward.total if chosen.reward else None,
                "rejected_reward": rejected.reward.total if rejected.reward else None,
            }
        )

    total_raw = len(raw_trajectories)
    total_curated = len(sft_curated)
    stats = {
        "total_raw_trajectories": total_raw,
        "unique_tasks_covered": len(accepted_by_task),
        "funnel_breakdown": dict(funnel),
        "sft_curated_count": total_curated,
        "sft_unfiltered_count": len(sft_unfiltered),
        "dpo_pairs_count": len(dpo_pairs),
        "error_recovery_count": recovery_count,
        "error_recovery_ratio": round(recovery_count / total_curated, 4) if total_curated > 0 else 0.0,
        "template_distribution": dict(template_counts),
        "char_length_stats": {
            "p50": _percentile(curated_lengths, 0.50),
            "p90": _percentile(curated_lengths, 0.90),
            "p99": _percentile(curated_lengths, 0.99),
            "max": max(curated_lengths) if curated_lengths else 0,
        },
    }
    return {
        "sft_curated": sft_curated,
        "sft_unfiltered": sft_unfiltered,
        "dpo_pairs": dpo_pairs,
        "stats": stats,
    }


def write_jsonl(records: list[dict[str, Any]], path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
