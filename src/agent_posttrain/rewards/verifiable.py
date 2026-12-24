from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel

from agent_posttrain.protocol.schema import RewardBreakdown, Trajectory

FormatBonusMode = Literal["always", "require_positive_outcome", "require_success"]


class RewardConfig(BaseModel):
    """分层可验证奖励超参（对齐 configs/protocol.yaml）。"""

    outcome_weight: float = 1.0
    format_bonus: float = 0.15
    format_bonus_mode: FormatBonusMode = "always"
    duplicate_call_penalty: float = 0.08
    invalid_call_penalty: float = 0.05
    max_turn_exceeded_penalty: float = 0.10
    max_penalty_cap: float = 0.35

    @classmethod
    def from_yaml(cls, path: str | Path) -> RewardConfig:
        """从 protocol.yaml 的 protocol.reward 节点加载奖励配置。"""
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        reward_section = raw.get("protocol", {}).get("reward", raw.get("reward", {}))
        return cls.model_validate(reward_section or {})


def compute_trajectory_reward(
    trajectory: Trajectory,
    config: RewardConfig | None = None,
) -> RewardBreakdown:
    """
    计算多轮 Agent 轨迹的分层可验证奖励，并产出 5 维面试核心诊断指标：
    1. Outcome Reward：任务终态或答案 EM/F1 可验证得分（主信号）
    2. Format Bonus：按 format_bonus_mode 门控发放，支持复现与治理 Format Reward Hacking
    3. Efficiency Penalty：惩罚完全重复的冗余工具调用及超步数未收敛
    4. Invalid Penalty：对格式解析失败/非法参数调用施加上限受控的轻度惩罚
    """
    cfg = config or RewardConfig()
    outcome_raw = trajectory.verification.score if trajectory.verification is not None else 0.0
    is_success = bool(trajectory.verification is not None and trajectory.verification.success)
    outcome = round(outcome_raw * cfg.outcome_weight, 4)

    num_turns = len(trajectory.steps)
    valid_turns = sum(1 for s in trajectory.steps if s.parsed.is_format_valid)
    format_valid_ratio = (valid_turns / num_turns) if num_turns > 0 else 0.0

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

    total_tool_calls = sum(len(s.parsed.tool_calls) for s in trajectory.steps)
    duplicate_calls = sum(s.duplicate_calls for s in trajectory.steps)
    invalid_calls = sum(s.invalid_calls for s in trajectory.steps)
    tool_error_turns = sum(1 for s in trajectory.steps if s.had_tool_error)
    recovered_turns = sum(1 for s in trajectory.steps if s.recovered_from_prior_error)
    error_recovery_rate = (
        round(recovered_turns / tool_error_turns, 4) if tool_error_turns > 0 else None
    )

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

    return RewardBreakdown(
        total=total,
        outcome=outcome,
        format_score=format_score,
        efficiency_penalty=efficiency_penalty,
        invalid_penalty=invalid_penalty,
        diagnostics={
            "num_turns": num_turns,
            "total_tool_calls": total_tool_calls,
            "format_valid_ratio": round(format_valid_ratio, 4),
            "all_turns_format_valid": valid_turns == num_turns and num_turns > 0,
            "format_bonus_mode": cfg.format_bonus_mode,
            "format_bonus_gated_out": answered_cleanly and not format_eligible,
            "duplicate_call_count": duplicate_calls,
            "invalid_call_count": invalid_calls,
            "tool_error_turns": tool_error_turns,
            "error_recovered_turns": recovered_turns,
            "error_recovery_rate": error_recovery_rate,
            "terminated_reason": trajectory.terminated_reason,
        },
    )
