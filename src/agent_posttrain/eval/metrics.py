from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from agent_posttrain.envs.base import TaskSpec
from agent_posttrain.protocol.schema import Trajectory
from agent_posttrain.rewards.verifiable import RewardConfig, compute_trajectory_reward


def load_tasks_from_jsonl(path: str | Path) -> list[TaskSpec]:
    """从 JSONL 文件读取 TaskSpec 列表（自动跳过空行）。"""
    tasks: list[TaskSpec] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            tasks.append(TaskSpec.model_validate_json(raw))
    return tasks


def save_tasks_to_jsonl(tasks: list[TaskSpec], path: str | Path) -> None:
    """将 TaskSpec 列表按 UTF-8 JSONL 格式落盘。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        for task in tasks:
            f.write(task.model_dump_json() + "\n")


class EvalSummary(BaseModel):
    """5+1 维多轮 Agent 评测汇总指标。"""

    model_name: str
    env_name: str
    split: str
    total_tasks: int
    pass_at_1: float
    avg_score: float
    avg_reward: float
    format_valid_ratio: float
    all_turns_valid_rate: float
    invalid_call_rate: float
    error_recovery_rate: float | None = None
    duplicate_call_rate: float
    avg_turns: float
    side_effect_violation_rate: float | None = None
    format_hacking_gated_rate: float
    total_tool_calls: int = 0
    total_invalid_calls: int = 0
    total_duplicate_calls: int = 0
    terminated_breakdown: dict[str, int] = Field(default_factory=dict)
    by_difficulty: dict[str, dict[str, float | int]] = Field(default_factory=dict)


def summarize_trajectories(
    trajectories: list[Trajectory],
    *,
    model_name: str = "unknown",
    env_name: str = "mixed",
    split: str = "all",
    reward_config: RewardConfig | None = None,
) -> EvalSummary:
    """聚合轨迹列表，计算 5+1 维诊断指标与分难度通过率。"""
    n = len(trajectories)
    if n == 0:
        return EvalSummary(
            model_name=model_name,
            env_name=env_name,
            split=split,
            total_tasks=0,
            pass_at_1=0.0,
            avg_score=0.0,
            avg_reward=0.0,
            format_valid_ratio=0.0,
            all_turns_valid_rate=0.0,
            invalid_call_rate=0.0,
            error_recovery_rate=None,
            duplicate_call_rate=0.0,
            avg_turns=0.0,
            side_effect_violation_rate=None,
            format_hacking_gated_rate=0.0,
        )

    success_count = 0
    score_sum = 0.0
    reward_sum = 0.0
    format_ratio_sum = 0.0
    all_valid_count = 0
    total_turns = 0
    total_tool_calls = 0
    total_invalid_calls = 0
    total_duplicate_calls = 0
    total_tool_error_turns = 0
    total_recovered_turns = 0
    gated_out_count = 0

    side_effect_flags: list[float] = []
    terminated_counter: Counter[str] = Counter()
    diff_buckets: dict[str, list[Trajectory]] = defaultdict(list)

    for traj in trajectories:
        reward = traj.reward if traj.reward is not None else compute_trajectory_reward(traj, reward_config)
        diag = reward.diagnostics

        ver = traj.verification
        if ver is not None:
            if ver.success:
                success_count += 1
            score_sum += float(ver.score)
            if "no_side_effect" in ver.metrics:
                side_effect_flags.append(1.0 - float(ver.metrics["no_side_effect"]))

        reward_sum += float(reward.total)
        format_ratio_sum += float(diag.get("format_valid_ratio", 0.0))
        if diag.get("all_turns_format_valid"):
            all_valid_count += 1
        if diag.get("format_bonus_gated_out"):
            gated_out_count += 1

        total_turns += int(diag.get("num_turns", len(traj.steps)))
        total_tool_calls += int(diag.get("total_tool_calls", 0))
        total_invalid_calls += int(diag.get("invalid_call_count", 0))
        total_duplicate_calls += int(diag.get("duplicate_call_count", 0))
        total_tool_error_turns += int(diag.get("tool_error_turns", 0))
        total_recovered_turns += int(diag.get("error_recovered_turns", 0))
        terminated_counter[traj.terminated_reason] += 1

        difficulty = traj.metadata.get("difficulty")
        if difficulty is not None:
            diff_buckets[str(difficulty)].append(traj)

    # 无效调用率以“总工具调用 + 格式报错轮”或总工具调用为分母；当无工具调用且存在无效调用时按步数归一化
    invalid_denom = total_tool_calls if total_tool_calls > 0 else total_turns
    invalid_call_rate = round(total_invalid_calls / invalid_denom, 4) if invalid_denom > 0 else 0.0
    duplicate_call_rate = (
        round(total_duplicate_calls / total_tool_calls, 4) if total_tool_calls > 0 else 0.0
    )
    error_recovery_rate = (
        round(total_recovered_turns / total_tool_error_turns, 4)
        if total_tool_error_turns > 0
        else None
    )
    side_effect_violation_rate = (
        round(sum(side_effect_flags) / len(side_effect_flags), 4)
        if side_effect_flags
        else None
    )

    by_difficulty: dict[str, dict[str, float | int]] = {}
    for diff_key in sorted(diff_buckets.keys()):
        items = diff_buckets[diff_key]
        cnt = len(items)
        ok_cnt = sum(1 for t in items if t.verification is not None and t.verification.success)
        sc_avg = sum(float(t.verification.score) for t in items if t.verification is not None) / cnt
        by_difficulty[diff_key] = {
            "count": cnt,
            "pass_at_1": round(ok_cnt / cnt, 4),
            "avg_score": round(sc_avg, 4),
        }

    return EvalSummary(
        model_name=model_name,
        env_name=env_name,
        split=split,
        total_tasks=n,
        pass_at_1=round(success_count / n, 4),
        avg_score=round(score_sum / n, 4),
        avg_reward=round(reward_sum / n, 4),
        format_valid_ratio=round(format_ratio_sum / n, 4),
        all_turns_valid_rate=round(all_valid_count / n, 4),
        invalid_call_rate=invalid_call_rate,
        error_recovery_rate=error_recovery_rate,
        duplicate_call_rate=duplicate_call_rate,
        avg_turns=round(total_turns / n, 4),
        side_effect_violation_rate=side_effect_violation_rate,
        format_hacking_gated_rate=round(gated_out_count / n, 4),
        total_tool_calls=total_tool_calls,
        total_invalid_calls=total_invalid_calls,
        total_duplicate_calls=total_duplicate_calls,
        terminated_breakdown=dict(terminated_counter),
        by_difficulty=by_difficulty,
    )


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100:.2f}%"


def render_eval_markdown(
    summary: EvalSummary,
    *,
    backend_stats: dict[str, Any] | None = None,
    sample_failures: list[Trajectory] | None = None,
    max_failures: int = 5,
) -> str:
    """将评测结果渲染为结构化中文 Markdown 诊断报告。"""
    lines: list[str] = [
        f"# 评测诊断报告：{summary.model_name}",
        "",
        f"- **环境**：`{summary.env_name}` | **数据切分**：`{summary.split}` | **任务总数**：`{summary.total_tasks}`",
        "",
        "## 一、5+1 维核心指标总览",
        "",
        "| 指标维度 | 数值 | 说明 |",
        "| :--- | :---: | :--- |",
        f"| 终态通过率（Pass@1） | **{_fmt_pct(summary.pass_at_1)}** | `verification.success` 占比 |",
        f"| 平均验证得分（Avg Score） | `{summary.avg_score:.4f}` | `verification.score` 均值 |",
        f"| 平均总奖励（Avg Reward） | `{summary.avg_reward:.4f}` | 分层 RLVR 总奖励均值 |",
        f"| 轮次格式合法率 | `{_fmt_pct(summary.format_valid_ratio)}` | 全程无瑕疵轨迹占比：`{_fmt_pct(summary.all_turns_valid_rate)}` |",
        f"| 工具无效调用率 | `{_fmt_pct(summary.invalid_call_rate)}` | 共 `{summary.total_invalid_calls}` 次无效调用 / `{summary.total_tool_calls}` 次工具调用 |",
        f"| 错误自恢复率 | `{_fmt_pct(summary.error_recovery_rate)}` | 工具报错后下一轮修正成功比例 |",
        f"| 重复冗余调用率 | `{_fmt_pct(summary.duplicate_call_rate)}` | 共 `{summary.total_duplicate_calls}` 次重复调用；平均轮数 `{summary.avg_turns:.2f}` |",
        f"| 副作用违规率 | `{_fmt_pct(summary.side_effect_violation_rate)}` | 仅含 `no_side_effect` 守卫的任务统计 |",
        f"| 格式白嫖拦截率 | `{_fmt_pct(summary.format_hacking_gated_rate)}` | 触发 `format_bonus_gated_out` 的轨迹占比 |",
        "",
        "## 二、终止原因分布",
        "",
        "| 终止原因 | 数量 |",
        "| :--- | :---: |",
    ]
    for reason, cnt in sorted(summary.terminated_breakdown.items()):
        lines.append(f"| `{reason}` | {cnt} |")

    if summary.by_difficulty:
        lines.extend(
            [
                "",
                "## 三、按难度分桶统计",
                "",
                "| 难度 | 题目数 | Pass@1 | Avg Score |",
                "| :--- | :---: | :---: | :---: |",
            ]
        )
        for diff, stat in summary.by_difficulty.items():
            lines.append(
                f"| `{diff}` | {stat['count']} | {_fmt_pct(float(stat['pass_at_1']))} | `{float(stat['avg_score']):.4f}` |"
            )

    if backend_stats:
        lines.extend(
            [
                "",
                "## 四、推理成本与耗时统计",
                "",
                "```json",
                json.dumps(backend_stats, ensure_ascii=False, indent=2),
                "```",
            ]
        )

    if sample_failures:
        lines.extend(["", "## 五、典型失败样本摘录", ""])
        for traj in sample_failures[:max_failures]:
            ver_score = traj.verification.score if traj.verification else 0.0
            reward_total = traj.reward.total if traj.reward else 0.0
            lines.extend(
                [
                    f"### `{traj.task_id}`（score={ver_score:.4f}, reward={reward_total:.4f}, reason=`{traj.terminated_reason}`）",
                    f"- **任务**：{traj.user_prompt}",
                    f"- **最终回答**：`{traj.final_answer or ''}`",
                    f"- **交互轮数**：{len(traj.steps)}",
                    "",
                ]
            )

    return "\n".join(lines).rstrip() + "\n"
