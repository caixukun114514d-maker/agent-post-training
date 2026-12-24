"""
基于 RAGEN (2504.20073) 与 RAGEN-2 (2604.06268) 的多轮 Agentic RL 训练健康与坍塌监控面板。
除常规 6 条生命线（outcome/format/entropy/length/duplicate/recovery）外，重点监测：
1. SNR（组间方差 / 组内方差）：衡量不同任务间的策略区分度
2. Template Similarity（跨任务思考模板重叠度）：捕捉常规全局 Entropy 看不出的 Template Collapse
3. Action-State MI Proxy（首轮动作与任务域/模板的离散互信息）：防止模型退化为输入无关的固定动作套路
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any

from pydantic import BaseModel, Field

from agent_posttrain.protocol.schema import Trajectory


def _tokenize_think_ngrams(text: str, n: int = 2) -> set[str]:
    clean = re.sub(r"\s+", " ", (text or "").strip().lower())
    if not clean:
        return set()
    # 中英混合：英文按词、中文按单字
    units = re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", clean)
    if len(units) < n:
        return set(units)
    return {" ".join(units[i : i + n]) for i in range(len(units) - n + 1)}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class CollapseDiagnostic(BaseModel):
    step: int
    num_trajectories: int
    num_groups: int
    reward_mean: float
    outcome_mean: float
    format_mean: float
    zero_std_group_ratio: float
    avg_turns: float
    avg_assistant_chars: float
    duplicate_call_rate: float
    error_recovery_rate: float
    snr: float
    template_similarity: float
    action_state_mi_proxy: float
    status: str  # HEALTHY | WARNING | COLLAPSE_ALERT
    alerts: list[str] = Field(default_factory=list)


class MultiTurnCollapseMonitor:
    """多轮 RL 在线步级健康诊断器（可直接接入 verl / 本地 RL 训练循环与 WandB）。"""

    def __init__(
        self,
        *,
        template_sim_threshold: float = 0.72,
        zero_std_warn_threshold: float = 0.60,
        mi_low_threshold: float = 0.10,
    ) -> None:
        self.template_sim_threshold = template_sim_threshold
        self.zero_std_warn_threshold = zero_std_warn_threshold
        self.mi_low_threshold = mi_low_threshold
        self.history: list[CollapseDiagnostic] = []

    def evaluate_step(self, step: int, trajectories: list[Trajectory]) -> CollapseDiagnostic:
        if not trajectories:
            raise ValueError("trajectories 不能为空")

        by_task: dict[str, list[Trajectory]] = defaultdict(list)
        rewards: list[float] = []
        outcomes: list[float] = []
        formats: list[float] = []
        turns_list: list[int] = []
        chars_list: list[int] = []

        total_calls = 0
        dup_calls = 0
        err_turns = 0
        rec_turns = 0

        # 用于 Template Collapse 检测：按不同任务抽取代表性思考串
        think_sets_by_task: dict[str, set[str]] = {}
        # 用于 MI(state_cluster; first_action) 检测
        joint_counts: Counter[tuple[str, str]] = Counter()
        state_counts: Counter[str] = Counter()
        action_counts: Counter[str] = Counter()

        for t in trajectories:
            by_task[t.task_id].append(t)
            rw = t.reward
            r_tot = rw.total if rw else 0.0
            r_out = rw.outcome if rw else (t.verification.score if t.verification else 0.0)
            r_fmt = rw.format_score if rw else 0.0
            rewards.append(r_tot)
            outcomes.append(r_out)
            formats.append(r_fmt)
            turns_list.append(len(t.steps))
            chars_list.append(sum(len(s.assistant_raw) for s in t.steps))

            for s in t.steps:
                total_calls += len(s.parsed.tool_calls)
                dup_calls += s.duplicate_calls
                if s.had_tool_error:
                    err_turns += 1
                if s.recovered_from_prior_error:
                    rec_turns += 1

            if t.task_id not in think_sets_by_task:
                all_think = " ".join((s.parsed.think or "") for s in t.steps)
                think_sets_by_task[t.task_id] = _tokenize_think_ngrams(all_think, n=2)

            state_key = str(t.metadata.get("template") or t.metadata.get("source") or t.domain or t.task_id)
            first_action = "answer_direct"
            if t.steps and t.steps[0].parsed.tool_calls:
                first_action = t.steps[0].parsed.tool_calls[0].name
            elif not t.steps:
                first_action = "empty"
            joint_counts[(state_key, first_action)] += 1
            state_counts[state_key] += 1
            action_counts[first_action] += 1

        # 1. 组内零方差比例 & SNR（组间均值方差 / 组内平均方差）
        zero_std_groups = 0
        group_means: list[float] = []
        within_vars: list[float] = []
        for g_trajs in by_task.values():
            g_r = [x.reward.total if x.reward else 0.0 for x in g_trajs]
            mu = sum(g_r) / len(g_r)
            group_means.append(mu)
            var = sum((x - mu) ** 2 for x in g_r) / len(g_r)
            within_vars.append(var)
            if len(g_r) <= 1 or math.sqrt(var) <= 1e-6:
                zero_std_groups += 1

        num_groups = len(by_task)
        zero_std_ratio = zero_std_groups / num_groups if num_groups else 0.0

        if len(group_means) > 1:
            g_mu = sum(group_means) / len(group_means)
            between_var = sum((m - g_mu) ** 2 for m in group_means) / len(group_means)
        else:
            between_var = 0.0
        mean_within_var = sum(within_vars) / len(within_vars) if within_vars else 0.0
        snr = between_var / (mean_within_var + 1e-4)

        # 2. 跨任务模板相似度（Template Collapse 代理）
        task_keys = list(think_sets_by_task.keys())[:32]
        pair_sims: list[float] = []
        for i in range(len(task_keys)):
            for j in range(i + 1, len(task_keys)):
                pair_sims.append(_jaccard(think_sets_by_task[task_keys[i]], think_sets_by_task[task_keys[j]]))
        template_sim = sum(pair_sims) / len(pair_sims) if pair_sims else 0.0

        # 3. 离散互信息代理 I(State; FirstAction)
        n_total = len(trajectories)
        mi = 0.0
        for (st, act), cnt in joint_counts.items():
            p_sa = cnt / n_total
            p_s = state_counts[st] / n_total
            p_a = action_counts[act] / n_total
            if p_sa > 0 and p_s > 0 and p_a > 0:
                mi += p_sa * math.log(p_sa / (p_s * p_a) + 1e-12)
        mi = max(0.0, mi)

        alerts: list[str] = []
        if zero_std_ratio >= self.zero_std_warn_threshold:
            alerts.append(
                f"zero_std_group_ratio={zero_std_ratio:.2%} 过高（大量全对/全错零梯度组），建议启用 DAPO Dynamic Sampling 或筛选难度题池。"
            )
        if template_sim >= self.template_sim_threshold and len(task_keys) >= 2:
            alerts.append(
                f"template_similarity={template_sim:.3f} 异常偏高，疑似触发 RAGEN-2 模板坍塌（跨任务输出高度雷同思维套话）。"
            )
        if len(state_counts) >= 2 and mi <= self.mi_low_threshold:
            alerts.append(
                f"action_state_mi_proxy={mi:.4f} 过低，模型首轮动作几乎与任务类型无关（退化为固定动作模板）。"
            )
        avg_out = sum(outcomes) / len(outcomes)
        avg_fmt = sum(formats) / len(formats)
        if avg_fmt >= 0.10 and avg_out <= 0.15:
            alerts.append(
                f"疑似 Format Reward Hacking：format_mean={avg_fmt:.3f} 较高但 outcome_mean={avg_out:.3f} 极低，请检查 format_bonus_mode 门控。"
            )

        status = "HEALTHY"
        if any("坍塌" in a or "Hacking" in a for a in alerts):
            status = "COLLAPSE_ALERT"
        elif alerts:
            status = "WARNING"

        diag = CollapseDiagnostic(
            step=step,
            num_trajectories=n_total,
            num_groups=num_groups,
            reward_mean=round(sum(rewards) / n_total, 4),
            outcome_mean=round(avg_out, 4),
            format_mean=round(avg_fmt, 4),
            zero_std_group_ratio=round(zero_std_ratio, 4),
            avg_turns=round(sum(turns_list) / n_total, 3),
            avg_assistant_chars=round(sum(chars_list) / n_total, 1),
            duplicate_call_rate=round(dup_calls / total_calls, 4) if total_calls else 0.0,
            error_recovery_rate=round(rec_turns / err_turns, 4) if err_turns else 0.0,
            snr=round(snr, 4),
            template_similarity=round(template_sim, 4),
            action_state_mi_proxy=round(mi, 4),
            status=status,
            alerts=alerts,
        )
        self.history.append(diag)
        return diag

    def to_wandb_dict(self, diag: CollapseDiagnostic) -> dict[str, Any]:
        return {
            "reward/mean": diag.reward_mean,
            "reward/outcome_mean": diag.outcome_mean,
            "reward/format_mean": diag.format_mean,
            "rl/zero_std_group_ratio": diag.zero_std_group_ratio,
            "env/avg_turns": diag.avg_turns,
            "response/assistant_chars_mean": diag.avg_assistant_chars,
            "env/duplicate_call_rate": diag.duplicate_call_rate,
            "env/error_recovery_rate": diag.error_recovery_rate,
            "ragen2/snr": diag.snr,
            "ragen2/template_similarity": diag.template_similarity,
            "ragen2/action_state_mi_proxy": diag.action_state_mi_proxy,
        }
