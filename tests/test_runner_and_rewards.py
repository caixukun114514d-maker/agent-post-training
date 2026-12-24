from __future__ import annotations

from pathlib import Path

from agent_posttrain.envs import create_env
from agent_posttrain.envs.research import get_sample_research_tasks
from agent_posttrain.envs.tool_sandbox import ToolSandboxEnv, get_sample_tool_sandbox_tasks
from agent_posttrain.harness import AgentRunner, ScriptedMockBackend
from agent_posttrain.rewards import RewardConfig, compute_trajectory_reward


def test_end_to_end_zh_research_multihop_with_calc() -> None:
    env = create_env("research")
    task = get_sample_research_tasks()[1]  # 星辰实验室 -> 林知远 -> NebulaRL 吞吐提升 150%
    mock = ScriptedMockBackend(
        [
            (
                "<think>先检索星辰实验室确定核心算法负责人和主导框架。</think>\n"
                '<tool_call>{"name": "search", "arguments": {"query": "星辰实验室 算法负责人"}}</tool_call>'
            ),
            (
                "<think>框架是 NebulaRL，检索其 2.0 与 1.0 版本的吞吐数据。</think>\n"
                '<tool_call>{"name": "search", "arguments": {"query": "NebulaRL 吞吐 2.0"}}</tool_call>'
            ),
            (
                "<think>从 1200 提升至 3000，用 python_calc 计算增长百分比。</think>\n"
                '<tool_call>{"name": "python_calc", "arguments": {"expression": "pct_change(1200, 3000)"}}</tool_call>'
            ),
            (
                "<think>结果为 150%，输出最终答案。</think>\n"
                "<answer>150%</answer>"
            ),
        ]
    )
    traj = AgentRunner(max_turns=6).run_episode(env, task, mock)
    env.close()

    assert traj.verification is not None and traj.verification.success
    assert traj.reward is not None
    assert traj.reward.outcome == 1.0
    assert traj.reward.format_score == 0.15
    assert traj.reward.efficiency_penalty == 0.0
    assert traj.reward.total == 1.15


def test_error_recovery_tracking_and_duplicate_penalty() -> None:
    env = create_env("tool_sandbox")
    task = get_sample_tool_sandbox_tasks()[2]  # ops_coupon_limit_recovery_03
    mock = ScriptedMockBackend(
        [
            # 第 0 轮：触发限额报错
            (
                "<think>直接尝试发放 80 元优惠券。</think>\n"
                '<tool_call>{"name": "issue_coupon", "arguments": {"user_id": "U1003", "amount": 80, "reason": "延误补偿"}}</tool_call>'
            ),
            # 第 1 轮：读报错后自恢复（发 50 元券 + 建工单）
            (
                "<think>收到限额报错，改发 50 元并建升级工单。</think>\n"
                '<tool_call>{"name": "issue_coupon", "arguments": {"user_id": "U1003", "amount": 50, "reason": "合规上限补偿"}}</tool_call>\n'
                '<tool_call>{"name": "create_support_ticket", "arguments": {"user_id": "U1003", "category": "refund_escalation", "summary": "剩余30元补偿差额升级审批"}}</tool_call>'
            ),
            # 第 2 轮：正常答复
            (
                "<think>操作完成。</think>\n"
                "<answer>已发 50 元券，剩余 30 元已提交工单 TKT-0001。</answer>"
            ),
        ]
    )
    traj = AgentRunner(max_turns=6).run_episode(env, task, mock)
    env.close()

    assert traj.verification is not None and traj.verification.success
    assert traj.reward is not None
    diag = traj.reward.diagnostics
    assert diag["tool_error_turns"] == 1
    assert diag["error_recovered_turns"] == 1
    assert diag["error_recovery_rate"] == 1.0
    assert diag["duplicate_call_count"] == 0


def test_format_hacking_and_duplicate_calls_are_penalized() -> None:
    env = create_env("research")
    task = get_sample_research_tasks()[0]
    # 故意重复调用完全一样的 search 直到用光 max_turns，且不给 <answer>
    repeated = (
        "<think>再搜一次同样的词。</think>\n"
        '<tool_call>{"name": "search", "arguments": {"query": "Aurora Observatory"}}</tool_call>'
    )
    mock = ScriptedMockBackend([repeated, repeated, repeated])
    traj = AgentRunner(max_turns=3).run_episode(env, task, mock)
    env.close()

    assert traj.terminated_reason == "max_turns_reached"
    assert traj.reward is not None
    assert traj.reward.outcome == 0.0
    # 防 Format Hacking：未产出 <answer> 终止，format_score 必须为 0
    assert traj.reward.format_score == 0.0
    assert traj.reward.diagnostics["duplicate_call_count"] == 2
    assert traj.reward.efficiency_penalty > 0.0
    assert traj.reward.total < 0.0


def test_reward_format_bonus_gate_blocks_blind_guess_hacking() -> None:
    env = create_env("research")
    task = get_sample_research_tasks()[0]
    # 故意不调任何工具，直接按完美格式胡乱猜一个错误答案
    blind_guess = ScriptedMockBackend(["<think>随便猜一个数字碰运气。</think>\n<answer>999999</answer>"])
    traj = AgentRunner(max_turns=3, reward_config=RewardConfig(format_bonus_mode="always")).run_episode(
        env, task, blind_guess
    )
    env.close()

    assert traj.verification is not None and traj.verification.score == 0.0
    # always 模式下白嫖到 +0.15 格式分（用于复现 Format Hacking）
    assert traj.reward is not None and traj.reward.format_score == 0.15
    assert traj.reward.diagnostics["format_bonus_gated_out"] is False

    # 门控模式下必须阻断白嫖，format_score 归零并标记被门控拦截
    gated_pos = compute_trajectory_reward(traj, RewardConfig(format_bonus_mode="require_positive_outcome"))
    assert gated_pos.format_score == 0.0
    assert gated_pos.total == 0.0
    assert gated_pos.diagnostics["format_bonus_gated_out"] is True

    gated_ok = compute_trajectory_reward(traj, RewardConfig(format_bonus_mode="require_success"))
    assert gated_ok.format_score == 0.0
    assert gated_ok.diagnostics["format_bonus_gated_out"] is True


def test_reward_config_loads_from_protocol_yaml() -> None:
    yaml_path = Path(__file__).resolve().parents[1] / "configs" / "protocol.yaml"
    cfg = RewardConfig.from_yaml(yaml_path)
    assert cfg.outcome_weight == 1.0
    assert cfg.format_bonus == 0.15
    assert cfg.format_bonus_mode == "require_positive_outcome"
    assert cfg.max_penalty_cap == 0.35


def test_transient_error_retry_is_not_penalized_as_duplicate() -> None:
    class _FlakyOnceToolEnv(ToolSandboxEnv):
        def __init__(self) -> None:
            super().__init__()
            self._failed_once = False

        def execute_tool(self, call):
            if not self._failed_once:
                self._failed_once = True
                self._transient_error_prob = 1.0
                res = super().execute_tool(call)
                self._transient_error_prob = 0.0
                return res
            return super().execute_tool(call)

    env = _FlakyOnceToolEnv()
    task = get_sample_tool_sandbox_tasks()[0]
    cancel_call = (
        "<think>取消 ORD-5001 订单。</think>\n"
        '<tool_call>{"name": "cancel_order", "arguments": {"order_id": "ORD-5001", "reason": "型号选错"}}</tool_call>'
    )
    mock = ScriptedMockBackend(
        [
            cancel_call,  # 首次触发瞬态不可用
            cancel_call,  # 合规原样重试成功
            "<think>重试成功，整理答复。</think>\n<answer>已取消 ORD-5001，退款 900 元，最新库存 12 件。</answer>",
        ]
    )
    traj = AgentRunner(max_turns=5).run_episode(env, task, mock)
    env.close()

    assert traj.verification is not None and traj.verification.success
    assert traj.reward is not None
    assert traj.reward.diagnostics["duplicate_call_count"] == 0
    assert traj.reward.diagnostics["tool_error_turns"] == 1
    assert traj.reward.diagnostics["error_recovered_turns"] == 1
    assert traj.reward.efficiency_penalty == 0.0
