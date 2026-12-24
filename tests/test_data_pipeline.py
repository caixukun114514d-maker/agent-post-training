from __future__ import annotations

from pathlib import Path

from agent_posttrain.data import (
    RejectionSamplingConfig,
    build_sft_and_dpo_exports,
    is_error_recovery_trajectory,
    load_dotenv_file,
    passes_rejection_gate,
)
from agent_posttrain.envs import create_env
from agent_posttrain.envs.tool_sandbox import get_sample_tool_sandbox_tasks
from agent_posttrain.harness import AgentRunner, ScriptedMockBackend


def test_load_dotenv_file_parses_without_overriding(tmp_path: Path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text('# comment\nFOO_TEST_KEY="bar_val"\nEMPTY_LINE_OK=123\n', encoding="utf-8")
    monkeypatch.delenv("FOO_TEST_KEY", raising=False)
    monkeypatch.setenv("EMPTY_LINE_OK", "preset")

    loaded = load_dotenv_file(env_file, override=False)
    assert "FOO_TEST_KEY" in loaded
    assert "EMPTY_LINE_OK" not in loaded


def test_rft_gate_error_recovery_and_dpo_pairing() -> None:
    tasks = get_sample_tool_sandbox_tasks()
    runner = AgentRunner(max_turns=6)

    # 1. 高质量自恢复通过轨迹（task 2: ops_coupon_limit_recovery_03）
    env = create_env("tool_sandbox")
    good_recovery = runner.run_episode(
        env,
        tasks[2],
        ScriptedMockBackend(
            [
                "<think>先试发 80 元触发会员限额核验。</think>\n"
                '<tool_call>{"name": "issue_coupon", "arguments": {"user_id": "U1003", "amount": 80, "reason": "延误"}}</tool_call>',
                "<think>收到限额报错，改发上限 50 元并建升级工单。</think>\n"
                '<tool_call>{"name": "issue_coupon", "arguments": {"user_id": "U1003", "amount": 50, "reason": "上限补偿"}}</tool_call>\n'
                '<tool_call>{"name": "create_support_ticket", "arguments": {"user_id": "U1003", "category": "refund_escalation", "summary": "剩余30元差额升级"}}</tool_call>',
                "<think>处理完成，整理答复。</think>\n<answer>已发 50 元券，剩余 30 元已建工单 TKT-0001。</answer>",
            ]
        ),
    )
    env.close()

    # 2. 同题失败轨迹（瞎答不调工具 -> 拒绝采样拦截，并可用于构造 DPO rejected）
    env = create_env("tool_sandbox")
    bad_same_task = runner.run_episode(
        env,
        tasks[2],
        ScriptedMockBackend(["<think>随便答一下。</think>\n<answer>无法发放。</answer>"]),
    )
    env.close()

    # 3. 缺 <think> 的格式瑕疵轨迹 -> 必须被 RFT 拦截
    env = create_env("tool_sandbox")
    bad_format = runner.run_episode(
        env,
        tasks[0],
        ScriptedMockBackend(
            [
                '<tool_call>{"name": "cancel_order", "arguments": {"order_id": "ORD-5001", "reason": "型号选错"}}</tool_call>',
                "<answer>已取消 ORD-5001，退款 900 元，库存 12 件。</answer>",
            ]
        ),
    )
    env.close()

    cfg = RejectionSamplingConfig()
    assert passes_rejection_gate(good_recovery, cfg) == (True, "accepted")
    assert is_error_recovery_trajectory(good_recovery) is True
    assert passes_rejection_gate(bad_same_task, cfg) == (False, "verification_failed")
    assert passes_rejection_gate(bad_format, cfg) == (False, "format_invalid")

    exports = build_sft_and_dpo_exports([good_recovery, bad_same_task, bad_format], config=cfg)
    assert exports["stats"]["sft_curated_count"] == 1
    assert exports["stats"]["error_recovery_count"] == 1
    assert exports["stats"]["error_recovery_ratio"] == 1.0
    assert exports["stats"]["sft_unfiltered_count"] == 3
    assert exports["stats"]["dpo_pairs_count"] == 1
    assert exports["dpo_pairs"][0]["task_id"] == tasks[2].task_id
