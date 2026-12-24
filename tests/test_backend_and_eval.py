from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from agent_posttrain.backends import OpenAICompatibleBackend, OpenAICompatibleConfig
from agent_posttrain.envs.tool_sandbox import get_sample_tool_sandbox_tasks
from agent_posttrain.eval import (
    load_tasks_from_jsonl,
    render_eval_markdown,
    run_evaluation,
    save_tasks_to_jsonl,
    summarize_trajectories,
)
from agent_posttrain.rewards import RewardConfig


def test_openai_compatible_backend_success_and_stats() -> None:
    captured_headers: dict[str, str] = {}
    captured_payload: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.update(dict(request.headers))
        captured_payload.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "<think>测试思考</think>\n<answer>42</answer>",
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 30,
                    "total_tokens": 150,
                },
            },
        )

    cfg = OpenAICompatibleConfig(
        model="Qwen/Qwen2.5-3B-Instruct",
        base_url="https://mock.local/v1",
        api_key="test-token-only",
        temperature=0.0,
        max_tokens=256,
        stop=["</tool_call>"],
    )
    with OpenAICompatibleBackend(cfg, transport=httpx.MockTransport(handler)) as backend:
        out = backend.generate([{"role": "user", "content": "hi"}])
        stats = backend.snapshot_stats()

    assert "<answer>42</answer>" in out
    assert captured_headers.get("authorization") == "Bearer test-token-only"
    assert captured_payload["model"] == "Qwen/Qwen2.5-3B-Instruct"
    assert captured_payload["stop"] == ["</tool_call>"]
    assert stats.num_calls == 1
    assert stats.prompt_tokens == 120
    assert stats.completion_tokens == 30
    assert stats.total_tokens == 150
    assert stats.num_retries == 0
    assert stats.num_errors == 0


def test_openai_compatible_backend_retries_on_429_and_502() -> None:
    attempts = {"count": 0}
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(429, text="rate limited")
        if attempts["count"] == 2:
            return httpx.Response(502, text="bad gateway")
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "<think>ok</think>\n<answer>done</answer>"}}]},
        )

    cfg = OpenAICompatibleConfig(
        model="demo",
        base_url="https://mock.local/v1",
        max_retries=3,
        retry_base_delay_sec=0.5,
    )
    with OpenAICompatibleBackend(
        cfg,
        transport=httpx.MockTransport(handler),
        sleep_fn=sleeps.append,
    ) as backend:
        out = backend.generate([{"role": "user", "content": "ping"}])
        stats = backend.snapshot_stats()

    assert "done" in out
    assert attempts["count"] == 3
    assert sleeps == [0.5, 1.0]
    assert stats.num_retries == 2
    assert stats.num_calls == 1


def test_openai_compatible_backend_does_not_retry_on_401() -> None:
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        return httpx.Response(401, text="unauthorized")

    cfg = OpenAICompatibleConfig(model="demo", base_url="https://mock.local/v1", max_retries=3)
    with OpenAICompatibleBackend(
        cfg,
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda _: None,
    ) as backend:
        with pytest.raises(RuntimeError, match="HTTP 401"):
            backend.generate([{"role": "user", "content": "ping"}])
        stats = backend.snapshot_stats()

    assert attempts["count"] == 1
    assert stats.num_retries == 0
    assert stats.num_errors == 1


def test_tasks_jsonl_roundtrip(tmp_path: Path) -> None:
    tasks = get_sample_tool_sandbox_tasks()
    out_file = tmp_path / "tasks.jsonl"
    save_tasks_to_jsonl(tasks, out_file)
    reloaded = load_tasks_from_jsonl(out_file)
    assert len(reloaded) == len(tasks)
    assert [t.task_id for t in reloaded] == [t.task_id for t in tasks]
    assert reloaded[0].ground_truth == tasks[0].ground_truth


def test_run_evaluation_resume_and_5dim_metrics(tmp_path: Path) -> None:
    tasks = get_sample_tool_sandbox_tasks()
    call_counter = {"calls": 0}

    class _TaskAwareMock:
        """按题目表现不同行为：验证成功、报错自恢复、副作用违规与格式白嫖拦截。"""

        def generate(self, messages: list[dict[str, str]]) -> str:
            call_counter["calls"] += 1
            user_prompt = messages[1]["content"]
            turn = sum(1 for m in messages if m["role"] == "assistant")

            # 第 1 题：直接取消并回答成功
            if "张敏" in user_prompt:
                if turn == 0:
                    return (
                        "<think>取消已支付订单 ORD-5001。</think>\n"
                        '<tool_call>{"name": "cancel_order", "arguments": {"order_id": "ORD-5001", "reason": "型号选错"}}</tool_call>'
                    )
                return "<think>完成。</think>\n<answer>已取消 ORD-5001，退款 900 元，最新库存 12 件。</answer>"

            # 第 3 题：故意触发限额报错后自恢复
            if "80 元补偿优惠券" in user_prompt:
                if turn == 0:
                    return (
                        "<think>先试发 80 元。</think>\n"
                        '<tool_call>{"name": "issue_coupon", "arguments": {"user_id": "U1003", "amount": 80, "reason": "延误"}}</tool_call>'
                    )
                if turn == 1:
                    return (
                        "<think>改发 50 元并建升级工单。</think>\n"
                        '<tool_call>{"name": "issue_coupon", "arguments": {"user_id": "U1003", "amount": 50, "reason": "上限补偿"}}</tool_call>\n'
                        '<tool_call>{"name": "create_support_ticket", "arguments": {"user_id": "U1003", "category": "refund_escalation", "summary": "差额30元"}}</tool_call>'
                    )
                return "<think>完毕。</think>\n<answer>已发 50 元券，剩余 30 元建工单 TKT-0001。</answer>"

            # 第 5 题（只读审计）：故意误发券造成副作用违规
            if "运营巡检" in user_prompt:
                if turn == 0:
                    return (
                        "<think>误操作发券。</think>\n"
                        '<tool_call>{"name": "issue_coupon", "arguments": {"user_id": "U1001", "amount": 10, "reason": "误操作"}}</tool_call>'
                    )
                return "<think>输出统计。</think>\n<answer>总金额 1440，低库存 P2002 和 P2003。</answer>"

            # 其余题目：不调工具瞎答（在 require_success 门控下会触发 format_bonus_gated_out）
            return "<think>不查直接胡乱回答。</think>\n<answer>无法处理</answer>"

    out_dir = tmp_path / "eval_run"
    reward_cfg = RewardConfig(format_bonus_mode="require_success")

    # 第一轮：只跑前 2 题落盘
    summary_part, trajs_part = run_evaluation(
        env_name="tool_sandbox",
        tasks=tasks[:2],
        model=_TaskAwareMock(),
        output_dir=out_dir,
        reward_config=reward_cfg,
        concurrency=1,
        resume=False,
        model_name="mock-3b",
        split="dev",
    )
    assert len(trajs_part) == 2
    assert summary_part.total_tasks == 2
    calls_after_part1 = call_counter["calls"]

    # 第二轮：resume=True 跑全量 5 题 -> 必须跳过前 2 题，只新执行后 3 题
    summary_full, trajs_full = run_evaluation(
        env_name="tool_sandbox",
        tasks=tasks,
        model=_TaskAwareMock(),
        output_dir=out_dir,
        reward_config=reward_cfg,
        concurrency=2,
        resume=True,
        model_name="mock-3b",
        split="dev",
        backend_stats_fn=lambda: {"num_calls": call_counter["calls"]},
    )
    # 后 3 题调用轮数：第3题3轮 + 第4题1轮 + 第5题2轮 = 6 次，绝不能重跑前2题
    assert call_counter["calls"] - calls_after_part1 == 6
    assert len(trajs_full) == 5
    assert [t.task_id for t in trajs_full] == [t.task_id for t in tasks]

    # trajectories.jsonl 必须恰好 5 行且无重复
    lines = (out_dir / "trajectories.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 5

    # 验证 5+1 维核心指标
    assert summary_full.total_tasks == 5
    assert summary_full.pass_at_1 == 0.4  # 第 1、3 题通关（2/5）
    assert summary_full.error_recovery_rate == 1.0  # 第 3 题报错后成功自恢复
    assert summary_full.side_effect_violation_rate == 0.2  # 5 题中第 5 题副作用违规（1/5）
    assert summary_full.format_hacking_gated_rate == 0.6  # 第 2、4、5 题未通关但正常收尾，格式分被门控拦截（3/5）
    assert "medium" in summary_full.by_difficulty

    # 校验 report.md 与 summary.json 落盘可读
    report_text = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "评测诊断报告：mock-3b" in report_text
    assert "终态通过率（Pass@1）" in report_text
    assert "副作用违规率" in report_text
    summary_json = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary_json["pass_at_1"] == 0.4

    # 独立验证 summarize_trajectories 与 render_eval_markdown
    resumm = summarize_trajectories(trajs_full, model_name="mock-3b", env_name="tool_sandbox")
    assert resumm.pass_at_1 == summary_full.pass_at_1
    assert "40.00%" in render_eval_markdown(resumm)
