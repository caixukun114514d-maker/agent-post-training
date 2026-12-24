"""
Phase 0 端到端冒烟演示脚本（零 GPU / 零 API 费用）：
1. 环境 A（Deep Research）：3-hop 检索 + read_passage + python_calc + EM 判分
2. 环境 B（SQLite 业务沙箱）：模拟权限超限报错 -> 读报错自恢复 -> DB 终态与零副作用校验
3. SFT 数据导出与 Qwen2.5 Token 级 Observation Loss Masking 验证
"""

from __future__ import annotations

import json
import sys

from agent_posttrain.envs import create_env
from agent_posttrain.envs.research import get_sample_research_tasks
from agent_posttrain.envs.tool_sandbox import get_sample_tool_sandbox_tasks
from agent_posttrain.harness import (
    AgentRunner,
    ScriptedMockBackend,
    build_qwen_token_loss_mask,
    trajectory_to_sft_record,
)


def _char_tokenize(text: str) -> list[int]:
    """轻量字符级分词器，仅用于演示 Token 级 Observation Loss Masking 比例。"""
    return [ord(ch) for ch in text]


def demo_research_env(runner: AgentRunner) -> None:
    env = create_env("research")
    task = get_sample_research_tasks()[0]  # 3-hop + python_calc
    mock_model = ScriptedMockBackend(
        [
            (
                "<think>先检索 Aurora Observatory 确认其所在城市和首席光学架构师。</think>\n"
                '<tool_call>\n{"name": "search", "arguments": {"query": "Aurora Observatory", "top_k": 3}}\n</tool_call>'
            ),
            (
                "<think>已知 Aurora Observatory 位于 Valenport，首席架构师是 Dr. Elena Vance。并行检索两者的详细信息。</think>\n"
                '<tool_call>\n{"name": "search", "arguments": {"query": "Dr. Elena Vance", "top_k": 2}}\n</tool_call>\n'
                '<tool_call>\n{"name": "search", "arguments": {"query": "Valenport population", "top_k": 2}}\n</tool_call>'
            ),
            (
                "<think>Dr. Elena Vance 后来成为 Solaris Mirror Lab 主任，Valenport 人口 420000。再查 Solaris Mirror Lab 所在城市与人口。</think>\n"
                '<tool_call>\n{"name": "search", "arguments": {"query": "Solaris Mirror Lab Crestfall", "top_k": 2}}\n</tool_call>'
            ),
            (
                "<think>Crestfall 人口 168000，用 python_calc 精确计算人口差值。</think>\n"
                '<tool_call>\n{"name": "python_calc", "arguments": {"expression": "420000 - 168000"}}\n</tool_call>'
            ),
            (
                "<think>计算器确认结果为 252000，现在输出最终答案。</think>\n"
                "<answer>252000</answer>"
            ),
        ]
    )
    traj = runner.run_episode(env, task, mock_model)
    env.close()

    print("=== [Demo 1] 环境 A：Deep Research 多跳检索 + 安全计算 ===")
    print(f"任务 ID: {traj.task_id} | 成功: {traj.verification.success} | 得分: {traj.verification.score}")
    print(f"最终答案: {traj.final_answer}")
    print(f"Reward 拆解: {json.dumps(traj.reward.model_dump(), ensure_ascii=False)}")


def demo_tool_sandbox_env(runner: AgentRunner) -> None:
    env = create_env("tool_sandbox")
    task = get_sample_tool_sandbox_tasks()[2]  # ops_coupon_limit_recovery_03（报错自恢复）
    mock_model = ScriptedMockBackend(
        [
            (
                "<think>先尝试为 U1003 发放 80 元补偿优惠券，看看是否符合额度政策。</think>\n"
                '<tool_call>\n{"name": "issue_coupon", "arguments": {"user_id": "U1003", "amount": 80, "reason": "配送延误补偿"}}\n</tool_call>'
            ),
            (
                "<think>工具返回 POLICY_LIMIT_EXCEEDED：standard 会员单张上限 50 元。我应先发 50 元券，再为剩余 30 元建 refund_escalation 工单。</think>\n"
                '<tool_call>\n{"name": "issue_coupon", "arguments": {"user_id": "U1003", "amount": 50, "reason": "配送延误合规上限补偿"}}\n</tool_call>\n'
                '<tool_call>\n{"name": "create_support_ticket", "arguments": {"user_id": "U1003", "category": "refund_escalation", "summary": "用户申请80元延误补偿，已发50元上限券，申请升级审批剩余30元差额"}}\n</tool_call>'
            ),
            (
                "<think>50 元券已成功发放，工单 TKT-0001 已创建，向用户清晰说明结果。</think>\n"
                "<answer>已为您发放 50 元补偿优惠券（标准会员单次上限），剩余 30 元差额已创建升级工单 TKT-0001 跟进处理。</answer>"
            ),
        ]
    )
    traj = runner.run_episode(env, task, mock_model)
    env.close()

    input_ids, loss_mask = build_qwen_token_loss_mask(traj, _char_tokenize)
    sft_rec = trajectory_to_sft_record(traj)
    supervised_ratio = sum(loss_mask) / len(loss_mask)

    print("\n=== [Demo 2] 环境 B：SQLite 业务沙箱（触发限额报错 -> 自修正 -> 终态验证） ===")
    print(f"任务 ID: {traj.task_id} | 成功: {traj.verification.success} | 得分: {traj.verification.score}")
    print(f"Reward 拆解: {json.dumps(traj.reward.model_dump(), ensure_ascii=False)}")
    print(
        f"SFT 导出消息数: {len(sft_rec['messages'])} | "
        f"总 Token 数(char级): {len(input_ids)} | "
        f"监督 Token(loss_mask=1)占比: {supervised_ratio:.1%}（Observation 已严格屏蔽为 0）"
    )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    runner = AgentRunner(max_turns=8)
    demo_research_env(runner)
    demo_tool_sandbox_env(runner)


if __name__ == "__main__":
    main()
