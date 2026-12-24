from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import torch

from agent_posttrain.envs.tool_sandbox import get_sample_tool_sandbox_tasks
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


def test_grpo_vs_dr_grpo_and_dapo_dynamic_sampling() -> None:
    # 两组：g1 有方差（有效组），g2 全为 1.0（零方差无效组）
    rewards = torch.tensor([0.0, 1.0, 0.0, 1.0, 1.0, 1.0], dtype=torch.float32)
    groups = ["g1", "g1", "g1", "g1", "g2", "g2"]

    adv_grpo = compute_vanilla_grpo_advantages(rewards, groups)
    adv_dr = compute_dr_grpo_advantages(rewards, groups)

    # 零方差组 g2 在两者中优势均必须为 0
    assert torch.allclose(adv_grpo[4:], torch.zeros(2))
    assert torch.allclose(adv_dr[4:], torch.zeros(2))
    # Dr.GRPO 不除以 std(0.5)，因此绝对值应是 GRPO 的一半（0.5 vs 1.0）
    assert abs(float(adv_grpo[1].item()) - 1.0) < 1e-4
    assert abs(float(adv_dr[1].item()) - 0.5) < 1e-4

    # DAPO Dynamic Sampling 精确剔除 g2
    kept, stats = filter_dynamic_sampling_groups(rewards, groups)
    assert kept == [0, 1, 2, 3]
    assert stats["zero_std_group_ratio"] == 0.5
    assert stats["kept_sample_ratio"] == round(4 / 6, 4)

    # DAPO Overlong Reward Shaping
    shaped = compute_overlong_reward_shaping(
        torch.tensor([1.0, 1.0, 1.0]),
        torch.tensor([1000, 1792, 2400]),
        max_length=2048,
        cache_len=512,
        penalty=0.2,
    )
    assert abs(float(shaped[0].item()) - 1.0) < 1e-5
    assert 0.89 < float(shaped[1].item()) < 0.91
    assert abs(float(shaped[2].item()) - 0.8) < 1e-5


def test_observation_mask_guarantees_zero_gradient_in_token_and_gspo_losses() -> None:
    torch.manual_seed(42)
    old_lp = torch.tensor([[-1.2, -0.8, -1.5, -0.5, -0.9], [-1.0, -1.1, -0.7, -0.6, -1.3]])
    # 位置 1, 2 为 <tool_response> 观测 token (mask=0)，严禁产生任何梯度
    mask = torch.tensor([[1.0, 0.0, 0.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0, 1.0]])
    adv = torch.tensor([1.0, -1.0])

    # 1. Token 级（DAPO / GRPO / Dr.GRPO）
    for agg in ("token_mean", "seq_mean", "dr_grpo_const"):
        new_lp = (old_lp + 0.05).clone().detach().requires_grad_(True)
        loss, metrics = compute_token_policy_loss(
            new_lp, old_lp, adv, mask, clip_low=0.2, clip_high=0.28, loss_agg=agg
        )
        loss.backward()
        assert new_lp.grad is not None
        # 被 mask 的观测 token 梯度必须严格为 0
        assert torch.all(new_lp.grad[:, 1:3] == 0.0)
        assert torch.any(new_lp.grad[:, 0] != 0.0)
        assert metrics["active_tokens"] == 6.0

    # 2. Sequence 级（GSPO）
    new_lp_gspo = (old_lp + 0.0001).clone().detach().requires_grad_(True)
    loss_gspo, metrics_gspo = compute_gspo_policy_loss(
        new_lp_gspo, old_lp, adv, mask, clip_low=3e-4, clip_high=4e-4
    )
    loss_gspo.backward()
    assert new_lp_gspo.grad is not None
    assert torch.all(new_lp_gspo.grad[:, 1:3] == 0.0)
    assert torch.any(new_lp_gspo.grad[:, 0] != 0.0)
    assert metrics_gspo["active_tokens"] == 6.0


def test_gigpo_anchor_step_advantages() -> None:
    # 3 条同任务轨迹在 step 0 共享相同锚点 "a0"，但在 step 1 分叉；轨迹 0 成功、轨迹 1/2 失败
    ep_rewards = torch.tensor([1.0, 0.0, 0.0])
    groups = ["task_1", "task_1", "task_1"]
    anchors = [
        ["a0", "a1_good"],
        ["a0", "a1_bad"],
        ["a0", "a1_bad"],
    ]
    step_rewards = [
        [0.8, 1.0],
        [0.1, 0.0],
        [0.1, 0.0],
    ]
    ep_adv, step_adv = compute_gigpo_advantages(
        ep_rewards, groups, anchors, step_rewards=step_rewards, episode_weight=1.0, step_weight=0.5
    )
    assert float(ep_adv[0].item()) > 0
    # 轨迹 0 在共享锚点 a0 上的步级合成优势应显著高于轨迹 1/2，且高于自身纯 episode 优势
    assert step_adv[0][0] > float(ep_adv[0].item())
    assert step_adv[0][0] > step_adv[1][0]


def test_verl_adapter_64_concurrent_isolation_and_ragen2_collapse_monitor() -> None:
    adapter = MultiTurnRolloutAdapter(max_turns=6)
    task = get_sample_tool_sandbox_tasks()[2]  # 限额报错自恢复任务

    def _run_worker(worker_i: int):
        sess = adapter.start_session(task)
        if worker_i % 2 == 0:
            # 偶数 worker 走完整报错自恢复通关路径
            r1 = sess.step(
                "<think>先试发 80 元核验额度。</think>\n"
                '<tool_call>{"name": "issue_coupon", "arguments": {"user_id": "U1003", "amount": 80, "reason": "延误"}}</tool_call>'
            )
            assert not r1["done"] and r1["observation_loss_mask"] == 0
            r2 = sess.step(
                "<think>超限，拆发 50 元券并建升级工单。</think>\n"
                '<tool_call>{"name": "issue_coupon", "arguments": {"user_id": "U1003", "amount": 50, "reason": "上限补偿"}}</tool_call>\n'
                '<tool_call>{"name": "create_support_ticket", "arguments": {"user_id": "U1003", "category": "refund_escalation", "summary": "剩余30元升级"}}</tool_call>'
            )
            assert not r2["done"]
            r3 = sess.step("<think>完成回复。</think>\n<answer>已发 50 元券，剩余 30 元建工单 TKT-0001。</answer>")
            assert r3["done"]
        else:
            # 奇数 worker 故意走一轮直接瞎答失败路径
            r1 = sess.step("<think>套话思考模版不变。</think>\n<answer>无法处理。</answer>")
            assert r1["done"]
        traj = sess.finalize()
        assert sess.closed is True
        return traj

    with ThreadPoolExecutor(max_workers=16) as pool:
        trajs = list(pool.map(_run_worker, range(64)))

    assert len(trajs) == 64
    assert sum(1 for t in trajs if t.verification and t.verification.success) == 32

    monitor = MultiTurnCollapseMonitor()
    diag = monitor.evaluate_step(step=1, trajectories=trajs)
    assert diag.num_trajectories == 64
    assert diag.zero_std_group_ratio == 0.0
    assert diag.error_recovery_rate == 1.0

    # 模拟 RAGEN-2 模板坍塌：两个不同任务输出完全相同的套话思考与固定动作
    t0 = get_sample_tool_sandbox_tasks()[0]
    t1 = get_sample_tool_sandbox_tasks()[1]
    collapsed_trajs = []
    for tk in (t0, t1):
        s = adapter.start_session(tk)
        s.step("<think>这是一个完全固定的跨任务雷同思考模板没有任何变化。</think>\n<answer>固定回答</answer>")
        collapsed_trajs.append(s.finalize())
    diag_col = monitor.evaluate_step(step=2, trajectories=collapsed_trajs)
    assert diag_col.template_similarity >= 0.99
    assert diag_col.status == "COLLAPSE_ALERT"
