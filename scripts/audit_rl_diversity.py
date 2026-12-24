"""
Phase 2 闸门 3 体检脚本（T=1.0, G=8 混合组多样性体检 + RL 黄金题池自动筛查）：
- 检测 SFT 冷启动权重是否因过拟合出现熵坍塌（8 条采样完全雷同）
- 统计全对组 (G/G)、全错组 (0/G)、黄金混合组 (0 < k < G) 占比以及 Pass@1 vs Pass@G 跃升空间
- 自动将“非全对、具备有效梯度潜力的题目”导出为 `rl_golden_pool.jsonl`，直供 Phase 3 Multi-Turn RL
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from agent_posttrain.backends import LocalTransformersBackend, LocalTransformersConfig
from agent_posttrain.envs import create_env
from agent_posttrain.eval import load_tasks_from_jsonl, save_tasks_to_jsonl
from agent_posttrain.harness import AgentRunner
from agent_posttrain.rewards import RewardConfig


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="SFT 冷启动 T=1.0 G=8 多样性体检与 RL 黄金题池筛查")
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--env", choices=["tool_sandbox", "research"], default="tool_sandbox")
    parser.add_argument("--tasks", required=True, help="候选 ID 训练集 JSONL")
    parser.add_argument("--limit", type=int, default=24, help="体检抽样题数")
    parser.add_argument("--group-size", type=int, default=8, help="每题采样轨迹数 G")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=640)
    parser.add_argument("--max-turns", type=int, default=8)
    parser.add_argument("--output-dir", default=str(root / "outputs" / "eval" / "rl_diversity_audit"))
    parser.add_argument("--golden-pool-out", default=str(root / "data" / "processed" / "rl_golden_pool.jsonl"))
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks_from_jsonl(args.tasks)[: args.limit]
    reward_cfg = RewardConfig.from_yaml(root / "configs" / "protocol.yaml")

    backend = LocalTransformersBackend(
        LocalTransformersConfig(
            model=args.model,
            adapter_path=args.adapter_path,
            load_in_4bit=args.load_in_4bit,
            temperature=args.temperature,
            top_p=0.95,
            max_tokens=args.max_tokens,
            stop=["<tool_response>"],
        )
    )
    runner = AgentRunner(max_turns=args.max_turns, reward_config=reward_cfg)

    all_pass = 0
    all_fail = 0
    mixed = 0
    pass_at_1_hits = 0
    pass_at_g_hits = 0
    unique_ratios: list[float] = []
    golden_tasks = []
    per_task_rows: list[dict[str, Any]] = []

    try:
        for idx, task in enumerate(tasks, start=1):
            successes = 0
            rewards = []
            hashes = set()
            for g in range(args.group_size):
                env = create_env(args.env)
                try:
                    traj = runner.run_episode(env, task, backend)
                finally:
                    env.close()
                ok = bool(traj.verification and traj.verification.success)
                if ok:
                    successes += 1
                if g == 0 and ok:
                    pass_at_1_hits += 1
                rewards.append(traj.reward.total if traj.reward else 0.0)
                blob = "||".join(s.assistant_raw.strip() for s in traj.steps)
                hashes.add(hashlib.sha1(blob.encode("utf-8")).hexdigest()[:12])

            if successes > 0:
                pass_at_g_hits += 1
            if successes == args.group_size:
                bucket = "all_pass"
                all_pass += 1
            elif successes == 0:
                bucket = "all_fail"
                all_fail += 1
            else:
                bucket = "mixed_golden"
                mixed += 1
                golden_tasks.append(task)

            uniq_ratio = len(hashes) / args.group_size
            unique_ratios.append(uniq_ratio)
            r_mean = sum(rewards) / len(rewards)
            r_std = (sum((x - r_mean) ** 2 for x in rewards) / len(rewards)) ** 0.5

            row = {
                "task_id": task.task_id,
                "template": task.metadata.get("template", "unknown"),
                "successes": successes,
                "group_size": args.group_size,
                "bucket": bucket,
                "unique_traj_ratio": round(uniq_ratio, 4),
                "reward_mean": round(r_mean, 4),
                "reward_std": round(r_std, 4),
            }
            per_task_rows.append(row)
            print(
                f"[Audit {idx}/{len(tasks)}] {task.task_id} ({row['template']}) -> "
                f"{successes}/{args.group_size} [{bucket}] | uniq={uniq_ratio:.2f} | r_std={r_std:.3f}",
                flush=True,
            )
    finally:
        backend.close()

    # 若混合组偏少，同时把有部分得分方差的非全对题也纳入 RL 题池
    if len(golden_tasks) < max(4, len(tasks) // 4):
        existing_ids = {t.task_id for t in golden_tasks}
        for row, task in zip(per_task_rows, tasks):
            if task.task_id not in existing_ids and row["bucket"] != "all_pass" and row["reward_std"] > 1e-4:
                golden_tasks.append(task)

    save_tasks_to_jsonl(golden_tasks, args.golden_pool_out)

    n = len(tasks)
    summary = {
        "model": args.model,
        "adapter_path": args.adapter_path,
        "temperature": args.temperature,
        "group_size": args.group_size,
        "total_tasks": n,
        "pass_at_1": round(pass_at_1_hits / n, 4) if n else 0.0,
        f"pass_at_{args.group_size}": round(pass_at_g_hits / n, 4) if n else 0.0,
        "all_pass_ratio": round(all_pass / n, 4) if n else 0.0,
        "all_fail_ratio": round(all_fail / n, 4) if n else 0.0,
        "mixed_golden_ratio": round(mixed / n, 4) if n else 0.0,
        "avg_unique_traj_ratio": round(sum(unique_ratios) / n, 4) if n else 0.0,
        "golden_pool_saved": len(golden_tasks),
        "per_task": per_task_rows,
    }
    (out_dir / "diversity_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md = [
        f"# 闸门 3：SFT 冷启动高温采样多样性体检报告（`T={args.temperature}, G={args.group_size}`）",
        "",
        f"- **模型**：`{args.model}`｜Adapter：`{args.adapter_path}`",
        f"- **体检题数**：`{n}` 题（每题采样 `{args.group_size}` 条轨迹）",
        f"- **Pass@1 → Pass@{args.group_size}**：`{summary['pass_at_1']*100:.2f}%` → **`{summary[f'pass_at_{args.group_size}']*100:.2f}%`**",
        f"- **黄金混合组占比（0 < k < {args.group_size}）**：**`{summary['mixed_golden_ratio']*100:.2f}%`**（{mixed}/{n}）",
        f"- **全对组（零梯度送分题）**：`{summary['all_pass_ratio']*100:.2f}%`（{all_pass}/{n}）",
        f"- **全错组（过难题）**：`{summary['all_fail_ratio']*100:.2f}%`（{all_fail}/{n}）",
        f"- **组内轨迹唯一率（防熵坍塌）**：`{summary['avg_unique_traj_ratio']*100:.2f}%`",
        f"- **已导出 RL 黄金题池**：`{args.golden_pool_out}`（`{len(golden_tasks)}` 题）",
        "",
        "| task_id | 模板 | 通过数 | 分桶 | 唯一率 | Reward Mean | Reward Std |",
        "| :--- | :--- | :---: | :--- | :---: | :---: | :---: |",
    ]
    for r in per_task_rows:
        md.append(
            f"| `{r['task_id']}` | `{r['template']}` | {r['successes']}/{r['group_size']} | "
            f"`{r['bucket']}` | `{r['unique_traj_ratio']:.2f}` | `{r['reward_mean']:.3f}` | `{r['reward_std']:.3f}` |"
        )
    (out_dir / "rl_diversity_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[Audit] 体检完成 -> {out_dir / 'rl_diversity_report.md'}", flush=True)


if __name__ == "__main__":
    main()
