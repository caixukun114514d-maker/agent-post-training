"""
自动汇总所有真实跑出的统一评测套件成绩单、SFT/SimPO/RL 训练日志与高反差轨迹 Case Study，
使用 matplotlib 生成 300dpi 科研级实验图表并落盘综合实验总报告。
严禁编造任何未实测数据：仅读取实际存在的 JSON / JSONL 实测文件。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                out.append(json.loads(s))
    return out


def _plot_benchmark_comparison(suites: list[dict[str, Any]], out_png: Path) -> None:
    if not suites:
        return
    labels = [s["tag"] for s in suites]
    metrics_spec = [
        ("tool_sandbox_id", "pass_at_1", "ToolSandbox ID Pass@1"),
        ("tool_sandbox_ood", "pass_at_1", "ToolSandbox OOD Pass@1"),
        ("tool_sandbox_id", "format_valid_ratio", "ID Format Valid"),
        ("tool_sandbox_id", "error_recovery_rate", "ID Error Recovery"),
    ]

    fig, axes = plt.subplots(1, len(metrics_spec), figsize=(15, 4.2), dpi=300)
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B3", "#CCB974", "#64B5CD"]

    for ax, (bkey, mkey, title) in zip(axes, metrics_spec):
        vals = []
        for s in suites:
            b = s.get("benchmarks", {}).get(bkey) or {}
            v = b.get(mkey)
            vals.append(float(v) * 100.0 if v is not None else 0.0)
        x = range(len(labels))
        bars = ax.bar(x, vals, color=[colors[i % len(colors)] for i in range(len(labels))], width=0.58)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylim(0, 108)
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
        ax.set_ylabel("%", fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2.0, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def _plot_sft_curves(ckpt_root: Path, out_png: Path) -> bool:
    runs = []
    for sub in sorted(ckpt_root.glob("*sft*")):
        hist = _load_jsonl(sub / "train_history.jsonl")
        if hist:
            runs.append((sub.name, hist))
    if not runs:
        return False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=300)
    for name, hist in runs:
        steps = [r["step"] for r in hist]
        losses = [r["loss"] for r in hist]
        gnorms = [r["grad_norm"] for r in hist]
        ax1.plot(steps, losses, marker="o", markersize=3, linewidth=1.8, label=name)
        ax2.plot(steps, gnorms, marker="s", markersize=2.5, linewidth=1.4, label=name)

    ax1.set_title("SFT Training Loss (Observation Masking Ablation)", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Optimization Step")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8)

    ax2.set_title("Gradient Norm Stability", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Optimization Step")
    ax2.set_ylabel("Grad Norm")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return True


def _plot_rl_curves(ckpt_root: Path, out_png: Path) -> bool:
    runs = []
    for sub in sorted(ckpt_root.glob("*rl*")):
        hist = _load_jsonl(sub / "rl_history.jsonl")
        if hist:
            runs.append((sub.name, hist))
    if not runs:
        return False

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.0), dpi=300)
    for name, hist in runs:
        steps = [r["step"] for r in hist]
        outcomes = [r["diag"]["outcome_mean"] for r in hist]
        zero_stds = [r["diag"]["zero_std_group_ratio"] * 100.0 for r in hist]
        tmpl_sims = [r["diag"]["template_similarity"] for r in hist]
        axes[0].plot(steps, outcomes, marker="o", markersize=3, label=name)
        axes[1].plot(steps, zero_stds, marker="s", markersize=3, label=name)
        axes[2].plot(steps, tmpl_sims, marker="^", markersize=3, label=name)

    axes[0].set_title("Multi-Turn RL Outcome Score", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("RL Step")
    axes[0].set_ylabel("Outcome Score")
    axes[1].set_title("Zero-Std Group Ratio (%)", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("RL Step")
    axes[1].set_ylabel("%")
    axes[2].set_title("RAGEN-2 Template Similarity (Collapse Monitor)", fontsize=10, fontweight="bold")
    axes[2].set_xlabel("RL Step")
    axes[2].set_ylabel("Jaccard Sim")

    for ax in axes:
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return True


def _extract_case_studies(eval_root: Path, base_tag: str, best_tag: str, max_cases: int = 3) -> list[dict[str, Any]]:
    base_p = eval_root / base_tag / "tool_sandbox_id" / "trajectories.jsonl"
    best_p = eval_root / best_tag / "tool_sandbox_id" / "trajectories.jsonl"
    if not base_p.exists() or not best_p.exists():
        return []
    base_map = {r["task_id"]: r for r in _load_jsonl(base_p)}
    best_map = {r["task_id"]: r for r in _load_jsonl(best_p)}
    cases = []
    for tid, b_rec in base_map.items():
        if tid not in best_map:
            continue
        m_rec = best_map[tid]
        b_ok = bool((b_rec.get("verification") or {}).get("success"))
        m_ok = bool((m_rec.get("verification") or {}).get("success"))
        if (not b_ok) and m_ok:
            cases.append(
                {
                    "task_id": tid,
                    "template": (b_rec.get("metadata") or {}).get("template", "unknown"),
                    "prompt": b_rec.get("user_prompt", ""),
                    "base_turns": len(b_rec.get("steps") or []),
                    "base_reason": b_rec.get("terminated_reason"),
                    "base_score": (b_rec.get("verification") or {}).get("score"),
                    "best_turns": len(m_rec.get("steps") or []),
                    "best_reason": m_rec.get("terminated_reason"),
                    "best_score": (m_rec.get("verification") or {}).get("score"),
                    "base_first_turn": ((b_rec.get("steps") or [{}])[0]).get("assistant_raw", "")[:320],
                    "best_final_answer": (m_rec.get("final_answer") or "")[:320],
                }
            )
            if len(cases) >= max_cases:
                break
    return cases


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="汇总全部真实实验结果并绘制 300dpi 实验图表")
    parser.add_argument("--eval-root", default=str(root / "outputs" / "eval"))
    parser.add_argument("--ckpt-root", default=str(root / "outputs" / "checkpoints"))
    parser.add_argument("--figures-dir", default=str(root / "docs" / "figures"))
    parser.add_argument("--report-out", default=str(root / "outputs" / "eval" / "EXPERIMENT_MASTER_REPORT.md"))
    parser.add_argument("--tags", nargs="*", default=None, help="指定汇总的模型 tag 顺序")
    args = parser.parse_args()

    eval_root = Path(args.eval_root)
    ckpt_root = Path(args.ckpt_root)
    fig_dir = Path(args.figures_dir)

    suites: list[dict[str, Any]] = []
    if args.tags:
        candidates = [eval_root / t / "suite_summary.json" for t in args.tags]
    else:
        candidates = sorted(eval_root.glob("*/suite_summary.json"))

    for p in candidates:
        if p.exists():
            suites.append(json.loads(p.read_text(encoding="utf-8")))

    _plot_benchmark_comparison(suites, fig_dir / "qwen3_4b_benchmark_comparison.png")
    has_sft_fig = _plot_sft_curves(ckpt_root, fig_dir / "qwen3_4b_sft_curves.png")
    has_rl_fig = _plot_rl_curves(ckpt_root, fig_dir / "qwen3_4b_rl_curves.png")

    lines = [
        "# Qwen3-4B-Instruct-2507 多轮 Agent 后训练本机实测总报告",
        "",
        "> 本报告全部数字均自动抽取自本地真实评测产物 `outputs/eval/*/suite_summary.json` 与真实训练日志，零手工杜撰。",
        "",
        "## 一、统一尺子全版本主实验对比表（Greedy `T=0.0`）",
        "",
        "| 模型版本 | ToolSandbox ID<br>(Pass@1 / Score) | ToolSandbox OOD<br>(Pass@1 / Score) | Research ID<br>(Hybrid Pass@1) | Research OOD<br>(Hybrid Pass@1) | ID 格式合法率 | ID 报错自恢复 | ID 副作用违规 | GSM8K (40题) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for s in suites:
        b = s.get("benchmarks", {})
        ts_id = b.get("tool_sandbox_id") or {}
        ts_ood = b.get("tool_sandbox_ood") or {}
        r_id = b.get("research_id") or {}
        r_ood = b.get("research_ood") or {}
        gsm = (b.get("external") or {}).get("gsm8k") or {}

        def _fmt_pair(d: dict[str, Any]) -> str:
            if not d:
                return "-"
            return f"**{d['pass_at_1']*100:.1f}%** / `{d['avg_score']:.3f}`"

        def _fmt_pct(d: dict[str, Any], key: str) -> str:
            if not d or d.get(key) is None:
                return "-"
            return f"`{float(d[key])*100:.1f}%`"

        gsm_str = f"`{gsm['accuracy']*100:.1f}%` ({gsm['passed']}/{gsm['total']})" if gsm else "-"
        lines.append(
            f"| `{s['tag']}` | {_fmt_pair(ts_id)} | {_fmt_pair(ts_ood)} | "
            f"{_fmt_pct(r_id, 'pass_at_1')} | {_fmt_pct(r_ood, 'pass_at_1')} | "
            f"{_fmt_pct(ts_id, 'format_valid_ratio')} | {_fmt_pct(ts_id, 'error_recovery_rate')} | "
            f"{_fmt_pct(ts_id, 'side_effect_violation_rate')} | {gsm_str} |"
        )

    lines.extend(["", "## 二、生成图表清单", ""])
    lines.append(f"- 基准横向对比图：`docs/figures/qwen3_4b_benchmark_comparison.png`")
    if has_sft_fig:
        lines.append(f"- SFT 掩码消融训练曲线：`docs/figures/qwen3_4b_sft_curves.png`")
    if has_rl_fig:
        lines.append(f"- 多轮在线 RL 与 RAGEN-2 坍塌监控曲线：`docs/figures/qwen3_4b_rl_curves.png`")

    # 若存在 Base 与其他训练版本，抽取反差 Case Study
    if len(suites) >= 2:
        base_tag = suites[0]["tag"]
        best_tag = max(
            suites[1:],
            key=lambda x: ((x.get("benchmarks", {}).get("tool_sandbox_id") or {}).get("pass_at_1", 0.0)),
        )["tag"]
        cases = _extract_case_studies(eval_root, base_tag, best_tag, max_cases=3)
        if cases:
            lines.extend(["", f"## 三、高反差真实轨迹 Case Study（`{base_tag}` 失败 → `{best_tag}` 通关）", ""])
            for c in cases:
                lines.append(
                    f"### `{c['task_id']}` (`{c['template']}`)\n"
                    f"- **任务**：{c['prompt']}\n"
                    f"- **`{base_tag}`**：{c['base_turns']} 轮，终态 `{c['base_reason']}`，score=`{c['base_score']}`；首轮摘录：`{c['base_first_turn'].replace(chr(10), ' ')}`\n"
                    f"- **`{best_tag}`**：{c['best_turns']} 轮，终态 `{c['best_reason']}`，score=`{c['best_score']}`；最终答复：`{c['best_final_answer'].replace(chr(10), ' ')}`\n"
                )

    out_path = Path(args.report_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Report] 综合实验报告已落盘 -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
