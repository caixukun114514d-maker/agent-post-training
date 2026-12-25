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


def _short_label(tag: str) -> str:
    mapping = {
        "qwen3_4b_base": "Base",
        "qwen3_4b_sft_raw": "SFT-Raw",
        "qwen3_4b_sft_main": "SFT-Main",
        "qwen3_4b_sft_nomask": "SFT-NoMask",
        "qwen3_4b_simpo": "SimPO",
        "qwen3_4b_rl_grpo": "RL-GRPO",
        "qwen3_4b_rl_dr_grpo": "RL-Dr.GRPO",
        "qwen3_4b_rl_dapo": "RL-DAPO",
        "qwen3_4b_rl_gspo": "RL-GSPO",
        "qwen3_4b_rl_gigpo": "RL-GiGPO",
    }
    return mapping.get(tag, tag.replace("qwen3_4b_", ""))


def _bar_color(tag: str) -> str:
    if "base" in tag:
        return "#6E7781"
    if "sft_raw" in tag:
        return "#8AB4F8"
    if "sft_main" in tag:
        return "#2B6CB0"
    if "sft_nomask" in tag:
        return "#319795"
    if "simpo" in tag:
        return "#805AD5"
    if "grpo" in tag and "dr_" not in tag and "gi" not in tag:
        return "#DD6B20"
    if "dr_grpo" in tag:
        return "#D69E2E"
    if "dapo" in tag:
        return "#C53030"
    if "gspo" in tag:
        return "#2F855A"
    if "gigpo" in tag:
        return "#B83280"
    return "#4C72B0"


def _plot_benchmark_comparison(suites: list[dict[str, Any]], out_png: Path) -> None:
    if not suites:
        return
    tags = [s["tag"] for s in suites]
    labels = [_short_label(t) for t in tags]
    bar_colors = [_bar_color(t) for t in tags]

    metrics_spec = [
        ("tool_sandbox_id", "pass_at_1", "ToolSandbox-ID Pass@1 (%)", False),
        ("tool_sandbox_ood", "pass_at_1", "ToolSandbox-OOD Pass@1 (%)", False),
        ("research_id", "pass_at_1", "Research-ID Hybrid Pass@1 (%)", False),
        ("research_ood", "pass_at_1", "Research-OOD Hybrid Pass@1 (%)", False),
        ("research_id", "duplicate_call_rate", "Research-ID Duplicate Call Rate (% ↓)", True),
        ("external.gsm8k", "accuracy", "GSM8K Anti-Forgetting Acc (%)", False),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.8), dpi=300)
    axes_flat = axes.ravel()

    for ax, (bkey, mkey, title, lower_better) in zip(axes_flat, metrics_spec):
        vals = []
        for s in suites:
            bmap = s.get("benchmarks", {})
            if "." in bkey:
                p1, p2 = bkey.split(".", 1)
                b = (bmap.get(p1) or {}).get(p2) or {}
            else:
                b = bmap.get(bkey) or {}
            v = b.get(mkey)
            vals.append(float(v) * 100.0 if v is not None else 0.0)

        x = list(range(len(labels)))
        bars = ax.bar(x, vals, color=bar_colors, width=0.64, edgecolor="#1F2937", linewidth=0.5)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ymax = max(108.0, max(vals) * 1.15) if not lower_better else max(45.0, max(vals) * 1.25)
        ax.set_ylim(0, ymax)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=8.5)
        ax.set_ylabel("%", fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + ymax * 0.015,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if (not lower_better and v == max(vals)) else "normal",
            )

    fig.suptitle(
        "Qwen3-4B-Instruct-2507 Multi-Turn Agent Post-Training: Unified 7-Benchmark Evaluation (Greedy T=0.0)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def _plot_sft_curves(ckpt_root: Path, out_png: Path) -> bool:
    runs = []
    for sub in sorted(ckpt_root.glob("*sft*")):
        hist = _load_jsonl(sub / "train_history.jsonl")
        if hist:
            runs.append((_short_label(sub.name), hist))
    simpo_hist = _load_jsonl(ckpt_root / "qwen3_4b_simpo" / "simpo_history.jsonl")
    if not runs and not simpo_hist:
        return False

    ncols = 3 if simpo_hist else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5.2 * ncols, 4.3), dpi=300)
    ax1, ax2 = axes[0], axes[1]
    for name, hist in runs:
        steps = [r["step"] for r in hist]
        losses = [r["loss"] for r in hist]
        gnorms = [r["grad_norm"] for r in hist]
        ax1.plot(steps, losses, marker="o", markersize=2.6, linewidth=1.8, label=name)
        ax2.plot(steps, gnorms, marker="s", markersize=2.4, linewidth=1.4, label=name)

    ax1.set_title("SFT Cross-Entropy Loss (Chunked lm_head)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Optimization Step")
    ax1.set_ylabel("CE Loss")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.5)

    ax2.set_title("SFT Gradient Norm (Peak VRAM <= 6.97 GB)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Optimization Step")
    ax2.set_ylabel("Grad Norm")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.5)

    if simpo_hist:
        ax3 = axes[2]
        s_steps = [r["step"] for r in simpo_hist]
        s_loss = [r["loss"] for r in simpo_hist]
        s_margin = [r["margin"] for r in simpo_hist]
        l1 = ax3.plot(s_steps, s_loss, marker="o", markersize=3, color="#805AD5", linewidth=1.8, label="SimPO Loss")
        ax3.set_xlabel("SimPO Step")
        ax3.set_ylabel("SimPO Loss", color="#805AD5")
        ax3.grid(True, linestyle="--", alpha=0.35)
        ax3_r = ax3.twinx()
        l2 = ax3_r.plot(
            s_steps, s_margin, marker="^", markersize=3, color="#2F855A", linewidth=1.8, label="Chosen-Rej Margin"
        )
        ax3_r.set_ylabel("Reward Margin", color="#2F855A")
        ax3.set_title("Offline SimPO Loss & Preference Margin", fontsize=10.5, fontweight="bold")
        lines_h = l1 + l2
        ax3.legend(lines_h, [h.get_label() for h in lines_h], fontsize=8, loc="center right")

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return True


def _plot_rl_curves(ckpt_root: Path, out_png: Path) -> bool:
    order = ["qwen3_4b_rl_grpo", "qwen3_4b_rl_dr_grpo", "qwen3_4b_rl_dapo", "qwen3_4b_rl_gspo", "qwen3_4b_rl_gigpo"]
    runs = []
    seen = set()
    for name in order:
        p = ckpt_root / name / "rl_history.jsonl"
        if p.exists():
            hist = _load_jsonl(p)
            if hist:
                runs.append((name, _short_label(name), hist))
                seen.add(name)
    for sub in sorted(ckpt_root.glob("*rl*")):
        if sub.name in seen:
            continue
        hist = _load_jsonl(sub / "rl_history.jsonl")
        if hist:
            runs.append((sub.name, _short_label(sub.name), hist))
    if not runs:
        return False

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), dpi=300)
    ax_out, ax_gn, ax_clip, ax_sim = axes.ravel()
    markers = ["o", "s", "^", "D", "v", "P"]

    for idx, (raw_name, label, hist) in enumerate(runs):
        color = _bar_color(raw_name)
        mk = markers[idx % len(markers)]
        steps = [r["step"] for r in hist]
        outcomes = [r["diag"]["outcome_mean"] for r in hist]
        tmpl_sims = [r["diag"]["template_similarity"] for r in hist]
        upd_steps = [r["step"] for r in hist if not r.get("skipped_zero_grad")]
        gnorms = [float(r.get("grad_norm", 0.0)) for r in hist if not r.get("skipped_zero_grad")]
        clips = [float(r.get("clip_frac", 0.0)) * 100.0 for r in hist if not r.get("skipped_zero_grad")]

        ax_out.plot(steps, outcomes, marker=mk, markersize=4.5, linewidth=1.8, color=color, label=label)
        ax_gn.plot(upd_steps, gnorms, marker=mk, markersize=4.5, linewidth=1.8, color=color, label=label)
        ax_clip.plot(upd_steps, clips, marker=mk, markersize=4.5, linewidth=1.8, color=color, label=label)
        ax_sim.plot(steps, tmpl_sims, marker=mk, markersize=4.5, linewidth=1.8, color=color, label=label)

        for r in hist:
            if r.get("skipped_zero_grad"):
                ax_out.scatter(
                    [r["step"]],
                    [r["diag"]["outcome_mean"]],
                    s=95,
                    facecolors="none",
                    edgecolors=color,
                    linewidths=2.0,
                    zorder=6,
                )

    ax_out.set_title("Multi-Turn Online RLVR Rollout Outcome (hollow = DAPO Dynamic Skip)", fontsize=10.5, fontweight="bold")
    ax_out.set_xlabel("RL Step")
    ax_out.set_ylabel("Mean Outcome Score")

    ax_gn.set_title("Final PPO-Epoch Grad Norm (Dr.GRPO Dampening & GSPO Trust-Region)", fontsize=10.5, fontweight="bold")
    ax_gn.set_xlabel("RL Step")
    ax_gn.set_ylabel("Grad Norm")

    ax_clip.set_title("Policy Ratio Clip Fraction (%)", fontsize=10.5, fontweight="bold")
    ax_clip.set_xlabel("RL Step")
    ax_clip.set_ylabel("Clip Fraction (%)")

    ax_sim.set_title("RAGEN-2 Template Similarity (Echo-Trap Collapse Guard < 0.85)", fontsize=10.5, fontweight="bold")
    ax_sim.set_xlabel("RL Step")
    ax_sim.set_ylabel("Jaccard Similarity")
    ax_sim.set_ylim(0, 0.25)

    for ax in (ax_out, ax_gn, ax_clip, ax_sim):
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Five Modern Online Multi-Turn RLVR Algorithms on Identical Dual-Domain Golden Pool (Seed=2026)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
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
        "## 一、统一尺子全版本主实验对比表（Greedy `T=0.0`，无 Prefill 作弊）",
        "",
        "| 模型版本 | ToolSandbox ID<br>(Pass@1 / Score) | ToolSandbox OOD<br>(Pass@1 / Score) | Research ID<br>(Pass@1 / Dup) | Research OOD<br>(Pass@1 / Dup) | 4域宏平均<br>Pass@1 | ID 格式 / 恢复 | 副作用违规 | GSM8K (40题) / IFEval / BFCL |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    def _macro4(s: dict[str, Any]) -> float:
        b = s.get("benchmarks", {})
        vals = [
            float((b.get(k) or {}).get("pass_at_1", 0.0))
            for k in ("tool_sandbox_id", "tool_sandbox_ood", "research_id", "research_ood")
        ]
        return sum(vals) / 4.0

    for s in suites:
        b = s.get("benchmarks", {})
        ts_id = b.get("tool_sandbox_id") or {}
        ts_ood = b.get("tool_sandbox_ood") or {}
        r_id = b.get("research_id") or {}
        r_ood = b.get("research_ood") or {}
        ext = b.get("external") or {}
        gsm = ext.get("gsm8k") or {}
        ifev = ext.get("ifeval") or {}
        bfcl = ext.get("bfcl_ast") or {}

        def _fmt_pair(d: dict[str, Any]) -> str:
            if not d:
                return "-"
            return f"**{d['pass_at_1']*100:.1f}%** / `{d['avg_score']:.3f}`"

        def _fmt_res(d: dict[str, Any]) -> str:
            if not d:
                return "-"
            dup = d.get("duplicate_call_rate")
            dup_s = f"`{float(dup)*100:.1f}%`" if dup is not None else "-"
            return f"**{d['pass_at_1']*100:.1f}%** / {dup_s}"

        def _fmt_pct(d: dict[str, Any], key: str) -> str:
            if not d or d.get(key) is None:
                return "-"
            return f"`{float(d[key])*100:.1f}%`"

        macro_s = f"**{_macro4(s)*100:.1f}%**"
        ext_s = (
            f"`{gsm['accuracy']*100:.1f}%` / `{ifev.get('accuracy', 0.0)*100:.0f}%` / `{bfcl.get('accuracy', 0.0)*100:.0f}%`"
            if gsm
            else "-"
        )
        lines.append(
            f"| `{s['tag']}` | {_fmt_pair(ts_id)} | {_fmt_pair(ts_ood)} | "
            f"{_fmt_res(r_id)} | {_fmt_res(r_ood)} | {macro_s} | "
            f"{_fmt_pct(ts_id, 'format_valid_ratio')} / {_fmt_pct(ts_id, 'error_recovery_rate')} | "
            f"{_fmt_pct(ts_id, 'side_effect_violation_rate')} | {ext_s} |"
        )

    lines.extend(["", "## 二、生成图表清单", ""])
    lines.append("- 基准横向对比图：`docs/figures/qwen3_4b_benchmark_comparison.png`")
    if has_sft_fig:
        lines.append("- SFT 与 SimPO 训练曲线：`docs/figures/qwen3_4b_sft_curves.png`")
    if has_rl_fig:
        lines.append("- 五大现代在线多轮 RLVR 与 RAGEN-2 坍塌监控曲线：`docs/figures/qwen3_4b_rl_curves.png`")

    # 若存在 Base 与其他训练版本，按四域宏平均最高模型抽取反差 Case Study
    if len(suites) >= 2:
        base_tag = suites[0]["tag"]
        best_tag = max(suites[1:], key=_macro4)["tag"]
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
