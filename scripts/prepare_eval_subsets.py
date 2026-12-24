"""
从已落盘的正式双域数据集（data/tool_sandbox 与 data/research）中按模板/来源确定性分层抽取
固定规模评测子集，保证 Base / SFT / Ablations / RL 所有版本在完全相同的标尺上可复现对比。
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from agent_posttrain.eval import load_tasks_from_jsonl, save_tasks_to_jsonl


def _stratified_take(tasks, *, key_fn, per_group: int):
    buckets = defaultdict(list)
    for t in tasks:
        buckets[key_fn(t)].append(t)
    selected = []
    # 按轮询交错排列，便于断点观测各模板进度
    keys = sorted(buckets.keys())
    for idx in range(per_group):
        for k in keys:
            if idx < len(buckets[k]):
                selected.append(buckets[k][idx])
    return selected


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "data" / "eval_subsets"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. 考场 B（ToolSandbox）：6 类 ID × 10 = 60 题；3 类 OOD × 15 = 45 题；训练集均衡抽样 180 题（6×30）
    ts_train = load_tasks_from_jsonl(root / "data" / "tool_sandbox" / "train.jsonl")
    ts_dev = load_tasks_from_jsonl(root / "data" / "tool_sandbox" / "dev_id.jsonl")
    ts_ood = load_tasks_from_jsonl(root / "data" / "tool_sandbox" / "test_ood.jsonl")

    ts_dev_60 = _stratified_take(ts_dev, key_fn=lambda t: str(t.metadata.get("template", "unknown")), per_group=10)
    ts_ood_45 = _stratified_take(ts_ood, key_fn=lambda t: str(t.metadata.get("template", "unknown")), per_group=15)
    ts_train_180 = _stratified_take(ts_train, key_fn=lambda t: str(t.metadata.get("template", "unknown")), per_group=30)

    save_tasks_to_jsonl(ts_dev_60, out_dir / "tool_sandbox_dev_id_60.jsonl")
    save_tasks_to_jsonl(ts_ood_45, out_dir / "tool_sandbox_test_ood_45.jsonl")
    save_tasks_to_jsonl(ts_train_180, out_dir / "tool_sandbox_train_180.jsonl")

    # 2. 考场 A（Research Hybrid RRF）：ID 30 题 + OOD 30 题（15 2Wiki + 15 MuSiQue）+ 训练采样 60 题
    res_train = load_tasks_from_jsonl(root / "data" / "research" / "train.jsonl")
    res_dev = load_tasks_from_jsonl(root / "data" / "research" / "dev_id.jsonl")
    res_2wiki = load_tasks_from_jsonl(root / "data" / "research" / "test_ood_2wiki.jsonl")
    res_musique = load_tasks_from_jsonl(root / "data" / "research" / "test_ood_musique.jsonl")

    res_dev_30 = res_dev[:30]
    res_ood_30 = res_2wiki[:15] + res_musique[:15]
    res_train_60 = res_train[:60]

    save_tasks_to_jsonl(res_dev_30, out_dir / "research_dev_id_30.jsonl")
    save_tasks_to_jsonl(res_ood_30, out_dir / "research_test_ood_30.jsonl")
    save_tasks_to_jsonl(res_train_60, out_dir / "research_train_60.jsonl")

    # 零泄漏校验
    ts_train_ids = {t.task_id for t in ts_train}
    assert ts_train_ids.isdisjoint({t.task_id for t in ts_dev_60})
    assert ts_train_ids.isdisjoint({t.task_id for t in ts_ood_45})

    manifest = {
        "tool_sandbox_dev_id_60": len(ts_dev_60),
        "tool_sandbox_test_ood_45": len(ts_ood_45),
        "tool_sandbox_train_180": len(ts_train_180),
        "research_dev_id_30": len(res_dev_30),
        "research_test_ood_30": len(res_ood_30),
        "research_train_60": len(res_train_60),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("分层评测与训练子集构建完成 ->", out_dir)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
