"""
在云端 / Colab 上一键拉取 HotpotQA + 2WikiMultiHopQA + MuSiQue 构建高密度离线语料池（5w–15w 段），
并可选构建 FAISS 稠密向量索引（不污染本地电脑硬盘）。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent_posttrain.envs.research import (
    DenseVectorRetriever,
    ResearchCorpusBuilder,
    check_research_split_leakage,
    load_jsonl_corpus,
)
from agent_posttrain.eval import save_tasks_to_jsonl


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="构建 Deep Research 离线维基语料库与 ID/OOD 多跳任务集")
    parser.add_argument("--output-dir", default=str(project_root / "data" / "research"), help="输出目录")
    parser.add_argument("--hotpot-train", type=int, default=2000, help="HotpotQA ID 训练集采样题数")
    parser.add_argument("--hotpot-dev", type=int, default=200, help="HotpotQA ID 验证集采样题数")
    parser.add_argument("--wiki2-ood", type=int, default=150, help="2WikiMultiHopQA OOD 测试题数")
    parser.add_argument("--musique-ood", type=int, default=150, help="MuSiQue OOD 测试题数")
    parser.add_argument("--max-docs", type=int, default=100000, help="语料段落上限")
    parser.add_argument("--build-dense-index", action="store_true", help="是否同时构建 FAISS 向量索引")
    parser.add_argument(
        "--dense-only",
        action="store_true",
        help="跳过语料下载，直接基于 output-dir 下已有的 corpus.jsonl 构建 FAISS 稠密向量索引并更新 manifest.json",
    )
    parser.add_argument("--dense-model", default="BAAI/bge-base-en-v1.5", help="稠密检索向量模型")
    parser.add_argument("--batch-size", type=int, default=128, help="稠密编码批大小")
    parser.add_argument("--device", default=None, help="编码设备（如 cuda / cpu）")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    if args.dense_only:
        corpus_path = out_dir / "corpus.jsonl"
        if not corpus_path.exists():
            raise SystemExit(f"[ERROR] 未找到已有语料文件: {corpus_path}")
        docs = load_jsonl_corpus(corpus_path)
        print(f"[Dense-Only] 已加载 {len(docs)} 篇文档，开始构建 FAISS 向量索引 ({args.dense_model})...", flush=True)
        dense_meta = DenseVectorRetriever.build_and_save(
            docs,
            out_dir / "dense_index",
            model_name=args.dense_model,
            batch_size=args.batch_size,
            device=args.device,
        ).model_dump()
        manifest_path = out_dir / "manifest.json"
        manifest = (
            json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_path.exists()
            else {"num_corpus_docs": len(docs)}
        )
        manifest["dense_index"] = dense_meta
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print("Dense 索引构建完成 ->", out_dir / "dense_index", flush=True)
        print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
        return

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("构建公开多跳数据集需要安装可选依赖：uv sync --extra eval") from exc

    builder = ResearchCorpusBuilder(max_docs=args.max_docs)

    print("[1/3] 加载 HotpotQA (distractor)...")
    hp_train_ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train")
    hp_dev_ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    train_tasks = builder.ingest_hotpotqa(hp_train_ds, split="train", source_name="hotpotqa", limit=args.hotpot_train)
    dev_tasks = builder.ingest_hotpotqa(hp_dev_ds, split="dev_id", source_name="hotpotqa", limit=args.hotpot_dev)

    ood_2wiki = []
    if args.wiki2_ood > 0:
        print("[2/3] 加载 2WikiMultiHopQA (OOD)...")
        wiki2_ds = load_dataset("framolfese/2WikiMultihopQA", split="validation")
        ood_2wiki = builder.ingest_hotpotqa(wiki2_ds, split="ood", source_name="2wiki", limit=args.wiki2_ood)

    ood_musique = []
    if args.musique_ood > 0:
        print("[3/3] 加载 MuSiQue (OOD)...")
        musique_ds = load_dataset("dgslibisey/MuSiQue", split="validation")
        ood_musique = builder.ingest_musique(musique_ds, split="ood", limit=args.musique_ood)

    ood_all = ood_2wiki + ood_musique
    leakage = check_research_split_leakage(train_tasks, dev_tasks, ood_all)
    if leakage:
        print(f"[警告] 检测到跨切分重复问题: {leakage}（将自动从 OOD/Dev 剔除重叠题）")
        from agent_posttrain.envs.research import normalize_qa_answer

        train_qs = {normalize_qa_answer(t.prompt) for t in train_tasks}
        dev_tasks = [t for t in dev_tasks if normalize_qa_answer(t.prompt) not in train_qs]
        id_qs = train_qs | {normalize_qa_answer(t.prompt) for t in dev_tasks}
        ood_2wiki = [t for t in ood_2wiki if normalize_qa_answer(t.prompt) not in id_qs]
        ood_musique = [t for t in ood_musique if normalize_qa_answer(t.prompt) not in id_qs]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = out_dir / "corpus.jsonl"
    builder.save_corpus(corpus_path)
    save_tasks_to_jsonl(train_tasks, out_dir / "train.jsonl")
    save_tasks_to_jsonl(dev_tasks, out_dir / "dev_id.jsonl")
    save_tasks_to_jsonl(ood_2wiki, out_dir / "test_ood_2wiki.jsonl")
    save_tasks_to_jsonl(ood_musique, out_dir / "test_ood_musique.jsonl")

    dense_meta = None
    if args.build_dense_index:
        print(f"[Dense] 开始构建 FAISS 向量索引 ({args.dense_model})...")
        dense_meta = DenseVectorRetriever.build_and_save(
            builder.documents,
            out_dir / "dense_index",
            model_name=args.dense_model,
            batch_size=args.batch_size,
            device=args.device,
        ).model_dump()

    manifest = {
        "num_corpus_docs": len(builder.documents),
        "counts": {
            "train": len(train_tasks),
            "dev_id": len(dev_tasks),
            "ood_2wiki": len(ood_2wiki),
            "ood_musique": len(ood_musique),
        },
        "dense_index": dense_meta,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("构建完成 ->", out_dir)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
