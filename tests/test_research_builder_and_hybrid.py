from __future__ import annotations

import os
from pathlib import Path

from fastapi.testclient import TestClient

from agent_posttrain.envs.research import (
    BM25Retriever,
    DenseVectorRetriever,
    HybridRRFRetriever,
    ResearchCorpusBuilder,
    check_research_split_leakage,
    create_app_from_env,
    load_jsonl_corpus,
)


def test_research_corpus_builder_dedup_and_leakage_guard(tmp_path: Path) -> None:
    builder = ResearchCorpusBuilder()

    hp_train = [
        {
            "id": "hp1",
            "question": "Which city hosts Aurora Observatory?",
            "answer": "Valenport",
            "level": "medium",
            "context": {
                "title": ["Aurora Observatory", "Valenport"],
                "sentences": [
                    ["Aurora Observatory is located in Valenport."],
                    ["Valenport is a coastal city."],
                ],
            },
        }
    ]
    hp_dev = [
        {
            "id": "hp2",
            "question": "What is the population of Valenport?",
            "answer": "420000",
            "context": [
                # 与 train 重复的段落，必须被去重而不是重复入库
                ["Valenport", ["Valenport is a coastal city."]],
                ["Valenport Census", ["Valenport has 420000 residents."]],
            ],
        }
    ]
    musique_ood = [
        {
            "id": "mq1",
            "question": "Who founded Horizon Photonics Lab?",
            "answer": "Elena Vance",
            "answer_aliases": ["Dr. Elena Vance"],
            "paragraphs": [
                {"title": "Horizon Photonics Lab", "paragraph_text": "Founded by Elena Vance in Crestfall."}
            ],
        }
    ]

    train_tasks = builder.ingest_hotpotqa(hp_train, split="train")
    dev_tasks = builder.ingest_hotpotqa(hp_dev, split="dev_id")
    ood_tasks = builder.ingest_musique(musique_ood, split="ood")

    # 4 个原始段落去重后应恰好 4 篇唯一文档（Valenport 重复被合并）
    assert len(builder.documents) == 4
    assert len(train_tasks) == 1 and len(dev_tasks) == 1 and len(ood_tasks) == 1
    assert check_research_split_leakage(train_tasks, dev_tasks, ood_tasks) == []

    # 故意制造重复问题，验证泄漏检测报警
    assert len(check_research_split_leakage(train_tasks, train_tasks, ood_tasks)) == 1

    corpus_file = tmp_path / "corpus.jsonl"
    builder.save_corpus(corpus_file)
    reloaded = load_jsonl_corpus(corpus_file)
    assert len(reloaded) == 4


def test_dense_vector_retriever_and_hybrid_factory_app(tmp_path: Path, monkeypatch) -> None:
    sample_corpus = Path(__file__).resolve().parents[1] / "data" / "sample" / "mini_wiki_corpus.jsonl"
    docs = load_jsonl_corpus(sample_corpus)

    # 轻量确定性哈希词袋向量器（零重型依赖，用于本地单测验证落盘/加载/RRF 融合）
    vocab = ["aurora", "valenport", "verl", "search", "qwen", "星辰", "林知远", "nebularl"]

    def tiny_embed(texts: list[str]) -> list[list[float]]:
        vecs: list[list[float]] = []
        for t in texts:
            low = t.lower()
            v = [float(low.count(w)) for w in vocab]
            if sum(v) == 0.0:
                v[0] = 1e-3
            vecs.append(v)
        return vecs

    index_dir = tmp_path / "dense_idx"
    meta = DenseVectorRetriever.build_and_save(
        docs,
        index_dir,
        model_name="tiny-mock-embed",
        embed_fn=tiny_embed,
        use_faiss=False,
    )
    assert meta.num_documents == len(docs)
    assert meta.dim == len(vocab)

    dense = DenseVectorRetriever.load(index_dir, docs, query_embed_fn=tiny_embed)
    hits = dense.search("NebulaRL 星辰", top_k=3)
    assert len(hits) == 3

    hybrid = HybridRRFRetriever(BM25Retriever(docs), dense_search_fn=dense.search)
    fused = hybrid.search("Aurora Valenport", top_k=3)
    assert len(fused) == 3

    # 验证多 Worker 工厂函数 create_app_from_env（BM25 模式）
    monkeypatch.setenv("RESEARCH_CORPUS_PATH", str(sample_corpus))
    monkeypatch.setenv("RESEARCH_DENSE_INDEX_DIR", "")
    app = create_app_from_env()
    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok"}
    resp = client.post("/search", json={"query": "Qwen2.5", "top_k": 2})
    assert resp.status_code == 200
    assert len(resp.json()["hits"]) > 0
