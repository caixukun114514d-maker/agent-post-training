from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent_posttrain.envs.research import (
    BM25Retriever,
    HybridRRFRetriever,
    ResearchEnv,
    SearchHit,
    UnsafeExpressionError,
    compute_em_f1,
    create_search_app,
    get_sample_research_tasks,
    load_jsonl_corpus,
    safe_eval_expression,
)
from agent_posttrain.protocol import ToolCall

CORPUS_PATH = Path(__file__).resolve().parents[1] / "data" / "sample" / "mini_wiki_corpus.jsonl"


def test_bm25_bilingual_retrieval_and_rrf() -> None:
    docs = load_jsonl_corpus(CORPUS_PATH)
    bm25 = BM25Retriever(docs)

    en_hits = bm25.search("Aurora Observatory Valenport", top_k=3)
    assert len(en_hits) > 0
    assert en_hits[0].doc_id == "wiki_006"

    zh_hits = bm25.search("星辰实验室 林知远", top_k=3)
    assert len(zh_hits) > 0
    assert zh_hits[0].doc_id in ("wiki_011", "wiki_012")

    # 模拟 Dense 排序并将 wiki_013 置顶，验证 RRF 正确融合
    def fake_dense(_query: str, _top_k: int) -> list[SearchHit]:
        return [
            SearchHit(doc_id="wiki_013", title="NebulaRL", snippet="mock", score=0.99),
            SearchHit(doc_id="wiki_011", title="星辰实验室", snippet="mock", score=0.90),
        ]

    hybrid = HybridRRFRetriever(bm25, dense_search_fn=fake_dense)
    fused = hybrid.search("星辰实验室 NebulaRL", top_k=3)
    fused_ids = [h.doc_id for h in fused]
    assert "wiki_011" in fused_ids
    assert "wiki_013" in fused_ids


def test_search_fastapi_server_endpoints() -> None:
    docs = load_jsonl_corpus(CORPUS_PATH)
    app = create_search_app(BM25Retriever(docs))
    client = TestClient(app)

    assert client.get("/health").json() == {"status": "ok"}

    resp = client.post("/search", json={"query": "verl HybridFlow", "top_k": 2})
    assert resp.status_code == 200
    assert resp.json()["hits"][0]["doc_id"] == "wiki_004"

    batch = client.post("/batch_search", json={"queries": ["Qwen2.5", "Search-R1"], "top_k": 1})
    assert batch.status_code == 200
    assert len(batch.json()["results"]) == 2

    doc_ok = client.get("/doc/wiki_005")
    assert doc_ok.status_code == 200
    assert doc_ok.json()["title"] == "Search-R1"
    assert client.get("/doc/nonexistent").status_code == 404


def test_safe_calculator_normal_and_security_blocks() -> None:
    assert safe_eval_expression("420000 - 168000") == 252000
    assert safe_eval_expression("pct_change(1200, 3000)") == 150
    assert safe_eval_expression("days_between('2024-02-01', '2025-01-01')") == 335
    assert safe_eval_expression("round(sqrt(2), 4)") == 1.4142

    for dangerous in [
        "__import__('os').system('echo hacked')",
        "(1).__class__.__base__",
        "10 ** 1000",
        "open('pyproject.toml')",
    ]:
        with pytest.raises(UnsafeExpressionError):
            safe_eval_expression(dangerous)

    with pytest.raises(ZeroDivisionError):
        safe_eval_expression("10 / 0")


def test_research_env_tools_and_scoring() -> None:
    env = ResearchEnv.from_jsonl(CORPUS_PATH)
    task = get_sample_research_tasks()[0]
    env.reset(task)

    # 错误 doc_id 应结构化返回而不抛异常
    bad_read = env.execute_tool(ToolCall(call_id="c1", name="read_passage", arguments={"doc_id": "missing"}))
    assert not bad_read.ok
    assert bad_read.error_code == "DOC_NOT_FOUND"

    # 千分位规范化 EM 核验
    em, f1 = compute_em_f1("252,000", ["252000"])
    assert em == 1.0 and f1 == 1.0

    ver_ok = env.verify("252,000")
    assert ver_ok.success and ver_ok.score == 1.0

    ver_bad = env.verify("999999")
    assert not ver_bad.success and ver_bad.score == 0.0


def test_research_env_close_propagates_to_retriever() -> None:
    class _ClosableRetriever:
        def __init__(self) -> None:
            self.closed = False

        def search(self, query: str, top_k: int = 3) -> list[SearchHit]:
            return []

        def get_document(self, doc_id: str) -> None:
            return None

        def close(self) -> None:
            self.closed = True

    retriever = _ClosableRetriever()
    env = ResearchEnv(retriever=retriever)
    assert not retriever.closed
    env.close()
    assert retriever.closed
