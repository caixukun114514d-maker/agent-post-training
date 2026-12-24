from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .corpus import load_jsonl_corpus
from .dense import DenseVectorRetriever
from .retriever import BM25Retriever, BaseRetriever, HybridRRFRetriever, SearchHit


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=3, ge=1, le=20)


class BatchSearchRequest(BaseModel):
    queries: list[str] = Field(..., min_length=1, max_length=128)
    top_k: int = Field(default=3, ge=1, le=20)


class SearchResponse(BaseModel):
    query: str
    hits: list[SearchHit]


def create_search_app(retriever: BaseRetriever) -> FastAPI:
    """构建轻量本地异步检索服务，供 Phase 3 多 Worker RL Rollout 并发查询。"""
    app = FastAPI(title="Agent Post-Training Local Search Server", version="0.2.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/search", response_model=SearchResponse)
    def search(req: SearchRequest) -> SearchResponse:
        hits = retriever.search(req.query, top_k=req.top_k)
        return SearchResponse(query=req.query, hits=hits)

    @app.post("/batch_search")
    def batch_search(req: BatchSearchRequest) -> dict[str, list[SearchResponse]]:
        results = [
            SearchResponse(query=q, hits=retriever.search(q, top_k=req.top_k))
            for q in req.queries
        ]
        return {"results": results}

    @app.get("/doc/{doc_id}")
    def get_doc(doc_id: str) -> dict[str, object]:
        doc = retriever.get_document(doc_id)
        if doc is None:
            raise HTTPException(status_code=404, detail=f"Document not found: {doc_id}")
        return doc.model_dump()

    return app


def create_app_from_env() -> FastAPI:
    """供 `uvicorn --workers N --factory` 多进程模式使用的检索服务工厂。"""
    default_corpus = Path(__file__).resolve().parents[4] / "data" / "sample" / "mini_wiki_corpus.jsonl"
    corpus_path = os.environ.get("RESEARCH_CORPUS_PATH", str(default_corpus))
    dense_dir = os.environ.get("RESEARCH_DENSE_INDEX_DIR", "").strip()
    dense_model = os.environ.get("RESEARCH_DENSE_MODEL", "").strip() or None

    docs = load_jsonl_corpus(corpus_path)
    bm25 = BM25Retriever(docs)
    retriever: BaseRetriever = bm25
    if dense_dir:
        dense = DenseVectorRetriever.load(dense_dir, docs, model_name=dense_model)
        retriever = HybridRRFRetriever(bm25, dense_search_fn=dense.search)
    return create_search_app(retriever)
