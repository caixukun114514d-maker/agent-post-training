from __future__ import annotations

import re
from collections.abc import Callable
from typing import Protocol

import httpx
from pydantic import BaseModel
from rank_bm25 import BM25Okapi

from .corpus import Document

_EN_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
_ZH_CHAR_RE = re.compile(r"[\u4e00-\u9fff]+")


class SearchHit(BaseModel):
    """单条检索命中结果。"""

    doc_id: str
    title: str
    snippet: str
    score: float


class BaseRetriever(Protocol):
    def search(self, query: str, top_k: int = 3) -> list[SearchHit]: ...

    def get_document(self, doc_id: str) -> Document | None: ...


def tokenize_multilingual(text: str) -> list[str]:
    """
    轻量中英文混合分词（零外部重型分词依赖）：
    - 英文与数字：转小写并按词元提取，同时拆出连字符子词（如 DeepSeek-R1 -> deepseek-r1, deepseek, r1）
    - 中文连续片段：提取单字 + 相邻二字词（bi-gram），兼顾精准词组与泛化召回
    """
    lowered = text.lower()
    tokens: list[str] = []

    for m in _EN_TOKEN_RE.finditer(lowered):
        tok = m.group(0)
        tokens.append(tok)
        if "-" in tok or "_" in tok or "." in tok:
            for part in re.split(r"[-_.]", tok):
                if part and part != tok:
                    tokens.append(part)

    for m in _ZH_CHAR_RE.finditer(lowered):
        seg = m.group(0)
        tokens.extend(list(seg))
        if len(seg) >= 2:
            tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1))

    return tokens


class BM25Retriever:
    """本地高速 BM25 检索器（零网络依赖、100% 确定性）。"""

    def __init__(self, documents: list[Document], snippet_chars: int = 320) -> None:
        self._docs = list(documents)
        self._doc_map = {doc.doc_id: doc for doc in self._docs}
        self._snippet_chars = snippet_chars

        tokenized_corpus = [
            tokenize_multilingual(f"{doc.title} {doc.title} {doc.text}")
            for doc in self._docs
        ]
        self._bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

    @property
    def num_documents(self) -> int:
        return len(self._docs)

    def get_document(self, doc_id: str) -> Document | None:
        return self._doc_map.get(doc_id)

    def search(self, query: str, top_k: int = 3) -> list[SearchHit]:
        if not self._docs or self._bm25 is None or not query.strip():
            return []

        q_tokens = tokenize_multilingual(query)
        if not q_tokens:
            return []

        scores = self._bm25.get_scores(q_tokens)
        ranked_indices = sorted(
            range(len(self._docs)),
            key=lambda i: (float(scores[i]), -i),
            reverse=True,
        )

        hits: list[SearchHit] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0.0 and len(hits) > 0:
                break
            doc = self._docs[idx]
            snippet = doc.text[: self._snippet_chars]
            if len(doc.text) > self._snippet_chars:
                snippet += "..."
            hits.append(
                SearchHit(
                    doc_id=doc.doc_id,
                    title=doc.title,
                    snippet=snippet,
                    score=round(score, 4),
                )
            )
            if len(hits) >= top_k:
                break
        return hits


class HybridRRFRetriever:
    """
    BM25 + 可选 Dense 向量检索的 Reciprocal Rank Fusion（RRF）融合器。
    Phase 0 默认仅启用 BM25；Phase 1/2 挂载 FAISS/E5/BGE 向量检索函数后无需改动上层环境。
    """

    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        dense_search_fn: Callable[[str, int], list[SearchHit]] | None = None,
        rrf_k: int = 60,
    ) -> None:
        self._bm25 = bm25_retriever
        self._dense_search_fn = dense_search_fn
        self._rrf_k = rrf_k

    def get_document(self, doc_id: str) -> Document | None:
        return self._bm25.get_document(doc_id)

    def search(self, query: str, top_k: int = 3) -> list[SearchHit]:
        if self._dense_search_fn is None:
            return self._bm25.search(query, top_k=top_k)

        candidate_k = max(top_k * 3, 10)
        bm25_hits = self._bm25.search(query, top_k=candidate_k)
        dense_hits = self._dense_search_fn(query, candidate_k)

        fused_scores: dict[str, float] = {}
        hit_cache: dict[str, SearchHit] = {}

        for rank, hit in enumerate(bm25_hits, start=1):
            fused_scores[hit.doc_id] = fused_scores.get(hit.doc_id, 0.0) + 1.0 / (self._rrf_k + rank)
            hit_cache[hit.doc_id] = hit

        for rank, hit in enumerate(dense_hits, start=1):
            fused_scores[hit.doc_id] = fused_scores.get(hit.doc_id, 0.0) + 1.0 / (self._rrf_k + rank)
            hit_cache.setdefault(hit.doc_id, hit)

        ranked_ids = sorted(fused_scores.keys(), key=lambda d: fused_scores[d], reverse=True)
        return [
            SearchHit(
                doc_id=doc_id,
                title=hit_cache[doc_id].title,
                snippet=hit_cache[doc_id].snippet,
                score=round(fused_scores[doc_id], 6),
            )
            for doc_id in ranked_ids[:top_k]
        ]


class RemoteRetrieverClient:
    """通过 HTTP 访问本地 FastAPI 检索微服务（供 Phase 3 verl 多进程并发 Rollout 共享索引）。"""

    def __init__(self, base_url: str = "http://127.0.0.1:8765", timeout: float = 10.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._client = httpx.Client(timeout=timeout)

    def search(self, query: str, top_k: int = 3) -> list[SearchHit]:
        resp = self._client.post(
            f"{self._base_url}/search",
            json={"query": query, "top_k": top_k},
        )
        resp.raise_for_status()
        data = resp.json()
        return [SearchHit(**item) for item in data.get("hits", [])]

    def get_document(self, doc_id: str) -> Document | None:
        resp = self._client.get(f"{self._base_url}/doc/{doc_id}")
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return Document(**resp.json())

    def close(self) -> None:
        self._client.close()
