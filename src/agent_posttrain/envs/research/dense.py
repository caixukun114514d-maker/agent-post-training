from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from .corpus import Document
from .retriever import SearchHit

EmbedFn = Callable[[list[str]], list[list[float]]]


class DenseIndexMeta(BaseModel):
    """稠密向量索引元信息。"""

    model_name: str
    dim: int
    num_documents: int
    backend: str = "faiss"


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return vec
    return [v / norm for v in vec]


def _make_sentence_transformer_embed_fn(
    model_name: str,
    *,
    batch_size: int = 128,
    device: str | None = None,
) -> EmbedFn:
    """延迟加载 SentenceTransformer，避免本机轻量环境强依赖 torch/faiss。"""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            "使用真实稠密向量模型需要安装可选依赖：uv sync --extra dense"
        ) from exc

    encoder = SentenceTransformer(model_name, device=device)

    def _encode(texts: list[str]) -> list[list[float]]:
        arr = encoder.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) >= 512,
        )
        return arr.tolist()

    return _encode


class DenseVectorRetriever:
    """
    稠密向量检索器（可插拔 FAISS / 纯 Python 精确余弦回退）：
    - 云端/Colab 安装 `--extra dense` 后自动使用 FAISS IndexFlatIP 毫秒级检索
    - 本机零重型依赖环境下支持注入 embed_fn 进行轻量化单测与混合 RRF 验证
    """

    def __init__(
        self,
        documents: list[Document],
        *,
        doc_ids: list[str],
        query_embed_fn: EmbedFn,
        faiss_index: Any | None = None,
        raw_vectors: list[list[float]] | None = None,
        snippet_chars: int = 320,
    ) -> None:
        self._doc_map = {d.doc_id: d for d in documents}
        self._doc_ids = list(doc_ids)
        self._query_embed_fn = query_embed_fn
        self._faiss_index = faiss_index
        self._raw_vectors = raw_vectors
        self._snippet_chars = snippet_chars

    @classmethod
    def build_and_save(
        cls,
        documents: list[Document],
        index_dir: str | Path,
        *,
        model_name: str = "BAAI/bge-base-en-v1.5",
        batch_size: int = 128,
        device: str | None = None,
        embed_fn: EmbedFn | None = None,
        use_faiss: bool = True,
    ) -> DenseIndexMeta:
        """对语料批量编码并落盘（支持 FAISS 或轻量 JSON 向量兜底）。"""
        if not documents:
            raise ValueError("documents 不能为空")

        encoder = embed_fn or _make_sentence_transformer_embed_fn(
            model_name, batch_size=batch_size, device=device
        )
        texts = [f"{doc.title}\n{doc.text}" for doc in documents]
        vectors = [_l2_normalize([float(x) for x in v]) for v in encoder(texts)]
        dim = len(vectors[0])
        doc_ids = [d.doc_id for d in documents]

        out_dir = Path(index_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "doc_ids.json").write_text(
            json.dumps(doc_ids, ensure_ascii=False), encoding="utf-8"
        )

        backend_used = "python"
        if use_faiss:
            try:
                import faiss
                import numpy as np

                mat = np.asarray(vectors, dtype="float32")
                index = faiss.IndexFlatIP(dim)
                index.add(mat)
                # 通过 serialize_index + Path.write_bytes 落盘，彻底规避 Windows 中文路径 C++ fopen 崩溃
                serialized = faiss.serialize_index(index)
                (out_dir / "dense.faiss").write_bytes(serialized.tobytes())
                backend_used = "faiss"
            except ImportError:
                if embed_fn is None:
                    raise ImportError(
                        "构建生产级 FAISS 索引需要安装可选依赖：uv sync --extra dense"
                    )
                (out_dir / "vectors.json").write_text(json.dumps(vectors), encoding="utf-8")
        else:
            (out_dir / "vectors.json").write_text(json.dumps(vectors), encoding="utf-8")

        meta = DenseIndexMeta(
            model_name=model_name,
            dim=dim,
            num_documents=len(documents),
            backend=backend_used,
        )
        (out_dir / "meta.json").write_text(meta.model_dump_json(indent=2), encoding="utf-8")
        return meta

    @classmethod
    def load(
        cls,
        index_dir: str | Path,
        documents: list[Document],
        *,
        model_name: str | None = None,
        device: str | None = None,
        query_embed_fn: EmbedFn | None = None,
        snippet_chars: int = 320,
    ) -> DenseVectorRetriever:
        src = Path(index_dir)
        meta = DenseIndexMeta.model_validate_json((src / "meta.json").read_text(encoding="utf-8"))
        doc_ids: list[str] = json.loads((src / "doc_ids.json").read_text(encoding="utf-8"))
        encoder = query_embed_fn or _make_sentence_transformer_embed_fn(
            model_name or meta.model_name, device=device
        )

        faiss_index = None
        raw_vectors = None
        if meta.backend == "faiss" and (src / "dense.faiss").exists():
            import faiss
            import numpy as np

            raw_bytes = (src / "dense.faiss").read_bytes()
            faiss_index = faiss.deserialize_index(np.frombuffer(raw_bytes, dtype="uint8"))
        else:
            raw_vectors = json.loads((src / "vectors.json").read_text(encoding="utf-8"))

        return cls(
            documents=documents,
            doc_ids=doc_ids,
            query_embed_fn=encoder,
            faiss_index=faiss_index,
            raw_vectors=raw_vectors,
            snippet_chars=snippet_chars,
        )

    def get_document(self, doc_id: str) -> Document | None:
        return self._doc_map.get(doc_id)

    def search(self, query: str, top_k: int = 3) -> list[SearchHit]:
        if not query.strip() or not self._doc_ids:
            return []
        q_vec = _l2_normalize([float(x) for x in self._query_embed_fn([query])[0]])

        scored_indices: list[tuple[int, float]] = []
        if self._faiss_index is not None:
            import numpy as np

            q_mat = np.asarray([q_vec], dtype="float32")
            scores, indices = self._faiss_index.search(q_mat, min(top_k, len(self._doc_ids)))
            for idx, sc in zip(indices[0].tolist(), scores[0].tolist()):
                if idx >= 0:
                    scored_indices.append((idx, float(sc)))
        elif self._raw_vectors is not None:
            for idx, vec in enumerate(self._raw_vectors):
                dot = sum(a * b for a, b in zip(q_vec, vec))
                scored_indices.append((idx, float(dot)))
            scored_indices.sort(key=lambda pair: pair[1], reverse=True)
            scored_indices = scored_indices[:top_k]

        hits: list[SearchHit] = []
        for idx, score in scored_indices:
            doc_id = self._doc_ids[idx]
            doc = self._doc_map.get(doc_id)
            if doc is None:
                continue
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
        return hits
