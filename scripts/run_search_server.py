"""一键启动本地异步离线检索微服务（支持 BM25 / Dense+FAISS RRF 混合检索与多 Worker 并发）。"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import uvicorn

from agent_posttrain.envs.research import (
    BM25Retriever,
    DenseVectorRetriever,
    HybridRRFRetriever,
    create_search_app,
    load_jsonl_corpus,
)


def main() -> None:
    default_corpus = Path(__file__).resolve().parents[1] / "data" / "sample" / "mini_wiki_corpus.jsonl"
    parser = argparse.ArgumentParser(description="启动离线多跳检索微服务（支持混合检索与多进程）")
    parser.add_argument("--corpus", type=Path, default=default_corpus, help="JSONL 语料文件路径")
    parser.add_argument("--dense-index-dir", type=str, default="", help="可选 FAISS 向量索引目录")
    parser.add_argument("--dense-model", type=str, default="", help="覆盖索引元信息中的向量编码器名称")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--workers", type=int, default=1, help="多进程 Worker 数量（>1 时启用工厂模式）")
    args = parser.parse_args()

    if args.workers > 1:
        os.environ["RESEARCH_CORPUS_PATH"] = str(args.corpus.resolve())
        os.environ["RESEARCH_DENSE_INDEX_DIR"] = args.dense_index_dir
        os.environ["RESEARCH_DENSE_MODEL"] = args.dense_model
        print(
            f"[SearchServer] 多进程启动 workers={args.workers} | corpus={args.corpus} "
            f"| dense={args.dense_index_dir or 'BM25-only'} | http://{args.host}:{args.port}"
        )
        uvicorn.run(
            "agent_posttrain.envs.research.server:create_app_from_env",
            host=args.host,
            port=args.port,
            workers=args.workers,
            factory=True,
        )
        return

    docs = load_jsonl_corpus(args.corpus)
    bm25 = BM25Retriever(docs)
    retriever = bm25
    if args.dense_index_dir:
        dense = DenseVectorRetriever.load(
            args.dense_index_dir,
            docs,
            model_name=args.dense_model or None,
        )
        retriever = HybridRRFRetriever(bm25, dense_search_fn=dense.search)
        mode = f"BM25+Dense(RRF:{args.dense_index_dir})"
    else:
        mode = "BM25-only"

    app = create_search_app(retriever)
    print(f"[SearchServer] 已加载 {len(docs)} 条文档 | 模式={mode} | http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
