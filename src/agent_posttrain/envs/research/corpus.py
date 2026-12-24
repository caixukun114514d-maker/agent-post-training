from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class Document(BaseModel):
    """本地离线检索语料切片。"""

    doc_id: str
    title: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


def load_jsonl_corpus(path: str | Path) -> list[Document]:
    """从 JSONL 加载离线检索语料（每行需包含 doc_id, title, text）。"""
    corpus_path = Path(path)
    if not corpus_path.exists():
        raise FileNotFoundError(f"语料文件不存在: {corpus_path}")

    docs: list[Document] = []
    with corpus_path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            item = json.loads(line)
            if "doc_id" not in item or "text" not in item:
                raise ValueError(f"语料第 {line_no} 行缺少必要字段 doc_id 或 text")
            docs.append(
                Document(
                    doc_id=str(item["doc_id"]),
                    title=str(item.get("title", "")),
                    text=str(item["text"]),
                    metadata=dict(item.get("metadata", {})),
                )
            )
    return docs
