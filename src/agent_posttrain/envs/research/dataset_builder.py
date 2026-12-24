from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from agent_posttrain.envs.base import TaskSpec

from .corpus import Document
from .env import normalize_qa_answer


def _doc_fingerprint(title: str, text: str) -> str:
    norm = f"{title.strip().lower()}||{ ' '.join(text.split()).lower() }"
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()


class ResearchCorpusBuilder:
    """
    将 HotpotQA / 2WikiMultiHopQA / MuSiQue 的上下文段落去重合并为高密度离线语料池：
    - 100% 保留每道题的金标准支持文档 + 大量高混淆干扰文档
    - 通过内容指纹去重并分配稳定 doc_id
    """

    def __init__(self, max_docs: int | None = None) -> None:
        self._max_docs = max_docs
        self._seen: dict[str, str] = {}
        self._docs: list[Document] = []

    @property
    def documents(self) -> list[Document]:
        return list(self._docs)

    def add_document(self, title: str, text: str, metadata: dict[str, Any] | None = None) -> str | None:
        clean_title = title.strip()
        clean_text = " ".join(text.split()).strip()
        if not clean_title or not clean_text:
            return None
        fp = _doc_fingerprint(clean_title, clean_text)
        if fp in self._seen:
            return self._seen[fp]
        if self._max_docs is not None and len(self._docs) >= self._max_docs:
            return None
        doc_id = f"wiki_{len(self._docs) + 1:06d}"
        self._seen[fp] = doc_id
        self._docs.append(
            Document(
                doc_id=doc_id,
                title=clean_title,
                text=clean_text,
                metadata=metadata or {},
            )
        )
        return doc_id

    def ingest_hotpotqa(
        self,
        records: Iterable[dict[str, Any]],
        *,
        split: str,
        source_name: str = "hotpotqa",
        limit: int | None = None,
    ) -> list[TaskSpec]:
        """解析 HotpotQA / 2WikiMultiHopQA 格式（context 含 title 与 sentences）。"""
        tasks: list[TaskSpec] = []
        for idx, rec in enumerate(records):
            if limit is not None and len(tasks) >= limit:
                break
            question = str(rec.get("question", "")).strip()
            answer = rec.get("answer")
            if not question or not answer:
                continue
            answers = [str(a).strip() for a in answer] if isinstance(answer, list) else [str(answer).strip()]
            answers = [a for a in answers if a]
            if not answers:
                continue

            ctx = rec.get("context") or {}
            # 兼容 HuggingFace dict 形式 {"title": [...], "sentences": [[...]]} 与原始 list 形式 [[title, [sents]]]
            if isinstance(ctx, dict):
                titles = ctx.get("title") or []
                sent_lists = ctx.get("sentences") or []
                pairs = list(zip(titles, sent_lists))
            else:
                pairs = [(item[0], item[1]) for item in ctx if len(item) >= 2]

            for title, sents in pairs:
                body = " ".join(str(s) for s in sents) if isinstance(sents, list) else str(sents)
                self.add_document(str(title), body, metadata={"source": source_name})

            raw_id = str(rec.get("id") or rec.get("_id") or f"{idx + 1:05d}")
            tasks.append(
                TaskSpec(
                    task_id=f"{source_name}_{split}_{raw_id}",
                    env_name="research",
                    domain="deep_research",
                    split=split,
                    prompt=question,
                    ground_truth={"answers": answers, "score_mode": "em_f1_blend"},
                    metadata={
                        "source": source_name,
                        "difficulty": str(rec.get("level") or "multi_hop"),
                        "question_type": str(rec.get("type") or "bridge"),
                    },
                )
            )
        return tasks

    def ingest_musique(
        self,
        records: Iterable[dict[str, Any]],
        *,
        split: str = "ood",
        limit: int | None = None,
    ) -> list[TaskSpec]:
        """解析 MuSiQue 格式（paragraphs 列表含 title / paragraph_text，answer + answer_aliases）。"""
        tasks: list[TaskSpec] = []
        for idx, rec in enumerate(records):
            if limit is not None and len(tasks) >= limit:
                break
            question = str(rec.get("question", "")).strip()
            main_ans = str(rec.get("answer", "")).strip()
            aliases = [str(a).strip() for a in (rec.get("answer_aliases") or []) if str(a).strip()]
            answers = list(dict.fromkeys([a for a in [main_ans, *aliases] if a]))
            if not question or not answers:
                continue

            for para in rec.get("paragraphs") or []:
                title = str(para.get("title", "")).strip()
                text = str(para.get("paragraph_text", "")).strip()
                self.add_document(title, text, metadata={"source": "musique"})

            raw_id = str(rec.get("id") or f"{idx + 1:05d}")
            tasks.append(
                TaskSpec(
                    task_id=f"musique_{split}_{raw_id}",
                    env_name="research",
                    domain="deep_research",
                    split=split,
                    prompt=question,
                    ground_truth={"answers": answers, "score_mode": "em_f1_blend"},
                    metadata={"source": "musique", "difficulty": "hard"},
                )
            )
        return tasks

    def save_corpus(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            for doc in self._docs:
                f.write(doc.model_dump_json() + "\n")


def check_research_split_leakage(
    train: list[TaskSpec],
    dev_id: list[TaskSpec],
    ood_tasks: list[TaskSpec],
) -> list[str]:
    """核查多跳问答 train / dev_id / ood 之间无规范化问题文本或 ID 泄漏。"""
    issues: list[str] = []
    train_q = {normalize_qa_answer(t.prompt) for t in train}
    dev_q = {normalize_qa_answer(t.prompt) for t in dev_id}
    ood_q = {normalize_qa_answer(t.prompt) for t in ood_tasks}

    if train_q & dev_q:
        issues.append(f"train 与 dev_id 存在 {len(train_q & dev_q)} 条重复问题")
    if (train_q | dev_q) & ood_q:
        issues.append(f"ID 切分与 OOD 存在 {len((train_q | dev_q) & ood_q)} 条重复问题")
    return issues
