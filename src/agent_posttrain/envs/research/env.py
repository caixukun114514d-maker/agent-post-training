from __future__ import annotations

import json
import re
import string
from collections import Counter
from pathlib import Path

from agent_posttrain.envs.base import BaseAgentEnv, TaskSpec
from agent_posttrain.protocol.schema import ToolCall, ToolResult, ToolSpec, VerificationResult

from .calc import UnsafeExpressionError, safe_eval_expression
from .corpus import load_jsonl_corpus
from .retriever import BM25Retriever, BaseRetriever

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_CN_PUNCT = "，。！？；：、“”‘’（）【】《》—…·"
_ALL_PUNCT_TABLE = str.maketrans("", "", string.punctuation + _CN_PUNCT)


def normalize_qa_answer(text: str) -> str:
    """对齐 HotpotQA / Search-R1 的规范化逻辑，并兼容中文与百分号/逗号数字。"""
    s = text.strip().lower()
    # 去掉千分位逗号（如 420,000 -> 420000）
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    s = s.translate(_ALL_PUNCT_TABLE)
    s = _ARTICLES_RE.sub(" ", s)
    s = " ".join(s.split())
    return s


def _tokenize_for_f1(norm_text: str) -> list[str]:
    """中文按字切分、英文数字按词切分，便于统一计算 Token-F1。"""
    tokens: list[str] = []
    for part in norm_text.split():
        # 将中英文混合段拆开
        for seg in re.findall(r"[\u4e00-\u9fff]|[a-z0-9]+(?:\.[a-z0-9]+)?", part):
            tokens.append(seg)
    return tokens


def compute_em_f1(prediction: str, ground_truths: list[str]) -> tuple[float, float]:
    """在多个等价参考答案中取最优 EM 与 Token-F1。"""
    if not prediction or not ground_truths:
        return 0.0, 0.0

    norm_pred = normalize_qa_answer(prediction)
    pred_tokens = _tokenize_for_f1(norm_pred)

    best_em = 0.0
    best_f1 = 0.0

    for gt in ground_truths:
        norm_gt = normalize_qa_answer(gt)
        if not norm_gt:
            continue
        em = 1.0 if norm_pred == norm_gt else 0.0
        best_em = max(best_em, em)

        gt_tokens = _tokenize_for_f1(norm_gt)
        if not pred_tokens or not gt_tokens:
            f1 = 0.0
        else:
            common = Counter(pred_tokens) & Counter(gt_tokens)
            num_same = sum(common.values())
            if num_same == 0:
                f1 = 0.0
            else:
                precision = num_same / len(pred_tokens)
                recall = num_same / len(gt_tokens)
                f1 = 2 * precision * recall / (precision + recall)
        best_f1 = max(best_f1, f1)

    return best_em, round(best_f1, 4)


class ResearchEnv(BaseAgentEnv):
    """环境 A：多跳 Deep Research + 安全计算推理环境。"""

    env_name = "research"
    domain = "deep_research"

    def __init__(
        self,
        retriever: BaseRetriever,
        default_top_k: int = 3,
        max_top_k: int = 8,
        max_passage_chars: int = 1800,
    ) -> None:
        self._retriever = retriever
        self._default_top_k = default_top_k
        self._max_top_k = max_top_k
        self._max_passage_chars = max_passage_chars
        self._current_task: TaskSpec | None = None
        self._read_docs: list[str] = []
        self._queries: list[str] = []

    @classmethod
    def from_jsonl(cls, corpus_path: str | Path, **kwargs: object) -> ResearchEnv:
        docs = load_jsonl_corpus(corpus_path)
        retriever = BM25Retriever(docs)
        return cls(retriever=retriever, **kwargs)  # type: ignore[arg-type]

    def domain_instruction(self) -> str:
        return (
            "你正在执行多跳信息检索与推理任务（Deep Research）。\n"
            "请先将复杂问题拆解为子问题，调用 `search` 查找相关文档，必要时调用 `read_passage` 阅读完整正文；"
            "涉及数值比较、差值或百分比计算时，优先使用 `python_calc` 确保零计算误差。\n"
            "最终在 `<answer>...</answer>` 中只给出简洁、精确的答案本体，不要添加多余寒暄。"
        )

    def tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="search",
                description="在本地离线知识库中按关键词或问题检索最相关的文档摘要列表。",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "检索关键词或短语"},
                        "top_k": {
                            "type": "integer",
                            "description": f"返回条数（1~{self._max_top_k}，默认 {self._default_top_k}）",
                            "default": self._default_top_k,
                        },
                    },
                    "required": ["query"],
                },
            ),
            ToolSpec(
                name="read_passage",
                description="按 doc_id 读取单篇文档的完整正文内容。",
                parameters={
                    "type": "object",
                    "properties": {
                        "doc_id": {"type": "string", "description": "由 search 返回的文档 ID"}
                    },
                    "required": ["doc_id"],
                },
            ),
            ToolSpec(
                name="python_calc",
                description=(
                    "安全数学计算器，支持四则运算、括号、round/sqrt/min/max/sum、"
                    "pct_change(old, new) 与 days_between('YYYY-MM-DD', 'YYYY-MM-DD')。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": "待求值的纯数学表达式，如 'pct_change(240, 360)' 或 '420000 / 168000'",
                        }
                    },
                    "required": ["expression"],
                },
            ),
        ]

    def reset(self, task: TaskSpec) -> str:
        self._current_task = task
        self._read_docs = []
        self._queries = []
        return task.prompt

    def execute_tool(self, call: ToolCall) -> ToolResult:
        if call.name == "search":
            return self._handle_search(call)
        if call.name == "read_passage":
            return self._handle_read_passage(call)
        if call.name == "python_calc":
            return self._handle_calc(call)
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            ok=False,
            error_code="UNKNOWN_TOOL",
            content=f"未知工具 '{call.name}'。可用工具: search, read_passage, python_calc。",
        )

    def _handle_search(self, call: ToolCall) -> ToolResult:
        query = call.arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                ok=False,
                error_code="INVALID_ARGUMENT",
                content="参数错误：'query' 必须为非空字符串。",
            )
        top_k = call.arguments.get("top_k", self._default_top_k)
        if not isinstance(top_k, int) or top_k < 1 or top_k > self._max_top_k:
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                ok=False,
                error_code="INVALID_ARGUMENT",
                content=f"参数错误：'top_k' 必须是 1 到 {self._max_top_k} 之间的整数。",
            )

        self._queries.append(query.strip())
        hits = self._retriever.search(query.strip(), top_k=top_k)
        payload = [hit.model_dump() for hit in hits]
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            ok=True,
            content=json.dumps(payload, ensure_ascii=False),
            metadata={"num_hits": len(hits)},
        )

    def _handle_read_passage(self, call: ToolCall) -> ToolResult:
        doc_id = call.arguments.get("doc_id")
        if not isinstance(doc_id, str) or not doc_id.strip():
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                ok=False,
                error_code="INVALID_ARGUMENT",
                content="参数错误：'doc_id' 必须为非空字符串。",
            )
        doc = self._retriever.get_document(doc_id.strip())
        if doc is None:
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                ok=False,
                error_code="DOC_NOT_FOUND",
                content=f"未找到文档 '{doc_id}'，请先调用 search 获取有效 doc_id。",
            )
        self._read_docs.append(doc.doc_id)
        text = doc.text[: self._max_passage_chars]
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            ok=True,
            content=json.dumps(
                {"doc_id": doc.doc_id, "title": doc.title, "text": text},
                ensure_ascii=False,
            ),
        )

    def _handle_calc(self, call: ToolCall) -> ToolResult:
        expr = call.arguments.get("expression")
        if not isinstance(expr, str) or not expr.strip():
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                ok=False,
                error_code="INVALID_ARGUMENT",
                content="参数错误：'expression' 必须为非空字符串。",
            )
        try:
            value = safe_eval_expression(expr)
        except (UnsafeExpressionError, ZeroDivisionError, ValueError, TypeError) as exc:
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                ok=False,
                error_code="CALC_ERROR",
                content=f"计算失败：{exc}",
            )
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            ok=True,
            content=json.dumps({"expression": expr, "result": value}, ensure_ascii=False),
        )

    def verify(self, final_answer: str | None) -> VerificationResult:
        if self._current_task is None:
            raise RuntimeError("必须先调用 reset(task) 再调用 verify()")

        gt = self._current_task.ground_truth
        answers = gt.get("answers", [])
        if isinstance(answers, str):
            answers = [answers]
        em, f1 = compute_em_f1(final_answer or "", list(answers))

        # 评分策略：默认以 EM 为硬通过标准；连续 reward 使用 0.5*EM + 0.5*F1（或任务自定义模式）
        score_mode = gt.get("score_mode", "em_f1_blend")
        if score_mode == "em_only":
            score = em
        else:
            score = round(0.5 * em + 0.5 * f1, 4)

        success = em >= 1.0 or (score_mode != "em_only" and f1 >= 0.85)
        return VerificationResult(
            success=success,
            score=score,
            metrics={"em": em, "f1": f1},
            details={
                "prediction": final_answer,
                "ground_truths": answers,
                "num_queries": len(self._queries),
                "read_docs": list(self._read_docs),
            },
        )

    def close(self) -> None:
        close_fn = getattr(self._retriever, "close", None)
        if callable(close_fn):
            close_fn()


def get_sample_research_tasks() -> list[TaskSpec]:
    """与 data/sample/mini_wiki_corpus.jsonl 配套的多跳种子任务（支持零下载单测与冒烟）。"""
    return [
        TaskSpec(
            task_id="research_multihop_01",
            env_name="research",
            domain="deep_research",
            split="dev",
            prompt=(
                "Aurora Observatory 的首席光学架构师后来担任主任的实验室位于哪座城市？"
                "这座城市与 Aurora Observatory 所在城市的人口相差多少？"
                "请只回答人口差值（整数）。"
            ),
            ground_truth={
                # Valenport (420000) vs Crestfall (168000) -> 252000
                "answers": ["252000", "252,000"],
                "score_mode": "em_only",
            },
            metadata={"hops": 3, "requires_calc": True},
        ),
        TaskSpec(
            task_id="research_multihop_02",
            env_name="research",
            domain="deep_research",
            split="dev",
            prompt=(
                "星辰实验室的核心算法负责人所主导的开源框架，其 2.0 版本相比 1.0 版本"
                "单机 8 卡吞吐提升了百分之多少？（例如回答 150%）"
            ),
            ground_truth={
                # (3000 - 1200) / 1200 * 100 = 150%
                "answers": ["150%", "150", "150.0%"],
                "score_mode": "em_only",
            },
            metadata={"hops": 2, "requires_calc": True, "lang": "zh"},
        ),
        TaskSpec(
            task_id="research_multihop_03",
            env_name="research",
            domain="deep_research",
            split="ood",
            prompt="DeepSeek-R1 所普及的 RL 算法最初是在哪篇论文中提出的？请直接写出论文/模型名。",
            ground_truth={
                "answers": ["DeepSeekMath", "DeepSeekMath paper"],
                "score_mode": "em_f1_blend",
            },
            metadata={"hops": 2, "requires_calc": False},
        ),
    ]
