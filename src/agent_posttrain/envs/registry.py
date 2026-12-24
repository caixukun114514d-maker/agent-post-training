from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import BaseAgentEnv
from .research.env import ResearchEnv
from .tool_sandbox.env import ToolSandboxEnv


def create_env(env_name: str, **kwargs: Any) -> BaseAgentEnv:
    """
    统一环境工厂：
    - 'research': 环境 A（Deep Research 离线检索 + 安全计算）
    - 'tool_sandbox': 环境 B（SQLite 多轮业务状态沙箱）
    - 预留 'bfcl_v3': Phase 1 接入第三方 BFCL v3 Multi-Turn 评测适配器
    """
    if env_name == "research":
        if "retriever" in kwargs:
            return ResearchEnv(**kwargs)
        corpus_path = kwargs.pop("corpus_path", None)
        if corpus_path is None:
            default_corpus = Path(__file__).resolve().parents[3] / "data" / "sample" / "mini_wiki_corpus.jsonl"
            corpus_path = default_corpus
        return ResearchEnv.from_jsonl(corpus_path, **kwargs)

    if env_name == "tool_sandbox":
        return ToolSandboxEnv(**kwargs)

    if env_name == "bfcl_v3":
        raise NotImplementedError(
            "BFCL v3 Multi-Turn 适配器将在 Phase 1 评测基线阶段接入（已预留注册入口）。"
        )

    raise ValueError(f"未知环境名: '{env_name}'。已注册环境: research, tool_sandbox")
