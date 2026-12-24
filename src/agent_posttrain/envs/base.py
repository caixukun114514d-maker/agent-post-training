from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field

from agent_posttrain.protocol.schema import ToolCall, ToolResult, ToolSpec, VerificationResult


class TaskSpec(BaseModel):
    """跨环境统一任务描述（用于 Eval Harness、数据合成与 RL Rollout）。"""

    task_id: str
    env_name: str
    domain: str
    split: str = "dev"
    prompt: str
    ground_truth: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class BaseAgentEnv(ABC):
    """所有可验证多轮 Agent 环境的统一抽象接口。"""

    env_name: str
    domain: str

    @abstractmethod
    def domain_instruction(self) -> str:
        """返回注入 system prompt 的领域说明。"""

    @abstractmethod
    def tools(self) -> list[ToolSpec]:
        """返回当前环境暴露给模型的全部工具 Schema。"""

    @abstractmethod
    def reset(self, task: TaskSpec) -> str:
        """绑定新任务并彻底重置环境状态，返回首轮 user prompt。"""

    @abstractmethod
    def execute_tool(self, call: ToolCall) -> ToolResult:
        """执行单次工具调用。必须捕获参数/业务异常并结构化返回，不得崩溃。"""

    @abstractmethod
    def verify(self, final_answer: str | None) -> VerificationResult:
        """基于任务终态或最终回答执行确定性可验证评分。"""

    def close(self) -> None:
        """释放数据库连接或网络句柄。"""
