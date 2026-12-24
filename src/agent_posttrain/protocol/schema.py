from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ParseIssue(str, Enum):
    """助手单轮输出的格式诊断标签，用于 Phase 1 评测报表与 Phase 3 Format Reward。"""

    EMPTY_OUTPUT = "empty_output"
    MISSING_THINK = "missing_think"
    EMPTY_THINK = "empty_think"
    INVALID_TOOL_JSON = "invalid_tool_json"
    INVALID_TOOL_STRUCTURE = "invalid_tool_structure"
    TOO_MANY_TOOL_CALLS = "too_many_tool_calls"
    EMPTY_ANSWER = "empty_answer"
    MIXED_TOOL_AND_ANSWER = "mixed_tool_and_answer"
    NO_ACTION_OR_ANSWER = "no_action_or_answer"


class ToolSpec(BaseModel):
    """统一工具声明（兼容 OpenAI Function Calling / Qwen2.5 Hermes 风格）。"""

    name: str
    description: str
    parameters: dict[str, Any] = Field(default_factory=dict)

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolCall(BaseModel):
    """解析后的单次工具调用。"""

    call_id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_text: str = ""


class ToolResult(BaseModel):
    """环境执行单次工具后的返回结果。"""

    call_id: str
    name: str
    ok: bool
    content: str
    error_code: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ParsedTurn(BaseModel):
    """单轮模型输出的解析与格式诊断结果。"""

    raw_text: str
    think: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    answer: str | None = None
    issues: list[ParseIssue] = Field(default_factory=list)

    @property
    def is_format_valid(self) -> bool:
        return len(self.issues) == 0

    @property
    def has_tool_calls(self) -> bool:
        return len(self.tool_calls) > 0

    @property
    def has_answer(self) -> bool:
        return self.answer is not None and len(self.answer.strip()) > 0


class TrajectoryStep(BaseModel):
    """单轮交互快照，完整保留用于 SFT 导出、Badcase 复盘与 RL 奖励计算。"""

    turn_idx: int
    assistant_raw: str
    parsed: ParsedTurn
    tool_results: list[ToolResult] = Field(default_factory=list)
    observation_text: str | None = None
    duplicate_calls: int = 0
    invalid_calls: int = 0
    had_tool_error: bool = False
    recovered_from_prior_error: bool = False


class VerificationResult(BaseModel):
    """环境终态/答案的可验证评分结果。"""

    success: bool
    score: float = Field(ge=0.0, le=1.0)
    metrics: dict[str, float] = Field(default_factory=dict)
    details: dict[str, Any] = Field(default_factory=dict)


class RewardBreakdown(BaseModel):
    """分层可验证奖励拆解（对齐 Phase 1 诊断与 Phase 3 GRPO Reward Function）。"""

    total: float
    outcome: float
    format_score: float
    efficiency_penalty: float = 0.0
    invalid_penalty: float = 0.0
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class Trajectory(BaseModel):
    """一条完整的多轮 Agent Rollout 轨迹。"""

    task_id: str
    env_name: str
    domain: str
    split: str = "dev"
    system_prompt: str
    user_prompt: str
    tools: list[ToolSpec] = Field(default_factory=list)
    steps: list[TrajectoryStep] = Field(default_factory=list)
    final_answer: str | None = None
    terminated_reason: str = "unknown"
    verification: VerificationResult | None = None
    reward: RewardBreakdown | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
