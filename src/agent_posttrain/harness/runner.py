from __future__ import annotations

import json
from typing import Protocol

from agent_posttrain.envs.base import BaseAgentEnv, TaskSpec
from agent_posttrain.protocol.parser import (
    format_tool_observation,
    make_call_signature,
    parse_assistant_turn,
    render_system_prompt,
)
from agent_posttrain.protocol.schema import ToolResult, Trajectory, TrajectoryStep
from agent_posttrain.rewards.verifiable import RewardConfig, compute_trajectory_reward


class ModelBackend(Protocol):
    """统一推理后端协议：可插拔本地 Mock、OpenAI 兼容 API、vLLM 或 Transformers 模型。"""

    def generate(self, messages: list[dict[str, str]]) -> str: ...


class ScriptedMockBackend:
    """按预设轮次输出助手文本的 Mock 后端，用于确定性单测与零算力管线冒烟验证。"""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self._cursor = 0

    def generate(self, messages: list[dict[str, str]]) -> str:
        if self._cursor >= len(self._responses):
            return "<think>无更多预设响应，结束回答。</think>\n<answer></answer>"
        text = self._responses[self._cursor]
        self._cursor += 1
        return text


class AgentRunner:
    """统一多轮 Agent Rollout 引擎（同时服务于 Phase 1 评测、Phase 2 轨迹采样与本地调试）。"""

    def __init__(
        self,
        max_turns: int = 8,
        max_tool_calls_per_turn: int = 3,
        max_observation_chars: int = 2500,
        reward_config: RewardConfig | None = None,
    ) -> None:
        self.max_turns = max_turns
        self.max_tool_calls_per_turn = max_tool_calls_per_turn
        self.max_observation_chars = max_observation_chars
        self.reward_config = reward_config or RewardConfig()

    def run_episode(
        self,
        env: BaseAgentEnv,
        task: TaskSpec,
        model: ModelBackend,
    ) -> Trajectory:
        user_prompt = env.reset(task)
        tools = env.tools()
        system_prompt = render_system_prompt(
            domain_instruction=env.domain_instruction(),
            tools=tools,
            max_turns=self.max_turns,
        )

        # 与 Qwen2.5 ChatML 对齐：工具返回作为 user 消息承载 <tool_response> 块
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        steps: list[TrajectoryStep] = []
        seen_signatures: set[str] = set()
        prior_had_error = False
        final_answer: str | None = None
        terminated_reason = "max_turns_reached"

        for turn_idx in range(self.max_turns):
            assistant_raw = model.generate(messages)
            parsed = parse_assistant_turn(
                assistant_raw,
                turn_idx=turn_idx,
                max_tool_calls=self.max_tool_calls_per_turn,
            )
            messages.append({"role": "assistant", "content": assistant_raw})

            # 分支 1：无工具调用且存在最终回答 -> 正常收尾
            if not parsed.has_tool_calls and parsed.has_answer:
                recovered = prior_had_error
                steps.append(
                    TrajectoryStep(
                        turn_idx=turn_idx,
                        assistant_raw=assistant_raw,
                        parsed=parsed,
                        recovered_from_prior_error=recovered,
                    )
                )
                final_answer = parsed.answer
                terminated_reason = "answered"
                break

            # 分支 2：存在可执行工具调用 -> 顺序执行并回收 observation
            if parsed.has_tool_calls:
                tool_results: list[ToolResult] = []
                dup_count = 0
                invalid_count = 0

                for call in parsed.tool_calls:
                    sig = make_call_signature(call)
                    if sig in seen_signatures:
                        dup_count += 1

                    res = env.execute_tool(call)
                    # 瞬态服务不可用属于可重试故障，不将签名记入已执行集合，避免误罚合规重试
                    if res.error_code != "TRANSIENT_SERVICE_UNAVAILABLE":
                        seen_signatures.add(sig)
                    if not res.ok and res.error_code in (
                        "UNKNOWN_TOOL",
                        "INVALID_ARGUMENT",
                        "SCHEMA_VALIDATION_ERROR",
                    ):
                        invalid_count += 1
                    tool_results.append(res)

                had_error = any(not r.ok for r in tool_results)
                recovered = prior_had_error and not had_error
                obs_text = format_tool_observation(
                    tool_results,
                    max_chars=self.max_observation_chars,
                )
                messages.append({"role": "user", "content": obs_text})

                steps.append(
                    TrajectoryStep(
                        turn_idx=turn_idx,
                        assistant_raw=assistant_raw,
                        parsed=parsed,
                        tool_results=tool_results,
                        observation_text=obs_text,
                        duplicate_calls=dup_count,
                        invalid_calls=invalid_count,
                        had_tool_error=had_error,
                        recovered_from_prior_error=recovered,
                    )
                )
                prior_had_error = had_error
                continue

            # 分支 3：既无有效工具调用也无有效回答（常见于格式解析报错）-> 反馈格式纠错观测
            format_feedback = ToolResult(
                call_id=f"t{turn_idx}_fmt",
                name="protocol_validator",
                ok=False,
                error_code="FORMAT_ERROR",
                content=json.dumps(
                    {
                        "message": "输出未包含合法的 <tool_call> 或 <answer> 块，请按协议修正格式后继续。",
                        "issues": [issue.value for issue in parsed.issues],
                    },
                    ensure_ascii=False,
                ),
            )
            obs_text = format_tool_observation([format_feedback], max_chars=self.max_observation_chars)
            messages.append({"role": "user", "content": obs_text})
            steps.append(
                TrajectoryStep(
                    turn_idx=turn_idx,
                    assistant_raw=assistant_raw,
                    parsed=parsed,
                    tool_results=[format_feedback],
                    observation_text=obs_text,
                    invalid_calls=1,
                    had_tool_error=True,
                    recovered_from_prior_error=False,
                )
            )
            prior_had_error = True

        verification = env.verify(final_answer)
        trajectory = Trajectory(
            task_id=task.task_id,
            env_name=env.env_name,
            domain=env.domain,
            split=task.split,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            tools=tools,
            steps=steps,
            final_answer=final_answer,
            terminated_reason=terminated_reason,
            verification=verification,
            metadata=dict(task.metadata),
        )
        trajectory.reward = compute_trajectory_reward(trajectory, config=self.reward_config)
        return trajectory
