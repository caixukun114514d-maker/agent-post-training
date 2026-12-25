from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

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


@dataclass
class _EpisodeState:
    """单条多轮评测会话状态（同时驱动单条与同步多轮批量推理，保证 100% 逻辑同源）。"""

    task: TaskSpec
    env: BaseAgentEnv
    system_prompt: str
    user_prompt: str
    tools: list[Any]
    messages: list[dict[str, str]]
    steps: list[TrajectoryStep] = field(default_factory=list)
    seen_signatures: set[str] = field(default_factory=set)
    prior_had_error: bool = False
    final_answer: str | None = None
    terminated_reason: str = "max_turns_reached"
    done: bool = False
    closed: bool = False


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

    def _init_episode(self, env: BaseAgentEnv, task: TaskSpec) -> _EpisodeState:
        user_prompt = env.reset(task)
        tools = env.tools()
        system_prompt = render_system_prompt(
            domain_instruction=env.domain_instruction(),
            tools=tools,
            max_turns=self.max_turns,
        )
        # 与 Qwen2.5/Qwen3 ChatML 对齐：工具返回作为 user 消息承载 <tool_response> 块
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        return _EpisodeState(
            task=task,
            env=env,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            tools=tools,
            messages=messages,
        )

    def _apply_assistant_turn(
        self,
        state: _EpisodeState,
        turn_idx: int,
        assistant_raw: str,
    ) -> bool:
        """执行单轮助手输出解析与环境交互；返回 True 表示该会话已终止。"""
        parsed = parse_assistant_turn(
            assistant_raw,
            turn_idx=turn_idx,
            max_tool_calls=self.max_tool_calls_per_turn,
        )
        state.messages.append({"role": "assistant", "content": assistant_raw})

        # 分支 1：无工具调用且存在最终回答 -> 正常收尾
        if not parsed.has_tool_calls and parsed.has_answer:
            recovered = state.prior_had_error
            state.steps.append(
                TrajectoryStep(
                    turn_idx=turn_idx,
                    assistant_raw=assistant_raw,
                    parsed=parsed,
                    recovered_from_prior_error=recovered,
                )
            )
            state.final_answer = parsed.answer
            state.terminated_reason = "answered"
            state.done = True
            return True

        # 分支 2：存在可执行工具调用 -> 顺序执行并回收 observation
        if parsed.has_tool_calls:
            tool_results: list[ToolResult] = []
            dup_count = 0
            invalid_count = 0

            for call in parsed.tool_calls:
                sig = make_call_signature(call)
                if sig in state.seen_signatures:
                    dup_count += 1

                res = state.env.execute_tool(call)
                # 瞬态服务不可用属于可重试故障，不将签名记入已执行集合，避免误罚合规重试
                if res.error_code != "TRANSIENT_SERVICE_UNAVAILABLE":
                    state.seen_signatures.add(sig)
                if not res.ok and res.error_code in (
                    "UNKNOWN_TOOL",
                    "INVALID_ARGUMENT",
                    "SCHEMA_VALIDATION_ERROR",
                ):
                    invalid_count += 1
                tool_results.append(res)

            had_error = any(not r.ok for r in tool_results)
            recovered = state.prior_had_error and not had_error
            obs_text = format_tool_observation(
                tool_results,
                max_chars=self.max_observation_chars,
            )
            state.messages.append({"role": "user", "content": obs_text})

            state.steps.append(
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
            state.prior_had_error = had_error
            return False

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
        state.messages.append({"role": "user", "content": obs_text})
        state.steps.append(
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
        state.prior_had_error = True
        return False

    def _finalize_episode(self, state: _EpisodeState) -> Trajectory:
        verification = state.env.verify(state.final_answer)
        trajectory = Trajectory(
            task_id=state.task.task_id,
            env_name=state.env.env_name,
            domain=state.env.domain,
            split=state.task.split,
            system_prompt=state.system_prompt,
            user_prompt=state.user_prompt,
            tools=state.tools,
            steps=state.steps,
            final_answer=state.final_answer,
            terminated_reason=state.terminated_reason,
            verification=verification,
            metadata=dict(state.task.metadata),
        )
        trajectory.reward = compute_trajectory_reward(trajectory, config=self.reward_config)
        return trajectory

    def run_episode(
        self,
        env: BaseAgentEnv,
        task: TaskSpec,
        model: ModelBackend,
    ) -> Trajectory:
        state = self._init_episode(env, task)
        for turn_idx in range(self.max_turns):
            assistant_raw = model.generate(state.messages)
            if self._apply_assistant_turn(state, turn_idx, assistant_raw):
                break
        return self._finalize_episode(state)

    def run_episodes_batch(
        self,
        env_factory: Callable[[TaskSpec], BaseAgentEnv],
        tasks: list[TaskSpec],
        model: Any,
        *,
        on_episode_done: Callable[[Trajectory], None] | None = None,
    ) -> list[Trajectory]:
        """
        同步多轮批量 Rollout：
        - 每轮收集当前 chunk 中全部活跃会话的 messages，调用一次 model.generate_batch(...)
        - 与 run_episode() 共享完全相同的解析/工具执行/验真/奖励逻辑，保证结果 100% 等价
        - 任意会话提前结束后立即回收环境句柄并触发 on_episode_done 落盘，剩余会话继续以更小批次推进
        """
        if not tasks:
            return []

        states: list[_EpisodeState] = []
        trajectories: list[Trajectory | None] = [None] * len(tasks)
        try:
            for task in tasks:
                env = env_factory(task)
                try:
                    states.append(self._init_episode(env, task))
                except Exception:
                    env.close()
                    raise

            active_indices = list(range(len(states)))
            for turn_idx in range(self.max_turns):
                if not active_indices:
                    break
                batch_messages = [states[i].messages for i in active_indices]
                batch_replies = model.generate_batch(batch_messages)
                if len(batch_replies) != len(active_indices):
                    raise RuntimeError(
                        f"generate_batch 返回数量不匹配：期望 {len(active_indices)}，实际 {len(batch_replies)}"
                    )

                next_active: list[int] = []
                for idx, reply in zip(active_indices, batch_replies):
                    state = states[idx]
                    finished = self._apply_assistant_turn(state, turn_idx, reply)
                    if finished:
                        try:
                            traj = self._finalize_episode(state)
                        finally:
                            state.env.close()
                            state.closed = True
                        trajectories[idx] = traj
                        if on_episode_done is not None:
                            on_episode_done(traj)
                    else:
                        next_active.append(idx)
                active_indices = next_active

            # 达到 max_turns 仍未回答的会话在此统一收尾落盘
            for idx in active_indices:
                state = states[idx]
                try:
                    traj = self._finalize_episode(state)
                finally:
                    state.env.close()
                    state.closed = True
                trajectories[idx] = traj
                if on_episode_done is not None:
                    on_episode_done(traj)
        finally:
            for state in states:
                if not state.closed:
                    try:
                        state.env.close()
                    finally:
                        state.closed = True

        return [t for t in trajectories if t is not None]
