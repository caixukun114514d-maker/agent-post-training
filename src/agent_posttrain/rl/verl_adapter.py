"""
Phase 3 `verl` / 本地在线多轮 RL 通用异步/同步 Rollout 适配器（MultiTurnRolloutAdapter）：
- 复用 Phase 0 统一协议、双域沙箱（ResearchEnv / ToolSandboxEnv）与分层 Verifiable Reward，零 Train-Test Skew
- 逐轮交互，明确标注每段 token 的 `response_mask`（assistant=1, `<tool_response>` 观测=0）
- 提取确定性步级状态锚点（`extract_step_anchor_key`），原生支持 GiGPO 步级优势分组
- 严格生命周期管理：每条轨迹结束/异常均保证 `env.close()` 零 SQLite / HTTP 句柄泄漏
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from agent_posttrain.envs import create_env
from agent_posttrain.envs.base import BaseAgentEnv, TaskSpec
from agent_posttrain.protocol.parser import (
    format_tool_observation,
    make_call_signature,
    parse_assistant_turn,
    render_system_prompt,
)
from agent_posttrain.protocol.schema import ToolResult, Trajectory, TrajectoryStep
from agent_posttrain.rewards.verifiable import RewardConfig, compute_trajectory_reward


def extract_step_anchor_key(
    turn_idx: int,
    prior_observation: str | None,
    tool_names_so_far: list[str],
) -> str:
    """
    为 GiGPO (NeurIPS 2025) 构造确定性步级状态锚点哈希：
    同一任务在相同轮次、经历相同工具序列且收到一致环境反馈前缀时，共享同一状态锚点，
    允许不同轨迹在该步之后分叉并计算微观 Step-Level 组内相对优势。
    """
    obs_norm = (prior_observation or "INIT").strip()[:300]
    raw = f"t={turn_idx}|tools={','.join(tool_names_so_far)}|obs={obs_norm}"
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
    return f"t{turn_idx}_{digest}"


@dataclass
class RolloutSession:
    """单条多轮 RL Rollout 轨迹会话状态（对应 verl 多轮 AgentLoop 的单实例）。"""

    task: TaskSpec
    env: BaseAgentEnv
    system_prompt: str
    max_turns: int
    max_tool_calls_per_turn: int
    max_observation_chars: int
    reward_config: RewardConfig
    messages: list[dict[str, str]] = field(default_factory=list)
    steps: list[TrajectoryStep] = field(default_factory=list)
    step_anchors: list[str] = field(default_factory=list)
    seen_signatures: set[str] = field(default_factory=set)
    tool_history: list[str] = field(default_factory=list)
    prior_observation: str | None = None
    prior_had_error: bool = False
    final_answer: str | None = None
    terminated_reason: str = "max_turns_reached"
    done: bool = False
    closed: bool = False

    def step(self, assistant_raw: str) -> dict[str, Any]:
        """
        接收策略模型本轮生成的 assistant 文本，在沙箱执行工具并返回下一步观测与完成标记：
        - 返回 `observation`（`None` 表示已结束）
        - 返回 `observation_loss_mask=0`，显式提醒训练引擎绝不对该段观测反传梯度
        """
        if self.done:
            raise RuntimeError("该 RolloutSession 已结束，禁止继续 step()")

        turn_idx = len(self.steps)
        anchor = extract_step_anchor_key(turn_idx, self.prior_observation, self.tool_history)
        self.step_anchors.append(anchor)

        parsed = parse_assistant_turn(
            assistant_raw,
            turn_idx=turn_idx,
            max_tool_calls=self.max_tool_calls_per_turn,
        )
        self.messages.append({"role": "assistant", "content": assistant_raw})

        # 分支 1：正常产出最终答案
        if not parsed.has_tool_calls and parsed.has_answer:
            self.steps.append(
                TrajectoryStep(
                    turn_idx=turn_idx,
                    assistant_raw=assistant_raw,
                    parsed=parsed,
                    recovered_from_prior_error=self.prior_had_error,
                )
            )
            self.final_answer = parsed.answer
            self.terminated_reason = "answered"
            self.done = True
            return {
                "done": True,
                "observation": None,
                "observation_loss_mask": 0,
                "anchor_key": anchor,
                "turn_idx": turn_idx,
            }

        # 分支 2：执行工具调用
        if parsed.has_tool_calls:
            tool_results: list[ToolResult] = []
            dup_count = 0
            invalid_count = 0
            for call in parsed.tool_calls:
                sig = make_call_signature(call)
                if sig in self.seen_signatures:
                    dup_count += 1
                res = self.env.execute_tool(call)
                self.tool_history.append(call.name)
                if res.error_code != "TRANSIENT_SERVICE_UNAVAILABLE":
                    self.seen_signatures.add(sig)
                if not res.ok and res.error_code in (
                    "UNKNOWN_TOOL",
                    "INVALID_ARGUMENT",
                    "SCHEMA_VALIDATION_ERROR",
                ):
                    invalid_count += 1
                tool_results.append(res)

            had_error = any(not r.ok for r in tool_results)
            recovered = self.prior_had_error and not had_error
            obs_text = format_tool_observation(tool_results, max_chars=self.max_observation_chars)
            self.messages.append({"role": "user", "content": obs_text})
            self.steps.append(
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
            self.prior_had_error = had_error
            self.prior_observation = obs_text
        else:
            # 分支 3：无合法工具也无答案 -> 反馈格式校验错误
            format_fb = ToolResult(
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
            obs_text = format_tool_observation([format_fb], max_chars=self.max_observation_chars)
            self.messages.append({"role": "user", "content": obs_text})
            self.steps.append(
                TrajectoryStep(
                    turn_idx=turn_idx,
                    assistant_raw=assistant_raw,
                    parsed=parsed,
                    tool_results=[format_fb],
                    observation_text=obs_text,
                    invalid_calls=1,
                    had_tool_error=True,
                )
            )
            self.prior_had_error = True
            self.prior_observation = obs_text

        if len(self.steps) >= self.max_turns:
            self.done = True
            self.terminated_reason = "max_turns_reached"

        return {
            "done": self.done,
            "observation": None if self.done else obs_text,
            "observation_loss_mask": 0,
            "anchor_key": anchor,
            "turn_idx": turn_idx,
        }

    def finalize(self) -> Trajectory:
        """回合结束：执行确定性 Verifier + 计算分层 Reward + 立即释放环境句柄。"""
        try:
            verification = self.env.verify(self.final_answer)
            traj = Trajectory(
                task_id=self.task.task_id,
                env_name=self.env.env_name,
                domain=self.env.domain,
                split=self.task.split,
                system_prompt=self.system_prompt,
                user_prompt=self.task.prompt,
                tools=self.env.tools(),
                steps=self.steps,
                final_answer=self.final_answer,
                terminated_reason=self.terminated_reason,
                verification=verification,
                metadata={
                    **self.task.metadata,
                    "step_anchors": list(self.step_anchors),
                },
            )
            traj.reward = compute_trajectory_reward(traj, self.reward_config)
            return traj
        finally:
            self.close()

    def close(self) -> None:
        if not self.closed:
            self.env.close()
            self.closed = True


class MultiTurnRolloutAdapter:
    """
    面向 `verl` 多轮 Tool-Use 与本地在线 RL 的环境工厂适配器：
    每次 `start_session(task)` 返回完全隔离的 `RolloutSession`，支持 64+ 并发无串库。
    """

    def __init__(
        self,
        *,
        env_kwargs_by_name: dict[str, dict[str, Any]] | None = None,
        max_turns: int = 8,
        max_tool_calls_per_turn: int = 3,
        max_observation_chars: int = 2500,
        reward_config: RewardConfig | None = None,
    ) -> None:
        self.env_kwargs_by_name = env_kwargs_by_name or {}
        self.max_turns = max_turns
        self.max_tool_calls_per_turn = max_tool_calls_per_turn
        self.max_observation_chars = max_observation_chars
        self.reward_config = reward_config or RewardConfig()

    def start_session(self, task: TaskSpec) -> RolloutSession:
        env_kwargs = dict(self.env_kwargs_by_name.get(task.env_name, {}))
        env = create_env(task.env_name, **env_kwargs)
        env.reset(task)
        sys_prompt = render_system_prompt(
            domain_instruction=env.domain_instruction(),
            tools=env.tools(),
            max_turns=self.max_turns,
        )
        return RolloutSession(
            task=task,
            env=env,
            system_prompt=sys_prompt,
            max_turns=self.max_turns,
            max_tool_calls_per_turn=self.max_tool_calls_per_turn,
            max_observation_chars=self.max_observation_chars,
            reward_config=self.reward_config,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": task.prompt},
            ],
        )
