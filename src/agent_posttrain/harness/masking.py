from __future__ import annotations

from collections.abc import Callable
from typing import Any

from agent_posttrain.protocol.schema import Trajectory


def trajectory_to_messages(
    trajectory: Trajectory,
    tool_role: str = "tool",
) -> list[dict[str, Any]]:
    """
    将多轮轨迹转为标准 Chat Messages，并附带显式 `loss_mask` 角色标注：
    - system / user / tool (环境 observation) -> loss_mask = 0（严禁计入梯度）
    - assistant (模型自身推理、工具调用、最终答案) -> loss_mask = 1
    """
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": trajectory.system_prompt, "loss_mask": 0},
        {"role": "user", "content": trajectory.user_prompt, "loss_mask": 0},
    ]

    for step in trajectory.steps:
        messages.append(
            {
                "role": "assistant",
                "content": step.assistant_raw,
                "loss_mask": 1,
            }
        )
        if step.observation_text is not None:
            messages.append(
                {
                    "role": tool_role,
                    "content": step.observation_text,
                    "loss_mask": 0,
                }
            )

    return messages


def trajectory_to_sft_record(
    trajectory: Trajectory,
    *,
    tool_role: str = "tool",
) -> dict[str, Any]:
    """
    导出可直接用于 LLaMA-Factory / ms-swift / 自定义训练脚本的 SFT 样本记录。
    注意：
    - 默认 `tool_role="tool"` 保持语义清晰与历史测试兼容；
    - 当观测文本已显式包含 `<tool_response>...</tool_response>` 并喂给 Qwen2.5/Qwen3 的
      `apply_chat_template` / `LLaMA-Factory(qwen3_nothink)` 时，推荐导出 `tool_role="user"`，
      彻底避免模板对 `role="tool"` 二次自动包裹导致双重 `<tool_response>` 嵌套，同时保持观测全被 mask（-100）。
    """
    messages = [
        {"role": m["role"], "content": m["content"]}
        for m in trajectory_to_messages(trajectory, tool_role=tool_role)
    ]
    return {
        "task_id": trajectory.task_id,
        "env_name": trajectory.env_name,
        "domain": trajectory.domain,
        "split": trajectory.split,
        "messages": messages,
        "reward_total": trajectory.reward.total if trajectory.reward else None,
        "success": trajectory.verification.success if trajectory.verification else None,
    }


def messages_to_qwen_token_loss_mask(
    messages: list[dict[str, Any]],
    tokenize_fn: Callable[[str], list[int]],
) -> tuple[list[int], list[int]]:
    """
    将标准多轮 messages 列表按 Qwen2.5 / Qwen3 ChatML 模板拼接为完整序列，并生成 token 级 `loss_mask`：
    - 仅 assistant 回复正文（含终止 `<|im_end|>\\n`）对应 loss_mask = 1
    - system / user / tool / observation 以及 `<|im_start|>role\\n` 头部全部为 0
    """
    input_ids: list[int] = []
    loss_mask: list[int] = []

    for msg in messages:
        role = str(msg["role"])
        content = str(msg["content"])
        chatml_role = "user" if role in {"tool", "observation"} else role
        header_ids = tokenize_fn(f"<|im_start|>{chatml_role}\n")
        body_ids = tokenize_fn(f"{content}<|im_end|>\n")

        input_ids.extend(header_ids)
        loss_mask.extend([0] * len(header_ids))

        explicit_mask = msg.get("loss_mask")
        is_supervised = (explicit_mask == 1) if explicit_mask is not None else (role == "assistant")
        mask_val = 1 if is_supervised else 0
        input_ids.extend(body_ids)
        loss_mask.extend([mask_val] * len(body_ids))

    return input_ids, loss_mask


def build_qwen_token_loss_mask(
    trajectory: Trajectory,
    tokenize_fn: Callable[[str], list[int]],
) -> tuple[list[int], list[int]]:
    """
    按 Qwen2.5 / Qwen3 ChatML 模板拼接完整序列，并生成 token 级 `loss_mask`。
    可注入任意 `tokenize_fn`（本地单测用轻量分词器，训练端直接传 HuggingFace tokenizer.encode）。
    """
    messages = trajectory_to_messages(trajectory, tool_role="tool")
    return messages_to_qwen_token_loss_mask(messages, tokenize_fn)
