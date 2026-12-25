"""
面向 12GB 单卡 + 大词表模型（如 Qwen3 vocab=151,936）的显存优化精确损失与对数概率计算：
- 标准 `model(input_ids).logits` + `F.cross_entropy` 在 seq=2800、fp32 lm_head 下单次需 5–7 GB 瞬态显存，
  在 RTX 5070 12GB 上极易触发 Windows WDDM 共享显存换页（降速 5–10x）甚至 OOM。
- 本模块直接从 Transformer backbone 提取 `last_hidden_state`（仅 ~29 MB），仅对有效监督位置按 chunk（默认 256 token）
  投影 `lm_head`，数学上与全词表计算严格等价，峰值显存直降 6 GB+。
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _unwrap_backbone_and_lm_head(model: Any) -> tuple[Any, Any]:
    """兼容原生 HuggingFace CausalLM 与 PEFT PeftModel，提取带 LoRA 层的 Transformer 主干与 lm_head。"""
    causal = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = getattr(causal, "model", None) or getattr(causal, "transformer", None)
    lm_head = causal.get_output_embeddings() if hasattr(causal, "get_output_embeddings") else getattr(causal, "lm_head", None)
    if backbone is None or lm_head is None:
        raise ValueError(f"无法从 {type(model).__name__} 提取 Transformer backbone 与 lm_head")
    return backbone, lm_head


def chunked_masked_ce_backward(
    model: Any,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    loss_scale: float = 1.0,
    chunk_size: int = 256,
    token_weight_map: dict[int, float] | None = None,
) -> float:
    """
    分块 `lm_head` 交叉熵前向 + 精确反传（用于 SFT，兼容 Observation Masking 与全序列 NoMask 消融）：
    1. Backbone 带梯度前向得到 `shift_h`（仅 ~29 MB）
    2. 对 `shift_labels != -100` 的有效 token 切片为独立叶节点 `h_act_leaf`，分 chunk 投影 `lm_head` 算 CE 并反传到 `h_act_leaf.grad`
       （每 chunk 峰值显存 <= 155 MB，chunk 结束即释放；同时支持 `lm_head` LoRA 梯度累积）
    3. 支持可选 `token_weight_map`（如对 Non-Thinking 基座中被强抑制的 `<think>`/`</think>` 协议控制标签适度加权，防止被 99% 常规文本梯度淹没）
    4. 一次性将 `h_act_leaf.grad` 散回 `shift_h.backward(grad_shift_h)`，梯度与全词表加权交叉熵数学等价。
    返回未缩放的平均交叉熵标量值（float）。
    """
    backbone, lm_head = _unwrap_backbone_and_lm_head(model)
    attention_mask = torch.ones_like(input_ids)
    out = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    hidden = out.last_hidden_state  # [B, L, H]

    shift_h = hidden[:, :-1, :]
    shift_labels = labels[:, 1:]
    active = shift_labels != -100
    n_active = int(active.sum().item())
    if n_active == 0:
        return 0.0

    h_act_detached = shift_h[active].detach().requires_grad_(True)  # [N_act, H]
    y_act = shift_labels[active]  # [N_act]
    lm_dtype = lm_head.weight.dtype

    if token_weight_map:
        w_act = torch.ones(n_active, dtype=torch.float32, device=y_act.device)
        for tid, w_val in token_weight_map.items():
            if w_val != 1.0:
                w_act = torch.where(y_act == int(tid), torch.full_like(w_act, float(w_val)), w_act)
        weight_denom = float(w_act.sum().item())
    else:
        w_act = None
        weight_denom = float(n_active)

    total_loss_val = 0.0
    for start in range(0, n_active, chunk_size):
        end = min(start + chunk_size, n_active)
        h_chunk = h_act_detached[start:end]
        y_chunk = y_act[start:end]
        logits_chunk = lm_head(h_chunk.to(lm_dtype)).float()
        if w_act is not None:
            per_tok = F.cross_entropy(logits_chunk, y_chunk, reduction="none")
            loss_chunk = (per_tok * w_act[start:end]).sum() / weight_denom
        else:
            loss_chunk = F.cross_entropy(logits_chunk, y_chunk, reduction="sum") / weight_denom
        total_loss_val += float(loss_chunk.detach().item())
        (loss_chunk * float(loss_scale)).backward()
        del logits_chunk, loss_chunk

    grad_shift_h = torch.zeros_like(shift_h)
    grad_shift_h[active] = h_act_detached.grad.to(shift_h.dtype)
    shift_h.backward(grad_shift_h)
    return total_loss_val


def chunked_masked_token_logprobs(
    model: Any,
    input_ids: torch.Tensor,
    shift_mask: torch.Tensor,
    *,
    grad_enabled: bool = True,
    chunk_size: int = 256,
) -> torch.Tensor:
    """
    显存高效计算整条序列的 token 级对数概率 `[B, L-1]`（用于 SimPO 与五大 RLVR 算法）：
    - 仅对 `shift_mask > 0` 的 assistant token 位置分 chunk 执行 `lm_head + log_softmax + gather`
    - `grad_enabled=True` 时对每个 chunk 使用非重入梯度检查点，瞬态 logits 显存 <= 155 MB，
      同时无缝支持后续 SimPO / GRPO / Dr.GRPO / DAPO / GSPO / GiGPO 任意损失反传
    - `shift_mask == 0` 的位置（如 `<tool_response>` 观测）严格填 0.0，零显存且零梯度
    """
    backbone, lm_head = _unwrap_backbone_and_lm_head(model)
    attention_mask = torch.ones_like(input_ids)
    ctx = torch.enable_grad() if grad_enabled else torch.no_grad()

    with ctx:
        out = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        shift_h = out.last_hidden_state[:, :-1, :]  # [B, L-1, H]
        target = input_ids[:, 1:]  # [B, L-1]
        active = shift_mask > 0

        if not bool(active.any().item()):
            return torch.zeros(target.shape, dtype=torch.float32, device=input_ids.device)

        h_act = shift_h[active]  # [N_act, H]
        y_act = target[active]  # [N_act]
        n_active = h_act.shape[0]
        lm_dtype = lm_head.weight.dtype

        def _chunk_lp_fn(h_c: torch.Tensor, y_c: torch.Tensor) -> torch.Tensor:
            logits_c = lm_head(h_c.to(lm_dtype)).float()
            lp_c = F.log_softmax(logits_c, dim=-1)
            return lp_c.gather(-1, y_c.unsqueeze(-1)).squeeze(-1)

        lp_chunks: list[torch.Tensor] = []
        for start in range(0, n_active, chunk_size):
            end = min(start + chunk_size, n_active)
            h_c = h_act[start:end]
            y_c = y_act[start:end]
            if grad_enabled:
                lp_c = checkpoint(_chunk_lp_fn, h_c, y_c, use_reentrant=False)
            else:
                lp_c = _chunk_lp_fn(h_c, y_c)
            lp_chunks.append(lp_c)

        act_lps = torch.cat(lp_chunks, dim=0)
        full_lps = torch.zeros(target.shape, dtype=torch.float32, device=input_ids.device)
        full_lps[active] = act_lps
        return full_lps
