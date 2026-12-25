from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from agent_posttrain.harness.memory_efficient_loss import (
    chunked_masked_ce_backward,
    chunked_masked_token_logprobs,
)


class _ToyBackbone(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False):
        h = torch.tanh(self.proj(self.embed(input_ids)))
        return SimpleNamespace(last_hidden_state=h)


class _ToyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 64, hidden_size: int = 16) -> None:
        super().__init__()
        self.model = _ToyBackbone(vocab_size, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        for p in self.lm_head.parameters():
            p.requires_grad = False

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
        h = self.model(input_ids, attention_mask=attention_mask).last_hidden_state
        return SimpleNamespace(logits=self.lm_head(h))


def test_chunked_masked_ce_matches_full_cross_entropy_exactly() -> None:
    torch.manual_seed(42)
    m_ref = _ToyCausalLM()
    m_opt = _ToyCausalLM()
    m_opt.load_state_dict(m_ref.state_dict())

    input_ids = torch.randint(0, 64, (1, 37))
    labels = input_ids.clone()
    labels[:, :10] = -100
    labels[:, 18:27] = -100

    # Reference full-vocab CE
    logits = m_ref(input_ids).logits[:, :-1, :].contiguous()
    ref_loss = F.cross_entropy(logits.view(-1, 64), labels[:, 1:].contiguous().view(-1), ignore_index=-100)
    (ref_loss * 0.25).backward()

    # Chunked masked CE (chunk_size=5 forces multiple chunks)
    opt_loss_val = chunked_masked_ce_backward(m_opt, input_ids, labels, loss_scale=0.25, chunk_size=5)

    assert abs(opt_loss_val - float(ref_loss.item())) < 1e-6
    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_opt.named_parameters()):
        assert n1 == n2
        if p1.requires_grad:
            assert p1.grad is not None and p2.grad is not None
            assert torch.allclose(p1.grad, p2.grad, atol=1e-6), f"Grad mismatch in {n1}"


def test_chunked_masked_ce_with_token_weights_and_trainable_lm_head() -> None:
    torch.manual_seed(7)
    m_ref = _ToyCausalLM()
    m_opt = _ToyCausalLM()
    # 同时开启 lm_head 可训练，验证分块反传对 lm_head 与 backbone 梯度同时严格等价
    for m in (m_ref, m_opt):
        for p in m.lm_head.parameters():
            p.requires_grad = True
    m_opt.load_state_dict(m_ref.state_dict())

    input_ids = torch.randint(0, 64, (1, 29))
    input_ids[0, 5] = 11
    input_ids[0, 17] = 12
    labels = input_ids.clone()
    labels[:, :3] = -100
    w_map = {11: 10.0, 12: 10.0}

    logits = m_ref(input_ids).logits[:, :-1, :].contiguous()
    s_labels = labels[:, 1:].contiguous()
    per_tok = F.cross_entropy(logits.view(-1, 64), s_labels.view(-1), ignore_index=-100, reduction="none")
    w = torch.where(s_labels.view(-1) == -100, torch.zeros_like(per_tok), torch.ones_like(per_tok))
    w = torch.where((s_labels.view(-1) == 11) | (s_labels.view(-1) == 12), torch.full_like(w, 10.0), w)
    ref_loss = (per_tok * w).sum() / w.sum()
    (ref_loss * 0.5).backward()

    opt_loss = chunked_masked_ce_backward(
        m_opt, input_ids, labels, loss_scale=0.5, chunk_size=4, token_weight_map=w_map
    )
    assert abs(opt_loss - float(ref_loss.item())) < 1e-5
    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_opt.named_parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5), f"Weighted grad mismatch in {n1}"


def test_chunked_masked_token_logprobs_matches_full_log_softmax_and_gradients() -> None:
    torch.manual_seed(123)
    m_ref = _ToyCausalLM()
    m_opt = _ToyCausalLM()
    m_opt.load_state_dict(m_ref.state_dict())

    input_ids = torch.randint(0, 64, (1, 31))
    shift_mask = torch.zeros((1, 30), dtype=torch.float32)
    shift_mask[:, 5:12] = 1.0
    shift_mask[:, 20:28] = 1.0
    weights = torch.randn((1, 30))

    # Reference
    logits = m_ref(input_ids).logits[:, :-1, :]
    ref_lp = F.log_softmax(logits.float(), dim=-1).gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    ref_obj = (ref_lp * shift_mask * weights).sum()
    ref_obj.backward()

    # Chunked
    opt_lp = chunked_masked_token_logprobs(m_opt, input_ids, shift_mask, grad_enabled=True, chunk_size=4)
    # Masked-out positions must be strictly 0
    assert torch.all(opt_lp[shift_mask == 0] == 0.0)
    assert torch.allclose(opt_lp[shift_mask > 0], ref_lp[shift_mask > 0], atol=1e-6)

    opt_obj = (opt_lp * shift_mask * weights).sum()
    opt_obj.backward()

    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_opt.named_parameters()):
        if p1.requires_grad:
            assert torch.allclose(p1.grad, p2.grad, atol=1e-6), f"Grad mismatch in {n1}"
