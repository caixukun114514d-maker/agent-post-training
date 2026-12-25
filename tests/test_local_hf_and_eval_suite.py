from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from agent_posttrain.backends.local_hf import (
    LocalTransformersBackend,
    LocalTransformersConfig,
    _is_native_bf16_supported,
    _maybe_clear_cuda_cache,
    _resolve_attn_implementation,
    _resolve_torch_dtype,
    _untie_lm_head_if_needed,
)
from agent_posttrain.backends.openai_compat import BackendStats


def _load_eval_suite_module() -> Any:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_model_eval_suite.py"
    spec = importlib.util.spec_from_file_location("run_model_eval_suite_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_fake_torch(
    *,
    cuda_available: bool,
    emulated_bf16: bool = True,
    native_bf16: bool = True,
    major: int = 8,
    legacy_bf16_sig: bool = False,
    total_memory_gb: float = 24.0,
    reserved_gb: float = 10.0,
    has_sdpa: bool = True,
) -> tuple[Any, dict[str, int]]:
    calls = {"empty_cache": 0}

    if legacy_bf16_sig:
        def is_bf16_supported() -> bool:
            return emulated_bf16
    else:
        def is_bf16_supported(including_emulation: bool = True) -> bool:
            return emulated_bf16 if including_emulation else native_bf16

    def empty_cache() -> None:
        calls["empty_cache"] += 1

    cuda_ns = SimpleNamespace(
        is_available=lambda: cuda_available,
        is_bf16_supported=is_bf16_supported,
        current_device=lambda: 0,
        get_device_properties=lambda idx=0: SimpleNamespace(
            major=major,
            total_memory=int(total_memory_gb * (1024**3)),
        ),
        memory_reserved=lambda: int(reserved_gb * (1024**3)),
        empty_cache=empty_cache,
    )
    functional_ns = (
        SimpleNamespace(scaled_dot_product_attention=object())
        if has_sdpa
        else SimpleNamespace()
    )
    fake_torch = SimpleNamespace(
        bfloat16=torch.bfloat16,
        float16=torch.float16,
        float32=torch.float32,
        cuda=cuda_ns,
        nn=SimpleNamespace(functional=functional_ns, Parameter=torch.nn.Parameter),
    )
    return fake_torch, calls


def test_dtype_resolution_t4_l4_a100_and_cpu() -> None:
    # Colab T4 (Turing SM 7.5): PyTorch 2.x returns True with emulation, False without emulation
    t4_torch, _ = _make_fake_torch(
        cuda_available=True,
        emulated_bf16=True,
        native_bf16=False,
        major=7,
        total_memory_gb=15.0,
    )
    assert _is_native_bf16_supported(t4_torch) is False
    assert _resolve_torch_dtype("auto", device="cuda", torch_module=t4_torch) is torch.float16
    assert _resolve_torch_dtype("bfloat16", device="cuda", torch_module=t4_torch) is torch.float16
    assert _resolve_torch_dtype("float32", device="cuda", torch_module=t4_torch) is torch.float32

    # Legacy PyTorch (<2.2) on T4 without including_emulation kwarg -> major=7 still falls back to fp16
    t4_legacy, _ = _make_fake_torch(
        cuda_available=True,
        emulated_bf16=True,
        major=7,
        legacy_bf16_sig=True,
    )
    assert _is_native_bf16_supported(t4_legacy) is False
    assert _resolve_torch_dtype("auto", device="cuda", torch_module=t4_legacy) is torch.float16

    # Colab L4 / A100 / H100 (SM >= 8.0) -> native bf16
    l4_torch, _ = _make_fake_torch(
        cuda_available=True,
        emulated_bf16=True,
        native_bf16=True,
        major=8,
        total_memory_gb=24.0,
    )
    assert _is_native_bf16_supported(l4_torch) is True
    assert _resolve_torch_dtype("auto", device="cuda", torch_module=l4_torch) is torch.bfloat16
    assert _resolve_torch_dtype("bfloat16", device="cuda", torch_module=l4_torch) is torch.bfloat16
    assert _resolve_torch_dtype("float16", device="cuda", torch_module=l4_torch) is torch.float16

    # CPU-only fallback -> float32
    cpu_torch, _ = _make_fake_torch(cuda_available=False)
    assert _resolve_torch_dtype("auto", device="cuda", torch_module=cpu_torch) is torch.float32
    assert _resolve_torch_dtype("auto", device="cpu", torch_module=cpu_torch) is torch.float32
    assert _resolve_torch_dtype("float16", device="cpu", torch_module=cpu_torch) is torch.float32


def test_attn_implementation_resolution_and_cuda_cache_policy() -> None:
    cuda_sdpa, _ = _make_fake_torch(cuda_available=True, has_sdpa=True)
    cuda_no_sdpa, _ = _make_fake_torch(cuda_available=True, has_sdpa=False)
    assert _resolve_attn_implementation("auto", use_cuda=True, torch_module=cuda_sdpa) == "sdpa"
    assert _resolve_attn_implementation("auto", use_cuda=False, torch_module=cuda_sdpa) is None
    assert _resolve_attn_implementation("auto", use_cuda=True, torch_module=cuda_no_sdpa) is None
    assert _resolve_attn_implementation("eager", use_cuda=True, torch_module=cuda_sdpa) == "eager"
    assert _resolve_attn_implementation(None, use_cuda=True, torch_module=cuda_sdpa) is None

    # Linux L4 24GB: 82% reserved does NOT trigger empty_cache; 92% DOES
    l4_82, calls_82 = _make_fake_torch(cuda_available=True, total_memory_gb=24.0, reserved_gb=19.7)
    assert _maybe_clear_cuda_cache(l4_82, torch.device("cuda:0"), platform="linux") is False
    assert calls_82["empty_cache"] == 0

    l4_92, calls_92 = _make_fake_torch(cuda_available=True, total_memory_gb=24.0, reserved_gb=22.1)
    assert _maybe_clear_cuda_cache(l4_92, torch.device("cuda:0"), platform="linux") is True
    assert calls_92["empty_cache"] == 1

    # Windows 12GB or Linux T4 15GB: 80% reserved DOES trigger empty_cache
    win_80, calls_w = _make_fake_torch(cuda_available=True, total_memory_gb=12.0, reserved_gb=9.6)
    assert _maybe_clear_cuda_cache(win_80, torch.device("cuda:0"), platform="win32") is True
    assert calls_w["empty_cache"] == 1

    t4_80, calls_t4 = _make_fake_torch(cuda_available=True, total_memory_gb=15.0, reserved_gb=12.0)
    assert _maybe_clear_cuda_cache(t4_80, torch.device("cuda:0"), platform="linux") is True
    assert calls_t4["empty_cache"] == 1

    # CPU tensor device never clears CUDA cache
    assert _maybe_clear_cuda_cache(l4_92, torch.device("cpu"), platform="linux") is False


def test_untie_lm_head_and_peft_merge_full_and_slimmed_on_cpu(tmp_path: Path) -> None:
    import copy

    from peft import LoraConfig, PeftModel, get_peft_model
    from safetensors.torch import load_file, save_file
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(42)
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    base_init = Qwen3ForCausalLM(copy.deepcopy(cfg))
    base_state = {k: v.detach().clone() for k, v in base_init.state_dict().items()}
    orig_embed = base_init.get_input_embeddings().weight.detach().clone()

    # Build a synthetic adapter targeting q_proj + lm_head (mirrors SFT/RL adapters)
    train_model = Qwen3ForCausalLM(copy.deepcopy(cfg))
    train_model.load_state_dict(base_state)
    _untie_lm_head_if_needed(train_model, torch)
    peft_train = get_peft_model(
        train_model,
        LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "lm_head"], bias="none"),
    )
    with torch.no_grad():
        for name, param in peft_train.named_parameters():
            if "lora_B" in name:
                param.fill_(0.25)

    full_dir = tmp_path / "adapter_full"
    peft_train.save_pretrained(full_dir)

    # Create a slimmed copy stripping unmodified lm_head.base_layer.weight
    slim_dir = tmp_path / "adapter_slim"
    slim_dir.mkdir()
    (slim_dir / "adapter_config.json").write_text(
        (full_dir / "adapter_config.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    full_tensors = load_file(str(full_dir / "adapter_model.safetensors"))
    slim_tensors = {
        k: v for k, v in full_tensors.items() if k != "base_model.model.lm_head.base_layer.weight"
    }
    save_file(slim_tensors, str(slim_dir / "adapter_model.safetensors"))

    x = torch.tensor([[1, 5, 12, 23]], dtype=torch.long)

    def _load_and_merge(adapter_dir: Path, *, merge: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m = Qwen3ForCausalLM(copy.deepcopy(cfg))
        m.load_state_dict(base_state)
        assert m.get_output_embeddings().weight.data_ptr() == m.get_input_embeddings().weight.data_ptr()
        assert m.config.tie_word_embeddings is True

        assert _untie_lm_head_if_needed(m, torch) is True
        assert m.get_output_embeddings().weight.data_ptr() != m.get_input_embeddings().weight.data_ptr()
        assert m.config.tie_word_embeddings is False

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pm = PeftModel.from_pretrained(m, str(adapter_dir))
            pm.eval()
            with torch.inference_mode():
                unmerged_logits = pm(x).logits.detach().clone()
            if merge:
                merged = pm.merge_and_unload()
                merged.eval()
                with torch.inference_mode():
                    merged_logits = merged(x).logits.detach().clone()
                out_embed = merged.get_input_embeddings().weight
                out_lm_head = merged.get_output_embeddings().weight.detach().clone()
            else:
                merged_logits = unmerged_logits
                out_embed = pm.base_model.model.get_input_embeddings().weight
                out_lm_head = pm.base_model.model.get_output_embeddings().base_layer.weight.detach().clone()

        tie_warns = [w for w in caught if "tie_word_embeddings" in str(w.message)]
        assert not tie_warns, f"Unexpected tie_word_embeddings warning: {tie_warns}"
        assert torch.equal(out_embed, orig_embed)
        if merge:
            assert not torch.equal(out_lm_head, orig_embed)
            assert (unmerged_logits - merged_logits).abs().max().item() < 1e-5
        return merged_logits, unmerged_logits, out_lm_head

    full_merged_logits, full_unmerged_logits, full_lm_head = _load_and_merge(full_dir, merge=True)
    slim_merged_logits, slim_unmerged_logits, slim_lm_head = _load_and_merge(slim_dir, merge=True)
    # Also verify unmerged path (mirrors load_in_4bit=True where PeftModel stays unmerged)
    _, unmerged_4bit_sim_logits, _ = _load_and_merge(slim_dir, merge=False)
    assert torch.equal(full_lm_head, slim_lm_head)
    assert (full_merged_logits - slim_merged_logits).abs().max().item() == 0.0
    assert (full_unmerged_logits - slim_unmerged_logits).abs().max().item() == 0.0
    assert (unmerged_4bit_sim_logits - full_unmerged_logits).abs().max().item() == 0.0


def test_local_hf_sdpa_fallback_and_greedy_inference_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    import transformers

    load_calls: list[dict[str, Any]] = []
    gen_records: dict[str, Any] = {}

    class _FakeTokenizer:
        eos_token = "<|im_end|>"
        eos_token_id = 2
        pad_token = "<|im_end|>"
        pad_token_id = 2

        def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
            return "PROMPT:" + messages[-1]["content"]

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return {"<|im_end|>": [2], "<tool_response>": [99]}.get(text, [10, 11])

        def __call__(self, prompt: str, return_tensors: str = "pt", add_special_tokens: bool = False) -> dict[str, torch.Tensor]:
            return {"input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long)}

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "<think>ok</think>\n<answer>42</answer><tool_response>should_cut"

    class _FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace(use_cache=False)

        def generate(self, **kwargs: Any) -> torch.Tensor:
            gen_records["inference_mode"] = torch.is_inference_mode_enabled()
            gen_records["kwargs"] = dict(kwargs)
            return torch.tensor([[1, 2, 3, 7, 8]], dtype=torch.long)

    def _fake_from_pretrained(model_name: str, **kwargs: Any) -> _FakeModel:
        load_calls.append(dict(kwargs))
        if kwargs.get("attn_implementation") == "sdpa":
            raise ValueError("sdpa not supported for mock arch")
        return _FakeModel()

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: _FakeTokenizer())
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", _fake_from_pretrained)

    backend = LocalTransformersBackend(
        LocalTransformersConfig(
            model="mock/qwen3-tiny",
            device="cpu",
            torch_dtype="auto",
            attn_implementation="sdpa",
            temperature=0.0,
            max_tokens=768,
            stop=["<tool_response>"],
        )
    )
    try:
        # First call tried sdpa, second call fell back gracefully without attn_implementation
        assert len(load_calls) == 2
        assert load_calls[0]["attn_implementation"] == "sdpa"
        assert "attn_implementation" not in load_calls[1]
        assert backend.resolved_attn_implementation is None
        assert backend.resolved_dtype is torch.float32
        assert backend.model.config.use_cache is True

        out = backend.generate([{"role": "user", "content": "hello"}])
        assert out == "<think>ok</think>\n<answer>42</answer>"
        assert gen_records["inference_mode"] is True
        assert gen_records["kwargs"]["do_sample"] is False
        assert gen_records["kwargs"]["temperature"] is None
        assert gen_records["kwargs"]["top_p"] is None
        assert gen_records["kwargs"]["top_k"] is None
        assert gen_records["kwargs"]["max_new_tokens"] == 768
        assert 99 in gen_records["kwargs"]["eos_token_id"]
    finally:
        backend.close()


def test_eval_suite_dense_device_cli_skip_if_done_and_progress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_eval_suite_module()

    # 1. --dense-device auto threshold (>= 20 GB -> cuda; 12-16 GB -> cpu)
    assert mod.resolve_dense_device("auto", cuda_available=True, vram_gb=22.5) == "cuda"
    assert mod.resolve_dense_device("auto", cuda_available=True, vram_gb=40.0) == "cuda"
    assert mod.resolve_dense_device("auto", cuda_available=True, vram_gb=15.0) == "cpu"
    assert mod.resolve_dense_device("auto", cuda_available=True, vram_gb=16.0) == "cpu"
    assert mod.resolve_dense_device("auto", cuda_available=True, vram_gb=12.0) == "cpu"
    assert mod.resolve_dense_device("auto", cuda_available=False, vram_gb=0.0) == "cpu"
    assert mod.resolve_dense_device("cpu", cuda_available=True, vram_gb=80.0) == "cpu"
    assert mod.resolve_dense_device("cuda", cuda_available=True, vram_gb=12.0) == "cuda"
    assert mod.resolve_dense_device("cuda", cuda_available=False, vram_gb=0.0) == "cpu"

    # 2. CLI parser defaults preserve Phase 2 unified eval protocol
    args = mod.build_arg_parser().parse_args([])
    assert args.max_tokens == 768
    assert args.max_turns == 8
    assert args.batch_size == 1
    assert args.dense_device == "auto"
    assert args.torch_dtype == "auto"
    assert args.attn_implementation == "auto"
    assert args.skip_if_done is False
    assert args.resume is False
    parsed_bs = mod.build_arg_parser().parse_args(["--batch-size", "12"])
    assert parsed_bs.batch_size == 12

    # 3. is_suite_complete & sub-benchmark skip helpers
    expected_internal = {
        "tool_sandbox_id": 60,
        "tool_sandbox_ood": 45,
        "research_id": 30,
        "research_ood": 30,
    }
    expected_external = {"gsm8k": ("hf", 40), "ifeval": ("sample", 2), "bfcl_ast": ("sample", 2)}

    assert mod.is_suite_complete(tmp_path, expected_internal=expected_internal, expected_external=expected_external) is False

    partial_suite = {
        "tag": "demo",
        "benchmarks": {
            "tool_sandbox_id": {"total_tasks": 60},
            "tool_sandbox_ood": {"total_tasks": 45},
            "research_id": {"total_tasks": 3},
        },
    }
    (tmp_path / "suite_summary.json").write_text(json.dumps(partial_suite), encoding="utf-8")
    assert mod.is_suite_complete(tmp_path, expected_internal=expected_internal, expected_external=expected_external) is False

    complete_suite = {
        "tag": "demo",
        "benchmarks": {
            "tool_sandbox_id": {"total_tasks": 60},
            "tool_sandbox_ood": {"total_tasks": 45},
            "research_id": {"total_tasks": 30},
            "research_ood": {"total_tasks": 30},
            "external": {
                "gsm8k": {"benchmark": "gsm8k", "source": "hf", "total": 40},
                "ifeval": {"benchmark": "ifeval", "source": "sample", "total": 2},
                "bfcl_ast": {"benchmark": "bfcl_ast", "source": "sample", "total": 2},
            },
        },
    }
    (tmp_path / "suite_summary.json").write_text(json.dumps(complete_suite), encoding="utf-8")
    assert mod.is_suite_complete(tmp_path, expected_internal=expected_internal, expected_external=expected_external) is True

    # main() with --skip-if-done must exit cleanly BEFORE touching LocalTransformersBackend
    def _boom(*a: Any, **kw: Any) -> None:
        raise AssertionError("Should not load LocalTransformersBackend when --skip-if-done matches complete suite")

    monkeypatch.setattr(mod, "LocalTransformersBackend", _boom)
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_model_eval_suite.py", "--tag", "demo", "--output-dir", str(tmp_path), "--skip-if-done"],
    )
    mod.main()
    assert "--skip-if-done 直接跳过" in capsys.readouterr().out

    # Per-benchmark skip helpers verify both summary.json and jsonl line count
    sub = tmp_path / "tool_sandbox_id"
    sub.mkdir()
    (sub / "summary.json").write_text(json.dumps({"total_tasks": 2, "pass_at_1": 1.0}), encoding="utf-8")
    assert mod.load_completed_internal_summary(sub, 2) is None  # missing trajectories.jsonl
    (sub / "trajectories.jsonl").write_text('{"a":1}\n{"a":2}\n', encoding="utf-8")
    assert mod.load_completed_internal_summary(sub, 2) == {"total_tasks": 2, "pass_at_1": 1.0}

    ext = tmp_path / "external"
    ext.mkdir()
    (ext / "gsm8k_summary.json").write_text(
        json.dumps({"benchmark": "gsm8k", "source": "sample", "total": 2, "passed": 2, "accuracy": 1.0}),
        encoding="utf-8",
    )
    (ext / "gsm8k_details.jsonl").write_text('{"x":1}\n{"x":2}\n', encoding="utf-8")
    assert mod.load_completed_external_summary(ext, "gsm8k", "sample", 2) is not None
    assert mod.load_completed_external_summary(ext, "gsm8k", "hf", 2) is None

    # 4. _StageProgressBackend transparent passthrough + progress print
    class _MiniBackend:
        def __init__(self) -> None:
            self.stats = BackendStats()
            self.seen: list[list[dict[str, str]]] = []

        def generate(self, messages: list[dict[str, str]]) -> str:
            self.seen.append(messages)
            self.stats.num_calls += 1
            self.stats.completion_tokens += 20
            self.stats.total_latency_sec += 0.5
            return "<think>t</think>\n<answer>ok</answer>"

        def snapshot_stats(self) -> BackendStats:
            return self.stats.model_copy(deep=True)

        def generate_batch(self, messages_list: list[list[dict[str, str]]]) -> list[str]:
            return [self.generate(m) for m in messages_list]

    mini = _MiniBackend()
    proxy = mod._StageProgressBackend(mini, stage_label="Research-ID", total_tasks=2, log_every_tasks=1)
    m1 = [{"role": "user", "content": "q1"}]
    m2 = [{"role": "user", "content": "q2"}]
    assert proxy.generate(m1) == "<think>t</think>\n<answer>ok</answer>"
    assert proxy.generate(m2) == "<think>t</think>\n<answer>ok</answer>"
    assert proxy.generate_batch([m1, m2]) == ["<think>t</think>\n<answer>ok</answer>"] * 2
    assert mini.seen == [m1, m2, m1, m2]
    out_log = capsys.readouterr().out
    assert "[Research-ID] 进度 1/2" in out_log


def test_local_hf_generate_batch_matches_single_on_synthetic_qwen3_and_oom_halving(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import transformers
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(123)
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    tiny_model = Qwen3ForCausalLM(cfg)
    tiny_model.eval()

    class _LeftPadToyTokenizer:
        eos_token = "<|im_end|>"
        eos_token_id = 2
        pad_token = "<|pad|>"
        pad_token_id = 0
        padding_side = "right"

        def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
            return messages[-1]["content"]

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            if text == "<|im_end|>":
                return [2]
            if text == "<tool_response>":
                return [63]
            return [int(tok) for tok in text.strip().split() if tok]

        def __call__(
            self,
            prompts: str | list[str],
            return_tensors: str = "pt",
            padding: bool = False,
            add_special_tokens: bool = False,
        ) -> dict[str, torch.Tensor]:
            if isinstance(prompts, str):
                ids = self.encode(prompts)
                return {
                    "input_ids": torch.tensor([ids], dtype=torch.long),
                    "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
                }
            seqs = [self.encode(p) for p in prompts]
            max_len = max(len(s) for s in seqs)
            padded_ids: list[list[int]] = []
            masks: list[list[int]] = []
            for s in seqs:
                pad_n = max_len - len(s)
                if self.padding_side == "left":
                    padded_ids.append([self.pad_token_id] * pad_n + s)
                    masks.append([0] * pad_n + [1] * len(s))
                else:
                    padded_ids.append(s + [self.pad_token_id] * pad_n)
                    masks.append([1] * len(s) + [0] * pad_n)
            return {
                "input_ids": torch.tensor(padded_ids, dtype=torch.long),
                "attention_mask": torch.tensor(masks, dtype=torch.long),
            }

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            parts: list[str] = []
            for tid in ids:
                if tid == 2:
                    parts.append("<|im_end|>")
                elif tid == 63:
                    parts.append("<tool_response>")
                else:
                    parts.append(f"t{tid}")
            return " ".join(parts)

    tok = _LeftPadToyTokenizer()
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: tok)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: tiny_model)

    backend = LocalTransformersBackend(
        LocalTransformersConfig(
            model="mock/qwen3-synthetic",
            device="cpu",
            torch_dtype="float32",
            attn_implementation=None,
            temperature=0.0,
            max_tokens=10,
            stop=["<tool_response>"],
        )
    )
    try:
        # Prompts with varying lengths to strictly test left-padding equivalence
        msg_batch = [
            [{"role": "user", "content": "5 11 19"}],
            [{"role": "user", "content": "7 13 21 29 37 41 43"}],
            [{"role": "user", "content": "9 15 23 31 39"}],
            [{"role": "user", "content": "4 8 12 16 20 24 28 32 36 40 44"}],
        ]
        single_outputs = [backend.generate(m) for m in msg_batch]
        single_stats = backend.snapshot_stats()

        backend.reset_stats()
        batch_outputs = backend.generate_batch(msg_batch)
        batch_stats = backend.snapshot_stats()

        assert batch_outputs == single_outputs
        assert tok.padding_side == "right"
        assert batch_stats.num_calls == single_stats.num_calls == 4
        assert batch_stats.prompt_tokens == single_stats.prompt_tokens
        assert batch_stats.completion_tokens == single_stats.completion_tokens
        assert batch_stats.total_tokens == single_stats.total_tokens

        # Edge cases: empty & single-item batch
        assert backend.generate_batch([]) == []
        assert backend.generate_batch([msg_batch[0]]) == [single_outputs[0]]

        # Recursive CUDA OOM halving test: fail any batch with bs > 2 -> splits 4 -> 2 + 2
        orig_generate = backend.model.generate
        seen_batch_sizes: list[int] = []

        def _oom_above_2(**kwargs: Any) -> torch.Tensor:
            bs = int(kwargs["input_ids"].shape[0])
            seen_batch_sizes.append(bs)
            if bs > 2:
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
            return orig_generate(**kwargs)

        monkeypatch.setattr(backend.model, "generate", _oom_above_2)
        backend.reset_stats()
        oom_outputs = backend.generate_batch(msg_batch)
        oom_stats = backend.snapshot_stats()

        assert oom_outputs == single_outputs
        assert seen_batch_sizes == [4, 2, 2]
        assert oom_stats.num_calls == 4
        assert oom_stats.prompt_tokens == single_stats.prompt_tokens
        assert oom_stats.completion_tokens == single_stats.completion_tokens
        assert "触发 CUDA OOM" in capsys.readouterr().out
    finally:
        backend.close()


def test_run_evaluation_batched_matches_sequential_and_resume(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from agent_posttrain.envs.tool_sandbox import get_sample_tool_sandbox_tasks
    from agent_posttrain.eval import run_evaluation
    from agent_posttrain.rewards import RewardConfig

    tasks = get_sample_tool_sandbox_tasks()
    reward_cfg = RewardConfig(format_bonus_mode="require_success")

    class _BatchedDeterministicMock:
        def __init__(self) -> None:
            self.single_calls = 0
            self.batch_calls: list[int] = []

        def _reply(self, messages: list[dict[str, str]]) -> str:
            user_prompt = messages[1]["content"]
            turn = sum(1 for m in messages if m["role"] == "assistant")

            if "张敏" in user_prompt:
                if turn == 0:
                    return (
                        "<think>取消已支付订单 ORD-5001。</think>\n"
                        '<tool_call>{"name": "cancel_order", "arguments": {"order_id": "ORD-5001", "reason": "型号选错"}}</tool_call>'
                    )
                return "<think>完成。</think>\n<answer>已取消 ORD-5001，退款 900 元，最新库存 12 件。</answer>"

            if "80 元补偿优惠券" in user_prompt:
                if turn == 0:
                    return (
                        "<think>先试发 80 元。</think>\n"
                        '<tool_call>{"name": "issue_coupon", "arguments": {"user_id": "U1003", "amount": 80, "reason": "延误"}}</tool_call>'
                    )
                if turn == 1:
                    return (
                        "<think>改发 50 元并建升级工单。</think>\n"
                        '<tool_call>{"name": "issue_coupon", "arguments": {"user_id": "U1003", "amount": 50, "reason": "上限补偿"}}</tool_call>\n'
                        '<tool_call>{"name": "create_support_ticket", "arguments": {"user_id": "U1003", "category": "refund_escalation", "summary": "差额30元"}}</tool_call>'
                    )
                return "<think>完毕。</think>\n<answer>已发 50 元券，剩余 30 元建工单 TKT-0001。</answer>"

            if "运营巡检" in user_prompt:
                if turn == 0:
                    return (
                        "<think>误操作发券。</think>\n"
                        '<tool_call>{"name": "issue_coupon", "arguments": {"user_id": "U1001", "amount": 10, "reason": "误操作"}}</tool_call>'
                    )
                return "<think>输出统计。</think>\n<answer>总金额 1440，低库存 P2002 和 P2003。</answer>"

            return "<think>不查直接胡乱回答。</think>\n<answer>无法处理</answer>"

        def generate(self, messages: list[dict[str, str]]) -> str:
            self.single_calls += 1
            return self._reply(messages)

        def generate_batch(self, messages_list: list[list[dict[str, str]]]) -> list[str]:
            self.batch_calls.append(len(messages_list))
            return [self._reply(m) for m in messages_list]

    mock_seq = _BatchedDeterministicMock()
    s_seq, t_seq = run_evaluation(
        env_name="tool_sandbox",
        tasks=tasks,
        model=mock_seq,
        output_dir=tmp_path / "seq",
        reward_config=reward_cfg,
        concurrency=1,
        batch_size=1,
        resume=False,
        model_name="mock-batched",
        split="dev",
    )

    mock_batch = _BatchedDeterministicMock()
    s_batch, t_batch = run_evaluation(
        env_name="tool_sandbox",
        tasks=tasks,
        model=mock_batch,
        output_dir=tmp_path / "batch",
        reward_config=reward_cfg,
        concurrency=1,
        batch_size=4,
        resume=False,
        model_name="mock-batched",
        split="dev",
        progress_label="ToolSandbox-Test",
    )
    out_log = capsys.readouterr().out

    # Exact metric & trajectory equivalence
    assert s_batch.model_dump() == s_seq.model_dump()
    assert [t.model_dump() for t in t_batch] == [t.model_dump() for t in t_seq]
    assert mock_batch.single_calls == 0
    # Chunk 1 (4 tasks): turn0=4, turn1=2 (2 answered at turn0), turn2=1 (task3 needs 3 turns); Chunk 2 (1 task): turn0=1, turn1=1
    assert mock_batch.batch_calls == [4, 2, 1, 1, 1]
    assert "[ToolSandbox-Test] 4/5 done" in out_log
    assert "[ToolSandbox-Test] 5/5 done" in out_log

    # Resume with batch_size=4 after running first 2 tasks -> must skip first 2 tasks!
    resume_dir = tmp_path / "resume_batch"
    mock_res1 = _BatchedDeterministicMock()
    run_evaluation(
        env_name="tool_sandbox",
        tasks=tasks[:2],
        model=mock_res1,
        output_dir=resume_dir,
        reward_config=reward_cfg,
        batch_size=2,
        resume=False,
        model_name="mock-batched",
        split="dev",
    )

    mock_res2 = _BatchedDeterministicMock()
    s_res, t_res = run_evaluation(
        env_name="tool_sandbox",
        tasks=tasks,
        model=mock_res2,
        output_dir=resume_dir,
        reward_config=reward_cfg,
        batch_size=4,
        resume=True,
        model_name="mock-batched",
        split="dev",
    )
    assert s_res.model_dump() == s_seq.model_dump()
    assert [t.task_id for t in t_res] == [t.task_id for t in tasks]
    # Only pending 3 tasks executed: turn0=3, turn1=2 (task4 answered at turn0), turn2=1 (task3) -> sum=6 calls
    assert mock_res2.batch_calls == [3, 2, 1]
    lines = (resume_dir / "trajectories.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 5


def test_run_external_benchmark_batched_matches_sequential(tmp_path: Path) -> None:
    ext_script = Path(__file__).resolve().parents[1] / "scripts" / "run_external_benchmarks.py"
    spec = importlib.util.spec_from_file_location("run_external_benchmarks_mod", ext_script)
    assert spec is not None and spec.loader is not None
    ext_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext_mod)

    class _BatchedExtMock(ext_mod._ExternalMockBackend):
        def __init__(self) -> None:
            self.batch_sizes: list[int] = []

        def generate_batch(self, messages_list: list[list[dict[str, str]]]) -> list[str]:
            self.batch_sizes.append(len(messages_list))
            return [self.generate(m) for m in messages_list]

    for bench in ("gsm8k", "ifeval", "bfcl_ast"):
        m_seq = _BatchedExtMock()
        s_seq = ext_mod.run_external_benchmark(
            benchmark=bench,
            model=m_seq,
            model_name="mock",
            output_dir=tmp_path / f"{bench}_seq",
            source="sample",
            limit=20,
            batch_size=1,
        )
        m_bat = _BatchedExtMock()
        s_bat = ext_mod.run_external_benchmark(
            benchmark=bench,
            model=m_bat,
            model_name="mock",
            output_dir=tmp_path / f"{bench}_bat",
            source="sample",
            limit=20,
            batch_size=4,
        )
        assert s_bat == s_seq
        assert m_seq.batch_sizes == []
        assert m_bat.batch_sizes == [s_seq["total"]]

