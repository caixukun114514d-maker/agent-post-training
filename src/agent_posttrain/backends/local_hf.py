from __future__ import annotations

import gc
import sys
import threading
import time
from typing import Any

from pydantic import BaseModel, Field

from .openai_compat import BackendStats


def _is_native_bf16_supported(torch_module: Any) -> bool:
    """检查当前 CUDA 设备是否具备原生硬件 bf16 支持（排除 Colab T4 SM 7.5 等软件仿真回退）。"""
    if not torch_module.cuda.is_available():
        return False
    try:
        return bool(torch_module.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        if not torch_module.cuda.is_bf16_supported():
            return False
        try:
            idx = (
                torch_module.cuda.current_device()
                if hasattr(torch_module.cuda, "current_device")
                else 0
            )
            props = torch_module.cuda.get_device_properties(idx)
            major = getattr(props, "major", None)
            if major is not None:
                return int(major) >= 8
        except Exception:
            pass
        return True


def _resolve_torch_dtype(
    requested: str,
    *,
    device: str,
    torch_module: Any,
) -> Any:
    """
    安全解析加载与计算精度：
    - CUDA SM >= 8.0（L4 / A100 / H100 / RTX 5070）：auto/bfloat16 -> bfloat16
    - CUDA SM < 8.0（Colab T4 Turing 7.5）：auto/bfloat16 -> 自动回退 float16（避免软仿真 3-5x 降速）
    - CPU 推理：auto/float16 -> float32
    """
    dtype_map = {
        "bfloat16": torch_module.bfloat16,
        "bf16": torch_module.bfloat16,
        "float16": torch_module.float16,
        "fp16": torch_module.float16,
        "float32": torch_module.float32,
        "fp32": torch_module.float32,
    }
    req = (requested or "auto").strip().lower()
    use_cuda = device.startswith("cuda") and bool(torch_module.cuda.is_available())
    native_bf16 = _is_native_bf16_supported(torch_module) if use_cuda else False

    if req == "auto":
        if not use_cuda:
            return torch_module.float32
        return torch_module.bfloat16 if native_bf16 else torch_module.float16

    resolved = dtype_map.get(req, torch_module.bfloat16)
    if not use_cuda:
        return torch_module.float32 if resolved == torch_module.float16 else resolved
    if resolved == torch_module.bfloat16 and not native_bf16:
        return torch_module.float16
    return resolved


def _resolve_attn_implementation(
    requested: str | None,
    *,
    use_cuda: bool,
    torch_module: Any,
) -> str | None:
    """在 CUDA 且 PyTorch 支持 SDPA 时默认启用 sdpa；CPU 或显式置空时回退默认实现。"""
    if requested is None:
        return None
    req = requested.strip().lower()
    if not req or req == "none":
        return None
    if req == "auto":
        nn_functional = getattr(getattr(torch_module, "nn", None), "functional", None)
        if use_cuda and hasattr(nn_functional, "scaled_dot_product_attention"):
            return "sdpa"
        return None
    return req


def _untie_lm_head_if_needed(base_model: Any, torch_module: Any) -> bool:
    """
    安全解绑 lm_head 与 embed_tokens 共享权重并同步关闭 config.tie_word_embeddings：
    1) 避免 bf16/fp16 下 merge_and_unload() 原地写入 lm_head 污染 embed_tokens；
    2) 避免 4-bit 或全量权重模式下加载含 lm_head.base_layer.weight 的适配器时污染 embed_tokens；
    3) 消除 PEFT `_check_merge_allowed()` 的 tie_word_embeddings 警告与版本差异隐患。
    """
    lm_head = base_model.get_output_embeddings() if hasattr(base_model, "get_output_embeddings") else None
    embed_tokens = base_model.get_input_embeddings() if hasattr(base_model, "get_input_embeddings") else None
    cfg = getattr(base_model, "config", None)
    cfg_tied = bool(getattr(cfg, "tie_word_embeddings", False))

    untied = False
    if lm_head is not None and hasattr(lm_head, "weight") and lm_head.weight is not None:
        shares_storage = (
            embed_tokens is not None
            and hasattr(embed_tokens, "weight")
            and embed_tokens.weight is not None
            and lm_head.weight.data_ptr() == embed_tokens.weight.data_ptr()
        )
        if shares_storage or cfg_tied:
            lm_head.weight = torch_module.nn.Parameter(
                lm_head.weight.detach().clone(),
                requires_grad=False,
            )
            untied = True

    if cfg is not None and cfg_tied:
        cfg.tie_word_embeddings = False
        untied = True
    return untied


def _is_cuda_oom(exc: BaseException, torch_module: Any) -> bool:
    """识别 PyTorch CUDA OutOfMemoryError 与显存不足 RuntimeError，触发安全折半降批。"""
    cuda_mod = getattr(torch_module, "cuda", None)
    oom_cls = getattr(cuda_mod, "OutOfMemoryError", None) if cuda_mod is not None else None
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        if "out of memory" in msg or "cuda error: out of memory" in msg:
            return True
    return False


def _maybe_clear_cuda_cache(
    torch_module: Any,
    target_device: Any,
    *,
    platform: str | None = None,
) -> bool:
    """
    按平台与显存容量自适应清理 PyTorch CUDA 缓存碎片：
    - Windows WDDM 或 <18GB 小显存卡（RTX 5070 12GB / T4 15-16GB）：>78% 触发防换页
    - Linux 大显存卡（Colab L4 24GB / A100 40-80GB / H100）：>90% 才触发，避免每轮无谓同步
    """
    if getattr(target_device, "type", None) != "cuda" or not torch_module.cuda.is_available():
        return False
    dev_idx = getattr(target_device, "index", None)
    if dev_idx is None:
        dev_idx = (
            torch_module.cuda.current_device()
            if hasattr(torch_module.cuda, "current_device")
            else 0
        )
    total_mem = int(torch_module.cuda.get_device_properties(dev_idx).total_memory)
    plat = platform or sys.platform
    threshold = 0.78 if (plat == "win32" or total_mem < 18 * (1024**3)) else 0.90
    if int(torch_module.cuda.memory_reserved()) > int(total_mem * threshold):
        torch_module.cuda.empty_cache()
        return True
    return False


class LocalTransformersConfig(BaseModel):
    """基于本地 PyTorch / Transformers 的推理后端配置（兼容 RTX 5070 与 Colab Linux T4/L4/A100/H100）。"""

    model: str = "Qwen/Qwen3-4B-Instruct-2507"
    adapter_path: str | None = None
    device: str = "cuda"
    torch_dtype: str = "auto"
    load_in_4bit: bool = False
    attn_implementation: str | None = "auto"
    temperature: float = 0.0
    top_p: float = 0.95
    max_tokens: int = 1024
    stop: list[str] | None = Field(default_factory=lambda: ["<tool_response>"])
    enable_thinking: bool | None = None
    prefill_assistant_prefix: str | None = None
    system_prompt_suffix: str | None = None
    trust_remote_code: bool = True


class LocalTransformersBackend:
    """
    本机 / Colab Linux GPU/CPU 推理后端，实现 ModelBackend 协议：
    - 自动识别原生 bf16（L4/A100/H100/RTX 5070）与 fp16（Colab T4 Turing），以及 bitsandbytes 4-bit NF4 量化
    - CUDA 下优先启用 SDPA 注意力（不支持时优雅回退默认实现）并使用 torch.inference_mode()
    - 支持挂载 PEFT LoRA Adapter，在非量化与 4-bit 模式下均安全解绑 tie_word_embeddings，并在非量化模式下 merge_and_unload
    - 与 OpenAICompatibleBackend 共享相同 BackendStats 统计口径
    """

    def __init__(self, config: LocalTransformersConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._stats = BackendStats()

        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        use_cuda = config.device.startswith("cuda") and bool(torch.cuda.is_available())
        torch_dtype = _resolve_torch_dtype(
            config.torch_dtype,
            device=config.device,
            torch_module=torch,
        )
        attn_impl = _resolve_attn_implementation(
            config.attn_implementation,
            use_cuda=use_cuda,
            torch_module=torch,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model,
            trust_remote_code=config.trust_remote_code,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        tf_major = int(str(transformers.__version__).split(".")[0])
        model_kwargs: dict[str, Any] = {
            "trust_remote_code": config.trust_remote_code,
            "low_cpu_mem_usage": True,
        }
        if tf_major >= 5:
            model_kwargs["use_kernels"] = False
        if attn_impl is not None:
            model_kwargs["attn_implementation"] = attn_impl

        if config.load_in_4bit:
            from transformers import BitsAndBytesConfig

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch_dtype,
            )
            model_kwargs["device_map"] = "auto"
        else:
            model_kwargs["dtype" if tf_major >= 5 else "torch_dtype"] = torch_dtype
            model_kwargs["device_map"] = config.device if use_cuda else "cpu"

        try:
            base_model = AutoModelForCausalLM.from_pretrained(config.model, **model_kwargs)
        except (ValueError, TypeError, ImportError, NotImplementedError) as exc:
            if "attn_implementation" not in model_kwargs:
                raise
            fallback_kwargs = dict(model_kwargs)
            bad_attn = fallback_kwargs.pop("attn_implementation", None)
            print(
                f"[LocalTransformersBackend] attn_implementation={bad_attn!r} 不可用 ({exc})，已自动回退默认注意力实现。",
                flush=True,
            )
            attn_impl = None
            base_model = AutoModelForCausalLM.from_pretrained(config.model, **fallback_kwargs)

        adapter_merged = False
        if config.adapter_path:
            from peft import PeftModel

            # 无论 bf16/fp16 还是 4-bit，挂载含 lm_head 的 LoRA 前先安全解绑 lm_head 与 embed_tokens
            _untie_lm_head_if_needed(base_model, torch)
            peft_model = PeftModel.from_pretrained(base_model, config.adapter_path)
            if not config.load_in_4bit:
                base_model = peft_model.merge_and_unload()
                adapter_merged = True
            else:
                base_model = peft_model

        if getattr(base_model, "config", None) is not None:
            base_model.config.use_cache = True
        base_model.eval()

        self.model = base_model
        self._torch = torch
        self.resolved_dtype = torch_dtype
        self.resolved_attn_implementation = attn_impl
        self.adapter_merged = adapter_merged
        self._stop_token_ids = self._build_stop_token_ids()

    def _build_stop_token_ids(self) -> list[int]:
        eos_ids: list[int] = []
        if self.tokenizer.eos_token_id is not None:
            eos_ids.append(int(self.tokenizer.eos_token_id))
        im_end = self.tokenizer.encode("<|im_end|>", add_special_tokens=False)
        if len(im_end) == 1 and im_end[0] not in eos_ids:
            eos_ids.append(int(im_end[0]))
        if self.config.stop:
            for st in self.config.stop:
                ids = self.tokenizer.encode(st, add_special_tokens=False)
                if len(ids) == 1 and ids[0] not in eos_ids:
                    eos_ids.append(int(ids[0]))
        return eos_ids

    def _render_prompt(self, messages: list[dict[str, str]]) -> str:
        req_messages: list[dict[str, str]] = []
        for idx, msg in enumerate(messages):
            role = "user" if msg.get("role") in {"tool", "observation"} else str(msg["role"])
            content = str(msg["content"])
            if idx == 0 and role == "system" and self.config.system_prompt_suffix:
                content = content + self.config.system_prompt_suffix
            req_messages.append({"role": role, "content": content})

        kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if self.config.enable_thinking is not None:
            kwargs["enable_thinking"] = self.config.enable_thinking

        try:
            rendered = str(self.tokenizer.apply_chat_template(req_messages, **kwargs))
        except TypeError:
            kwargs.pop("enable_thinking", None)
            rendered = str(self.tokenizer.apply_chat_template(req_messages, **kwargs))
        if self.config.prefill_assistant_prefix and not rendered.endswith(self.config.prefill_assistant_prefix):
            rendered = rendered + self.config.prefill_assistant_prefix
        return rendered

    def _apply_stop_strings(self, text: str) -> str:
        if not self.config.stop:
            return text
        cut_pos = len(text)
        for s in self.config.stop:
            if not s:
                continue
            pos = text.find(s)
            if pos != -1 and pos < cut_pos:
                cut_pos = pos
        return text[:cut_pos]

    def _build_gen_kwargs(self) -> dict[str, Any]:
        do_sample = self.config.temperature > 0.0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.config.max_tokens,
            "do_sample": do_sample,
            "eos_token_id": self._stop_token_ids or self.tokenizer.eos_token_id,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = self.config.temperature
            gen_kwargs["top_p"] = self.config.top_p
        else:
            # 避免 Qwen3 默认 generation_config 的采样参数在 greedy 模式下报警告
            gen_kwargs["temperature"] = None
            gen_kwargs["top_p"] = None
            gen_kwargs["top_k"] = None
        return gen_kwargs

    def _trim_batch_new_ids(self, raw_new_ids: list[int]) -> list[int]:
        """截断批量生成中早停样本在首个停止 token 之后被补齐的 pad token，保证 token 统计与 bs=1 严格一致。"""
        stop_ids = set(self._stop_token_ids)
        if not stop_ids and self.tokenizer.eos_token_id is not None:
            stop_ids.add(int(self.tokenizer.eos_token_id))
        for idx, tok_id in enumerate(raw_new_ids):
            if tok_id in stop_ids:
                return raw_new_ids[: idx + 1]
        pad_id = self.tokenizer.pad_token_id
        if pad_id is not None:
            end = len(raw_new_ids)
            while end > 0 and raw_new_ids[end - 1] == int(pad_id):
                end -= 1
            return raw_new_ids[:end]
        return raw_new_ids

    def _decode_and_postprocess(self, new_ids: list[int], *, prefilled_think: bool) -> str:
        text = self.tokenizer.decode(new_ids, skip_special_tokens=False)
        # 剔除末尾 `<|im_end|>` 等特殊结束符，保留业务标签 `<think>` / `<tool_call>` / `<answer>`
        for eos_str in ("<|im_end|>", "<|endoftext|>"):
            if eos_str in text:
                text = text.split(eos_str, 1)[0]
        text = self._apply_stop_strings(text).strip()
        if self.config.prefill_assistant_prefix:
            pref = self.config.prefill_assistant_prefix
            if not text.lstrip().startswith(pref.strip()):
                text = f"{pref}{text}"
        elif prefilled_think and not text.lstrip().startswith("<think>"):
            text = f"<think>\n{text}"
        return text

    def generate(self, messages: list[dict[str, str]]) -> str:
        torch = self._torch
        prompt_text = self._render_prompt(messages)
        prefilled_think = prompt_text.rstrip().endswith("<think>")

        with self._lock:
            t0 = time.perf_counter()
            inputs = self.tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
            target_device = next(self.model.parameters()).device
            out_ids = None
            try:
                inputs = {k: v.to(target_device) for k, v in inputs.items()}
                prompt_len = int(inputs["input_ids"].shape[1])
                gen_kwargs = self._build_gen_kwargs()
                with torch.inference_mode():
                    out_ids = self.model.generate(**inputs, **gen_kwargs)
                new_ids = out_ids[0, prompt_len:].tolist()
            finally:
                del out_ids, inputs

            _maybe_clear_cuda_cache(torch, target_device)
            latency = time.perf_counter() - t0
            comp_len = len(new_ids)

            self._stats.num_calls += 1
            self._stats.prompt_tokens += prompt_len
            self._stats.completion_tokens += comp_len
            self._stats.total_tokens += prompt_len + comp_len
            self._stats.total_latency_sec = round(self._stats.total_latency_sec + latency, 6)

        return self._decode_and_postprocess(new_ids, prefilled_think=prefilled_think)

    def _generate_batch_once(self, messages_list: list[list[dict[str, str]]]) -> list[str]:
        torch = self._torch
        prompts = [self._render_prompt(msgs) for msgs in messages_list]
        prefilled_thinks = [p.rstrip().endswith("<think>") for p in prompts]

        per_item_new_ids: list[list[int]] = []
        with self._lock:
            t0 = time.perf_counter()
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            orig_padding_side = getattr(self.tokenizer, "padding_side", "right")
            self.tokenizer.padding_side = "left"
            try:
                inputs = self.tokenizer(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                )
            finally:
                self.tokenizer.padding_side = orig_padding_side

            target_device = next(self.model.parameters()).device
            out_ids = None
            try:
                inputs = {k: v.to(target_device) for k, v in inputs.items()}
                padded_prompt_len = int(inputs["input_ids"].shape[1])
                attn_mask = inputs.get("attention_mask")
                if attn_mask is not None:
                    prompt_lens = [int(attn_mask[i].sum().item()) for i in range(len(prompts))]
                else:
                    prompt_lens = [padded_prompt_len] * len(prompts)

                gen_kwargs = self._build_gen_kwargs()
                with torch.inference_mode():
                    out_ids = self.model.generate(**inputs, **gen_kwargs)

                for i in range(len(prompts)):
                    raw_ids = out_ids[i, padded_prompt_len:].tolist()
                    per_item_new_ids.append(self._trim_batch_new_ids(raw_ids))
            finally:
                del out_ids, inputs

            _maybe_clear_cuda_cache(torch, target_device)
            latency = time.perf_counter() - t0
            total_prompt_tok = sum(prompt_lens)
            total_comp_tok = sum(len(ids) for ids in per_item_new_ids)

            self._stats.num_calls += len(prompts)
            self._stats.prompt_tokens += total_prompt_tok
            self._stats.completion_tokens += total_comp_tok
            self._stats.total_tokens += total_prompt_tok + total_comp_tok
            self._stats.total_latency_sec = round(self._stats.total_latency_sec + latency, 6)

        return [
            self._decode_and_postprocess(new_ids, prefilled_think=prefilled)
            for new_ids, prefilled in zip(per_item_new_ids, prefilled_thinks)
        ]

    def generate_batch(self, messages_list: list[list[dict[str, str]]]) -> list[str]:
        """
        左填充批量贪心推理（100% 对齐单条 Phase 2 协议）：
        - 与 generate() 共用相同模板渲染、贪心参数、stop 停词截断与统计口径
        - 若单批触发 CUDA OOM，自动清理显存并递归折半拆分直至 bs=1，确保长上下文评测永不崩溃
        """
        if not messages_list:
            return []
        if len(messages_list) == 1:
            return [self.generate(messages_list[0])]

        try:
            return self._generate_batch_once(messages_list)
        except Exception as exc:
            if not _is_cuda_oom(exc, self._torch):
                raise
            gc.collect()
            if self._torch.cuda.is_available():
                self._torch.cuda.empty_cache()
            mid = len(messages_list) // 2
            print(
                f"[LocalTransformersBackend] Batch size {len(messages_list)} 触发 CUDA OOM，"
                f"自动折半拆分为 {mid} + {len(messages_list) - mid} 重试...",
                flush=True,
            )
            left = self.generate_batch(messages_list[:mid])
            right = self.generate_batch(messages_list[mid:])
            return left + right

    def snapshot_stats(self) -> BackendStats:
        with self._lock:
            return self._stats.model_copy(deep=True)

    def reset_stats(self) -> None:
        with self._lock:
            self._stats = BackendStats()

    def close(self) -> None:
        if hasattr(self, "model") and self.model is not None:
            del self.model
            self.model = None
        gc.collect()
        if hasattr(self, "_torch") and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()

    def __enter__(self) -> LocalTransformersBackend:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
