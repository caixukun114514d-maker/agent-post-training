from __future__ import annotations

import gc
import threading
import time
from typing import Any

from pydantic import BaseModel, Field

from .openai_compat import BackendStats


class LocalTransformersConfig(BaseModel):
    """基于本地 PyTorch / Transformers 的推理后端配置（面向 RTX 5070 12GB 等单卡实测）。"""

    model: str = "Qwen/Qwen3-4B-Instruct-2507"
    adapter_path: str | None = None
    device: str = "cuda"
    torch_dtype: str = "bfloat16"
    load_in_4bit: bool = False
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
    本机 GPU/CPU 本地推理后端，实现 ModelBackend 协议：
    - 支持 bfloat16 原生加载（如 Qwen3-4B-Instruct-2507 在 12GB 显存直跑）或 bitsandbytes 4-bit NF4 量化
    - 支持挂载 PEFT LoRA Adapter（评测 SFT/DPO 权重时免合并即测）
    - 自动处理 Thinking 模板预填 `<think>\\n` 前缀还原与 stop 停词精准截断
    - 与 OpenAICompatibleBackend 共享相同 BackendStats 统计口径
    """

    def __init__(self, config: LocalTransformersConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._stats = BackendStats()

        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        if config.torch_dtype.lower() == "auto":
            torch_dtype = (
                torch.bfloat16
                if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
                else torch.float16
            )
        else:
            torch_dtype = dtype_map.get(config.torch_dtype.lower(), torch.bfloat16)
            if (
                torch_dtype == torch.bfloat16
                and torch.cuda.is_available()
                and not torch.cuda.is_bf16_supported()
            ):
                torch_dtype = torch.float16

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
            if config.device == "cuda" and torch.cuda.is_available():
                model_kwargs["device_map"] = "cuda"
            else:
                model_kwargs["device_map"] = "cpu"

        base_model = AutoModelForCausalLM.from_pretrained(config.model, **model_kwargs)
        if config.adapter_path:
            from peft import PeftModel

            # 当非量化 bf16 加载含 lm_head 的 LoRA 时，先解绑 lm_head 与 embed_tokens 再 merge_and_unload：
            # 1) 避免原地修改 lm_head 污染 embed_tokens（与 4-bit 训练时 lm_head 独立 fp32 严格一致）；
            # 2) merge_and_unload 消除未融合 LoRA 推理延迟，评测速度恢复 2.5–3x 并降低显存占用。
            if not config.load_in_4bit:
                lm_head = base_model.get_output_embeddings()
                if lm_head is not None and hasattr(lm_head, "weight"):
                    lm_head.weight = torch.nn.Parameter(
                        lm_head.weight.detach().clone(), requires_grad=False
                    )
            peft_model = PeftModel.from_pretrained(base_model, config.adapter_path)
            base_model = peft_model.merge_and_unload() if not config.load_in_4bit else peft_model

        base_model.eval()
        self.model = base_model
        self._torch = torch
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

    def generate(self, messages: list[dict[str, str]]) -> str:
        torch = self._torch
        prompt_text = self._render_prompt(messages)
        prefilled_think = prompt_text.rstrip().endswith("<think>")

        with self._lock:
            t0 = time.perf_counter()
            inputs = self.tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
            target_device = next(self.model.parameters()).device
            inputs = {k: v.to(target_device) for k, v in inputs.items()}
            prompt_len = int(inputs["input_ids"].shape[1])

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

            with torch.inference_mode():
                out_ids = self.model.generate(**inputs, **gen_kwargs)

            new_ids = out_ids[0, prompt_len:].tolist()
            del out_ids, inputs
            if torch.cuda.is_available():
                # 防止 12GB 显存下 PyTorch 缓存碎片越过 Windows WDDM 临界线触发系统内存换页（降速 3–5x）
                total_mem = torch.cuda.get_device_properties(0).total_memory
                if torch.cuda.memory_reserved() > int(total_mem * 0.78):
                    torch.cuda.empty_cache()
            latency = time.perf_counter() - t0
            comp_len = len(new_ids)

            self._stats.num_calls += 1
            self._stats.prompt_tokens += prompt_len
            self._stats.completion_tokens += comp_len
            self._stats.total_tokens += prompt_len + comp_len
            self._stats.total_latency_sec = round(self._stats.total_latency_sec + latency, 6)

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
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()

    def __enter__(self) -> LocalTransformersBackend:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
