from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from typing import Any

import httpx
from pydantic import BaseModel, Field


class BackendStats(BaseModel):
    """推理后端调用统计（用于成本估算、延迟监控与评测汇报）。"""

    num_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    total_latency_sec: float = 0.0
    num_retries: int = 0
    num_errors: int = 0


class OpenAICompatibleConfig(BaseModel):
    """OpenAI Chat Completions 兼容接口配置（适配 vLLM / Ollama / DeepSeek / Qwen / Gemini）。"""

    model: str
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    api_key: str | None = None
    temperature: float = 0.0
    max_tokens: int = 1024
    top_p: float = 1.0
    stop: list[str] | None = None
    timeout_sec: float = 120.0
    max_retries: int = 3
    retry_base_delay_sec: float = 1.0
    merge_reasoning_content: bool = False
    system_prompt_suffix: str | None = None
    extra_body: dict[str, Any] = Field(default_factory=dict)


class OpenAICompatibleBackend:
    """基于 httpx 的轻量 OpenAI 兼容推理后端，实现 ModelBackend 协议。"""

    def __init__(
        self,
        config: OpenAICompatibleConfig,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self._sleep = sleep_fn
        self._lock = threading.Lock()
        self._stats = BackendStats()
        self._endpoint = f"{config.base_url.rstrip('/')}/chat/completions"

        headers: dict[str, str] = {"Content-Type": "application/json"}
        api_key = config.api_key if config.api_key is not None else os.environ.get(config.api_key_env, "")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        self._client = httpx.Client(
            headers=headers,
            timeout=httpx.Timeout(config.timeout_sec),
            transport=transport,
        )

    def generate(self, messages: list[dict[str, str]]) -> str:
        req_messages = messages
        if self.config.system_prompt_suffix and messages and messages[0].get("role") == "system":
            req_messages = [
                {"role": "system", "content": messages[0]["content"] + self.config.system_prompt_suffix},
                *messages[1:],
            ]
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": req_messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "top_p": self.config.top_p,
        }
        if self.config.stop:
            payload["stop"] = list(self.config.stop)
        if self.config.extra_body:
            payload.update(self.config.extra_body)

        last_exc: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = self._client.post(self._endpoint, json=payload)
                latency = time.perf_counter() - t0

                # 429 限流与 5xx 服务端异常可指数退避重试
                if resp.status_code == 429 or resp.status_code >= 500:
                    last_exc = RuntimeError(
                        f"推理服务返回可重试错误 HTTP {resp.status_code}: {resp.text[:300]}"
                    )
                    if attempt < self.config.max_retries:
                        with self._lock:
                            self._stats.num_retries += 1
                        self._sleep(self.config.retry_base_delay_sec * (2**attempt))
                        continue
                    with self._lock:
                        self._stats.num_errors += 1
                    raise last_exc

                # 其余 4xx 属于客户端鉴权/参数错误，直接失败不重试
                if resp.status_code >= 400:
                    with self._lock:
                        self._stats.num_errors += 1
                    raise RuntimeError(
                        f"推理服务返回客户端错误 HTTP {resp.status_code}: {resp.text[:300]}"
                    )

                data = resp.json()
                text = self._extract_message_text(data)
                usage = data.get("usage") or {}
                prompt_tok = int(usage.get("prompt_tokens") or 0)
                comp_tok = int(usage.get("completion_tokens") or 0)
                total_tok = int(usage.get("total_tokens") or (prompt_tok + comp_tok))

                with self._lock:
                    self._stats.num_calls += 1
                    self._stats.prompt_tokens += prompt_tok
                    self._stats.completion_tokens += comp_tok
                    self._stats.total_tokens += total_tok
                    self._stats.total_latency_sec = round(self._stats.total_latency_sec + latency, 6)
                return text

            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last_exc = exc
                if attempt < self.config.max_retries:
                    with self._lock:
                        self._stats.num_retries += 1
                    self._sleep(self.config.retry_base_delay_sec * (2**attempt))
                    continue
                with self._lock:
                    self._stats.num_errors += 1
                raise RuntimeError(f"推理请求网络异常且重试耗尽: {exc}") from exc

        with self._lock:
            self._stats.num_errors += 1
        raise RuntimeError(f"推理请求失败: {last_exc}")

    def _extract_message_text(self, data: dict[str, Any]) -> str:
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"推理返回缺少 choices 字段: {str(data)[:300]}")
        msg = choices[0].get("message") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        if self.config.merge_reasoning_content and reasoning and "<think>" not in content:
            return f"<think>{reasoning.strip()}</think>\n{content.strip()}"
        return str(content)

    def snapshot_stats(self) -> BackendStats:
        with self._lock:
            return self._stats.model_copy(deep=True)

    def reset_stats(self) -> None:
        with self._lock:
            self._stats = BackendStats()

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> OpenAICompatibleBackend:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
