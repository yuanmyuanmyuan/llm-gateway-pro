from __future__ import annotations

import threading
import time
from typing import Any

from llm_gateway.config import ProviderSpec
from llm_gateway.providers.base import ProviderResponse, UpstreamProvider


class MockUpstreamProvider(UpstreamProvider):
    """Multi-tier simulated upstream with runtime fault-injection for failover & load benchmarks."""

    def __init__(self, spec: ProviderSpec) -> None:
        super().__init__(spec)
        self._lock = threading.Lock()
        self._fault_mode = False

    def set_fault_mode(self, enabled: bool) -> None:
        with self._lock:
            self._fault_mode = bool(enabled)

    @property
    def fault_mode(self) -> bool:
        with self._lock:
            return self._fault_mode

    def chat(self, messages: list[dict[str, Any]], temperature: float = 0.7) -> ProviderResponse:
        _ = temperature
        if self.spec.simulated_latency_ms > 0:
            time.sleep(self.spec.simulated_latency_ms / 1000.0)
        if self.fault_mode:
            raise RuntimeError(f"Upstream 503 Service Unavailable ({self.spec.name})")

        last_user = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                last_user = str(m.get("content", ""))
                break
        prompt_tokens = max(8, sum(len(str(m.get("content", ""))) for m in messages) // 2)
        reply = (
            f"[{self.spec.name}/{self.spec.model}] 已处理您的请求：「{last_user[:80]}」"
            f"（路由层级：{self.spec.tier}，已完成安全脱敏与推理响应）。"
        )
        completion_tokens = max(12, len(reply) // 2)
        return ProviderResponse(
            content=reply,
            model=self.spec.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
