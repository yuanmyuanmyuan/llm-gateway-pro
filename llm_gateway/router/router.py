from __future__ import annotations

import re
import threading

from llm_gateway.providers.base import UpstreamProvider
from llm_gateway.resilience.circuit_breaker import CircuitBreaker

COMPLEX_PROMPT_RE = re.compile(
    r"(架构|证明|推导|算法|代码|重构|sql|优化|分析|设计|对比|深度|微调|量化|pytorch|transformer)",
    re.IGNORECASE,
)


class SmartRouter:
    """Routes requests via cost_aware cascading, weighted canary, or priority failover."""

    def __init__(
        self,
        providers: list[UpstreamProvider],
        breakers: dict[str, CircuitBreaker],
        strategy: str = "cost_aware",
    ) -> None:
        self.providers = providers
        self.breakers = breakers
        self.strategy = strategy
        self._lock = threading.Lock()
        self._rr_cursor = 0

    def classify_tier(self, prompt: str, requested_model: str = "auto") -> str:
        if requested_model and requested_model not in ("auto", "default"):
            for p in self.providers:
                if p.spec.model == requested_model or p.spec.name == requested_model:
                    return p.spec.tier
        if len(prompt) >= 120 or COMPLEX_PROMPT_RE.search(prompt):
            return "strong"
        return "fast"

    def select_candidates(self, prompt: str, requested_model: str = "auto") -> tuple[str, list[UpstreamProvider]]:
        tier = self.classify_tier(prompt, requested_model)

        if self.strategy == "cost_aware":
            primary = [p for p in self.providers if p.spec.tier == tier]
            backups = [p for p in self.providers if p.spec.tier != tier]
            backups.sort(key=lambda p: p.spec.priority)
            ordered = primary + backups
        elif self.strategy == "weighted":
            expanded: list[UpstreamProvider] = []
            for p in self.providers:
                expanded.extend([p] * max(1, p.spec.weight))
            with self._lock:
                start = self._rr_cursor % len(expanded)
                self._rr_cursor += 1
            first = expanded[start]
            rest = [p for p in self.providers if p.spec.name != first.spec.name]
            ordered = [first] + rest
        else:
            ordered = sorted(self.providers, key=lambda p: p.spec.priority)

        # Filter out OPEN circuit breakers (keep fallback if all are open)
        healthy = [p for p in ordered if self.breakers[p.spec.name].allow_request()]
        return tier, (healthy if healthy else ordered)
