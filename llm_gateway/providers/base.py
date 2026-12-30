from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from llm_gateway.config import ProviderSpec


@dataclass
class ProviderResponse:
    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int


class UpstreamProvider(ABC):
    def __init__(self, spec: ProviderSpec) -> None:
        self.spec = spec

    @abstractmethod
    def chat(self, messages: list[dict[str, Any]], temperature: float = 0.7) -> ProviderResponse:
        """Execute a chat completion call or raise RuntimeError on upstream failure."""

    def estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return round(
            (prompt_tokens / 1000.0) * self.spec.price_in_per_1k
            + (completion_tokens / 1000.0) * self.spec.price_out_per_1k,
            6,
        )
