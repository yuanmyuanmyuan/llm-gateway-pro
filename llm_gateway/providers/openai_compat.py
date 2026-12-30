from __future__ import annotations

from typing import Any

import requests

from llm_gateway.providers.base import ProviderResponse, UpstreamProvider


class OpenAICompatProvider(UpstreamProvider):
    """Real OpenAI-compatible HTTP upstream (DashScope / DeepSeek / OpenAI / Ollama)."""

    def chat(self, messages: list[dict[str, Any]], temperature: float = 0.7) -> ProviderResponse:
        url = f"{self.spec.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.spec.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.spec.model,
            "messages": messages,
            "temperature": temperature,
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=self.spec.timeout_s)
        resp.raise_for_status()
        data = resp.json()
        content = str(data["choices"][0]["message"]["content"])
        usage = data.get("usage", {}) or {}
        p_tok = int(usage.get("prompt_tokens", max(8, len(str(messages)) // 4)))
        c_tok = int(usage.get("completion_tokens", max(8, len(content) // 4)))
        return ProviderResponse(
            content=content,
            model=str(data.get("model", self.spec.model)),
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
        )
