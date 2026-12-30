from __future__ import annotations

import random
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from llm_gateway.cache.semantic_cache import TwoLayerSemanticCache
from llm_gateway.config import GatewayConfig
from llm_gateway.providers.base import UpstreamProvider
from llm_gateway.providers.mock import MockUpstreamProvider
from llm_gateway.providers.openai_compat import OpenAICompatProvider
from llm_gateway.resilience.circuit_breaker import CircuitBreaker
from llm_gateway.resilience.rate_limiter import TokenBucketLimiter
from llm_gateway.router.router import SmartRouter
from llm_gateway.security.guardrail import PIIGuardrail
from llm_gateway.telemetry.ledger import TelemetryLedger

VALID_STRATEGIES = ("cost_aware", "weighted", "priority")


def _build_providers(cfg: GatewayConfig) -> list[UpstreamProvider]:
    items: list[UpstreamProvider] = []
    for spec in cfg.providers:
        if spec.kind == "openai_compat" and spec.base_url and spec.api_key:
            items.append(OpenAICompatProvider(spec))
        else:
            items.append(MockUpstreamProvider(spec))
    return items


class GatewayEngine:
    """Core AI Inference Gateway: RateLimit -> BudgetCap -> PII -> Cache -> Route/Retry/Failover -> Ledger."""

    def __init__(self, cfg: GatewayConfig, ledger_db: str | Path = ".gateway/ledger.db") -> None:
        self.cfg = cfg
        self.providers = _build_providers(cfg)
        self.provider_map = {p.spec.name: p for p in self.providers}
        self.breakers = {
            p.spec.name: CircuitBreaker(cfg.cb_failure_threshold, cfg.cb_recovery_timeout_s)
            for p in self.providers
        }
        self.router = SmartRouter(self.providers, self.breakers, strategy=cfg.strategy)
        self.limiter = TokenBucketLimiter(rpm=cfg.rpm, tpm=cfg.tpm)
        self.cache = TwoLayerSemanticCache(
            max_entries=cfg.cache_max_entries,
            ttl_s=cfg.cache_ttl_s,
            similarity_threshold=cfg.cache_similarity_threshold,
        )
        self.ledger = TelemetryLedger(ledger_db)
        self._max_in_price = max(p.spec.price_in_per_1k for p in self.providers)
        self._max_out_price = max(p.spec.price_out_per_1k for p in self.providers)

    def _baseline_cost(self, p_tok: int, c_tok: int) -> float:
        return round((p_tok / 1000.0) * self._max_in_price + (c_tok / 1000.0) * self._max_out_price, 6)

    def set_strategy(self, strategy: str) -> bool:
        if strategy not in VALID_STRATEGIES:
            return False
        self.cfg.strategy = strategy
        self.router.strategy = strategy
        return True

    def list_models(self) -> list[dict[str, Any]]:
        return [
            {"id": p.spec.model, "object": "model", "owned_by": p.spec.name, "tier": p.spec.tier}
            for p in self.providers
        ]

    def provider_statuses(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for p in self.providers:
            cb = self.breakers[p.spec.name].snapshot()
            fault = p.fault_mode if isinstance(p, MockUpstreamProvider) else False
            out.append(
                {
                    "name": p.spec.name,
                    "model": p.spec.model,
                    "tier": p.spec.tier,
                    "kind": p.spec.kind,
                    "fault_mode": fault,
                    **cb,
                }
            )
        return out

    def set_provider_fault(self, name: str, enabled: bool) -> bool:
        p = self.provider_map.get(name)
        if isinstance(p, MockUpstreamProvider):
            p.set_fault_mode(enabled)
            return True
        return False

    def _check_budget(self, tenant: str, date_prefix: str) -> tuple[bool, float]:
        if self.cfg.max_daily_cost_usd <= 0:
            return True, 0.0
        spent = self.ledger.tenant_daily_cost(tenant, date_prefix)
        return spent < self.cfg.max_daily_cost_usd, round(spent, 6)

    def chat_completions(
        self,
        messages: list[dict[str, Any]],
        model: str = "auto",
        temperature: float = 0.7,
        tenant: str = "default",
    ) -> tuple[int, dict[str, Any], dict[str, str]]:
        """Process an OpenAI-compatible chat completion request. Returns (status_code, body, headers)."""
        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        t0 = time.perf_counter()
        now_dt = datetime.now()
        created_at = now_dt.isoformat(timespec="seconds")
        date_prefix = now_dt.strftime("%Y-%m-%d")

        raw_prompt = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "user")
        est_tokens = max(16, len(raw_prompt) // 2)

        # 1. Token-bucket rate limiting
        allowed, retry_after = self.limiter.allow(tenant, estimated_tokens=est_tokens)
        if not allowed:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self.ledger.record(
                {
                    "req_id": req_id,
                    "created_at": created_at,
                    "tenant": tenant,
                    "strategy": self.cfg.strategy,
                    "provider": "rate_limiter",
                    "model": model,
                    "cache_layer": "none",
                    "failover_used": False,
                    "pii_masked": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cost_usd": 0.0,
                    "baseline_cost_usd": 0.0,
                    "latency_ms": latency_ms,
                    "ttft_ms": latency_ms,
                    "status_code": 429,
                    "error": "rate_limit_exceeded",
                }
            )
            return (
                429,
                {"error": {"message": "Rate limit exceeded", "type": "rate_limit_error", "retry_after": retry_after}},
                {"Retry-After": str(retry_after)},
            )

        # 2. Per-tenant daily budget guard
        budget_ok, spent = self._check_budget(tenant, date_prefix)
        if not budget_ok:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self.ledger.record(
                {
                    "req_id": req_id,
                    "created_at": created_at,
                    "tenant": tenant,
                    "strategy": self.cfg.strategy,
                    "provider": "budget_guard",
                    "model": model,
                    "cache_layer": "none",
                    "failover_used": False,
                    "pii_masked": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cost_usd": 0.0,
                    "baseline_cost_usd": 0.0,
                    "latency_ms": latency_ms,
                    "ttft_ms": latency_ms,
                    "status_code": 429,
                    "error": f"daily_budget_exceeded (${spent} >= ${self.cfg.max_daily_cost_usd})",
                }
            )
            return (
                429,
                {
                    "error": {
                        "message": f"Daily budget exceeded for tenant '{tenant}' (${spent} / ${self.cfg.max_daily_cost_usd})",
                        "type": "budget_exceeded",
                    }
                },
                {},
            )

        # 3. PII Guardrail
        pii_masked = 0
        injection_warn = False
        safe_messages = messages
        if self.cfg.mask_pii:
            safe_messages, pii_masked, injection_warn = PIIGuardrail.sanitize_messages(messages)
        safe_prompt = "\n".join(str(m.get("content", "")) for m in safe_messages if m.get("role") == "user")

        # 4. Route tier & Inverted-Index Semantic Cache lookup
        tier, candidates = self.router.select_candidates(safe_prompt, requested_model=model)
        if self.cfg.cache_enabled:
            hit_layer, cached_resp, sim = self.cache.lookup(tier, safe_prompt)
            if hit_layer is not None and cached_resp is not None:
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                usage = cached_resp.get("usage", {})
                p_tok = int(usage.get("prompt_tokens", est_tokens))
                c_tok = int(usage.get("completion_tokens", 24))
                base_cost = self._baseline_cost(p_tok, c_tok)
                self.ledger.record(
                    {
                        "req_id": req_id,
                        "created_at": created_at,
                        "tenant": tenant,
                        "strategy": self.cfg.strategy,
                        "provider": "semantic_cache",
                        "model": cached_resp.get("model", model),
                        "cache_layer": hit_layer,
                        "failover_used": False,
                        "pii_masked": pii_masked,
                        "prompt_tokens": p_tok,
                        "completion_tokens": c_tok,
                        "cost_usd": 0.0,
                        "baseline_cost_usd": base_cost,
                        "latency_ms": latency_ms,
                        "ttft_ms": latency_ms,
                        "status_code": 200,
                        "error": "",
                    }
                )
                body = dict(cached_resp)
                body["id"] = req_id
                body["x_gateway"] = {
                    "provider": "semantic_cache",
                    "tier": tier,
                    "cache_layer": hit_layer,
                    "cache_similarity": sim,
                    "failover_used": False,
                    "pii_masked": pii_masked,
                    "injection_warn": injection_warn,
                    "cost_usd": 0.0,
                    "latency_ms": latency_ms,
                    "ttft_ms": latency_ms,
                }
                return 200, body, {}

        # 5. Upstream call with transient retry backoff, Circuit Breaker & Automatic Failover
        last_err = ""
        max_attempts = 1 + max(0, self.cfg.max_retries_per_provider)
        for idx, prov in enumerate(candidates):
            cb = self.breakers[prov.spec.name]
            for attempt in range(max_attempts):
                try:
                    res = prov.chat(safe_messages, temperature=temperature)
                    cb.record_success()
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    cost = prov.estimate_cost(res.prompt_tokens, res.completion_tokens)
                    base_cost = self._baseline_cost(res.prompt_tokens, res.completion_tokens)
                    failover_used = idx > 0

                    envelope = {
                        "id": req_id,
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": res.model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": res.content},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": res.prompt_tokens,
                            "completion_tokens": res.completion_tokens,
                            "total_tokens": res.prompt_tokens + res.completion_tokens,
                        },
                        "x_gateway": {
                            "provider": prov.spec.name,
                            "tier": tier,
                            "cache_layer": "miss",
                            "failover_used": failover_used,
                            "pii_masked": pii_masked,
                            "injection_warn": injection_warn,
                            "cost_usd": cost,
                            "latency_ms": latency_ms,
                            "ttft_ms": latency_ms,
                        },
                    }

                    if self.cfg.cache_enabled:
                        self.cache.put(tier, safe_prompt, envelope)

                    self.ledger.record(
                        {
                            "req_id": req_id,
                            "created_at": created_at,
                            "tenant": tenant,
                            "strategy": self.cfg.strategy,
                            "provider": prov.spec.name,
                            "model": res.model,
                            "cache_layer": "miss",
                            "failover_used": failover_used,
                            "pii_masked": pii_masked,
                            "prompt_tokens": res.prompt_tokens,
                            "completion_tokens": res.completion_tokens,
                            "cost_usd": cost,
                            "baseline_cost_usd": base_cost,
                            "latency_ms": latency_ms,
                            "ttft_ms": latency_ms,
                            "status_code": 200,
                            "error": "",
                        }
                    )
                    return 200, envelope, {}
                except Exception as exc:
                    last_err = str(exc)
                    if attempt + 1 < max_attempts:
                        time.sleep(0.01 * (2**attempt) + random.uniform(0.0, 0.005))
                    else:
                        cb.record_failure()

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.ledger.record(
            {
                "req_id": req_id,
                "created_at": created_at,
                "tenant": tenant,
                "strategy": self.cfg.strategy,
                "provider": "none",
                "model": model,
                "cache_layer": "miss",
                "failover_used": True,
                "pii_masked": pii_masked,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cost_usd": 0.0,
                "baseline_cost_usd": 0.0,
                "latency_ms": latency_ms,
                "ttft_ms": latency_ms,
                "status_code": 502,
                "error": last_err,
            }
        )
        return 502, {"error": {"message": f"All upstream providers failed: {last_err}", "type": "upstream_error"}}, {}

    def chat_completions_stream(
        self,
        messages: list[dict[str, Any]],
        model: str = "auto",
        temperature: float = 0.7,
        tenant: str = "default",
    ) -> tuple[int, dict[str, str], Iterator[dict[str, Any]] | dict[str, Any]]:
        """OpenAI-compatible SSE chunk generator."""
        status, body, headers = self.chat_completions(
            messages=messages, model=model, temperature=temperature, tenant=tenant
        )
        if status != 200:
            return status, headers, body

        def _gen() -> Iterator[dict[str, Any]]:
            content = body["choices"][0]["message"]["content"]
            chunk_size = 8
            created = body["created"]
            req_id = body["id"]
            resp_model = body["model"]
            for i in range(0, len(content), chunk_size):
                piece = content[i : i + chunk_size]
                yield {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": resp_model,
                    "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                }
            yield {
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": resp_model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "x_gateway": body.get("x_gateway", {}),
            }

        return 200, headers, _gen()
