from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ProviderSpec:
    name: str
    kind: str = "mock"  # mock | openai_compat
    tier: str = "fast"  # fast | strong | backup
    model: str = "qwen-turbo"
    base_url: str = ""
    api_key: str = ""
    weight: int = 1
    priority: int = 10
    price_in_per_1k: float = 0.001
    price_out_per_1k: float = 0.002
    simulated_latency_ms: int = 15
    timeout_s: int = 30


@dataclass
class GatewayConfig:
    strategy: str = "cost_aware"
    cache_enabled: bool = True
    cache_max_entries: int = 500
    cache_ttl_s: float = 300.0
    cache_similarity_threshold: float = 0.72
    cb_failure_threshold: int = 2
    cb_recovery_timeout_s: float = 15.0
    rpm: int = 120
    tpm: int = 120000
    max_daily_cost_usd: float = 5.0
    max_retries_per_provider: int = 1
    mask_pii: bool = True
    providers: list[ProviderSpec] = field(default_factory=list)


def load_gateway_config(path: str | Path | None = None) -> GatewayConfig:
    root = Path(__file__).resolve().parent.parent
    cfg_path = Path(path) if path else root / "config" / "gateway.yaml"
    raw: dict[str, Any] = {}
    if cfg_path.exists():
        with cfg_path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

    routing = raw.get("routing", {}) or {}
    cache = raw.get("cache", {}) or {}
    cb = raw.get("circuit_breaker", {}) or {}
    rl = raw.get("rate_limit", {}) or {}
    res_cfg = raw.get("resilience", {}) or {}
    sec = raw.get("security", {}) or {}

    providers = [ProviderSpec(**p) for p in (raw.get("providers") or [])]
    if not providers:
        providers = [
            ProviderSpec(name="fast-cheap-primary", tier="fast", model="qwen-turbo", price_in_per_1k=0.0003, price_out_per_1k=0.0006),
            ProviderSpec(name="strong-primary", tier="strong", model="qwen-plus", price_in_per_1k=0.002, price_out_per_1k=0.006),
            ProviderSpec(name="backup-fallback", tier="backup", model="deepseek-chat", price_in_per_1k=0.001, price_out_per_1k=0.002),
        ]

    return GatewayConfig(
        strategy=str(routing.get("strategy", "cost_aware")),
        cache_enabled=bool(cache.get("enabled", True)),
        cache_max_entries=int(cache.get("max_entries", 500)),
        cache_ttl_s=float(cache.get("ttl_s", 300.0)),
        cache_similarity_threshold=float(cache.get("similarity_threshold", 0.72)),
        cb_failure_threshold=int(cb.get("failure_threshold", 2)),
        cb_recovery_timeout_s=float(cb.get("recovery_timeout_s", 15.0)),
        rpm=int(rl.get("rpm", 120)),
        tpm=int(rl.get("tpm", 120000)),
        max_daily_cost_usd=float(rl.get("max_daily_cost_usd", 5.0)),
        max_retries_per_provider=int(res_cfg.get("max_retries_per_provider", 1)),
        mask_pii=bool(sec.get("mask_pii", True)),
        providers=providers,
    )
