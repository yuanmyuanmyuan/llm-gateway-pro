from __future__ import annotations

import threading
import time
from dataclasses import dataclass


@dataclass
class _Bucket:
    tokens: float
    capacity: float
    refill_per_s: float
    last_refill: float

    def consume(self, amount: float, now: float) -> tuple[bool, float]:
        elapsed = max(0.0, now - self.last_refill)
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_per_s)
        self.last_refill = now
        if self.tokens >= amount:
            self.tokens -= amount
            return True, 0.0
        deficit = amount - self.tokens
        retry_after = deficit / max(1e-6, self.refill_per_s)
        return False, round(retry_after, 2)


class TokenBucketLimiter:
    """Thread-safe per-tenant RPM & TPM token-bucket rate limiter."""

    def __init__(self, rpm: int = 120, tpm: int = 120000) -> None:
        self.rpm = max(1, rpm)
        self.tpm = max(100, tpm)
        self._lock = threading.Lock()
        self._req_buckets: dict[str, _Bucket] = {}
        self._tok_buckets: dict[str, _Bucket] = {}

    def allow(self, tenant: str, estimated_tokens: int = 50) -> tuple[bool, float]:
        now = time.monotonic()
        with self._lock:
            if tenant not in self._req_buckets:
                self._req_buckets[tenant] = _Bucket(float(self.rpm), float(self.rpm), self.rpm / 60.0, now)
                self._tok_buckets[tenant] = _Bucket(float(self.tpm), float(self.tpm), self.tpm / 60.0, now)

            ok_r, retry_r = self._req_buckets[tenant].consume(1.0, now)
            if not ok_r:
                return False, max(0.5, retry_r)
            ok_t, retry_t = self._tok_buckets[tenant].consume(float(max(1, estimated_tokens)), now)
            if not ok_t:
                return False, max(0.5, retry_t)
            return True, 0.0
