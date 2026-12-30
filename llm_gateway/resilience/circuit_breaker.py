from __future__ import annotations

import threading
import time
from typing import Any


class CircuitBreaker:
    """Thread-safe 3-state Circuit Breaker (CLOSED -> OPEN -> HALF_OPEN -> CLOSED)."""

    def __init__(self, failure_threshold: int = 2, recovery_timeout_s: float = 15.0) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_timeout_s = recovery_timeout_s
        self._lock = threading.Lock()
        self._state = "CLOSED"
        self._failures = 0
        self._opened_at = 0.0

    def allow_request(self) -> bool:
        now = time.monotonic()
        with self._lock:
            if self._state == "CLOSED":
                return True
            if self._state == "OPEN":
                if now - self._opened_at >= self.recovery_timeout_s:
                    self._state = "HALF_OPEN"
                    return True
                return False
            # HALF_OPEN allows probe
            return True

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._state = "CLOSED"

    def record_failure(self) -> None:
        now = time.monotonic()
        with self._lock:
            self._failures += 1
            if self._state == "HALF_OPEN" or self._failures >= self.failure_threshold:
                self._state = "OPEN"
                self._opened_at = now

    def snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            state = self._state
            if state == "OPEN" and (now - self._opened_at >= self.recovery_timeout_s):
                state = "HALF_OPEN"
            return {
                "state": state,
                "consecutive_failures": self._failures,
                "failure_threshold": self.failure_threshold,
            }
