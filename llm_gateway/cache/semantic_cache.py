from __future__ import annotations

import hashlib
import math
import re
import threading
import time
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
from typing import Any


def _normalize_text(text: str) -> str:
    return re.sub(r"[\s，。？！、,.?!:：;；\"'“”‘’()（）]+", "", text.strip().lower())


def _ngram_vector(text: str) -> tuple[dict[str, float], float]:
    norm = _normalize_text(text)
    if not norm:
        return {}, 0.0
    tokens = [norm[i : i + 2] for i in range(max(1, len(norm) - 1))] if len(norm) >= 2 else [norm]
    counts = Counter(tokens)
    norm_val = math.sqrt(sum(v * v for v in counts.values()))
    return dict(counts), norm_val


def _cosine(vec_a: dict[str, float], norm_a: float, vec_b: dict[str, float], norm_b: float) -> float:
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    dot = sum(val * vec_b.get(k, 0.0) for k, val in vec_a.items())
    return dot / (norm_a * norm_b)


@dataclass
class _CacheEntry:
    key: str
    tier: str
    vec: dict[str, float]
    vec_norm: float
    response: dict[str, Any]
    expires_at: float


class TwoLayerSemanticCache:
    """Thread-safe L1 Exact (SHA-256) + L2 Inverted-Index Semantic Cache with LRU & TTL."""

    def __init__(
        self,
        max_entries: int = 500,
        ttl_s: float = 300.0,
        similarity_threshold: float = 0.72,
    ) -> None:
        self.max_entries = max_entries
        self.ttl_s = ttl_s
        self.similarity_threshold = similarity_threshold
        self._lock = threading.Lock()
        self._store: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._inv_index: dict[str, set[str]] = defaultdict(set)
        self._l1_hits = 0
        self._l2_hits = 0
        self._misses = 0
        self._evictions = 0

    @staticmethod
    def _exact_key(tier: str, prompt: str) -> str:
        raw = f"{tier}:{_normalize_text(prompt)}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _remove_entry_unlocked(self, key: str) -> None:
        entry = self._store.pop(key, None)
        if entry is None:
            return
        for tok in entry.vec:
            bucket = self._inv_index.get(tok)
            if bucket is not None:
                bucket.discard(key)
                if not bucket:
                    del self._inv_index[tok]

    def _evict_expired_unlocked(self, now: float) -> None:
        expired = [k for k, v in self._store.items() if v.expires_at <= now]
        for k in expired:
            self._remove_entry_unlocked(k)
            self._evictions += 1

    def lookup(self, tier: str, prompt: str) -> tuple[str | None, dict[str, Any] | None, float]:
        """Return (hit_layer: 'L1_exact' | 'L2_semantic' | None, response, similarity)."""
        now = time.monotonic()
        key = self._exact_key(tier, prompt)
        with self._lock:
            self._evict_expired_unlocked(now)
            # L1 Exact hit
            entry = self._store.get(key)
            if entry is not None:
                self._store.move_to_end(key)
                self._l1_hits += 1
                return "L1_exact", dict(entry.response), 1.0

            # L2 Inverted-Index Semantic hit
            q_vec, q_norm = _ngram_vector(prompt)
            if q_norm <= 0.0:
                self._misses += 1
                return None, None, 0.0

            candidate_keys: set[str] = set()
            for tok in q_vec:
                if tok in self._inv_index:
                    candidate_keys.update(self._inv_index[tok])

            best_sim = 0.0
            best_entry: _CacheEntry | None = None
            for cand_key in candidate_keys:
                item = self._store.get(cand_key)
                if item is None or item.tier != tier:
                    continue
                sim = _cosine(q_vec, q_norm, item.vec, item.vec_norm)
                if sim > best_sim:
                    best_sim = sim
                    best_entry = item

            if best_entry is not None and best_sim >= self.similarity_threshold:
                self._store.move_to_end(best_entry.key)
                self._l2_hits += 1
                return "L2_semantic", dict(best_entry.response), round(best_sim, 3)

            self._misses += 1
        return None, None, 0.0

    def put(self, tier: str, prompt: str, response: dict[str, Any]) -> None:
        now = time.monotonic()
        key = self._exact_key(tier, prompt)
        vec, vec_norm = _ngram_vector(prompt)
        with self._lock:
            self._evict_expired_unlocked(now)
            if key in self._store:
                self._remove_entry_unlocked(key)
            self._store[key] = _CacheEntry(
                key=key,
                tier=tier,
                vec=vec,
                vec_norm=vec_norm,
                response=dict(response),
                expires_at=now + self.ttl_s,
            )
            for tok in vec:
                self._inv_index[tok].add(key)
            self._store.move_to_end(key)
            while len(self._store) > self.max_entries:
                oldest_key = next(iter(self._store))
                self._remove_entry_unlocked(oldest_key)
                self._evictions += 1

    def clear(self) -> int:
        with self._lock:
            n = len(self._store)
            self._store.clear()
            self._inv_index.clear()
            return n

    def size(self) -> int:
        with self._lock:
            return len(self._store)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self._l1_hits + self._l2_hits + self._misses
            return {
                "entries": len(self._store),
                "index_tokens": len(self._inv_index),
                "l1_hits": self._l1_hits,
                "l2_hits": self._l2_hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "hit_rate_pct": round(((self._l1_hits + self._l2_hits) / total) * 100.0, 1) if total else 0.0,
            }
