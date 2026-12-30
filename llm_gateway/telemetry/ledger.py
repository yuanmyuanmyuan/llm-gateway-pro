from __future__ import annotations

import sqlite3
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((p / 100.0) * (len(sorted_vals) - 1)))))
    return round(sorted_vals[idx], 2)


class TelemetryLedger:
    """SQLite request, TTFT, latency, cache, failover, and cost ledger + Prometheus exporter."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS requests (
                    req_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    tenant TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    cache_layer TEXT NOT NULL,
                    failover_used INTEGER NOT NULL,
                    pii_masked INTEGER NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    cost_usd REAL NOT NULL,
                    baseline_cost_usd REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    ttft_ms REAL NOT NULL DEFAULT 0.0,
                    status_code INTEGER NOT NULL,
                    error TEXT NOT NULL
                )
                """
            )
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(requests)").fetchall()}
            if "ttft_ms" not in cols:
                conn.execute("ALTER TABLE requests ADD COLUMN ttft_ms REAL NOT NULL DEFAULT 0.0")

    def record(self, item: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO requests (
                    req_id, created_at, tenant, strategy, provider, model, cache_layer,
                    failover_used, pii_masked, prompt_tokens, completion_tokens,
                    cost_usd, baseline_cost_usd, latency_ms, ttft_ms, status_code, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item["req_id"],
                    item["created_at"],
                    item["tenant"],
                    item["strategy"],
                    item["provider"],
                    item["model"],
                    item["cache_layer"],
                    1 if item.get("failover_used") else 0,
                    int(item.get("pii_masked", 0)),
                    int(item.get("prompt_tokens", 0)),
                    int(item.get("completion_tokens", 0)),
                    float(item.get("cost_usd", 0.0)),
                    float(item.get("baseline_cost_usd", 0.0)),
                    float(item.get("latency_ms", 0.0)),
                    float(item.get("ttft_ms", item.get("latency_ms", 0.0))),
                    int(item.get("status_code", 200)),
                    str(item.get("error", "")),
                ),
            )

    def tenant_daily_cost(self, tenant: str, date_prefix: str) -> float:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0.0) AS s FROM requests WHERE tenant = ? AND created_at LIKE ?",
                (tenant, f"{date_prefix}%"),
            ).fetchone()
        return float(row["s"]) if row else 0.0

    def recent_logs(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM requests ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def get_summary(self) -> dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM requests").fetchall()
        total = len(rows)
        if total == 0:
            return {
                "total_requests": 0,
                "success_rate_pct": 0.0,
                "cache_hit_rate_pct": 0.0,
                "l1_hits": 0,
                "l2_hits": 0,
                "failover_count": 0,
                "rate_limited_count": 0,
                "total_cost_usd": 0.0,
                "baseline_cost_usd": 0.0,
                "cost_saved_pct": 0.0,
                "avg_ttft_ms": 0.0,
                "p50_ms": 0.0,
                "p95_ms": 0.0,
                "p99_ms": 0.0,
                "by_provider": {},
            }

        ok_cnt = sum(1 for r in rows if r["status_code"] == 200)
        l1 = sum(1 for r in rows if r["cache_layer"] == "L1_exact")
        l2 = sum(1 for r in rows if r["cache_layer"] == "L2_semantic")
        failovers = sum(1 for r in rows if r["failover_used"] == 1)
        rl_cnt = sum(1 for r in rows if r["status_code"] == 429)
        cost = sum(float(r["cost_usd"]) for r in rows)
        base_cost = sum(float(r["baseline_cost_usd"]) for r in rows)
        latencies = sorted(float(r["latency_ms"]) for r in rows if r["status_code"] == 200)
        ttfts = [float(r["ttft_ms"]) for r in rows if r["status_code"] == 200]
        saved_pct = round(((base_cost - cost) / base_cost) * 100.0, 1) if base_cost > 0 else 0.0

        prov_acc: dict[str, list[sqlite3.Row]] = defaultdict(list)
        for r in rows:
            prov_acc[r["provider"]].append(r)

        by_provider: dict[str, Any] = {}
        for pname, plist in prov_acc.items():
            p_reqs = len(plist)
            p_errs = sum(1 for x in plist if x["status_code"] != 200)
            p_avg_lat = round(sum(float(x["latency_ms"]) for x in plist) / p_reqs, 2)
            p_cost = round(sum(float(x["cost_usd"]) for x in plist), 6)
            by_provider[pname] = {
                "requests": p_reqs,
                "errors": p_errs,
                "avg_latency_ms": p_avg_lat,
                "cost_usd": p_cost,
            }

        return {
            "total_requests": total,
            "success_rate_pct": round((ok_cnt / total) * 100.0, 1),
            "cache_hit_rate_pct": round(((l1 + l2) / total) * 100.0, 1),
            "l1_hits": l1,
            "l2_hits": l2,
            "failover_count": failovers,
            "rate_limited_count": rl_cnt,
            "total_cost_usd": round(cost, 6),
            "baseline_cost_usd": round(base_cost, 6),
            "cost_saved_pct": max(0.0, saved_pct),
            "avg_ttft_ms": round(sum(ttfts) / len(ttfts), 2) if ttfts else 0.0,
            "p50_ms": _percentile(latencies, 50),
            "p95_ms": _percentile(latencies, 95),
            "p99_ms": _percentile(latencies, 99),
            "by_provider": by_provider,
        }

    def render_prometheus_metrics(self) -> str:
        s = self.get_summary()
        lines = [
            "# HELP llm_gateway_requests_total Total requests handled by gateway",
            "# TYPE llm_gateway_requests_total counter",
            f"llm_gateway_requests_total {s['total_requests']}",
            f'llm_gateway_cache_hits_total{{layer="L1_exact"}} {s["l1_hits"]}',
            f'llm_gateway_cache_hits_total{{layer="L2_semantic"}} {s["l2_hits"]}',
            f"llm_gateway_failovers_total {s['failover_count']}",
            f"llm_gateway_rate_limited_total {s['rate_limited_count']}",
            f"llm_gateway_avg_ttft_ms {s['avg_ttft_ms']}",
            f"llm_gateway_latency_p95_ms {s['p95_ms']}",
            f"llm_gateway_cost_saved_pct {s['cost_saved_pct']}",
        ]
        for pname, pstat in s["by_provider"].items():
            lines.append(f'llm_gateway_provider_requests_total{{provider="{pname}"}} {pstat["requests"]}')
            lines.append(f'llm_gateway_provider_avg_latency_ms{{provider="{pname}"}} {pstat["avg_latency_ms"]}')
        lines.append("")
        return "\n".join(lines)
