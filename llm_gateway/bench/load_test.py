from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

from llm_gateway.core.gateway import GatewayEngine

SAMPLE_WORKLOAD = [
    "你好，请用一句话介绍 Python。",
    "你好，请用一句话介绍Python",  # L1 exact dup after normalization
    "请用一句话介绍一下 Python 语言。",  # L2 semantic dup
    "请帮我设计一个高并发微服务架构，包含限流、熔断与降级方案。",  # complex -> strong
    "帮我设计一个高并发微服务架构，包括限流熔断和降级方案",  # L2 semantic dup
    "什么是 HTTP 429 状态码？",
    "什么是HTTP 429状态码",  # L1 exact dup
    "请推导 Transformer 中 RoPE 旋转位置编码的相对位置内积不变性证明。",  # complex -> strong
    "我的手机号是 13912990905，帮我总结一下今天的日程。",  # PII masking test
    "帮我写一段 SQL 查询各城市订单总营收。",  # complex -> strong
]


def run_load_benchmark(
    engine: GatewayEngine,
    total_requests: int = 40,
    concurrency: int = 8,
    report_dir: str | Path = "reports",
) -> tuple[dict[str, Any], Path]:
    """Run concurrent mixed workload benchmark against GatewayEngine and write Markdown report."""
    prompts = [SAMPLE_WORKLOAD[i % len(SAMPLE_WORKLOAD)] for i in range(total_requests)]
    t0 = time.perf_counter()

    def _one(idx: int) -> tuple[int, dict[str, Any]]:
        status, body, _ = engine.chat_completions(
            messages=[{"role": "user", "content": prompts[idx]}],
            model="auto",
            tenant="bench_tenant",
        )
        return status, body

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        results = list(pool.map(_one, range(total_requests)))

    elapsed_s = max(1e-4, time.perf_counter() - t0)
    qps = round(total_requests / elapsed_s, 1)
    ok_cnt = sum(1 for st, _ in results if st == 200)
    summary = engine.ledger.get_summary()
    bench_metrics = {
        "total_requests": total_requests,
        "concurrency": concurrency,
        "elapsed_s": round(elapsed_s, 3),
        "qps": qps,
        "http_200_count": ok_cnt,
        **summary,
    }

    out_dir = Path(report_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = out_dir / f"gateway_bench_{ts}.md"
    md = "\n".join(
        [
            f"# LLM Gateway Pro 并发压测报告（{ts}）",
            "",
            f"- 压测请求数：**{total_requests}**（并发度：**{concurrency}**）",
            f"- 吞吐量（QPS）：**{qps} req/s**（总耗时 {bench_metrics['elapsed_s']}s）",
            f"- 总体成功率：**{summary['success_rate_pct']}%**",
            f"- 语义缓存命中率：**{summary['cache_hit_rate_pct']}%**（L1 精确 {summary['l1_hits']} / L2 语义 {summary['l2_hits']}）",
            f"- 成本节省比例：**{summary['cost_saved_pct']}%**（实际 `${summary['total_cost_usd']}` vs 全走强模型基线 `${summary['baseline_cost_usd']}`）",
            f"- 延迟分位：P50 = **{summary['p50_ms']} ms**，P95 = **{summary['p95_ms']} ms**，P99 = **{summary['p99_ms']} ms**",
            f"- 熔断降级次数：**{summary['failover_count']}**",
            "",
        ]
    )
    report_path.write_text(md, encoding="utf-8")
    return bench_metrics, report_path
