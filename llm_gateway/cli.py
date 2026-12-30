from __future__ import annotations

import argparse
import json

from llm_gateway.bench.load_test import run_load_benchmark
from llm_gateway.config import load_gateway_config
from llm_gateway.core.gateway import GatewayEngine
from llm_gateway.web.server import run_server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m llm_gateway",
        description="LLM Gateway Pro：OpenAI 兼容多模型路由、熔断降级、限流、语义缓存与成本审计网关",
    )
    parser.add_argument("-c", "--config", default=None, help="gateway.yaml 路径")
    parser.add_argument("--ledger", default=".gateway/ledger.db", help="SQLite 审计账本路径")

    sub = parser.add_subparsers(dest="cmd", required=False)
    p_srv = sub.add_parser("serve", help="启动 OpenAI 兼容网关与实时运维控制台")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8767)
    p_srv.add_argument("--no-open", action="store_true")

    p_bench = sub.add_parser("bench", help="运行并发压测并生成 Markdown 报告")
    p_bench.add_argument("--requests", type=int, default=40)
    p_bench.add_argument("--concurrency", type=int, default=8)

    p_chat = sub.add_parser("chat", help="命令行单次测试网关推理")
    p_chat.add_argument("prompt", help="输入提示词")

    args = parser.parse_args(argv)
    cfg = load_gateway_config(args.config)
    engine = GatewayEngine(cfg, ledger_db=args.ledger)

    if args.cmd is None:
        run_server(engine, host="127.0.0.1", port=8767, open_browser=True)
        return 0

    if args.cmd == "serve":
        run_server(engine, host=args.host, port=args.port, open_browser=not args.no_open)
        return 0

    if args.cmd == "bench":
        metrics, rpath = run_load_benchmark(engine, total_requests=args.requests, concurrency=args.concurrency)
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        print(f"压测报告已保存：{rpath}")
        return 0

    if args.cmd == "chat":
        st, body, _ = engine.chat_completions(messages=[{"role": "user", "content": args.prompt}])
        print(f"HTTP {st}")
        print(json.dumps(body, ensure_ascii=False, indent=2))
        return 0

    return 0
