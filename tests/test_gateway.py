from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path

import requests

from llm_gateway.bench.load_test import run_load_benchmark
from llm_gateway.config import GatewayConfig, load_gateway_config
from llm_gateway.core.gateway import GatewayEngine
from llm_gateway.security.guardrail import PIIGuardrail
from llm_gateway.web.server import make_server


class TestLLMGatewayPro(unittest.TestCase):
    def test_pii_guardrail_masks_sensitive_tokens(self) -> None:
        raw = "联系我 13912990905 或 yuanhe018@gmail.com，密钥 sk-1234567890abcdef1234"
        cleaned, cnt, _ = PIIGuardrail.sanitize_text(raw)
        self.assertEqual(cnt, 3)
        self.assertNotIn("13912990905", cleaned)
        self.assertNotIn("yuanhe018@gmail.com", cleaned)
        self.assertNotIn("sk-1234567890abcdef1234", cleaned)

    def test_routing_semantic_cache_circuit_breaker_and_rate_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_gateway_config()
            cfg.rpm = 30
            cfg.cb_failure_threshold = 2
            cfg.cb_recovery_timeout_s = 60.0
            engine = GatewayEngine(cfg, ledger_db=Path(tmp) / "ledger.db")

            # 1. Cost-aware routing: simple -> fast, complex -> strong
            st1, b1, _ = engine.chat_completions([{"role": "user", "content": "你好，介绍一下Python"}])
            self.assertEqual(st1, 200)
            self.assertEqual(b1["x_gateway"]["provider"], "fast-cheap-primary")

            st2, b2, _ = engine.chat_completions([{"role": "user", "content": "请推导 Transformer RoPE 旋转位置编码的数学证明"}])
            self.assertEqual(st2, 200)
            self.assertEqual(b2["x_gateway"]["provider"], "strong-primary")

            # 2. L1 exact cache & L2 semantic cache
            _, b_l1, _ = engine.chat_completions([{"role": "user", "content": "你好，介绍一下 Python！"}])
            self.assertEqual(b_l1["x_gateway"]["cache_layer"], "L1_exact")
            self.assertEqual(b_l1["x_gateway"]["cost_usd"], 0.0)

            _, b_l2, _ = engine.chat_completions([{"role": "user", "content": "你好，请介绍一下Python语言"}])
            self.assertEqual(b_l2["x_gateway"]["cache_layer"], "L2_semantic")

            # 3. Circuit Breaker & Automatic Failover
            engine.set_provider_fault("fast-cheap-primary", True)
            st_f1, b_f1, _ = engine.chat_completions([{"role": "user", "content": "今天天气怎么样"}])
            self.assertEqual(st_f1, 200)
            self.assertTrue(b_f1["x_gateway"]["failover_used"])
            self.assertNotEqual(b_f1["x_gateway"]["provider"], "fast-cheap-primary")

            st_f2, b_f2, _ = engine.chat_completions([{"role": "user", "content": "明天几点开会"}])
            self.assertEqual(st_f2, 200)
            self.assertEqual(engine.breakers["fast-cheap-primary"].snapshot()["state"], "OPEN")

            # 4. Rate limiter returns HTTP 429 when exhausted
            tiny_cfg = load_gateway_config()
            tiny_cfg.rpm = 2
            rl_engine = GatewayEngine(tiny_cfg, ledger_db=Path(tmp) / "rl.db")
            self.assertEqual(rl_engine.chat_completions([{"role": "user", "content": "a"}], tenant="t1")[0], 200)
            self.assertEqual(rl_engine.chat_completions([{"role": "user", "content": "b"}], tenant="t1")[0], 200)
            st_429, _, hdrs = rl_engine.chat_completions([{"role": "user", "content": "c"}], tenant="t1")
            self.assertEqual(st_429, 429)
            self.assertIn("Retry-After", hdrs)

    def test_http_openai_compat_and_load_benchmark(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = load_gateway_config()
            cfg.rpm = 200
            engine = GatewayEngine(cfg, ledger_db=tmp_path / "ledger.db")
            server = make_server(engine, host="127.0.0.1", port=0, report_dir=tmp_path / "reports")
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"
            try:
                self.assertEqual(requests.get(f"{base}/health", timeout=5).status_code, 200)
                r_models = requests.get(f"{base}/v1/models", timeout=5)
                self.assertEqual(r_models.status_code, 200)
                self.assertEqual(len(r_models.json()["data"]), 3)

                r_chat = requests.post(
                    f"{base}/v1/chat/completions",
                    json={"model": "auto", "messages": [{"role": "user", "content": "请用一句话介绍高并发网关"}]},
                    timeout=5,
                )
                self.assertEqual(r_chat.status_code, 200)
                self.assertIn("choices", r_chat.json())

                metrics, rpath = run_load_benchmark(engine, total_requests=20, concurrency=4, report_dir=tmp_path / "reports")
                self.assertTrue(rpath.exists())
                self.assertGreater(metrics["cache_hit_rate_pct"], 0.0)
                self.assertGreater(metrics["cost_saved_pct"], 0.0)

                r_prom = requests.get(f"{base}/metrics", timeout=5)
                self.assertEqual(r_prom.status_code, 200)
                self.assertIn("llm_gateway_requests_total", r_prom.text)
                self.assertIn("llm_gateway_provider_requests_total", r_prom.text)

                # SSE streaming test ("stream": true)
                r_sse = requests.post(
                    f"{base}/v1/chat/completions",
                    json={"model": "auto", "stream": True, "messages": [{"role": "user", "content": "流式输出测试一句话"}]},
                    timeout=5,
                )
                self.assertEqual(r_sse.status_code, 200)
                self.assertIn("text/event-stream", r_sse.headers.get("Content-Type", ""))
                self.assertIn("chat.completion.chunk", r_sse.text)
                self.assertIn("data: [DONE]", r_sse.text)

                # Hot-switch routing strategy & cache stats/clear
                r_strat = requests.post(f"{base}/api/strategy", json={"strategy": "priority"}, timeout=5)
                self.assertEqual(r_strat.status_code, 200)
                self.assertEqual(r_strat.json()["strategy"], "priority")

                r_cstats = requests.get(f"{base}/api/cache", timeout=5)
                self.assertEqual(r_cstats.status_code, 200)
                self.assertGreater(r_cstats.json()["index_tokens"], 0)

                r_cclear = requests.post(f"{base}/api/cache/clear", timeout=5)
                self.assertEqual(r_cclear.status_code, 200)
                self.assertEqual(requests.get(f"{base}/api/cache", timeout=5).json()["entries"], 0)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_daily_budget_guard_blocks_overspend(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_gateway_config()
            cfg.cache_enabled = False
            cfg.max_daily_cost_usd = 0.00001  # tiny cap so 2nd request is blocked
            engine = GatewayEngine(cfg, ledger_db=Path(tmp) / "budget.db")

            st1, _, _ = engine.chat_completions([{"role": "user", "content": "第一条消耗预算的请求"}], tenant="budget_user")
            self.assertEqual(st1, 200)
            st2, body2, _ = engine.chat_completions([{"role": "user", "content": "第二条应被预算护栏拦截"}], tenant="budget_user")
            self.assertEqual(st2, 429)
            self.assertEqual(body2["error"]["type"], "budget_exceeded")


if __name__ == "__main__":
    unittest.main()
