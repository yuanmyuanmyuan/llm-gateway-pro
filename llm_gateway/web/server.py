from __future__ import annotations

import json
import re
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from llm_gateway.bench.load_test import run_load_benchmark
from llm_gateway.core.gateway import GatewayEngine


def _make_handler(engine: GatewayEngine, static_dir: Path, report_dir: Path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def _send_json(self, data: Any, status: int = 200, extra_headers: dict[str, str] | None = None) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _send_text(self, text: str, content_type: str = "text/plain; charset=utf-8") -> None:
            body = text.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/" or self.path == "/index.html":
                self._send_text((static_dir / "index.html").read_text(encoding="utf-8"), "text/html; charset=utf-8")
                return
            if self.path == "/health":
                self._send_json({"status": "ok", "cache_entries": engine.cache.size()})
                return
            if self.path == "/metrics":
                self._send_text(engine.ledger.render_prometheus_metrics())
                return
            if self.path == "/v1/models":
                self._send_json({"object": "list", "data": engine.list_models()})
                return
            if self.path == "/api/stats":
                self._send_json(engine.ledger.get_summary())
                return
            if self.path == "/api/logs":
                self._send_json({"logs": engine.ledger.recent_logs(limit=30)})
                return
            if self.path == "/api/providers":
                self._send_json({"providers": engine.provider_statuses(), "strategy": engine.cfg.strategy})
                return
            if self.path == "/api/cache":
                self._send_json(engine.cache.stats())
                return
            self._send_json({"error": "not found"}, status=404)

        def do_POST(self) -> None:
            if self.path == "/v1/chat/completions":
                payload = self._read_json()
                messages = payload.get("messages") or []
                model = str(payload.get("model") or "auto")
                temperature = float(payload.get("temperature", 0.7))
                stream = bool(payload.get("stream", False))
                auth = self.headers.get("Authorization", "")
                tenant = auth.replace("Bearer ", "").strip() or str(payload.get("user") or "default")

                if stream:
                    status, headers, stream_or_err = engine.chat_completions_stream(
                        messages=messages,
                        model=model,
                        temperature=temperature,
                        tenant=tenant,
                    )
                    if status != 200:
                        self._send_json(stream_or_err, status=status, extra_headers=headers)
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    for chunk in stream_or_err:  # type: ignore[union-attr]
                        line = f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")
                        self.wfile.write(line)
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                status, body, headers = engine.chat_completions(
                    messages=messages,
                    model=model,
                    temperature=temperature,
                    tenant=tenant,
                )
                self._send_json(body, status=status, extra_headers=headers)
                return

            if self.path == "/api/strategy":
                payload = self._read_json()
                strat = str(payload.get("strategy") or "")
                if not engine.set_strategy(strat):
                    self._send_json({"error": f"invalid strategy: {strat}"}, status=400)
                    return
                self._send_json({"ok": True, "strategy": engine.cfg.strategy})
                return

            if self.path == "/api/cache/clear":
                cleared = engine.cache.clear()
                self._send_json({"ok": True, "cleared": cleared})
                return

            m_fault = re.match(r"^/api/providers/([^/]+)/fault$", self.path)
            if m_fault:
                name = m_fault.group(1)
                payload = self._read_json()
                ok = engine.set_provider_fault(name, bool(payload.get("enabled", False)))
                if not ok:
                    self._send_json({"error": f"provider not found or not mock: {name}"}, status=404)
                    return
                self._send_json({"ok": True, "providers": engine.provider_statuses()})
                return

            if self.path == "/api/bench":
                payload = self._read_json()
                reqs = int(payload.get("requests", 30))
                conc = int(payload.get("concurrency", 6))
                metrics, rpath = run_load_benchmark(engine, total_requests=reqs, concurrency=conc, report_dir=report_dir)
                self._send_json({"metrics": metrics, "report_path": str(rpath)})
                return

            self._send_json({"error": "not found"}, status=404)

    return Handler


def make_server(
    engine: GatewayEngine,
    host: str = "127.0.0.1",
    port: int = 8767,
    report_dir: str | Path = "reports",
) -> ThreadingHTTPServer:
    static_dir = Path(__file__).resolve().parent / "static"
    return ThreadingHTTPServer((host, port), _make_handler(engine, static_dir, Path(report_dir)))


def run_server(
    engine: GatewayEngine,
    host: str = "127.0.0.1",
    port: int = 8767,
    open_browser: bool = True,
    report_dir: str | Path = "reports",
) -> None:
    server = make_server(engine, host=host, port=port, report_dir=report_dir)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}"
    print(f"LLM Gateway Pro 已启动: {url}  (OpenAI 兼容接口: {url}/v1/chat/completions)")
    if open_browser:
        t = threading.Timer(0.5, lambda: webbrowser.open(url))
        t.daemon = True
        t.start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止网关服务。")
    finally:
        server.server_close()
