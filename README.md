# LLM Gateway Pro：生产级多模型 AI 推理网关

面向 **AI 后端 / LLMOps / 稳定性工程** 的轻量级推理网关，开箱即用（零额外重依赖）：

- **OpenAI 兼容代理（含 SSE 流式输出）**：`POST /v1/chat/completions`（支持 `"stream": true`）、`GET /v1/models`、`GET /health`、`GET /metrics`（Prometheus）。
- **智能路由与热切换**：支持 `cost_aware`（简单提问走低价快模型、复杂推理/代码走强模型）、`weighted`（灰度分流）与 `priority` 策略，并支持运行时热切换（`POST /api/strategy`）。
- **高可用韧性 + 预算护栏**：每 Provider 独立三态熔断器（`CLOSED / OPEN / HALF_OPEN`）+ 指数退避重试 + 自动降级 + 多租户令牌桶 RPM/TPM 限流与**单日成本预算上限（`max_daily_cost_usd`）**。
- **倒排索引两级语义缓存 + PII 脱敏**：L1 精确哈希 + L2 n-gram 倒排索引加速余弦语义缓存，上游调用前自动脱敏手机号、身份证、邮箱与 `sk-` 密钥。
- **一键运维台 + Docker 部署**：双击 `start_ui.bat`、`python -m llm_gateway` 或 `docker compose up` 一键启动。

## 快速启动

```powershell
cd F:\workout\llm-gateway-pro

# 方式一：一键打开运维控制台（http://127.0.0.1:8767）
python -m llm_gateway

# 方式二：Docker Compose 一键部署
docker compose up -d --build

# 方式三：命令行并发压测并生成 Markdown 报告
python -m llm_gateway bench --requests 40 --concurrency 8

# 运行全套单元与 HTTP/SSE 集成测试
python -m unittest discover -s tests -v
```

详见架构文档：[docs/ARCHITECTURE_AND_BENCHMARK.md](file:///F:/workout/llm-gateway-pro/docs/ARCHITECTURE_AND_BENCHMARK.md)。
