# LLM Gateway Pro 架构设计与压测指南

```mermaid
flowchart LR
    Client["OpenAI SDK / PDF-TOC-Cloud / SQL-Agent"] --> RL["Token-Bucket 限流 (RPM/TPM)"]
    RL --> PII["PII 脱敏护栏 (手机/邮箱/身份证/API Key)"]
    PII --> Cache["两级语义缓存 (L1 SHA-256 + L2 Cosine)"]
    Cache -- 命中 --> Resp["返回响应 ($0, <2ms)"]
    Cache -- 未命中 --> Router["SmartRouter (成本分级 / 加权 / 优先级)"]
    Router --> CB["3态熔断器 (CLOSED/OPEN/HALF_OPEN)"]
    CB --> Up1["Fast/Cheap Provider"]
    CB --> Up2["Strong Provider"]
    CB -- 失败自动降级 --> Up3["Backup Fallback"]
    Up1 & Up2 & Up3 --> Ledger["SQLite 成本审计 + Prometheus /metrics"]
```

## 核心工程亮点
1. **标准 OpenAI 协议兼容**：`POST /v1/chat/completions` 与 `GET /v1/models`，任何现有项目只需把 `base_url` 改为 `http://127.0.0.1:8767/v1` 即可无缝接入。
2. **两级语义缓存**：L1 精确哈希毫秒命中；L2 字符 n-gram 余弦相似度捕获改写/同义重复提问，大幅削减 Token 账单与 P95 延迟。
3. **三态熔断器与自动降级**：连续失败达阈值自动进入 `OPEN` 状态跳过故障节点，冷却后 `HALF_OPEN` 探活恢复。
4. **可观测性**：内置 SQLite 账本统计 P50/P95/P99、缓存命中率、成本节省比，并原生暴露 Prometheus `/metrics`。
