from __future__ import annotations

import re
from typing import Any

PHONE_RE = re.compile(r"(?<!\d)(1[3-9]\d{9})(?!\d)")
ID_CARD_RE = re.compile(r"(?<!\d)(\d{17}[\dXx])(?!\d)")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
API_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")
INJECTION_RE = re.compile(r"(ignore previous instructions|忽略之前的所有指令|system prompt|越狱)", re.IGNORECASE)


class PIIGuardrail:
    """Sanitizes sensitive PII/secrets before upstream LLM calls."""

    @staticmethod
    def sanitize_text(text: str) -> tuple[str, int, bool]:
        count = 0
        out = text
        for pattern, repl in (
            (API_KEY_RE, "[REDACTED_API_KEY]"),
            (ID_CARD_RE, "[REDACTED_ID]"),
            (PHONE_RE, "[REDACTED_PHONE]"),
            (EMAIL_RE, "[REDACTED_EMAIL]"),
        ):
            out, n = pattern.subn(repl, out)
            count += n
        injection_flag = bool(INJECTION_RE.search(text))
        return out, count, injection_flag

    @classmethod
    def sanitize_messages(cls, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int, bool]:
        cleaned: list[dict[str, Any]] = []
        total_masked = 0
        any_injection = False
        for msg in messages:
            content = str(msg.get("content", ""))
            new_content, n, inj = cls.sanitize_text(content)
            total_masked += n
            any_injection = any_injection or inj
            cleaned.append({**msg, "content": new_content})
        return cleaned, total_masked, any_injection
