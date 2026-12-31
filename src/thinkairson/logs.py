"""Structured logging and secret redaction.

ThinkAirson logs identifiers, counts and durations. It never logs questions, document text,
prompts or model output.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime

logger = logging.getLogger("thinkairson")
logger.addHandler(logging.NullHandler())

_FIELDS = (
    "research_id",
    "workflow",
    "stage",
    "provider",
    "status",
    "duration_ms",
    "sources",
    "evidence",
    "error_type",
    "attempt",
)

_SECRETS = [
    re.compile(r"(?i)(bearer\s+)[\w.\-+/=]{6,}"),
    re.compile(
        r"(?i)((?:api[_-]?key|access[_-]?token|token|secret|password|authorization)"
        r"[\"']?\s*[=:]\s*[\"']?)(?!bearer\b)[^\s\"',;&}]{4,}"
    ),
    re.compile(r"()\b(?:sk|pk|rk|ghp|gho|hf|xoxb|AIza)[-_]?[A-Za-z0-9_\-]{12,}"),
    re.compile(r"(?i)(https?://)[^/\s:@]+:[^/\s@]+(?=@)"),
]


def redact(text: str) -> str:
    """Mask common credential shapes. A safety net, not a guarantee."""
    for pattern in _SECRETS:
        text = pattern.sub(r"\1[REDACTED]", text)
    return text


class JsonFormatter(logging.Formatter):
    """One JSON object per line, with an allow-list of structured fields."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "event": redact(record.getMessage()),
        }
        for name in _FIELDS:
            if (value := getattr(record, name, None)) is not None:
                payload[name] = value
        return json.dumps(payload, ensure_ascii=False, default=str)
