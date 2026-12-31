"""Validated, immutable configuration."""

from __future__ import annotations

import os
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, field_validator

from .exceptions import ConfigurationError

ENV_PREFIX = "THINKAIRSON_"


class ExecutionMode(StrEnum):
    OFFLINE = "offline"
    HYBRID = "hybrid"
    ONLINE = "online"


class ThinkAirsonConfig(BaseModel):
    """Engine settings. Unknown keys are rejected so that typos never pass silently."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: ExecutionMode = ExecutionMode.OFFLINE

    provider: str | None = Field(
        default=None, description="Registered provider to use. None means extractive, no model."
    )
    model: str | None = Field(default=None, description="Model name passed to the provider.")
    ollama_url: str = Field(
        default="http://127.0.0.1:11434", description="Used when `provider` is 'ollama'."
    )
    ollama_allow_cloud_models: bool = Field(
        default=False, description="Permit Ollama models that send prompts to ollama.com."
    )
    openai_api_key: SecretStr | None = Field(
        default=None,
        description="Used when `provider` is 'openai'. from_env also accepts OPENAI_API_KEY.",
    )
    compatible_url: str | None = Field(
        default=None, description="Used when `provider` is 'openai-compatible'; ends in /v1."
    )
    compatible_api_key: SecretStr | None = Field(
        default=None, description="Key for `compatible_url`, if it needs one."
    )
    compatible_is_local: bool = Field(
        default=False,
        description="Promise that the server at `compatible_url` runs on this machine and does "
        "not forward prompts, so that offline mode may use it.",
    )
    max_output_tokens: int = Field(default=1024, ge=16, le=32_768)
    max_prompt_chars: int = Field(default=12_000, ge=1_000, le=1_000_000)
    provider_timeout_seconds: float = Field(default=120.0, gt=0, le=3_600)
    max_retries: int = Field(default=1, ge=0, le=10)
    retry_backoff_seconds: float = Field(default=1.0, ge=0, le=60)
    max_concurrent_llm_calls: int = Field(default=1, ge=1, le=32)

    research_timeout_seconds: float = Field(default=300.0, gt=0, le=86_400)
    max_tasks: int = Field(default=24, ge=5, le=50)
    max_evidence: int = Field(
        default=20,
        ge=1,
        le=200,
        description="Passages gathered to answer. Checks and comparisons may add a few more.",
    )
    max_question_chars: int = Field(default=4_000, ge=10, le=100_000)

    planner: Literal["rules", "model"] = Field(
        default="rules", description="'model' asks the configured provider to split the question."
    )
    max_iterations: int = Field(
        default=2, ge=1, le=5, description="Search rounds. Later rounds only fill gaps."
    )

    search_provider: str | None = Field(
        default=None, description="Registered search provider, such as 'searxng'."
    )
    searxng_url: str = Field(
        default="http://127.0.0.1:8080", description="Used when `search_provider` is 'searxng'."
    )
    max_web_pages: int = Field(default=8, ge=1, le=50, description="Pages read per research.")
    max_page_bytes: int = Field(default=3_000_000, ge=1_000, le=100_000_000)
    web_timeout_seconds: float = Field(default=15.0, gt=0, le=300)
    web_cache_seconds: float = Field(
        default=900.0, ge=0, le=86_400, description="In-memory reuse of searches and pages."
    )
    respect_robots: bool = Field(
        default=True, description="Skip search results whose robots.txt disallows us."
    )

    verifier: Literal["rules", "model"] = Field(
        default="rules",
        description="'model' also asks the configured provider to judge each statement.",
    )
    max_claims: int = Field(default=20, ge=1, le=200, description="Statements checked per run.")
    stale_after_days: int = Field(
        default=730, ge=1, le=36_500, description="Older dated sources count as outdated."
    )

    max_documents: int = Field(default=200, ge=1, le=10_000)
    max_document_bytes: int = Field(default=10_000_000, ge=1, le=500_000_000)
    max_extracted_chars: int = Field(default=20_000_000, ge=1, le=500_000_000)
    max_pdf_pages: int = Field(default=2_000, ge=1, le=100_000)
    chunk_chars: int = Field(default=1_000, ge=200, le=10_000)
    allowed_directories: tuple[Path, ...] | None = Field(
        default=None, description="If set, only files inside these directories may be read."
    )

    database_path: Path | None = Field(
        default=None, description="SQLite file for research history. None keeps it in memory."
    )
    retention_days: int | None = Field(
        default=None, ge=1, le=36_500, description="Delete older research. None keeps everything."
    )
    max_stored_results: int = Field(
        default=32, ge=0, le=10_000, description="History size when no database_path is set."
    )

    @field_validator("provider", "model", "search_provider")
    @classmethod
    def _blank_is_none(cls, value: str | None) -> str | None:
        return (value.strip() or None) if value is not None else None

    @classmethod
    def load(cls, value: ThinkAirsonConfig | Mapping[str, Any] | None = None) -> ThinkAirsonConfig:
        """Build a config from an instance, a mapping, or defaults."""
        if isinstance(value, ThinkAirsonConfig):
            return value
        try:
            return cls.model_validate(dict(value or {}))
        except ValidationError as exc:
            raise ConfigurationError(_describe(exc)) from None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, **overrides: Any) -> ThinkAirsonConfig:
        """Read ``THINKAIRSON_<FIELD>`` variables. Unrecognised names are an error.

        ``THINKAIRSON_ALLOWED_DIRECTORIES`` is split on ``os.pathsep``.
        """
        source = os.environ if env is None else env
        values: dict[str, Any] = {}
        for key, raw in source.items():
            if not key.upper().startswith(ENV_PREFIX) or not raw.strip():
                continue
            if key.upper().startswith((f"{ENV_PREFIX}SERVER_", f"{ENV_PREFIX}TEST_")):
                continue
            field = key[len(ENV_PREFIX) :].lower()
            values[field] = (
                [part for part in raw.split(os.pathsep) if part]
                if field == "allowed_directories"
                else raw.strip()
            )
        # The usual name, but only for OpenAI itself: another server must never receive this key.
        if (
            {**values, **overrides}.get("provider") == "openai"
            and "openai_api_key" not in {**values, **overrides}
            and (key := source.get("OPENAI_API_KEY", "").strip())
        ):
            values["openai_api_key"] = key
        return cls.load({**values, **overrides})


def _describe(exc: ValidationError) -> str:
    # Input values are left out on purpose: they may contain secrets.
    parts = [
        f"{'.'.join(str(p) for p in e['loc']) or 'config'}: {e['msg']}"
        for e in exc.errors(include_input=False, include_url=False)
    ]
    return "Invalid configuration: " + "; ".join(parts)
