"""Bounded provider access: concurrency, timeout, retry and structured output."""

from __future__ import annotations

import json
import re
import threading
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from ..config import ExecutionMode, ThinkAirsonConfig
from ..exceptions import (
    CancellationError,
    InvalidOutputError,
    ProviderError,
    ThinkAirsonError,
    ThinkAirsonTimeoutError,
)
from ..execution import RunContext
from ..logs import logger, redact
from ..netguard import offline_guard
from .base import GenerationRequest, GenerationResponse, LLMProvider

M = TypeVar("M", bound=BaseModel)

_FENCE = re.compile(r"^\s*```(?:json)?\s*\n(.*?)\n?```\s*$", re.DOTALL)


class LLMClient:
    def __init__(self, config: ThinkAirsonConfig) -> None:
        self._config = config
        self._slots = threading.BoundedSemaphore(config.max_concurrent_llm_calls)

    def generate(
        self, ctx: RunContext, provider: LLMProvider, request: GenerationRequest
    ) -> GenerationResponse:
        abandoned = threading.Event()
        request = request.model_copy(update={"should_stop": abandoned.is_set})

        def call() -> GenerationResponse:
            # Held by the worker, so an abandoned call still counts until it really ends.
            with self._slots, offline_guard(self._config.mode is ExecutionMode.OFFLINE):
                if abandoned.is_set():
                    raise ProviderError("Generation was abandoned")
                try:
                    return provider.generate(request)
                except ThinkAirsonError:
                    raise
                except Exception as exc:
                    raise ProviderError(f"{type(exc).__name__}: {redact(str(exc))}") from exc

        attempt = 0
        while True:
            attempt += 1
            try:
                try:
                    response = ctx.call(call, timeout=self._config.provider_timeout_seconds)
                except (CancellationError, ThinkAirsonTimeoutError):
                    abandoned.set()
                    raise
                if not isinstance(response, GenerationResponse):
                    raise ProviderError("Provider did not return a GenerationResponse")
                return response
            except ProviderError as exc:
                logger.warning(
                    "provider call failed",
                    extra={
                        "research_id": ctx.run_id,
                        "provider": provider.name,
                        "attempt": attempt,
                        "error_type": type(exc).__name__,
                    },
                )
                if not exc.retryable or attempt > self._config.max_retries:
                    raise
            ctx.sleep(self._config.retry_backoff_seconds * 2 ** (attempt - 1))

    def generate_structured(
        self, ctx: RunContext, provider: LLMProvider, request: GenerationRequest, schema: type[M]
    ) -> M:
        """Generate and validate. Invalid output gets one repair attempt, then an error."""
        request = request.model_copy(update={"json_schema": schema.model_json_schema()})
        problem = ""
        for attempt in range(2):
            prompt = request.prompt
            if attempt:
                prompt += f"\n\nYour previous reply was rejected: {problem}\nReply with JSON only."
            response = self.generate(ctx, provider, request.model_copy(update={"prompt": prompt}))
            try:
                return schema.model_validate(json.loads(_unfence(response.text)))
            except ValidationError as exc:
                first = exc.errors(include_input=False, include_url=False)[0]
                problem = f"{'.'.join(map(str, first['loc'])) or 'root'}: {first['msg']}"
            except (json.JSONDecodeError, RecursionError):
                problem = "not valid JSON"
        raise InvalidOutputError(f"Model output did not match the schema ({redact(problem)})")


def _unfence(text: str) -> str:
    match = _FENCE.match(text)
    return match.group(1) if match else text
