"""Ollama provider, using only the standard library."""

from __future__ import annotations

import http.client
import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from urllib.parse import urlsplit

from ..exceptions import ConfigurationError, ProviderError, ProviderTimeoutError
from ..netguard import is_loopback
from .base import (
    GenerationRequest,
    GenerationResponse,
    LLMProvider,
    ProviderHealth,
    ProviderLocality,
)

_MAX_REPLY_BYTES = 20_000_000
_CONTEXT_STEP = 4_096


class OllamaProvider(LLMProvider):
    """Talks to an Ollama server.

    A loopback Ollama can still forward prompts to ollama.com when a *cloud* model is selected.
    Those models are refused unless `allow_cloud_models=True`, which makes this provider count
    as a network provider. Proxy settings and redirects are never followed.
    """

    name = "ollama"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        *,
        default_model: str | None = None,
        allow_cloud_models: bool = False,
    ) -> None:
        parts = urlsplit(base_url)
        try:
            port = parts.port
        except ValueError:
            raise ConfigurationError("Ollama URL has an invalid port") from None
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ConfigurationError("Ollama URL must look like http://127.0.0.1:11434")
        if parts.username or parts.password or parts.query or parts.fragment:
            raise ConfigurationError("Ollama URL must not contain credentials, query or fragment")
        self._secure = parts.scheme == "https"
        self._host = parts.hostname
        self._port = port or (443 if self._secure else 11434)
        self._path = parts.path.rstrip("/")
        self._default_model = default_model
        self._allow_cloud = allow_cloud_models
        self.locality = (
            ProviderLocality.LOCAL
            if is_loopback(self._host) and not allow_cloud_models
            else ProviderLocality.NETWORK
        )

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        deadline = time.monotonic() + request.timeout_seconds
        model = request.model or self._default_model
        if not model:
            raise ProviderError("No Ollama model is configured; set `model`")
        self._refuse_cloud(model, deadline)
        body: dict[str, Any] = {
            "model": model,
            "stream": True,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.prompt},
            ],
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_output_tokens,
                "num_ctx": _context_size(request),
            },
        }
        if request.json_schema is not None:
            body["format"] = request.json_schema
        pieces: list[str] = []
        with self._open("POST", "/api/chat", body, deadline) as response:
            size = 0
            finished = False
            while line := response.readline(_MAX_REPLY_BYTES):
                size += len(line)
                if size > _MAX_REPLY_BYTES:
                    raise ProviderError("Ollama reply is too large")
                # Closing the connection makes Ollama stop generating.
                if request.should_stop is not None and request.should_stop():
                    raise ProviderError("Generation was abandoned")
                if time.monotonic() >= deadline:
                    raise ProviderTimeoutError("Ollama exceeded the time limit")
                event = _parse(line)
                if "error" in event:
                    raise ProviderError(f"Ollama: {event['error']}")
                message = event.get("message")
                if isinstance(message, dict):
                    pieces.append(str(message.get("content") or ""))
                if event.get("done"):
                    if event.get("done_reason") == "length":
                        raise ProviderError(
                            "Ollama stopped at the output limit; raise max_output_tokens"
                        )
                    finished = True
                    break
        if not finished:
            raise ProviderError("Ollama closed the connection early", retryable=True)
        return GenerationResponse(text="".join(pieces), model=model)

    def models(self, *, timeout: float = 10.0) -> list[str]:
        """Names of installed models."""
        data = self._json("GET", "/api/tags", None, time.monotonic() + timeout)
        items = data.get("models")
        if not isinstance(items, list):
            raise ProviderError("Unexpected reply from Ollama")
        return sorted(str(m["name"]) for m in items if isinstance(m, dict) and "name" in m)

    def health(self) -> ProviderHealth:
        try:
            installed = self.models()
        except ProviderError as exc:
            return ProviderHealth(available=False, detail=str(exc))
        wanted = self._default_model
        if wanted and wanted not in installed and f"{wanted}:latest" not in installed:
            return ProviderHealth(
                available=False,
                detail=f"Model {wanted!r} is not installed. Run: ollama pull {wanted}",
            )
        return ProviderHealth(available=True, detail=f"{len(installed)} model(s) installed")

    def _refuse_cloud(self, model: str, deadline: float) -> None:
        if self._allow_cloud:
            return
        info = self._json("POST", "/api/show", {"model": model}, deadline)
        if info.get("remote_host") or info.get("remote_model"):
            raise ProviderError(
                f"Model {model!r} runs in Ollama's cloud, so prompts would leave this machine"
            )

    def _json(
        self, method: str, path: str, body: dict[str, Any] | None, deadline: float
    ) -> dict[str, Any]:
        with self._open(method, path, body, deadline) as response:
            data = response.read(_MAX_REPLY_BYTES + 1)
        if len(data) > _MAX_REPLY_BYTES:
            raise ProviderError("Ollama reply is too large")
        return _parse(data)

    @contextmanager
    def _open(
        self, method: str, path: str, body: dict[str, Any] | None, deadline: float
    ) -> Iterator[http.client.HTTPResponse]:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ProviderTimeoutError("Ollama exceeded the time limit")
        # http.client ignores proxy variables and never follows redirects.
        kind = http.client.HTTPSConnection if self._secure else http.client.HTTPConnection
        connection = kind(self._host, self._port, timeout=remaining)
        response: http.client.HTTPResponse | None = None
        try:
            payload = None if body is None else json.dumps(body).encode()
            connection.request(
                method, self._path + path, payload, {"Content-Type": "application/json"}
            )
            response = connection.getresponse()
            if response.status != 200:
                raise self._http_error(response, body)
            yield response
        except TimeoutError as exc:
            if isinstance(exc, ProviderError):
                raise
            raise ProviderTimeoutError("Ollama did not answer in time") from None
        except ConnectionRefusedError:
            raise ProviderError(
                f"Cannot reach Ollama at {self._host}:{self._port}. Is it running?"
            ) from None
        except (OSError, http.client.HTTPException) as exc:
            raise ProviderError(
                f"Connection to Ollama failed ({type(exc).__name__})", retryable=True
            ) from None
        finally:
            if response is not None:
                response.close()
            connection.close()

    @staticmethod
    def _http_error(
        response: http.client.HTTPResponse, body: dict[str, Any] | None
    ) -> ProviderError:
        try:
            detail = str(_parse(response.read(10_000)).get("error", ""))[:300]
        except ProviderError:
            detail = ""
        if response.status == 404 and body:
            model = body.get("model")
            return ProviderError(f"Model {model!r} is not installed. Run: ollama pull {model}")
        return ProviderError(
            f"Ollama returned HTTP {response.status} {detail}".rstrip(),
            retryable=response.status in (429, 502, 503, 504),
        )


def _parse(data: bytes) -> dict[str, Any]:
    try:
        value = json.loads(data)
    except (ValueError, RecursionError):
        raise ProviderError("Ollama sent an unreadable reply") from None
    if not isinstance(value, dict):
        raise ProviderError("Unexpected reply from Ollama")
    return value


def _context_size(request: GenerationRequest) -> int:
    """Context window to request. Ollama silently cuts prompts that exceed its default.

    UTF-8 bytes / 3 overestimates tokens for ordinary text. Rounding up in steps avoids
    reloading the model for every slightly different prompt.
    """
    prompt_bytes = len(request.system.encode()) + len(request.prompt.encode())
    needed = prompt_bytes // 3 + request.max_output_tokens + 256
    return -(-needed // _CONTEXT_STEP) * _CONTEXT_STEP
