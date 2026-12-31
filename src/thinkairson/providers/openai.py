"""OpenAI and OpenAI-compatible servers, using only the standard library."""

from __future__ import annotations

import http.client
import json
import ssl
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from urllib.parse import urlsplit

from pydantic import SecretStr

from ..exceptions import ConfigurationError, ProviderError, ProviderTimeoutError
from ..logs import redact
from ..netguard import is_loopback
from .base import (
    GenerationRequest,
    GenerationResponse,
    LLMProvider,
    ProviderHealth,
    ProviderLocality,
)

OPENAI_URL = "https://api.openai.com/v1"
_MAX_REPLY_BYTES = 20_000_000
_OPTIONAL = ("temperature", "response_format", "max_completion_tokens")


class OpenAICompatibleProvider(LLMProvider):
    """Talks to any server with the `/chat/completions` API.

    It counts as a network provider, even on this machine, because such servers often forward to
    a cloud service and there is no way to ask them. Pass `local=True` only if you know that a
    server on this machine keeps prompts here. Proxy settings and redirects are never followed.
    """

    name = "openai-compatible"

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | SecretStr | None = None,
        default_model: str | None = None,
        local: bool = False,
    ) -> None:
        parts = urlsplit(base_url)
        try:
            port = parts.port
        except ValueError:
            raise ConfigurationError("The server URL has an invalid port") from None
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ConfigurationError("The server URL must look like https://host/v1")
        if parts.username or parts.password or parts.query or parts.fragment:
            raise ConfigurationError("The server URL must not contain credentials or a query")
        loopback = is_loopback(parts.hostname)
        if local and not loopback:
            raise ConfigurationError("Only a server on this machine can be declared local")
        key = api_key.get_secret_value() if isinstance(api_key, SecretStr) else api_key
        if key and not (key.isascii() and key.isprintable() and " " not in key):
            raise ConfigurationError("The API key contains characters that are not allowed")
        if key and parts.scheme == "http" and not loopback:
            raise ConfigurationError("An API key is only sent over https")
        self._secure = parts.scheme == "https"
        self._host = parts.hostname
        self._port = port or (443 if self._secure else 80)
        self._path = parts.path.rstrip("/")
        self._key = SecretStr(key) if key else None
        self._default_model = default_model
        self._refused: set[tuple[str, str]] = set()  # (model, parameter) the server rejected
        self._lock = threading.Lock()
        self.locality = ProviderLocality.LOCAL if local else ProviderLocality.NETWORK

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        deadline = time.monotonic() + request.timeout_seconds
        model = request.model or self._default_model
        if not model:
            raise ProviderError("No model is configured; set `model`")
        # Servers and models differ in what they accept. Each refusal removes one parameter, so
        # this ends after at most one more attempt than there are optional parameters.
        while True:
            try:
                return self._attempt(request, model, deadline)
            except _RefusedError as refused:
                with self._lock:
                    self._refused.add((model, refused.parameter))

    def _attempt(
        self, request: GenerationRequest, model: str, deadline: float
    ) -> GenerationResponse:
        body = self._body(request, model)
        pieces: list[str] = []
        reason: object = None
        with self._open("POST", "/chat/completions", body, deadline) as response:
            size = 0
            while line := response.readline(_MAX_REPLY_BYTES):
                size += len(line)
                if size > _MAX_REPLY_BYTES:
                    raise ProviderError("The model's reply is too large")
                # Closing the connection makes most servers stop generating.
                if request.should_stop is not None and request.should_stop():
                    raise ProviderError("Generation was abandoned")
                if time.monotonic() >= deadline:
                    raise ProviderTimeoutError("The model exceeded the time limit")
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                event = _parse(data)
                if event.get("error"):
                    raise ProviderError(f"The model server reported: {_message(event)}")
                choices = event.get("choices")
                choice = choices[0] if isinstance(choices, list) and choices else {}
                if not isinstance(choice, dict):
                    raise ProviderError("Unexpected reply from the model server")
                delta = choice.get("delta")
                if isinstance(delta, dict):
                    if delta.get("refusal"):
                        raise ProviderError("The model refused to answer")
                    pieces.append(str(delta.get("content") or ""))
                reason = choice.get("finish_reason") or reason
        if reason is None:
            raise ProviderError("The model server closed the connection early", retryable=True)
        if reason == "length":
            raise ProviderError("The model stopped at the output limit; raise max_output_tokens")
        if reason == "content_filter":
            raise ProviderError("The model server's content filter stopped the answer")
        return GenerationResponse(text="".join(pieces), model=model)

    def _body(self, request: GenerationRequest, model: str) -> dict[str, Any]:
        with self._lock:
            refused = {parameter for name, parameter in self._refused if name == model}
        system = request.system
        body: dict[str, Any] = {"model": model, "stream": True}
        if "max_completion_tokens" in refused:
            body["max_tokens"] = request.max_output_tokens  # the older name
        else:
            body["max_completion_tokens"] = request.max_output_tokens
        if "temperature" not in refused:
            body["temperature"] = request.temperature
        if request.json_schema is not None:
            if "response_format" in refused:
                system += "\nReply with JSON only, matching this schema:\n" + json.dumps(
                    request.json_schema
                )
            else:
                body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "reply",
                        "schema": request.json_schema,
                        "strict": False,  # strict mode accepts only part of JSON Schema
                    },
                }
        body["messages"] = [
            {"role": "system", "content": system},
            {"role": "user", "content": request.prompt},
        ]
        return body

    def health(self) -> ProviderHealth:
        """Ask for the list of models. Nothing is generated."""
        try:
            with self._open("GET", "/models", None, time.monotonic() + 10) as response:
                data = response.read(_MAX_REPLY_BYTES + 1)
            items = _parse(data[:_MAX_REPLY_BYTES]).get("data")
        except ProviderError as exc:
            return ProviderHealth(available=False, detail=str(exc))
        names = {str(m.get("id")) for m in items or [] if isinstance(m, dict)}
        wanted = self._default_model
        if wanted and wanted not in names:
            return ProviderHealth(
                available=False, detail=f"The server does not list the model {wanted!r}"
            )
        return ProviderHealth(available=True, detail=f"{len(names)} model(s) listed")

    @contextmanager
    def _open(
        self, method: str, path: str, body: dict[str, Any] | None, deadline: float
    ) -> Iterator[http.client.HTTPResponse]:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ProviderTimeoutError("The model exceeded the time limit")
        # http.client ignores proxy variables and never follows redirects.
        connection = (
            http.client.HTTPSConnection(
                self._host, self._port, timeout=remaining, context=ssl.create_default_context()
            )
            if self._secure
            else http.client.HTTPConnection(self._host, self._port, timeout=remaining)
        )
        headers = {"Content-Type": "application/json"}
        if self._key is not None:
            headers["Authorization"] = f"Bearer {self._key.get_secret_value()}"
        response: http.client.HTTPResponse | None = None
        try:
            payload = None if body is None else json.dumps(body).encode()
            connection.request(method, self._path + path, payload, headers)
            response = connection.getresponse()
            if response.status != 200:
                raise self._problem(response, body or {})
            yield response
        except TimeoutError as exc:
            if isinstance(exc, ProviderError):
                raise
            raise ProviderTimeoutError("The model server did not answer in time") from None
        except ConnectionRefusedError:
            raise ProviderError(f"Cannot reach {self._host}:{self._port}. Is it running?") from None
        except (OSError, http.client.HTTPException) as exc:
            raise ProviderError(
                f"Connection to the model server failed ({type(exc).__name__})", retryable=True
            ) from None
        finally:
            if response is not None:
                response.close()
            connection.close()

    def _problem(self, response: http.client.HTTPResponse, body: dict[str, Any]) -> ProviderError:
        status = response.status
        if status in (401, 403):  # the server's text may repeat part of the key
            return ProviderError(f"The model server refused the API key (HTTP {status})")
        try:
            data = _parse(response.read(10_000))
        except ProviderError:
            data = {}
        detail = _message(data)
        if self._key is not None:
            detail = detail.replace(self._key.get_secret_value(), "[REDACTED]")
        if status in (400, 422):
            error = data.get("error")
            named = str(error.get("param") or "") if isinstance(error, dict) else ""
            for parameter in _OPTIONAL:
                if parameter in body and (named.startswith(parameter) or parameter in detail):
                    return _RefusedError(parameter)
        return ProviderError(
            f"The model server returned HTTP {status} {detail}".rstrip(),
            retryable=status in (408, 409, 429, 500, 502, 503, 504),
        )


class OpenAIProvider(OpenAICompatibleProvider):
    """OpenAI's own service. Always a network provider."""

    name = "openai"

    def __init__(self, api_key: str | SecretStr, *, default_model: str | None = None) -> None:
        super().__init__(OPENAI_URL, api_key=api_key, default_model=default_model)


class _RefusedError(ProviderError):
    """The server does not accept an optional parameter."""

    def __init__(self, parameter: str) -> None:
        super().__init__(f"The server does not accept {parameter!r}")
        self.parameter = parameter


def _parse(data: bytes) -> dict[str, Any]:
    try:
        value = json.loads(data)
    except (ValueError, RecursionError):
        raise ProviderError("The model server sent an unreadable reply") from None
    if not isinstance(value, dict):
        raise ProviderError("Unexpected reply from the model server")
    return value


def _message(data: dict[str, Any]) -> str:
    error = data.get("error")
    text = error.get("message") if isinstance(error, dict) else error
    return redact(str(text or ""))[:300]
