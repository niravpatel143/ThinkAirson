"""Search provider contract and the SearXNG implementation."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, ClassVar
from urllib.parse import urlencode, urlsplit

from pydantic import BaseModel, ConfigDict, Field

from ..exceptions import ConfigurationError, RetrievalError
from ..models import Document
from ..providers.base import ProviderHealth, ProviderLocality
from ..text import normalize
from .http import trusted_get

_MAX_REPLY_BYTES = 5_000_000


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    query: str = Field(repr=False)
    limit: int = 10
    timeout_seconds: float = 15.0
    should_stop: Callable[[], bool] = Field(default=lambda: False, exclude=True, repr=False)


class SearchHit(BaseModel):
    """One result. ThinkAirson reads the page itself; the snippet is never used as evidence.

    A data source that already has the full text can set `document`, and nothing is fetched.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    url: str
    title: str = ""
    snippet: str = ""
    document: Document | None = None


class SearchReply(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    hits: list[SearchHit]
    warnings: list[str] = Field(default_factory=list)


class SearchProvider(ABC):
    """Subclass to connect a search service or your own data.

    A LOCAL provider must not cause any network traffic. It can be used in offline mode, where
    its hits need to carry `document`.
    """

    name: ClassVar[str]
    locality: ProviderLocality

    @abstractmethod
    def search(self, request: SearchRequest) -> SearchReply:
        """Return hits, best first, or raise RetrievalError."""

    @abstractmethod
    def health(self) -> ProviderHealth:
        """Report whether the provider can currently serve requests."""


class SearxngProvider(SearchProvider):
    """Uses a SearXNG server you run or trust. Its settings.yml must allow the JSON format."""

    name = "searxng"
    # Even a server on this machine forwards queries to public search engines.
    locality = ProviderLocality.NETWORK

    def __init__(self, base_url: str = "http://127.0.0.1:8080") -> None:
        try:
            parts = urlsplit(base_url)
            valid = parts.scheme in ("http", "https") and parts.hostname and parts.port != 0
        except ValueError:
            valid = False
        if not valid:
            raise ConfigurationError("SearXNG URL must look like http://127.0.0.1:8080")
        if "@" in parts.netloc or parts.query or parts.fragment:
            raise ConfigurationError("SearXNG URL must not contain credentials, query or fragment")
        self._base = base_url.rstrip("/")

    def search(self, request: SearchRequest) -> SearchReply:
        query = urlencode({"q": request.query, "format": "json"})
        response = trusted_get(
            f"{self._base}/search?{query}",
            timeout=request.timeout_seconds,
            max_bytes=_MAX_REPLY_BYTES,
            should_stop=request.should_stop,
        )
        if response.status == 403:
            raise RetrievalError(
                "SearXNG refused the request. Add 'json' to search.formats in its settings.yml"
            )
        if response.status == 429:
            raise RetrievalError("SearXNG is limiting requests", retryable=True)
        if response.status != 200:
            raise RetrievalError(
                f"SearXNG returned HTTP {response.status}", retryable=response.status >= 500
            )
        try:
            data = json.loads(response.body)
            results = data["results"]
            failed = data.get("unresponsive_engines") or []
            hits = [_hit(item) for item in results if isinstance(item, dict) and item.get("url")]
        except (ValueError, RecursionError, KeyError, TypeError, AttributeError):
            raise RetrievalError("SearXNG sent an unexpected reply; check searxng_url") from None
        engines = sorted({str(item[0]) for item in failed if isinstance(item, list) and item})
        if not hits and engines:
            raise RetrievalError(
                f"SearXNG found nothing because these engines failed: {', '.join(engines)[:200]}",
                retryable=True,
            )
        warnings = [f"Search engines that did not respond: {', '.join(engines)[:200]}."]
        return SearchReply(hits=hits[: request.limit], warnings=warnings if engines else [])

    def health(self) -> ProviderHealth:
        try:
            response = trusted_get(f"{self._base}/healthz", timeout=5, max_bytes=10_000)
        except RetrievalError as exc:
            return ProviderHealth(available=False, detail=str(exc))
        if response.status != 200:
            return ProviderHealth(available=False, detail=f"HTTP {response.status}")
        return ProviderHealth(
            available=True, detail="Server is up. JSON output is only checked by a real search"
        )


def _hit(item: dict[str, Any]) -> SearchHit:
    return SearchHit(
        url=str(item["url"]),
        title=normalize(str(item.get("title") or ""))[:300],
        snippet=normalize(str(item.get("content") or ""))[:1_000],
    )
