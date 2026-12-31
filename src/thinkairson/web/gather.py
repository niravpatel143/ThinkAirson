"""Searching, choosing pages and reading them, within one research run."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode, urlsplit

from ..config import ExecutionMode, ThinkAirsonConfig
from ..exceptions import RetrievalError, ThinkAirsonError
from ..execution import RunContext
from ..logs import redact
from ..models import Document
from ..netguard import offline_guard
from .http import SafeFetcher, TTLCache, parse_url
from .pages import page_to_document
from .search import SearchHit, SearchProvider, SearchReply, SearchRequest

_RESULTS_PER_QUERY = 10
_PAGES_PER_HOST = 2
_WORKERS = 4
_MAX_QUERY_CHARS = 300
_TRACKING = ("utm_", "fbclid", "gclid", "mc_cid", "mc_eid")


@dataclass
class _Candidate:
    hit: SearchHit
    score: float = 0.0


def canonical_url(url: str) -> str:
    """A key that treats trivially different addresses of one page as equal."""
    parts = parse_url(url)
    query = urlencode(
        sorted(
            (key, value)
            for key, value in parse_qsl(parts.query, keep_blank_values=True)
            if not key.lower().startswith(_TRACKING)
        )
    )
    host = (parts.netloc or "").removeprefix("www.")
    return f"{host}{parts.path.rstrip('/')}?{query}"


class WebGatherer:
    def __init__(
        self,
        config: ThinkAirsonConfig,
        fetcher: SafeFetcher,
        provider: SearchProvider | None,
        cache: TTLCache[SearchReply],
    ) -> None:
        self._config = config
        self._fetcher = fetcher
        self._provider = provider
        self._cache = cache
        self._candidates: dict[str, _Candidate] = {}
        self._tried: set[str] = set()
        self._hosts: Counter[str] = Counter()
        self.pages_read = 0

    def search(self, ctx: RunContext, query: str) -> tuple[int, list[str]]:
        """Run one query. Returns how many results it gave, and any warnings."""
        provider = self._provider
        if provider is None:
            raise RetrievalError("No search provider is configured")
        query = query[:_MAX_QUERY_CHARS]
        key = (provider.name, query)
        reply = self._cache.get(key)
        if reply is None:
            reply = self._ask(ctx, provider, query)
            self._cache.put(key, reply)
        for rank, hit in enumerate(reply.hits[:_RESULTS_PER_QUERY]):
            if hit.document is not None:
                url = f"document:{hit.document.sha256}"
            else:
                try:
                    url = canonical_url(hit.url)
                except RetrievalError:
                    continue
            # Reciprocal rank fusion: pages found by several queries rise.
            self._candidates.setdefault(url, _Candidate(hit)).score += 1 / (60 + rank)
        return len(reply.hits), reply.warnings

    def _ask(self, ctx: RunContext, provider: SearchProvider, query: str) -> SearchReply:
        request = SearchRequest(
            query=query,
            limit=_RESULTS_PER_QUERY,
            timeout_seconds=self._config.web_timeout_seconds,
            should_stop=ctx.is_stopped,
        )

        def call() -> SearchReply:
            with offline_guard(self._config.mode is ExecutionMode.OFFLINE):
                try:
                    reply = provider.search(request)
                except ThinkAirsonError:
                    raise
                except Exception as exc:
                    raise RetrievalError(f"{type(exc).__name__}: {redact(str(exc))}") from exc
            if not isinstance(reply, SearchReply):
                raise RetrievalError("Search provider did not return a SearchReply")
            return reply

        attempt = 0
        while True:
            attempt += 1
            try:
                return ctx.call(call, timeout=self._config.web_timeout_seconds + 1)
            except RetrievalError as exc:
                if not exc.retryable or attempt > self._config.max_retries:
                    raise
            ctx.sleep(self._config.retry_backoff_seconds * 2 ** (attempt - 1))

    def read(self, ctx: RunContext, count: int) -> tuple[list[Document], list[str]]:
        """Read up to `count` of the best unread results. Returns documents and failures.

        Failed pages are replaced by the next best, trying at most twice `count` pages.
        """
        count = min(count, self._config.max_web_pages - self.pages_read)
        documents: list[Document] = []
        failures: list[str] = []
        attempts = 2 * count
        while len(documents) < count and attempts > 0:
            batch = self._next(min(count - len(documents), attempts))
            if not batch:
                break
            attempts -= len(batch)
            ready = [hit.document for hit in batch if hit.document is not None]
            documents += ready
            read, failed = self.fetch(
                ctx, [hit.url for hit in batch if hit.document is None], check_robots=True
            )
            documents += read
            failures += [f"{urlsplit(url).hostname}: {error}" for url, error in failed]
        self.pages_read += len(documents)
        return documents, failures

    def _next(self, count: int) -> list[SearchHit]:
        chosen: list[SearchHit] = []
        for url, candidate in sorted(self._candidates.items(), key=lambda item: -item[1].score):
            if len(chosen) >= count:
                break
            host = url.split("/")[0]
            if url in self._tried:
                continue
            if candidate.hit.document is None:
                if self._hosts[host] >= _PAGES_PER_HOST:
                    continue  # one site must not dominate the evidence
                self._hosts[host] += 1
            self._tried.add(url)
            chosen.append(candidate.hit)
        return chosen

    def fetch(
        self, ctx: RunContext, urls: Sequence[str], *, check_robots: bool
    ) -> tuple[list[Document], list[tuple[str, RetrievalError]]]:
        """Fetch URLs in parallel, keeping their order."""
        if self._config.mode is ExecutionMode.OFFLINE:
            return [], [(url, RetrievalError("Web pages are blocked offline")) for url in urls]

        def load(url: str) -> Document:
            response = self._fetcher.get(url, check_robots=check_robots, should_stop=ctx.is_stopped)
            return page_to_document(
                response,
                max_chars=self._config.max_extracted_chars,
                max_pages=self._config.max_pdf_pages,
                check=ctx.check,
            )

        outcomes = ctx.gather(
            [lambda url=url: load(url) for url in urls],
            timeout=self._config.web_timeout_seconds + 5,
            workers=_WORKERS,
        )
        documents: list[Document] = []
        failures: list[tuple[str, RetrievalError]] = []
        for url, outcome in zip(urls, outcomes, strict=True):
            if isinstance(outcome, Document):
                documents.append(outcome)
            elif isinstance(outcome, RetrievalError):
                failures.append((url, outcome))
            else:
                failures.append((url, RetrievalError(f"Unreadable ({type(outcome).__name__})")))
        return documents, failures
