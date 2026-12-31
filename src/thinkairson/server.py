"""Optional HTTP API. Needs the `server` extra.

Clients cannot change the mode, model or limits, and cannot name files on the server: those are
fixed by whoever starts it.
"""

from __future__ import annotations

import argparse
import asyncio
import hmac
import os
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager, contextmanager
from typing import Any, Literal, TypeVar, cast

from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

from . import __version__
from .config import ThinkAirsonConfig
from .engine import ThinkAirson
from .exceptions import (
    ConfigurationError,
    DocumentProcessingError,
    InputError,
    ProviderError,
    ThinkAirsonError,
    ThinkAirsonTimeoutError,
)
from .html import CONTENT_POLICY, markdown_to_html
from .jobs import Job, JobManager, JobState, Outcome, QueueFullError, Run
from .logs import logger, redact
from .models import (
    AnalysisKind,
    AnalysisResult,
    ComparisonResult,
    Criterion,
    Depth,
    Document,
    ResearchPlan,
    ResearchResult,
    VerificationReport,
)
from .report import render_markdown

try:
    from fastapi import FastAPI, Request
    from fastapi.exceptions import RequestValidationError
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse, PlainTextResponse, Response
    from starlette.exceptions import HTTPException
    from starlette.types import ASGIApp, Message, Receive, Scope, Send
except ImportError as exc:  # pragma: no cover
    raise ImportError("The server needs FastAPI: pip install 'thinkairson[server]'") from exc

R = TypeVar("R", bound=ResearchResult | VerificationReport | ComparisonResult | AnalysisResult)

_LOOPBACK = ("127.0.0.1", "localhost", "[::1]")
_PREFIX = "THINKAIRSON_SERVER_"
_BODY_SECONDS = 30
_MAX_CLIENTS = 10_000


class ServerSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    api_key: SecretStr | None = Field(
        default=None, min_length=16, description="Clients send it as X-API-Key or a bearer token."
    )
    allowed_hosts: tuple[str, ...] | None = Field(
        default=None,
        description="Accepted Host headers. Default: this computer only, or any with an api_key.",
    )
    cors_origins: tuple[str, ...] = Field(
        default=(), description="Websites whose scripts may call the API."
    )
    max_request_bytes: int = Field(default=2_000_000, ge=1_000, le=100_000_000)
    submissions_per_minute: int = Field(default=30, ge=1, le=100_000)
    reads_per_minute: int = Field(default=300, ge=1, le=1_000_000)
    workers: int = Field(default=1, ge=1, le=32, description="Jobs run at the same time.")
    max_queued: int = Field(default=20, ge=1, le=10_000)

    @classmethod
    def load(cls, value: ServerSettings | Mapping[str, Any] | None = None) -> ServerSettings:
        if isinstance(value, ServerSettings):
            return value
        try:
            return cls.model_validate(dict(value or {}))
        except ValidationError as exc:
            # Values are left out on purpose: one of them is the key.
            detail = "; ".join(
                f"{'.'.join(map(str, e['loc']))}: {e['msg']}"
                for e in exc.errors(include_input=False, include_url=False)
            )
            raise ConfigurationError(f"Invalid server settings: {detail}") from None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> ServerSettings:
        """Read `THINKAIRSON_SERVER_<FIELD>`. Lists are comma-separated."""
        values: dict[str, Any] = {}
        for key, raw in (os.environ if env is None else env).items():
            if key.upper().startswith(_PREFIX) and raw.strip():
                name = key[len(_PREFIX) :].lower()
                values[name] = (
                    tuple(part.strip() for part in raw.split(",") if part.strip())
                    if name in ("allowed_hosts", "cors_origins")
                    else raw.strip()
                )
        return cls.load(values)


# -- request bodies ------------------------------------------------------------------------


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DocumentBody(_Body):
    text: str = Field(min_length=1)
    title: str = Field(default="Untitled text", min_length=1, max_length=200)
    type: Literal["text", "markdown"] = "text"


class PlanBody(_Body):
    question: str = Field(min_length=1)
    depth: Depth = Depth.STANDARD


class _SourcesBody(_Body):
    documents: list[DocumentBody] | None = Field(
        default=None, max_length=200, description="Omit to use the server's own collection."
    )
    urls: list[str] | None = Field(default=None, max_length=50)

    def loaded(self) -> list[Document] | None:
        return None if self.documents is None else _documents(self.documents)


class ResearchBody(_SourcesBody):
    question: str = Field(min_length=1)
    depth: Depth = Depth.STANDARD


class VerifyBody(_SourcesBody):
    claims: str | list[str]


class CompareBody(_SourcesBody):
    options: list[str] = Field(max_length=50)
    criteria: list[str | Criterion] = Field(max_length=50)
    budget: str | None = Field(default=None, max_length=100)


class AnalyzeBody(_Body):
    documents: list[DocumentBody] | None = Field(default=None, max_length=200)
    kinds: list[AnalysisKind] | None = Field(default=None, min_length=1, max_length=10)
    summary_sentences: int = Field(default=3, ge=1, le=50)


class ErrorDetail(_Body):
    type: str
    message: str


class ErrorBody(_Body):
    error: ErrorDetail


def _documents(items: Sequence[DocumentBody]) -> list[Document]:
    return [Document.from_text(d.text, title=d.title, source_type=d.type) for d in items]


# -- protection ----------------------------------------------------------------------------


class _Limiter:
    """A token bucket per client, in memory. Behind a proxy all clients look like one."""

    def __init__(self, per_minute: int) -> None:
        self._rate = per_minute / 60
        self._size = float(max(1, per_minute))
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()

    def _level(self, client: str) -> float:
        level, then = self._buckets.get(client, (self._size, time.monotonic()))
        return min(self._size, level + (time.monotonic() - then) * self._rate)

    def empty(self, client: str) -> bool:
        return self._level(client) < 1

    def take(self, client: str) -> bool:
        level = self._level(client)
        allowed = level >= 1
        self._buckets[client] = (level - 1 if allowed else level, time.monotonic())
        self._buckets.move_to_end(client)
        while len(self._buckets) > _MAX_CLIENTS:
            self._buckets.popitem(last=False)
        return allowed

    @property
    def wait(self) -> str:
        return str(max(1, round(1 / self._rate)))


class _Gate:
    """Checks host, key, rate and size before anything reads the request."""

    def __init__(self, app: ASGIApp, settings: ServerSettings) -> None:
        self._app = app
        self._key = settings.api_key.get_secret_value().encode() if settings.api_key else None
        hosts = settings.allowed_hosts or (("*",) if self._key else _LOOPBACK)
        self._hosts = {host.lower() for host in hosts}
        self._limit = settings.max_request_bytes
        self._submissions = _Limiter(settings.submissions_per_minute)
        self._reads = _Limiter(settings.reads_per_minute)
        self._failures = _Limiter(20)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self._app(scope, receive, send)
            return
        if scope["type"] != "http":  # there are no websockets here
            return
        headers = {k.decode("latin-1").lower(): v for k, v in scope["headers"]}
        problem = self._refuse(scope, headers)
        if problem is None:
            body, problem = await self._read(receive, headers)
        if problem is not None:
            await problem(scope, receive, send)
            return
        sent = False

        async def replay() -> Message:
            nonlocal sent
            if sent:
                return await receive()  # later messages only announce a disconnect
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}

        await self._app(scope, replay, send)

    def _refuse(self, scope: Scope, headers: Mapping[str, bytes]) -> Response | None:
        host = headers.get("host", b"").decode("latin-1").lower()
        name = host if host.endswith("]") else host.rpartition(":")[0] or host
        if "*" not in self._hosts and name not in self._hosts:
            # Stops web pages from reaching a local server through DNS rebinding.
            return _error(400, "InvalidHost", "This Host header is not allowed")
        client = scope["client"][0] if scope.get("client") else "unknown"
        if scope["path"] == "/health":
            limiter = self._reads
        else:
            if self._key is not None:
                if self._failures.empty(client):
                    return _busy(self._failures)
                if not hmac.compare_digest(_sent_key(headers), self._key):
                    self._failures.take(client)
                    return _error(
                        401, "Unauthorized", "A valid API key is required",
                        {"WWW-Authenticate": "Bearer"},
                    )  # fmt: skip
            submits = scope["method"] == "POST" and not scope["path"].endswith("/cancel")
            limiter = self._submissions if submits else self._reads
        return None if limiter.take(client) else _busy(limiter)

    async def _read(
        self, receive: Receive, headers: Mapping[str, bytes]
    ) -> tuple[bytes, Response | None]:
        too_large = _error(
            413, "RequestTooLarge", f"The request is larger than {self._limit} bytes"
        )
        declared = headers.get("content-length", b"0")
        if declared.isdigit() and int(declared) > self._limit:
            return b"", too_large
        parts: list[bytes] = []
        size = 0
        try:
            async with asyncio.timeout(_BODY_SECONDS):
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        return b"", _error(400, "Disconnected", "The client went away")
                    part = message.get("body", b"")
                    size += len(part)
                    if size > self._limit:
                        return b"", too_large
                    parts.append(part)
                    if not message.get("more_body", False):
                        return b"".join(parts), None
        except TimeoutError:
            return b"", _error(408, "RequestTimeout", "The request body took too long to arrive")


def _sent_key(headers: Mapping[str, bytes]) -> bytes:
    if key := headers.get("x-api-key"):
        return key
    kind, _, token = headers.get("authorization", b"").partition(b" ")
    return token.strip() if kind.lower() == b"bearer" else b""


def _error(
    status: int, kind: str, message: str, headers: Mapping[str, str] | None = None
) -> JSONResponse:
    return JSONResponse(
        {"error": {"type": kind, "message": redact(message)}},
        status_code=status,
        headers=dict(headers or {}),
    )


def _busy(limiter: _Limiter) -> JSONResponse:
    return _error(429, "RateLimited", "Too many requests", {"Retry-After": limiter.wait})


_STATUS: tuple[tuple[type[ThinkAirsonError], int], ...] = (
    (QueueFullError, 503),
    (InputError, 422),
    (DocumentProcessingError, 422),
    (ConfigurationError, 400),
    (ThinkAirsonTimeoutError, 504),
    (ProviderError, 502),
)


# -- application ---------------------------------------------------------------------------


def create_app(
    engine: ThinkAirson | ThinkAirsonConfig | Mapping[str, Any] | None = None,
    settings: ServerSettings | Mapping[str, Any] | None = None,
) -> FastAPI:
    """Build the API around an engine. An engine you pass in stays yours to close.

    Without an `api_key`, only requests addressed to this computer are accepted.
    """
    chosen = ServerSettings.load(settings)
    owned = not isinstance(engine, ThinkAirson)
    tw = engine if isinstance(engine, ThinkAirson) else ThinkAirson(engine)
    jobs = JobManager(workers=chosen.workers, max_queued=chosen.max_queued)
    direct = threading.BoundedSemaphore(2)  # plan and analyze answer in the request itself

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        await asyncio.to_thread(jobs.close)
        if owned:
            tw.close()

    app = FastAPI(
        title="ThinkAirson",
        version=__version__,
        lifespan=lifespan,
        docs_url=None,  # those pages load scripts from the internet; /openapi.json is enough
        redoc_url=None,
        responses={422: {"model": ErrorBody}, 429: {"model": ErrorBody}},
    )
    app.add_middleware(_Gate, settings=chosen)
    if chosen.cors_origins:
        app.add_middleware(  # added last, so it is outermost and answers preflight requests
            CORSMiddleware,
            allow_origins=list(chosen.cors_origins),
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["X-API-Key", "Authorization", "Content-Type"],
        )
    _handle_errors(app)

    @contextmanager
    def at_once() -> Iterator[None]:
        if not direct.acquire(blocking=False):
            raise QueueFullError("The server is busy")
        try:
            yield
        finally:
            direct.release()

    def submit(kind: str, run: Run) -> Job:
        return jobs.submit(kind, tw, run)

    def finished(research_id: str) -> Outcome | None:
        result = jobs.result(research_id)
        if result is None and jobs.get(research_id) is None:
            try:
                result = tw.get_result(research_id)  # from history, perhaps an earlier start
            except InputError:
                raise HTTPException(404, "No research with this id") from None
        return _without_paths(result) if result is not None else None

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.post("/research", status_code=202)
    def research(body: ResearchBody) -> Job:
        """Start research. Poll the status, then fetch the result."""
        documents = body.loaded()
        tw._question(body.question)
        tw._sources(documents, body.urls)
        return submit(
            "research",
            lambda job_id, progress: tw.research(
                body.question,
                documents=documents,
                urls=body.urls,
                depth=body.depth,
                research_id=job_id,
                on_progress=progress,
            ),
        )

    @app.post("/research/plan")
    def plan(body: PlanBody) -> ResearchPlan:
        with at_once():
            return tw.plan(body.question, depth=body.depth)

    @app.post("/research/analyze")
    def analyze(body: AnalyzeBody) -> AnalysisResult:
        documents = None if body.documents is None else _documents(body.documents)
        with at_once():
            result = tw.analyze(
                documents, kinds=body.kinds, summary_sentences=body.summary_sentences
            )
        return _without_paths(result)

    @app.post("/research/verify", status_code=202)
    def verify(body: VerifyBody) -> Job:
        """Start checking statements."""
        documents = body.loaded()
        tw._claims(body.claims)
        tw._sources(documents, body.urls)
        return submit(
            "verify",
            lambda job_id, progress: tw.verify(
                body.claims,
                documents=documents,
                urls=body.urls,
                research_id=job_id,
                on_progress=progress,
            ),
        )

    @app.post("/research/compare", status_code=202)
    def compare(body: CompareBody) -> Job:
        """Start comparing options."""
        documents = body.loaded()
        tw._check_comparison(body.options, body.criteria, body.budget)
        tw._sources(documents, body.urls)
        return submit(
            "compare",
            lambda job_id, progress: tw.compare(
                body.options,
                body.criteria,
                documents=documents,
                urls=body.urls,
                budget=body.budget,
                research_id=job_id,
                on_progress=progress,
            ),
        )

    @app.get(
        "/research/{research_id}",
        response_model=ResearchResult | VerificationReport | ComparisonResult,
        responses={202: {"model": Job, "description": "Not finished yet"}},
    )
    def get_result(research_id: str) -> Response:
        """The result; or the job with status 202 while it is not finished."""
        result = finished(research_id)
        if result is not None:
            return Response(result.model_dump_json(), media_type="application/json")
        job = jobs.get(research_id)
        if job is None:
            raise HTTPException(404, "No research with this id")
        if job.done:
            raise HTTPException(409, f"This job was {job.state} and has no result")
        return Response(job.model_dump_json(), status_code=202, media_type="application/json")

    @app.get("/research/{research_id}/status")
    def get_status(research_id: str) -> Job:
        if job := jobs.get(research_id):
            return job
        result = finished(research_id)
        created = tw._store.created(research_id)
        if result is None or created is None:
            raise HTTPException(404, "No research with this id")
        return Job(
            id=research_id,
            kind=_kind(result),
            state=JobState.FINISHED,
            outcome=result.status,
            created_at=created,
            finished_at=created,
        )

    @app.get("/research/{research_id}/report", response_class=PlainTextResponse)
    def get_report(
        research_id: str, format: Literal["markdown", "html"] = "markdown"
    ) -> PlainTextResponse:
        """The research as Markdown or a self-contained HTML page."""
        result = finished(research_id)
        if not isinstance(result, ResearchResult):
            raise HTTPException(409, "There is no research report for this id (yet)")
        report = render_markdown(result)
        if format == "markdown":
            return PlainTextResponse(report, media_type="text/markdown")
        return PlainTextResponse(
            markdown_to_html(report, title=result.question),
            media_type="text/html",
            headers={
                "Content-Security-Policy": CONTENT_POLICY,
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.post("/research/{research_id}/cancel")
    def cancel(research_id: str) -> Job:
        """Ask a job to stop. It may take a moment; poll the status."""
        if not jobs.cancel(research_id):
            finished(research_id)  # 404 if unknown
            raise HTTPException(409, "This job is not running")
        job = jobs.get(research_id)
        if job is None:
            raise HTTPException(404, "No research with this id")
        return job

    @app.delete("/research/{research_id}", status_code=204, response_model=None)
    def delete(research_id: str) -> None:
        """Permanently delete a finished result."""
        job = jobs.get(research_id)
        if job is not None and not job.done:
            raise HTTPException(409, "Cancel this job first")
        forgotten = jobs.forget(research_id)
        if not (tw.delete_research(research_id) or forgotten):
            raise HTTPException(404, "No research with this id")

    return app


def _handle_errors(app: FastAPI) -> None:
    @app.exception_handler(ThinkAirsonError)
    async def known(_: Request, exc: ThinkAirsonError) -> JSONResponse:
        status = next((code for kind, code in _STATUS if isinstance(exc, kind)), 500)
        message = str(exc) if status != 500 else "The request failed"
        headers = {"Retry-After": "5"} if status == 503 else None
        return _error(status, type(exc).__name__, message, headers)

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        # The default reply repeats the input, which may be a whole document.
        detail = "; ".join(
            f"{'.'.join(str(p) for p in e['loc'] if p != 'body') or 'body'}: {e['msg']}"
            for e in exc.errors()[:5]
        )
        return _error(422, "InvalidRequest", detail)

    @app.exception_handler(HTTPException)
    async def http(_: Request, exc: HTTPException) -> JSONResponse:
        return _error(exc.status_code, "RequestError", str(exc.detail), exc.headers)

    @app.exception_handler(Exception)
    async def unexpected(_: Request, exc: Exception) -> JSONResponse:
        logger.error("request crashed", extra={"error_type": type(exc).__name__})
        return _error(500, "InternalError", "The request failed")


def _kind(result: Outcome) -> str:
    if isinstance(result, ResearchResult):
        return "research"
    return "verify" if isinstance(result, VerificationReport) else "compare"


def _without_paths(result: R) -> R:
    """Clients learn the name of a file on the server, never where it is."""
    sources = [
        s.model_copy(update={"uri": f"file:{s.uri.rpartition('/')[2]}"})
        if s.uri.startswith("file:")
        else s
        for s in result.sources
    ]
    return cast(R, result.model_copy(update={"sources": sources}))


# -- command line --------------------------------------------------------------------------


def main(arguments: Sequence[str] | None = None, run: Callable[..., None] | None = None) -> int:
    """`thinkairson-server`. Settings come from THINKAIRSON_* and THINKAIRSON_SERVER_* variables."""
    parser = argparse.ArgumentParser(prog="thinkairson-server", description="ThinkAirson HTTP API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--documents", nargs="*", default=[], help="files clients may research")
    options = parser.parse_args(arguments)
    try:
        settings = ServerSettings.from_env()
        if options.host not in ("127.0.0.1", "localhost", "::1") and settings.api_key is None:
            raise ConfigurationError(
                f"Set {_PREFIX}API_KEY before listening on anything but this computer"
            )
        engine = ThinkAirson(ThinkAirsonConfig.from_env())
        if options.documents:
            engine.add_documents(options.documents)
    except ThinkAirsonError as exc:
        print(f"thinkairson-server: {exc}", file=sys.stderr)
        return 2
    if run is None:
        import uvicorn

        run = uvicorn.run
    try:
        run(create_app(engine, settings), host=options.host, port=options.port, server_header=False)
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
