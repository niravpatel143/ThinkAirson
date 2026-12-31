"""The public entry point."""

from __future__ import annotations

import re
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, TypeVar

from .analysis import analyze_corpus
from .claims import Quantity, extract_claims, quantities
from .comparison import MAX_CRITERIA, MAX_OPTIONS, compare_options, recommend_from
from .config import ExecutionMode, ThinkAirsonConfig
from .documents import is_unc, load_document
from .exceptions import (
    CancellationError,
    ConfigurationError,
    DocumentProcessingError,
    InputError,
    ProviderError,
    RetrievalError,
    StorageError,
    ThinkAirsonError,
    ThinkAirsonTimeoutError,
    WorkflowError,
)
from .execution import ProgressCallback, RunContext
from .html import markdown_to_html
from .intake import Intake, search_and_read
from .logs import logger
from .models import (
    AnalysisKind,
    AnalysisResult,
    Claim,
    Comparison,
    ComparisonResult,
    Conflict,
    Criterion,
    Depth,
    Document,
    MemoryHit,
    QuestionUnderstanding,
    RankedOption,
    Recommendation,
    ResearchPlan,
    ResearchResult,
    ResearchStatus,
    ResearchSummary,
    SourceRecord,
    TaskStatus,
    VerificationReport,
    VerificationStatus,
)
from .netguard import offline_guard
from .planning import MIN_SEARCH_TASKS, build_plan, propose_steps
from .providers.base import LLMProvider, ProviderHealth, ProviderLocality
from .providers.client import LLMClient
from .providers.ollama import OllamaProvider
from .providers.openai import OpenAICompatibleProvider, OpenAIProvider
from .providers.registry import ProviderRegistry
from .recommendation import follow_ups
from .report import render_markdown
from .retrieval import Corpus, EvidenceLedger
from .storage import Outcome, ResearchStore
from .text import normalize, words
from .understanding import understand
from .verification import EVIDENCE_PER_CLAIM, ClaimChecker, find_conflicts
from .web.gather import WebGatherer
from .web.http import SafeFetcher, TTLCache
from .web.search import SearchProvider, SearchReply, SearxngProvider
from .workflow import RunState, run_plan

MAX_LOOKUPS = 5  # web searches per verify() or compare()
DocumentInput = str | Path | Document
E = TypeVar("E", Depth, AnalysisKind)
_RUN_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


def _headline(state: RunState) -> str | None:
    """The first finding that did not fail its check."""
    failed = {
        claim.text
        for claim in state.claims
        if claim.status in (VerificationStatus.CONTRADICTED, VerificationStatus.UNSUPPORTED)
    }
    return next((f.text for f in state.findings if f.text not in failed), None)


class ThinkAirson:
    """Local-first research engine. Instances are safe to share between threads."""

    def __init__(self, config: ThinkAirsonConfig | Mapping[str, Any] | None = None) -> None:
        self.config = ThinkAirsonConfig.load(config)
        self.providers = ProviderRegistry(self.config.mode, LLMProvider)  # type: ignore[type-abstract]
        self.search_providers = ProviderRegistry(self.config.mode, SearchProvider)  # type: ignore[type-abstract]
        if self.config.search_provider == SearxngProvider.name:
            self.search_providers.register(SearxngProvider(self.config.searxng_url))
        self._searches: TTLCache[SearchReply] = TTLCache(self.config.web_cache_seconds)
        self._fetcher = SafeFetcher(
            timeout=self.config.web_timeout_seconds,
            max_bytes=self.config.max_page_bytes,
            cache_seconds=self.config.web_cache_seconds,
            respect_robots=self.config.respect_robots,
        )
        if self.config.provider == OllamaProvider.name:
            self.providers.register(
                OllamaProvider(
                    self.config.ollama_url,
                    default_model=self.config.model,
                    allow_cloud_models=self.config.ollama_allow_cloud_models,
                )
            )
        elif self.config.provider == OpenAIProvider.name:
            if self.config.openai_api_key is None:
                raise ConfigurationError("provider='openai' needs openai_api_key")
            self.providers.register(
                OpenAIProvider(self.config.openai_api_key, default_model=self.config.model)
            )
        elif self.config.provider == OpenAICompatibleProvider.name:
            if self.config.compatible_url is None:
                raise ConfigurationError("provider='openai-compatible' needs compatible_url")
            self.providers.register(
                OpenAICompatibleProvider(
                    self.config.compatible_url,
                    api_key=self.config.compatible_api_key,
                    default_model=self.config.model,
                    local=self.config.compatible_is_local,
                )
            )
        self._client = LLMClient(self.config)
        self._lock = threading.Lock()
        self._documents: OrderedDict[str, Document] = OrderedDict()
        self._active: dict[str, RunContext] = {}
        path = self.config.database_path
        if path and self.config.mode is ExecutionMode.OFFLINE and is_unc(str(path)):
            raise ConfigurationError("database_path is a network path; mode is offline")
        self._store = ResearchStore(
            path,
            retention_days=self.config.retention_days,
            max_sessions=self.config.max_stored_results if path is None else None,
        )

    def close(self) -> None:
        """Close the history database. The engine cannot be used afterwards."""
        self._store.close()

    def __enter__(self) -> ThinkAirson:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # -- providers -------------------------------------------------------------------------

    def register_provider(self, provider: LLMProvider, *, replace: bool = False) -> None:
        """Make a provider available. It is used only when `config.provider` names it."""
        self.providers.register(provider, replace=replace)

    def register_search_provider(self, provider: SearchProvider, *, replace: bool = False) -> None:
        """Make a search service or data source available. `config.search_provider` selects it."""
        self.search_providers.register(provider, replace=replace)

    def search_health(self) -> ProviderHealth:
        """Check the configured search provider."""
        provider = self._search_provider()
        if provider is None:
            raise ConfigurationError("No search provider is configured")
        return self._health(provider)

    def provider_health(self, name: str | None = None) -> ProviderHealth:
        """Check a provider (default: the configured one)."""
        chosen = name or self.config.provider
        if chosen is None:
            raise ConfigurationError("No provider is configured")
        return self._health(self.providers.get(chosen))

    def _health(self, provider: LLMProvider | SearchProvider) -> ProviderHealth:
        with self._run(None, None) as ctx:
            try:
                return ctx.call(
                    lambda: self._guarded_health(provider),
                    timeout=self.config.provider_timeout_seconds,
                )
            except Exception as exc:
                return ProviderHealth(available=False, detail=type(exc).__name__)

    def _guarded_health(self, provider: LLMProvider | SearchProvider) -> ProviderHealth:
        with offline_guard(self.config.mode is ExecutionMode.OFFLINE):
            return provider.health()

    # -- documents -------------------------------------------------------------------------

    def add_documents(self, documents: Sequence[DocumentInput]) -> list[Document]:
        """Add documents to this engine's collection. All are added, or none on error.

        Strings are always file paths; use `Document.from_text` for raw text.
        """
        items = self._as_sequence(documents)
        with self._run(None, None) as ctx:
            loaded = [self._load(item, ctx) for item in items]
        with self._lock:
            merged = self._documents | {d.sha256: d for d in loaded}
            if len(merged) > self.config.max_documents:
                raise InputError(f"More than {self.config.max_documents} documents")
            self._documents = OrderedDict(merged)
        return loaded

    def clear_documents(self) -> None:
        with self._lock:
            self._documents.clear()

    # -- research --------------------------------------------------------------------------

    def plan(self, question: str, *, depth: Depth | str = Depth.STANDARD) -> ResearchPlan:
        """Show how a question would be researched.

        Nothing is searched or read. With `planner="model"` the configured model is called,
        and its failure raises here.
        """
        level = self._enum(Depth, depth, "depth")
        understanding = understand(self._question(question))
        provider = self._model()
        search = self._search_provider()
        steps = None
        if self.config.planner == "model" and provider is not None:
            with self._run(None, None) as ctx:
                steps = propose_steps(
                    ctx, self._client, provider, self.config, understanding, level
                )
        return self._build_plan(understanding, level, search, steps)

    def _build_plan(
        self,
        understanding: QuestionUnderstanding,
        depth: Depth,
        search: SearchProvider | None,
        steps: Sequence[tuple[str, str]] | None,
    ) -> ResearchPlan:
        # Hybrid mode searches the internet only if local documents leave gaps.
        first = search is not None and (
            self.config.mode is not ExecutionMode.HYBRID
            or search.locality is ProviderLocality.LOCAL
        )
        return build_plan(understanding, depth, self.config.max_tasks, search=first, steps=steps)

    def _model(self) -> LLMProvider | None:
        if self.config.provider:
            return self.providers.get(self.config.provider)
        if self.config.planner == "model":
            raise ConfigurationError("planner='model' needs a provider")
        return None

    def _search_provider(self) -> SearchProvider | None:
        name = self.config.search_provider
        if name is None:
            return None
        if self.config.max_tasks < MIN_SEARCH_TASKS:
            raise ConfigurationError(f"Searching needs max_tasks of at least {MIN_SEARCH_TASKS}")
        return self.search_providers.get(name)

    def research(
        self,
        question: str,
        *,
        documents: Sequence[DocumentInput] | None = None,
        urls: Sequence[str] | None = None,
        depth: Depth | str = Depth.STANDARD,
        research_id: str | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> ResearchResult:
        """Research a question against documents, given web pages, and web search.

        Uses `documents` if given, otherwise the engine's collection. `urls` are read in online
        and hybrid mode. Web search needs `config.search_provider`: online mode always searches,
        hybrid mode only when local evidence is missing.

        Bad arguments and configuration raise. Anything that goes wrong while running is
        reported through `result.status` and `result.errors`; call `result.raise_for_status()`
        for exceptions.
        """
        level = self._enum(Depth, depth, "depth")
        understanding = understand(self._question(question))
        provider = self._model()
        search, pages, items = self._sources(documents, urls)
        web = WebGatherer(self.config, self._fetcher, search, self._searches)
        state = RunState(plan=self._build_plan(understanding, level, search, None))
        with self._run(research_id, on_progress) as ctx:
            status = self._attempt(
                ctx,
                state,
                lambda: self._research(
                    ctx, state, items, pages, web, provider, search, understanding, level
                ),
            )
            result = self._finish(ctx, state, status, provider, search, web.pages_read)
            self._save(result, state)
        # After the run is closed, so a callback that calls get_report() finds it.
        total = len(state.plan.tasks) + 1
        ctx.progress("finished", f"Research {result.status}", total, total)
        return result

    def _research(
        self,
        ctx: RunContext,
        state: RunState,
        items: Sequence[DocumentInput],
        pages: Sequence[str],
        web: WebGatherer,
        provider: LLMProvider | None,
        search: SearchProvider | None,
        understanding: QuestionUnderstanding,
        level: Depth,
    ) -> None:
        self._take_in(ctx, state, items, pages, web)
        if self.config.planner == "model" and provider is not None:
            ctx.progress("plan", "Planning with the model", 0, 1)
            try:
                steps = propose_steps(
                    ctx, self._client, provider, self.config, understanding, level
                )
                state.plan = self._build_plan(understanding, level, search, steps)
            except ProviderError as exc:
                state.record("plan", exc)
                state.limitations.append("Model planning failed; rules were used instead.")
        run_plan(
            ctx, state, self.config, self._client, provider, web if search is not None else None
        )

    # -- checking and comparing ------------------------------------------------------------

    def verify(
        self,
        claims: str | Sequence[str],
        *,
        documents: Sequence[DocumentInput] | None = None,
        urls: Sequence[str] | None = None,
        research_id: str | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> VerificationReport:
        """Check statements against documents, given pages and web search.

        A string is split into sentences; questions and advice in it are reported as not
        checked. Sources are chosen as in `research`. The report is saved to history.
        """
        checkable, skipped = self._claims(claims)
        provider = self._model() if self.config.verifier == "model" else None
        if self.config.verifier == "model" and provider is None:
            raise ConfigurationError("verifier='model' needs a provider")
        search, pages, items = self._sources(documents, urls)
        web = WebGatherer(self.config, self._fetcher, search, self._searches)
        found = [Claim(id=f"C{n}", text=text) for n, text in enumerate(checkable, 1)]
        conflicts: list[Conflict] = []
        state = Intake()

        def body() -> None:
            self._take_in(ctx, state, items, pages, web)
            corpus, ledger = self._index(ctx, state, EVIDENCE_PER_CLAIM * len(found))
            checker = ClaimChecker(ctx, state, corpus, ledger, self.config, self._client, provider)
            wanted = found[: self.config.max_claims]
            local = search is not None and search.locality is ProviderLocality.LOCAL
            first = self.config.mode is ExecutionMode.ONLINE or local
            if search is not None and not first:
                # Hybrid mode goes online only for statements your documents do not settle.
                checker.check_all(found)
                wanted = [c for c in wanted if c.status is VerificationStatus.UNSUPPORTED]
            if search is not None and wanted:
                ctx.progress("search", "Searching for evidence", 0, 2)
                queries = [c.text[:200] for c in wanted[:MAX_LOOKUPS]]
                search_and_read(ctx, state, corpus, web, queries, self.config.max_web_pages)
                if len(wanted) > MAX_LOOKUPS:
                    state.limitations.append(
                        f"Only the first {MAX_LOOKUPS} statements were searched for on the web."
                    )
            ctx.progress("verify", f"Checking {len(found)} statement(s)", 1, 2)
            checker.check_all(found)
            conflicts.extend(find_conflicts(ctx, ledger))

        with self._run(research_id, on_progress) as ctx:
            status = self._attempt(ctx, state, body)
            found += [
                Claim(
                    id=f"C{len(found) + n}",
                    text=text,
                    explanation="Not checked: a question, advice, or too short to check.",
                )
                for n, text in enumerate(skipped, 1)
            ]
            report = VerificationReport(
                id=ctx.run_id,
                status=self._status(state, status),
                claims=found,
                conflicts=conflicts,
                **self._common(ctx, state, search),
            )
            counts = ", ".join(f"{n} {s.replace('_', ' ')}" for s, n in report.counts.items())
            self._save(report, state, " ".join(c.text for c in found), counts)
        return report

    def compare(
        self,
        options: Sequence[str],
        criteria: Sequence[str | Criterion],
        *,
        documents: Sequence[DocumentInput] | None = None,
        urls: Sequence[str] | None = None,
        budget: str | None = None,
        research_id: str | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> ComparisonResult:
        """Score options on explicit criteria, using quoted evidence.

        An option may be a topic or the name of one of the documents. Without a model only
        criteria with a comparable amount for every option can be scored. The result is saved to
        history.
        """
        names, chosen, limit = self._check_comparison(options, criteria, budget)
        provider = self._model()
        search, pages, items = self._sources(documents, urls)
        web = WebGatherer(self.config, self._fetcher, search, self._searches)
        state = Intake()
        table = [
            Comparison(options=[RankedOption(name=n) for n in names], criteria=chosen, cells=[])
        ]
        advice: list[Recommendation] = []

        def body() -> None:
            self._take_in(ctx, state, items, pages, web)
            corpus, ledger = self._index(ctx, state, 3 * len(names) * len(chosen))

            def run(model: LLMProvider | None) -> Comparison:
                return compare_options(
                    ctx, state, corpus, ledger, self.config, names, chosen,
                    budget=limit, client=self._client, provider=model,
                )  # fmt: skip

            lacking = list(names)
            local = search is not None and search.locality is ProviderLocality.LOCAL
            if search is not None and not (self.config.mode is ExecutionMode.ONLINE or local):
                draft = run(None)
                lacking = [
                    n
                    for n in names
                    if any(c.option == n and not c.evidence_ids for c in draft.cells)
                ]
            if search is not None and lacking:
                ctx.progress("search", "Searching for evidence", 0, 2)
                topic = " ".join(c.name.replace("_", " ") for c in chosen[:3])
                queries = [f"{name} {topic}" for name in lacking[:MAX_LOOKUPS]]
                search_and_read(ctx, state, corpus, web, queries, self.config.max_web_pages)
                if len(lacking) > MAX_LOOKUPS:
                    state.limitations.append(
                        f"Only the first {MAX_LOOKUPS} options were searched for on the web."
                    )
            ctx.progress("compare", f"Comparing {len(names)} options", 1, 2)
            table[0] = run(provider)
            best, reason = recommend_from(table[0], ledger)
            if best:
                advice.append(best)
            else:
                state.limitations.append(reason)

        with self._run(research_id, on_progress) as ctx:
            status = self._attempt(ctx, state, body)
            result = ComparisonResult(
                id=ctx.run_id,
                status=self._status(state, status),
                comparison=table[0],
                recommendations=advice,
                **self._common(ctx, state, search),
            )
            asked = f"Compare {', '.join(names)} by {', '.join(c.name for c in chosen)}"
            self._save(result, state, asked, " ".join(a.text for a in advice))
        return result

    def _save(
        self, result: Outcome, state: Intake, question: str | None = None, answer: str | None = None
    ) -> None:
        try:
            self._store.save(result, question=question, answer=answer)
        except StorageError as exc:
            # The work itself is fine, so return it, but say it was not saved.
            state.record("save", exc)
            result.errors = state.errors
            if result.status is ResearchStatus.COMPLETED:
                result.status = ResearchStatus.PARTIAL

    def cancel(self, research_id: str) -> bool:
        """Ask a running research to stop. Returns False if it is not running.

        Call from another thread or from the progress callback.
        """
        with self._lock:
            ctx = self._active.get(research_id)
        if ctx is None:
            return False
        ctx.cancel()
        return True

    def get_report(
        self, research_id: str, *, format: Literal["markdown", "html", "json"] = "markdown"
    ) -> str:
        """Render a stored research as Markdown or a self-contained HTML page.

        `json` exports anything in history, including checks and comparisons.
        """
        if format == "json":
            return self.get_result(research_id).model_dump_json(indent=2)
        if format == "markdown":
            return render_markdown(self.get_research(research_id))
        if format == "html":
            result = self.get_research(research_id)
            return markdown_to_html(render_markdown(result), title=result.question)
        raise InputError(f"Unknown report format {format!r}; use 'markdown', 'html' or 'json'")

    # -- history ---------------------------------------------------------------------------

    def get_research(self, research_id: str) -> ResearchResult:
        """Load a stored research result."""
        result = self.get_result(research_id)
        if not isinstance(result, ResearchResult):
            raise InputError(f"{research_id!r} is not a research; use get_result()")
        return result

    def get_result(self, research_id: str) -> Outcome:
        """Load anything from history: a research, a check or a comparison."""
        result = self._store.get(research_id)
        if result is None:
            raise InputError(f"No stored result with id {research_id!r}")
        return result

    def list_research(self, *, limit: int = 50) -> list[ResearchSummary]:
        """Everything in history, newest first. `kind` tells research, verify and compare apart."""
        return self._store.recent(self._limit(limit))

    def list_sources(self, *, limit: int = 50) -> list[SourceRecord]:
        """Sources cited in stored research, most recently used first."""
        return self._store.sources(self._limit(limit))

    def search_memory(self, query: str, *, limit: int = 10) -> list[MemoryHit]:
        """Find past work by keywords in its question, answer or evidence."""
        return self._store.search(self._question(query), self._limit(limit))

    def delete_research(self, research_id: str) -> bool:
        """Permanently delete one stored research. Returns False if it does not exist."""
        return self._store.delete(research_id) > 0

    def clear_history(self) -> int:
        """Permanently delete all stored research. Returns how many were deleted."""
        return self._store.delete(None)

    # -- analysis --------------------------------------------------------------------------

    def analyze(
        self,
        documents: Sequence[DocumentInput] | None = None,
        *,
        kinds: Sequence[AnalysisKind | str] | None = None,
        summary_sentences: int = 3,
    ) -> AnalysisResult:
        """Extract a summary plus cost, risk, benefit and assumption passages.

        Raises on any unreadable document, cancellation or timeout.
        """
        chosen = (
            list(AnalysisKind)
            if kinds is None
            else [self._enum(AnalysisKind, kind, "kind") for kind in kinds]
        )
        if not chosen:
            raise InputError("kinds must not be empty")
        if not 1 <= summary_sentences <= 50:
            raise InputError("summary_sentences must be between 1 and 50")
        if documents is None:
            with self._lock:
                loaded = list(self._documents.values())
        else:
            items = self._as_sequence(documents)
            if len(items) > self.config.max_documents:
                raise InputError(f"More than {self.config.max_documents} documents")
            with self._run(None, None) as ctx:
                loaded = [self._load(item, ctx) for item in items]
        if not loaded:
            raise InputError("No documents to analyze")
        with self._run(None, None) as ctx:
            corpus = Corpus(loaded, chunk_chars=self.config.chunk_chars, ctx=ctx)
            return analyze_corpus(
                corpus,
                chosen,
                ctx,
                max_evidence=self.config.max_evidence,
                summary_sentences=summary_sentences,
            )

    def summarize(
        self, documents: Sequence[DocumentInput] | None = None, *, max_sentences: int = 3
    ) -> AnalysisResult:
        """Extractive summary: up to `max_sentences` quoted sentences per document."""
        return self.analyze(
            documents, kinds=[AnalysisKind.SUMMARY], summary_sentences=max_sentences
        )

    # -- internals -------------------------------------------------------------------------

    def _sources(
        self, documents: Sequence[DocumentInput] | None, urls: Sequence[str] | None
    ) -> tuple[SearchProvider | None, list[str], Sequence[DocumentInput]]:
        search = self._search_provider()
        pages = self._urls(urls)
        if self.config.mode is ExecutionMode.ONLINE and search is None and not pages:
            raise ConfigurationError("Online mode needs `search_provider` or `urls`")
        if documents is None:
            with self._lock:
                return search, pages, list(self._documents.values())
        items = self._as_sequence(documents)
        if len(items) > self.config.max_documents:
            raise InputError(f"More than {self.config.max_documents} documents")
        return search, pages, items

    def _take_in(
        self,
        ctx: RunContext,
        state: Intake,
        items: Sequence[DocumentInput],
        pages: Sequence[str],
        web: WebGatherer,
    ) -> None:
        """Load the documents and pages the caller named. Unreadable ones are recorded."""
        for item in items:
            ctx.check()
            try:
                state.documents.append(self._load(item, ctx))
            except DocumentProcessingError as exc:
                state.record("load_documents", exc)
        if pages:
            ctx.progress("fetch", f"Reading {len(pages)} given page(s)", 0, 1)
            # The caller chose these pages, so robots.txt (for crawlers) is not applied.
            read, failed = web.fetch(ctx, pages, check_robots=False)
            state.documents.extend(read)
            state.given_pages = len(read)
            for url, error in failed:
                state.record("fetch", RetrievalError(f"{url[:200]}: {error}"))

    def _index(self, ctx: RunContext, state: Intake, room: int) -> tuple[Corpus, EvidenceLedger]:
        corpus = Corpus(state.documents, chunk_chars=self.config.chunk_chars, ctx=ctx)
        ledger = EvidenceLedger(corpus, limit=room, stale_after_days=self.config.stale_after_days)
        state.ledger = ledger
        return corpus, ledger

    @staticmethod
    def _attempt(ctx: RunContext, state: Intake, body: Callable[[], None]) -> ResearchStatus | None:
        """Run and turn failures into a status. None means it ran to the end."""
        try:
            body()
        except CancellationError:
            return ResearchStatus.CANCELLED
        except ThinkAirsonTimeoutError as exc:
            state.record("run", exc)
            return ResearchStatus.TIMED_OUT
        except ThinkAirsonError as exc:
            state.record("run", exc)
            return ResearchStatus.FAILED
        except Exception as exc:
            logger.error(
                "workflow crashed",
                extra={"research_id": ctx.run_id, "error_type": type(exc).__name__},
            )
            raise WorkflowError(f"Unexpected {type(exc).__name__} in the workflow") from exc
        return None

    @staticmethod
    def _status(state: Intake, status: ResearchStatus | None) -> ResearchStatus:
        if status is not None:
            return status
        if not state.evidence:
            nothing_loaded = not state.documents and state.errors
            return ResearchStatus.FAILED if nothing_loaded else ResearchStatus.INSUFFICIENT_EVIDENCE
        return ResearchStatus.PARTIAL if state.errors else ResearchStatus.COMPLETED

    @staticmethod
    def _scope(state: Intake, search: SearchProvider | None) -> str | None:
        """What was and was not consulted."""
        if state.searched or state.given_pages:
            return (
                "Web sources were sorted by address, wording and date only. Whether a site is "
                "right was not assessed."
            )
        if not state.documents:
            return "No documents were available, and the web was not searched."
        if search is not None:
            return "The web was not searched, because the supplied documents had matching passages."
        return "Only the supplied documents were consulted, not the web."

    def _common(
        self, ctx: RunContext, state: Intake, search: SearchProvider | None
    ) -> dict[str, Any]:
        scope = self._scope(state, search)
        return {
            "evidence": state.evidence,
            "sources": state.sources,
            "limitations": list(dict.fromkeys([*state.limitations, *([scope] if scope else [])])),
            "errors": state.errors,
            "metadata": {
                "mode": self.config.mode.value,
                "provider": self.config.provider,
                "model": self.config.model if self.config.provider else None,
                "search_provider": search.name if search and state.searched else None,
                "documents": len(state.documents),
                "duration_ms": round(ctx.elapsed * 1000),
            },
        }

    def _claims(self, claims: str | Sequence[str]) -> tuple[list[str], list[str]]:
        if isinstance(claims, str):
            checkable, skipped = extract_claims(self._question(claims))
            if not checkable and not skipped:
                raise InputError("claims contain no statement")
            return checkable, skipped
        items = list(claims)
        if not items:
            raise InputError("claims must not be empty")
        return list(dict.fromkeys(normalize(self._question(item)) for item in items)), []

    def _check_comparison(
        self, options: Sequence[str], criteria: Sequence[str | Criterion], budget: str | None
    ) -> tuple[list[str], list[Criterion], Quantity | None]:
        names = self._names(options, "options", 2, MAX_OPTIONS)
        chosen = [
            c if isinstance(c, Criterion) else Criterion(name=c)
            for c in self._names(criteria, "criteria", 1, MAX_CRITERIA)
        ]
        limit = next(iter(quantities(budget)), None) if budget else None
        if budget and limit is None:
            raise InputError("budget must contain an amount, such as '₹50,000'")
        return names, chosen, limit

    @staticmethod
    def _names(values: Sequence[Any], label: str, least: int, most: int) -> list[Any]:
        if isinstance(values, str | Criterion):
            raise InputError(f"{label} must be a list")
        cleaned: list[Any] = []
        seen: set[str] = set()
        for value in values:
            text = value.name if isinstance(value, Criterion) else value
            if not isinstance(text, str) or not words(text) or len(text) > 100:
                raise InputError(f"Each of the {label} must be 1 to 100 characters of text")
            if normalize(text).casefold() in seen:
                raise InputError(f"{label} contains {text!r} twice")
            seen.add(normalize(text).casefold())
            cleaned.append(value if isinstance(value, Criterion) else normalize(text))
        if not least <= len(cleaned) <= most:
            raise InputError(f"{label} needs {least} to {most} entries")
        return cleaned

    @contextmanager
    def _run(
        self, run_id: str | None, on_progress: ProgressCallback | None
    ) -> Iterator[RunContext]:
        run_id = run_id if run_id is not None else uuid.uuid4().hex
        if not _RUN_ID.fullmatch(run_id):
            raise InputError("research_id must be 1-64 letters, digits, '-' or '_'")
        ctx = RunContext(
            run_id, timeout=self.config.research_timeout_seconds, on_progress=on_progress
        )
        with self._lock:
            if run_id in self._active or self._store.exists(run_id):
                raise InputError(f"research_id {run_id!r} is already in use")
            self._active[run_id] = ctx
        try:
            yield ctx
        finally:
            ctx.close()
            with self._lock:
                self._active.pop(run_id, None)

    def _finish(
        self,
        ctx: RunContext,
        state: RunState,
        status: ResearchStatus | None,
        provider: LLMProvider | None,
        search: SearchProvider | None,
        pages_read: int,
    ) -> ResearchResult:
        for task in state.plan.tasks:
            if task.status is TaskStatus.RUNNING:
                task.status = TaskStatus.FAILED
                task.note = "Interrupted"
            elif task.status is TaskStatus.PENDING:
                task.status = TaskStatus.SKIPPED
        status = self._status(state, status)
        if state.documents and not state.evidence and not (state.searched or state.given_pages):
            scope = None if search is None else self._scope(state, search)
        else:
            scope = self._scope(state, search)
        if scope:
            state.limitations.append(scope)
        workflow = "web_research" if state.searched or state.given_pages else "basic_research"

        understanding = state.plan.understanding
        answer = state.answer or f"No answer: the research was {status.value.replace('_', ' ')}."
        cited = len({i for f in state.findings for i in f.evidence_ids})
        result = ResearchResult(
            id=ctx.run_id,
            status=status,
            question=understanding.question,
            answer=answer,
            summary=_headline(state) or answer,
            understanding=understanding,
            plan=state.plan.tasks,
            findings=state.findings,
            risks=state.risks,
            evidence=state.evidence,
            sources=state.sources,
            claims=state.claims,
            conflicts=state.conflicts,
            comparison=state.comparison,
            recommendations=state.recommendations,
            action_plan=[
                *state.steps,
                *follow_ups(state.unanswered, state.claims, state.conflicts),
            ],
            assumptions=understanding.assumptions,
            unanswered_questions=[
                *state.unanswered,
                *([] if state.comparison else understanding.missing_information),
            ],
            limitations=list(dict.fromkeys(state.limitations)),
            errors=state.errors,
            metadata={
                "workflow": workflow,
                "mode": self.config.mode.value,
                "depth": state.plan.depth.value,
                "synthesis": state.synthesis,
                "provider": provider.name if provider else None,
                "model": self.config.model if provider else None,
                "planner": state.plan.method,
                "verifier": state.claims[0].method if state.claims else None,
                "search_provider": search.name if search and state.searched else None,
                "web_pages_read": pages_read + state.given_pages,
                "plan_revisions": state.plan.revisions,
                "duration_ms": round(ctx.elapsed * 1000),
                "documents": len(state.documents),
                "evidence_cited": cited,
            },
        )
        logger.info(
            "research finished",
            extra={
                "research_id": ctx.run_id,
                "workflow": workflow,
                "status": status.value,
                "provider": provider.name if provider else None,
                "duration_ms": result.metadata["duration_ms"],
                "sources": len(result.sources),
                "evidence": len(result.evidence),
            },
        )
        return result

    def _load(self, item: DocumentInput, ctx: RunContext) -> Document:
        if isinstance(item, Document):
            if len(item.text) > self.config.max_document_bytes:
                raise DocumentProcessingError(f"{item.title}: larger than the document limit")
            if not item.text.strip():
                raise DocumentProcessingError(f"{item.title}: contains no text")
            return item
        return load_document(item, self.config, ctx.check)

    def _urls(self, urls: Sequence[str] | None) -> list[str]:
        if urls is None:
            return []
        if isinstance(urls, str) or not all(isinstance(url, str) for url in urls):
            raise InputError("urls must be a list of strings")
        if len(urls) > self.config.max_web_pages:
            raise InputError(f"More than {self.config.max_web_pages} urls")
        if urls and self.config.mode is ExecutionMode.OFFLINE:
            raise ConfigurationError("urls cannot be read; mode is offline")
        return list(dict.fromkeys(urls))

    @staticmethod
    def _limit(limit: int) -> int:
        if not 1 <= limit <= 1_000:
            raise InputError("limit must be between 1 and 1000")
        return limit

    @staticmethod
    def _as_sequence(documents: Sequence[DocumentInput]) -> list[DocumentInput]:
        if isinstance(documents, str | Path | Document):
            raise InputError("documents must be a list, not a single item")
        items = list(documents)
        for item in items:
            if not isinstance(item, str | Path | Document):
                raise InputError(f"Expected a path or Document, got {type(item).__name__}")
        return items

    def _question(self, question: str) -> str:
        if not isinstance(question, str) or not question.strip():
            raise InputError("question must be a non-empty string")
        if len(question) > self.config.max_question_chars:
            raise InputError(f"question exceeds {self.config.max_question_chars} characters")
        return question

    @staticmethod
    def _enum(kind: type[E], value: E | str, name: str) -> E:
        try:
            return kind(value)
        except ValueError:
            options = ", ".join(member.value for member in kind)
            raise InputError(f"Unknown {name} {value!r}; use one of: {options}") from None
