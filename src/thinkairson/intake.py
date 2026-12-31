"""What every kind of run collects: documents, web pages, limitations and errors."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from .exceptions import ProviderError, RetrievalError
from .execution import RunContext
from .logs import redact
from .models import Document, Evidence, Source, StageError
from .retrieval import Corpus, EvidenceLedger
from .web.gather import WebGatherer


@dataclass
class Intake:
    """Survives cancellation, timeout and failure, so partial work is kept."""

    documents: list[Document] = field(default_factory=list)
    ledger: EvidenceLedger | None = None
    given_pages: int = 0
    searched: bool = False
    limitations: list[str] = field(default_factory=list)
    errors: list[StageError] = field(default_factory=list)

    @property
    def evidence(self) -> list[Evidence]:
        return self.ledger.evidence if self.ledger else []

    @property
    def sources(self) -> list[Source]:
        return self.ledger.sources if self.ledger else []

    def record(self, stage: str, exc: Exception) -> None:
        self.errors.append(
            StageError(stage=stage, error_type=type(exc).__name__, message=redact(str(exc)))
        )


def search_and_read(
    ctx: RunContext,
    state: Intake,
    corpus: Corpus,
    web: WebGatherer,
    queries: Sequence[str],
    pages: int,
) -> None:
    """Run some searches and add the best pages to the corpus. Failures are recorded."""
    state.searched = True
    for query in dict.fromkeys(queries):
        ctx.check()
        try:
            _, warnings = web.search(ctx, query)
            state.limitations.extend(warnings)
        except (RetrievalError, ProviderError) as exc:
            state.record("search", exc)
            break
    documents, failures = web.read(ctx, pages)
    state.documents.extend(documents)
    corpus.extend(documents, ctx)
    if failures:
        state.limitations.append(
            f"{len(failures)} page(s) could not be read: {'; '.join(failures[:5])}."
        )
        if not documents:
            state.record("fetch", RetrievalError("None of the pages found could be read"))
