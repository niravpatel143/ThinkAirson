"""BM25 keyword retrieval and the evidence ledger."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from .documents import Chunk, LineIndex, chunk_document
from .execution import RunContext
from .models import Document, Evidence, Source
from .quality import assess_source
from .text import Span, normalize, sentences, terms

_K1 = 1.5
_B = 0.75
_QUOTE_CHARS = 400


@dataclass(slots=True)
class Hit:
    chunk: Chunk
    score: float


class Corpus:
    """A searchable set of documents. Identical content is indexed once.

    Documents may be added but never removed, so document indexes stay valid.
    """

    def __init__(self, documents: Sequence[Document], *, chunk_chars: int, ctx: RunContext) -> None:
        self._chunk_chars = chunk_chars
        self._hashes: set[str] = set()
        self.documents: list[Document] = []
        self.chunks: list[Chunk] = []
        self._counts: list[Counter[str]] = []
        self._frequency: Counter[str] = Counter()
        self._average = 1.0
        self.duplicates = 0
        self.extend(documents, ctx)

    def extend(self, documents: Sequence[Document], ctx: RunContext) -> None:
        for document in documents:
            ctx.check()
            if document.sha256 in self._hashes:
                self.duplicates += 1
                continue
            self._hashes.add(document.sha256)
            chunks = chunk_document(document, len(self.documents), self._chunk_chars)
            self.documents.append(document)
            self.chunks += chunks
            for chunk in chunks:
                counts = Counter(chunk.terms)
                self._counts.append(counts)
                self._frequency.update(counts.keys())
        if self.chunks:
            self._average = sum(len(chunk.terms) for chunk in self.chunks) / len(self.chunks)

    def idf(self, term: str) -> float:
        n = self._frequency[term]
        return math.log(1 + (len(self.chunks) - n + 0.5) / (n + 0.5))

    def search(
        self,
        query: Sequence[str],
        *,
        limit: int,
        require_any: Sequence[str] = (),
        min_coverage: float = 0.0,
    ) -> list[Hit]:
        """Rank chunks for stemmed query terms.

        ``require_any`` drops chunks with none of those terms. ``min_coverage`` is the
        fraction of distinct query terms a chunk must contain.
        """
        wanted = set(query)
        required = set(require_any)
        hits: list[Hit] = []
        for chunk, counts in zip(self.chunks, self._counts, strict=True):
            matched = wanted & counts.keys()
            if not matched or len(matched) / len(wanted) < min_coverage:
                continue
            if required and not required & counts.keys():
                continue
            norm = _K1 * (1 - _B + _B * len(chunk.terms) / self._average)
            score = sum(
                self.idf(t) * counts[t] * (_K1 + 1) / (counts[t] + norm) for t in sorted(matched)
            )
            hits.append(Hit(chunk, score))
        hits.sort(key=lambda h: (-h.score, h.chunk.document, h.chunk.span.start))
        return hits[:limit]

    def best_quote(self, chunk: Chunk, query: Sequence[str]) -> Span:
        """The most relevant sentence in a chunk, extended with what follows while it fits.

        It crosses into another paragraph only if the next sentence is relevant as well.
        """
        text = self.documents[chunk.document].text
        spans = list(sentences(text, *chunk.span)) or [chunk.span]
        wanted = set(query)

        def relevance(span: Span) -> float:
            return sum(self.idf(t) for t in wanted & set(terms(text[span.start : span.end])))

        best = max(range(len(spans)), key=lambda i: (relevance(spans[i]), -i))
        start, end = spans[best]
        for following in spans[best + 1 :]:
            gap = text[end : following.start]
            if following.end - start > _QUOTE_CHARS:
                break
            if gap.count("\n") > 1 and not relevance(following):
                break
            end = following.end
        return Span(start, end)


class EvidenceLedger:
    """Issues evidence and source ids. The only place either is created."""

    def __init__(self, corpus: Corpus, *, limit: int, stale_after_days: int = 730) -> None:
        self._corpus = corpus
        self._stale_after_days = stale_after_days
        self._chunks: dict[str, Chunk] = {}
        self._limit = limit
        self._sources: dict[int, Source] = {}
        self._lines: dict[int, LineIndex] = {}
        self._by_quote: dict[str, Evidence] = {}

    @property
    def remaining(self) -> int:
        return self._limit - len(self._by_quote)

    def allow(self, extra: int) -> None:
        """Make room for passages found while checking statements or comparing options."""
        self._limit = max(self._limit, len(self._by_quote) + extra)

    def chunk(self, item: Evidence) -> Chunk | None:
        """Where a recorded passage came from."""
        return self._chunks.get(item.id)

    @property
    def evidence(self) -> list[Evidence]:
        return list(self._by_quote.values())

    @property
    def sources(self) -> list[Source]:
        return list(self._sources.values())

    def _enclosing(self, document_index: int, span: Span) -> Evidence | None:
        source = self._sources.get(document_index)
        return next(
            (
                item
                for item in self._by_quote.values()
                if source
                and item.source_id == source.id
                and item.char_start <= span.start
                and span.end <= item.char_end
            ),
            None,
        )

    def add(self, chunk: Chunk, span: Span, *, score: float = 0.0) -> Evidence | None:
        """Record a verbatim passage.

        A quote already recorded, or lying inside a recorded one from the same document,
        returns the existing item. Returns None when the evidence limit is reached.
        """
        document_index = chunk.document
        document = self._corpus.documents[document_index]
        quote = document.text[span.start : span.end]
        key = normalize(quote).casefold()
        existing = self._by_quote.get(key) or self._enclosing(document_index, span)
        if existing:
            existing.score = max(existing.score, round(score, 4))
            return existing
        if len(self._by_quote) >= self._limit:
            return None
        lines = self._lines.setdefault(document_index, LineIndex(document.text))
        source = self._sources.get(document_index)
        if source is None:
            source = self._sources[document_index] = Source(
                id=f"S{len(self._sources) + 1}",
                title=document.title,
                uri=document.uri,
                source_type=document.source_type,
                sha256=document.sha256,
                retrieved_at=document.retrieved_at,
                published_at=document.published_at,
                metadata=dict(document.metadata),
                quality=assess_source(document, stale_after_days=self._stale_after_days),
            )
        item = Evidence(
            id=f"E{len(self._by_quote) + 1}",
            source_id=source.id,
            quote=quote,
            char_start=span.start,
            char_end=span.end,
            line_start=lines.line(span.start),
            line_end=lines.line(max(span.start, span.end - 1)),
            section=chunk.section,
            page=chunk.page,
            record=chunk.record,
            score=round(score, 4),
        )
        self._by_quote[key] = item
        self._chunks[item.id] = chunk
        return item
