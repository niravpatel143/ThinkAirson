"""Extractive analysis. Every output is a verbatim passage with an evidence id."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from typing import NamedTuple

from .documents import Chunk
from .execution import RunContext
from .facets import matches
from .models import AnalysisKind, AnalysisResult, Finding, StatementKind
from .retrieval import Corpus, EvidenceLedger
from .text import Span, normalize, sentences, terms

LEXICAL_LIMITATION = (
    "Cost, risk, benefit and assumption passages are found by vocabulary, so "
    "unusually worded statements can be misclassified or missed."
)


class _Sentence(NamedTuple):
    chunk: Chunk
    span: Span
    terms: list[str]


def _sentences(corpus: Corpus, chunks: Iterable[Chunk], ctx: RunContext) -> list[_Sentence]:
    found = []
    for chunk in chunks:
        ctx.check()
        text = corpus.documents[chunk.document].text
        for span in sentences(text, *chunk.span):
            tokens = terms(text[span.start : span.end])
            if len(tokens) >= 3:
                found.append(_Sentence(chunk, span, tokens))
    return found


def central_sentences(
    corpus: Corpus, document_index: int, count: int, ctx: RunContext
) -> list[tuple[Chunk, Span, float]]:
    """Pick sentences covering a document's most frequent terms, avoiding repetition.

    SumBasic: after a sentence is chosen, the terms it covers lose weight.
    """
    chunks = [c for c in corpus.chunks if c.document == document_index]
    pool = _sentences(corpus, chunks, ctx)
    frequency = Counter(t for s in pool for t in s.terms)
    total = sum(frequency.values()) or 1
    weight = {t: n / total for t, n in frequency.items()}
    chosen: list[tuple[Chunk, Span, float]] = []
    while pool and len(chosen) < count:
        ctx.check()
        scores = [sum(weight[t] for t in s.terms) / len(s.terms) for s in pool]
        best = max(range(len(pool)), key=lambda i: (scores[i], -i))
        sentence = pool.pop(best)
        chosen.append((sentence.chunk, sentence.span, scores[best]))
        for term in set(sentence.terms):
            weight[term] **= 2
    return sorted(chosen, key=lambda item: item[1].start)


def sourced_finding(quote: str, evidence_id: str) -> Finding:
    return Finding(text=normalize(quote), kind=StatementKind.SOURCED, evidence_ids=[evidence_id])


def analyze_corpus(
    corpus: Corpus,
    kinds: Sequence[AnalysisKind],
    ctx: RunContext,
    *,
    max_evidence: int,
    summary_sentences: int,
) -> AnalysisResult:
    ledger = EvidenceLedger(corpus, limit=max_evidence)
    result = AnalysisResult(limitations=["Extractive: passages are quoted, not interpreted."])
    dropped = False

    if AnalysisKind.SUMMARY in kinds:
        for index in range(len(corpus.documents)):
            for chunk, span, score in central_sentences(corpus, index, summary_sentences, ctx):
                item = ledger.add(chunk, span, score=score)
                if item is None:
                    dropped = True
                else:
                    result.summary.append(sourced_finding(item.quote, item.id))

    lexical = [kind for kind in kinds if kind is not AnalysisKind.SUMMARY]
    pool = _sentences(corpus, corpus.chunks, ctx) if lexical else []
    for kind in lexical:
        section = result.sections.setdefault(kind, [])
        for chunk, span, _ in pool:
            text = corpus.documents[chunk.document].text[span.start : span.end]
            if not matches(kind.value, text):
                continue
            item = ledger.add(chunk, span)
            if item is None:
                dropped = True
                break
            section.append(sourced_finding(item.quote, item.id))
    if lexical:
        result.limitations.append(LEXICAL_LIMITATION)
    if dropped:
        result.limitations.append(
            f"Stopped at the limit of {max_evidence} evidence items; more passages matched."
        )
    result.evidence = ledger.evidence
    result.sources = ledger.sources
    return result
