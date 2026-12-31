"""Adapter for AIRSON Nova, and for similar desktop or voice assistants.

It imports nothing from Nova and never touches Nova's files or databases. Nova hands over plain
values and callables. See docs/nova.md for the few lines needed on Nova's side.
"""

from __future__ import annotations

import queue
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..config import ExecutionMode, ThinkAirsonConfig
from ..engine import DocumentInput, ThinkAirson
from ..exceptions import ConfigurationError, InputError
from ..execution import ProgressCallback
from ..jobs import Job, JobManager, JobState, Outcome
from ..models import (
    ProgressEvent,
    ResearchResult,
    ResearchStatus,
    StatementKind,
    VerificationStatus,
)
from ..report import render_markdown
from ..text import normalize, terms
from ..understanding import understand

_SPOKEN_CHARS = 320
_AMOUNT = re.compile(
    r"[$€£₹]\s?\d|\b(?:rs|inr|usd|eur|gbp)\b|\d\s*(?:rupees?|dollars?|euros?|pounds?)\b", re.I
)
_PRICE_WORDS = frozenset(terms("cost price pricing charge fee expense"))
_MAX_CONTEXT_WORDS = 8
_REFERS_BACK = re.compile(
    r"\b(?:it|its|that|this|they|them|their|these|those|he|she|the same|the (?:first|second)"
    r" one)\b|^\s*(?:and|what about|how about)\b",
    re.I,
)
# Question words that a good answer need not repeat.
_ASKING = frozenset(
    terms("much many long often old big far date day time year month amount tell say please name")
)
_FAILED = (
    VerificationStatus.CONTRADICTED,
    VerificationStatus.UNSUPPORTED,
    VerificationStatus.OUTDATED,
)


class NovaReply(BaseModel):
    """One finished request, in the three forms an assistant needs."""

    model_config = ConfigDict(extra="forbid")

    question: str
    status: Literal["answered", "nothing_found", "cancelled", "failed", "unclear"]
    spoken: str = Field(description="Short and plain. Safe to read aloud.")
    text: str = Field(description="The full report in Markdown, for the screen.")
    card: dict[str, Any] = Field(
        default_factory=dict, description="Plain values for a dashboard; JSON-safe."
    )
    result: ResearchResult | None = None


class NovaResearch:
    """Research in the background, honouring Nova's online/offline choice.

    `is_online` is asked before every request, and again during online ones: as soon as it
    returns False, a running online request is cancelled. The default is always offline.
    """

    def __init__(
        self,
        *,
        model: str | None = None,
        ollama_url: str = "http://127.0.0.1:11434",
        document_folders: Sequence[str | Path] | None = None,
        is_online: Callable[[], bool] = lambda: False,
        online: Mapping[str, Any] | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> None:
        """`options` are extra ThinkAirson settings. `online` holds those used only while online,
        such as `search_provider` and `searxng_url`.
        """
        shared: dict[str, Any] = dict(options or {})
        if "mode" in shared or "mode" in (online or {}):
            raise ConfigurationError("The mode follows `is_online`; do not set it")
        if model:
            shared |= {"provider": "ollama", "model": model, "ollama_url": ollama_url}
        if document_folders is not None:
            shared["allowed_directories"] = tuple(Path(f) for f in document_folders)
        self._offline = ThinkAirson({**shared, "mode": "offline"})
        self._online: ThinkAirson | None = None
        if online is not None:
            settings = {"mode": ExecutionMode.HYBRID, **shared, **online}
            self._online = ThinkAirson(ThinkAirsonConfig.load(settings))
        self._is_online = is_online
        self._jobs = JobManager(workers=1, max_queued=5, keep=10)
        self._lock = threading.Lock()

    def close(self) -> None:
        """Stop everything. Call when the assistant shuts down."""
        self._jobs.close()
        self._offline.close()
        if self._online is not None:
            self._online.close()

    # -- asking ----------------------------------------------------------------------------

    def ask(
        self,
        question: str,
        *,
        history: Sequence[Mapping[str, Any]] = (),
        documents: Sequence[DocumentInput] = (),
        urls: Sequence[str] = (),
        depth: str = "standard",
        on_progress: ProgressCallback | None = None,
        on_done: Callable[[NovaReply], None],
    ) -> str:
        """Start a request and return its id at once.

        `history` is the conversation as `{"role", "content"}` items. It is used only to work
        out what words like "it" refer to, only offline, and it is not stored.

        `on_progress` and `on_done` are called on a background thread, so do not touch widgets
        in them: put something in a queue instead, or use `ask_to_queue`.
        """
        online = self._online_now()
        engine = self._online if online and self._online is not None else self._offline
        if urls and engine is self._offline:
            raise ConfigurationError("Web pages cannot be read while offline")
        full, note = _resolve(engine._question(question), history)
        if note and engine is not self._offline:
            # The question goes to a search engine; earlier conversation must not go with it.
            reply = _unclear(question)
            return self._jobs.submit(
                "unclear", engine, lambda *_: _never(), on_done=lambda *_: on_done(reply)
            ).id

        def progress(event: ProgressEvent) -> None:
            if engine is not self._offline and not self._online_now():
                engine.cancel(event.research_id)
            if on_progress is not None:
                on_progress(event)

        def done(job: Job, result: Outcome | None) -> None:
            on_done(_reply(question, note, job, result if _is_research(result) else None))

        return self._jobs.submit(
            "research",
            engine,
            lambda job_id, report: engine.research(
                full,
                documents=list(documents),
                urls=list(urls) or None,
                depth=depth,
                research_id=job_id,
                on_progress=report,
            ),
            on_progress=progress,
            on_done=done,
        ).id

    def ask_to_queue(self, question: str, responses: queue.Queue[Any], **options: Any) -> str:
        """Like `ask`, but posts to Nova's response queue.

        Posts `("system", report)` to show, then `("response", text)`, which Nova also speaks.
        """

        def done(reply: NovaReply) -> None:
            if reply.result is not None and reply.result.evidence:
                responses.put(("system", reply.text))
            responses.put(("response", reply.spoken))

        return self.ask(question, on_done=done, **options)

    def stop(self) -> str | None:
        """Cancel all requests. Fits `core.emergency_stop.add_handler`."""
        jobs = self._jobs.active()
        for job in jobs:
            self._jobs.cancel(job.id)
        return "research" if jobs else None

    def busy(self) -> bool:
        return bool(self._jobs.active())

    def _online_now(self) -> bool:
        try:
            return self._online is not None and self._is_online() is True
        except Exception:
            return False  # if the setting cannot be read, stay offline


def _never() -> ResearchResult:
    raise InputError("The question needs to be clearer")


def _is_research(result: Outcome | None) -> bool:
    return isinstance(result, ResearchResult)


def _resolve(question: str, history: Sequence[Mapping[str, Any]]) -> tuple[str, str]:
    """Add the previous topic when a question refers back. Returns the question and a note."""
    if not _REFERS_BACK.search(question):
        return question, ""
    own = set(terms(question))
    for item in reversed(history):
        content = item.get("content")
        if item.get("role") != "user" or not isinstance(content, str) or not content.strip():
            continue
        if normalize(content).casefold() == normalize(question).casefold():
            continue  # assistants often store the current question first
        topic = [w for w in understand(content[:2_000]).keywords if not own & set(terms(w))]
        if topic:
            words = " ".join(topic[:_MAX_CONTEXT_WORDS])
            return f"{question} ({words})", f"Taken to be about: {words}."
    return question, ""


# -- replies -------------------------------------------------------------------------------


def _unclear(question: str) -> NovaReply:
    spoken = "Please say the full question. I don't send earlier conversation to the internet."
    return NovaReply(question=question, status="unclear", spoken=spoken, text=spoken)


def _reply(question: str, note: str, job: Job, result: Any) -> NovaReply:
    if result is None:
        cancelled = job.state is JobState.CANCELLED
        spoken = "Okay, I stopped the research."
        if not cancelled:
            detail = job.error.message if job.error else "unknown error"
            spoken = f"I couldn't do that research. {_plain(detail)}"
        return NovaReply(
            question=question,
            status="cancelled" if cancelled else "failed",
            spoken=spoken,
            text=spoken,
        )
    status, spoken = _spoken(result)
    absent, elsewhere = _missing(result) if status == "answered" else ([], [])
    if elsewhere:
        words = _either(elsewhere)
        spoken = f"This doesn't mention {words}, but another passage I found does. {spoken}"
    if absent:
        words = _either(absent)
        spoken = f"I found nothing about {words}. The closest I found: {spoken}"
        note = f"{note}\n\nNo passage used mentions {words}.".strip()
    warnings = [f"{c.text} ({c.status.replace('_', ' ')})" for c in _doubtful(result)]
    text = render_markdown(result)
    if note:
        text = f"{note}\n\n{text}"
    return NovaReply(
        question=question,
        status=status,
        spoken=spoken,
        text=text,
        result=result,
        card={
            "id": result.id,
            "question": question,
            "note": note,
            "status": result.status.value,
            "headline": result.summary,
            "answer": result.answer,
            "warnings": warnings,
            "conflicts": len(result.conflicts),
            "recommendation": result.recommendations[0].text if result.recommendations else None,
            "next_steps": [step.text for step in result.action_plan],
            "sources": [
                {
                    "id": s.id,
                    "title": s.title,
                    "uri": s.uri,
                    "type": s.quality.category.value if s.quality else None,
                }
                for s in result.sources
            ],
            "errors": [e.message for e in result.errors],
            "mode": result.metadata.get("mode"),
            "seconds": round(result.metadata.get("duration_ms", 0) / 1000, 1),
        },
    )


def _doubtful(result: ResearchResult) -> list[Any]:
    return [c for c in result.claims if c.status in _FAILED]


def _missing(result: ResearchResult) -> tuple[list[str], list[str]]:
    """Words of the question that no quoted passage has, and those only other passages have.

    "Other" means other than the passage read aloud. Headings and titles count as well.
    """
    first = next((f for f in result.findings if f.kind is StatementKind.SOURCED), None)
    if first is None or any(f.kind is StatementKind.GENERATED for f in result.findings):
        return [], []  # a model's own statement is checked separately
    titles = {s.id: s.title for s in result.sources}
    said, found = set(_ASKING), set(_ASKING)
    for item in result.evidence:
        words = set(terms(f"{item.quote} {item.section or ''} {titles[item.source_id]}"))
        if words & _PRICE_WORDS or _AMOUNT.search(item.quote):
            words |= _PRICE_WORDS
        found |= words
        if item.id in first.evidence_ids:
            said |= words
    asked = [w for w in understand(result.question).keywords if terms(w)]
    absent = [w for w in asked if not set(terms(w)) & found]
    return absent, [w for w in asked if w not in absent and not set(terms(w)) & said]


def _either(words: Sequence[str]) -> str:
    return " or ".join(f'"{w}"' for w in words[:3])


def _spoken(
    result: ResearchResult,
) -> tuple[Literal["answered", "nothing_found", "cancelled", "failed"], str]:
    if result.status is ResearchStatus.CANCELLED:
        return "cancelled", "Okay, I stopped the research."
    if result.status is ResearchStatus.TIMED_OUT:
        return "failed", "The research took too long, so I stopped it."
    if result.status is ResearchStatus.FAILED:
        return "failed", "The research failed. The details are on the screen."
    if not result.findings:
        return "nothing_found", "I found nothing about that in the sources I could read."
    failed = {c.text for c in _doubtful(result)}
    first = next((f for f in result.findings if f.text not in failed), None)
    if first is None:
        return "answered", "I got an answer, but no source confirms it. Please check the screen."
    said = _shorten(_plain(first.text))
    if first.kind is StatementKind.SOURCED and first.evidence_ids:
        titles = {s.id: s.title for s in result.sources}
        source = next(e.source_id for e in result.evidence if e.id == first.evidence_ids[0])
        said = f"According to {_plain(titles[source])}: {said}"
    parts = [said]
    if result.recommendations:
        parts.append(f"My suggestion: {_shorten(_plain(result.recommendations[0].text), 160)}")
    if failed:
        parts.append(f"I left out {len(failed)} statement(s) that no source confirms.")
    if result.conflicts:
        parts.append("Some sources disagree.")
    if result.status is ResearchStatus.PARTIAL:
        parts.append("Some of it didn't work, so this may be incomplete.")
    return "answered", " ".join(parts)


def _plain(text: str) -> str:
    """Drop what sounds bad when read aloud: links, markup and citation marks."""
    text = re.sub(r"https?://\S+", "a link", text)
    text = re.sub(r"\[[^\]]{0,20}\]", "", text)
    return normalize(re.sub(r"[*_#`>|\\]+", " ", text))


def _shorten(text: str, limit: int = _SPOKEN_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip(",;:") + "…"
