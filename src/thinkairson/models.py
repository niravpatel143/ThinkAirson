"""Typed public data models."""

from __future__ import annotations

import hashlib
from collections import Counter
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .exceptions import CancellationError, ResearchError, ThinkAirsonTimeoutError


def utcnow() -> datetime:
    return datetime.now(UTC)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Depth(StrEnum):
    QUICK = "quick"
    STANDARD = "standard"
    DEEP = "deep"


class QuestionType(StrEnum):
    COMPARISON = "comparison"
    DECISION = "decision"
    SUMMARY = "summary"
    HOW_TO = "how_to"
    EXPLANATION = "explanation"
    GENERAL = "general"


class ResearchStatus(StrEnum):
    COMPLETED = "completed"
    PARTIAL = "partial"  # usable, but at least one step failed; see `errors`
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"
    FAILED = "failed"


class TaskStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class TaskKind(StrEnum):
    SEARCH = "search"
    FETCH = "fetch"
    OVERVIEW = "overview"
    RETRIEVE = "retrieve"
    ANALYZE = "analyze"
    SYNTHESIZE = "synthesize"
    VERIFY = "verify"
    RECOMMEND = "recommend"


class StatementKind(StrEnum):
    """What a statement is, so readers never confuse a quotation with model output."""

    SOURCED = "sourced"
    GENERATED = "generated"


class VerificationStatus(StrEnum):
    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    CONTRADICTED = "contradicted"
    UNSUPPORTED = "unsupported"
    OUTDATED = "outdated"
    NOT_CHECKED = "not_checked"


class AnalysisKind(StrEnum):
    SUMMARY = "summary"
    COSTS = "costs"
    RISKS = "risks"
    BENEFITS = "benefits"
    ASSUMPTIONS = "assumptions"


class SourceCategory(StrEnum):
    INSTITUTIONAL = "institutional"  # government, academic, intergovernmental address
    GENERAL = "general"
    SELF_PUBLISHED = "self_published"
    PROMOTIONAL = "promotional"
    SUPPLIED = "supplied"  # a document or text you provided


class EvidenceStrength(StrEnum):
    """How much independent evidence there is. Not a probability of being true."""

    STRONG = "strong"
    MODERATE = "moderate"
    WEAK = "weak"
    NONE = "none"


class Segment(_Model):
    """Where a stretch of extracted text came from."""

    start: int
    end: int
    section: str | None = None
    page: int | None = None
    record: str | None = None


class Document(_Model):
    """Text to research. Files are loaded for you; use `from_text` for in-memory text."""

    title: str
    uri: str
    text: str = Field(repr=False)
    sha256: str
    source_type: str = "text"
    retrieved_at: datetime = Field(default_factory=utcnow)
    published_at: datetime | None = Field(
        default=None, description="Only a date the source itself declares."
    )
    segments: list[Segment] = Field(
        default_factory=list, repr=False, description="Set for PDF, DOCX, CSV and JSON."
    )
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_text(
        cls,
        text: str,
        *,
        title: str = "Untitled text",
        source_type: Literal["text", "markdown"] = "text",
    ) -> Document:
        """Wrap in-memory text. Use source_type="markdown" to get section tracking."""
        digest = hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()
        return cls(
            title=title,
            uri=f"text:{digest[:16]}",
            text=text,
            sha256=digest,
            source_type=source_type,
        )


class SourceQuality(_Model):
    """Signals about a source. They say who is probably speaking, not whether they are right."""

    category: SourceCategory
    age_days: int | None = Field(
        default=None, description="Since it was published or updated. None: no date declared."
    )
    stale: bool = False
    reasons: list[str] = Field(default_factory=list)


class Source(_Model):
    id: str
    title: str
    uri: str
    source_type: str
    sha256: str
    retrieved_at: datetime
    published_at: datetime | None = Field(
        default=None, description="None when unknown. Never estimated."
    )
    quality: SourceQuality | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Evidence(_Model):
    """A verbatim passage: ``document.text[char_start:char_end] == quote``.

    For PDF, DOCX, CSV and JSON, offsets and line numbers refer to the extracted text; use
    `page`, `section` or `record` to find the passage in the original file.
    """

    id: str
    source_id: str
    quote: str
    char_start: int
    char_end: int
    line_start: int
    line_end: int
    section: str | None = None
    page: int | None = None
    record: str | None = Field(default=None, description="CSV row or JSON path.")
    score: float = Field(default=0.0, description="Lexical relevance. Not a truth measure.")


class Constraint(_Model):
    kind: str
    value: str
    matched_text: str = Field(description="The exact words in the question this came from.")


class QuestionUnderstanding(_Model):
    question: str
    question_type: QuestionType
    keywords: list[str]
    subjects: list[str] = Field(default_factory=list, description="Options named for comparison.")
    constraints: list[Constraint] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    method: str = "deterministic"

    def constraint(self, kind: str) -> str | None:
        return next((c.value for c in self.constraints if c.kind == kind), None)


class ResearchTask(_Model):
    id: str
    kind: TaskKind
    title: str
    query: str = ""
    facet: str | None = None
    priority: int = Field(default=1, ge=1, description="1 is most important.")
    depends_on: list[str] = Field(default_factory=list)
    status: TaskStatus = TaskStatus.PENDING
    evidence_ids: list[str] = Field(default_factory=list)
    note: str | None = None


class ResearchPlan(_Model):
    understanding: QuestionUnderstanding
    depth: Depth
    tasks: list[ResearchTask]
    method: Literal["rules", "model"] = "rules"
    revisions: int = 0


class Finding(_Model):
    text: str
    kind: StatementKind
    evidence_ids: list[str] = Field(default_factory=list)


class Claim(_Model):
    """A statement and the outcome of checking it against evidence."""

    id: str
    text: str
    evidence_ids: list[str] = Field(
        default_factory=list, description="What the statement's author cited."
    )
    status: VerificationStatus = VerificationStatus.NOT_CHECKED
    supporting_ids: list[str] = Field(default_factory=list)
    contradicting_ids: list[str] = Field(default_factory=list)
    strength: EvidenceStrength = EvidenceStrength.NONE
    method: Literal["none", "rules", "model"] = "none"
    explanation: str = ""


class Conflict(_Model):
    """Two sources whose passages appear to disagree."""

    evidence_ids: list[str]
    explanation: str


class Criterion(_Model):
    """Something options are compared on."""

    name: str = Field(min_length=1, max_length=100)
    weight: float = Field(default=1.0, gt=0, le=100)
    lower_is_better: bool | None = Field(
        default=None, description="None: use the default for well-known criteria such as cost."
    )


class ComparisonCell(_Model):
    option: str
    criterion: str
    score: float | None = Field(default=None, ge=0, le=5, description="5 is most favourable.")
    method: Literal["measured", "model", "unscored"] = "unscored"
    explanation: str = ""
    evidence_ids: list[str] = Field(default_factory=list)


class RankedOption(_Model):
    name: str
    rank: int | None = None
    total: float | None = Field(default=None, description="Weighted mean of comparable scores.")
    over_budget: bool | None = Field(default=None, description="None: not known.")


class Comparison(_Model):
    options: list[RankedOption]
    criteria: list[Criterion]
    cells: list[ComparisonCell]
    ranked_on: list[str] = Field(
        default_factory=list, description="Criteria for which every option has a score."
    )
    methodology: str = ""

    def cell(self, option: str, criterion: str) -> ComparisonCell:
        for item in self.cells:
            if item.option == option and item.criterion == criterion:
                return item
        raise KeyError((option, criterion))


class Recommendation(_Model):
    """Advice, never a fact. `basis` says how it was reached."""

    text: str
    basis: Literal["comparison", "model"]
    explanation: str = ""
    evidence_ids: list[str] = Field(default_factory=list)
    alternatives: list[str] = Field(default_factory=list)
    pros: list[Finding] = Field(default_factory=list)
    cons: list[Finding] = Field(default_factory=list)
    required_resources: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class ActionItem(_Model):
    text: str
    when: Literal["next", "first_week", "first_month"] = "next"
    kind: Literal["rules", "model"] = "rules"


class StageError(_Model):
    stage: str
    error_type: str
    message: str


class ProgressEvent(_Model):
    research_id: str
    stage: str
    message: str
    completed: int
    total: int
    timestamp: datetime = Field(default_factory=utcnow)


class AnalysisResult(_Model):
    summary: list[Finding] = Field(default_factory=list)
    sections: dict[AnalysisKind, list[Finding]] = Field(default_factory=dict)
    evidence: list[Evidence] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(f"{f.text} [{', '.join(f.evidence_ids)}]" for f in self.summary)


class _Outcome(_Model):
    """Shared by everything that reports failure in `status` instead of raising."""

    id: str
    status: ResearchStatus
    evidence: list[Evidence] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    errors: list[StageError] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def _raise(self) -> None:
        detail = "; ".join(f"{e.stage}: {e.message}" for e in self.errors)
        if self.status is ResearchStatus.CANCELLED:
            raise CancellationError(f"Research {self.id} was cancelled")
        if self.status is ResearchStatus.TIMED_OUT:
            raise ThinkAirsonTimeoutError(f"Research {self.id} timed out: {detail}")
        if self.status is ResearchStatus.FAILED:
            raise ResearchError(f"Research {self.id} failed: {detail}")


class VerificationReport(_Outcome):
    """Outcome of `verify()`."""

    claims: list[Claim] = Field(default_factory=list)
    conflicts: list[Conflict] = Field(default_factory=list)

    @property
    def counts(self) -> dict[VerificationStatus, int]:
        return dict(Counter(claim.status for claim in self.claims))

    def raise_for_status(self) -> VerificationReport:
        """Raise if the run was cancelled, timed out, or failed. Returns self otherwise."""
        self._raise()
        return self


class ComparisonResult(_Outcome):
    """Outcome of `compare()`."""

    comparison: Comparison
    recommendations: list[Recommendation] = Field(default_factory=list)

    def raise_for_status(self) -> ComparisonResult:
        """Raise if the run was cancelled, timed out, or failed. Returns self otherwise."""
        self._raise()
        return self


class ResearchResult(_Outcome):
    question: str
    answer: str
    summary: str
    understanding: QuestionUnderstanding
    plan: list[ResearchTask] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    risks: list[Finding] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    conflicts: list[Conflict] = Field(default_factory=list)
    comparison: Comparison | None = None
    recommendations: list[Recommendation] = Field(default_factory=list)
    action_plan: list[ActionItem] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    unanswered_questions: list[str] = Field(default_factory=list)

    def raise_for_status(self) -> ResearchResult:
        """Raise if the run was cancelled, timed out, or failed. Returns self otherwise.

        PARTIAL and INSUFFICIENT_EVIDENCE do not raise: they are honest, usable outcomes.
        """
        self._raise()
        return self


class ResearchSummary(_Model):
    id: str
    kind: Literal["research", "verify", "compare"] = "research"
    question: str
    status: ResearchStatus
    created_at: datetime


class MemoryHit(ResearchSummary):
    """A past research matching a memory search."""

    score: float = Field(description="0 to 1: share of the query's words found, by rarity.")
    passages: list[str] = Field(default_factory=list)


class SourceRecord(_Model):
    title: str
    uri: str
    sha256: str
    times_used: int
    last_retrieved_at: datetime
