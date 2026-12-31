"""The basic research workflow: a bounded walk over a validated plan."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from .analysis import LEXICAL_LIMITATION, central_sentences, sourced_finding
from .claims import quantities
from .comparison import MAX_OPTIONS, compare_options, recommend_from
from .config import ThinkAirsonConfig
from .exceptions import ProviderError, RetrievalError
from .execution import RunContext
from .facets import FACETS, matches
from .intake import Intake
from .logs import logger
from .models import (
    ActionItem,
    Claim,
    Comparison,
    Conflict,
    Criterion,
    Depth,
    Evidence,
    Finding,
    QuestionType,
    Recommendation,
    ResearchPlan,
    ResearchTask,
    StatementKind,
    TaskKind,
    TaskStatus,
    VerificationStatus,
)
from .planning import NO_MATCH, gaps, revise_plan
from .providers.base import LLMProvider
from .providers.client import LLMClient
from .recommendation import ask_for_advice
from .retrieval import Corpus, EvidenceLedger
from .synthesis import (
    generate_statements,
    pick_passages,
    render_extractive,
    render_statements,
)
from .text import terms
from .verification import EVIDENCE_PER_CLAIM, ClaimChecker, find_conflicts
from .web.gather import WebGatherer

_HITS = {Depth.QUICK: 4, Depth.STANDARD: 5, Depth.DEEP: 8}
_OVERVIEW_SENTENCES = {Depth.QUICK: 2, Depth.STANDARD: 3, Depth.DEEP: 5}
_MIN_COVERAGE = 0.25
_ANSWER_PASSAGES = 5

_PAGES = {Depth.QUICK: 3, Depth.STANDARD: 5, Depth.DEEP: 8}

NO_EVIDENCE = "No relevant evidence was found, so no answer is given."


@dataclass
class RunState(Intake):
    """Everything a research run has gathered so far."""

    plan: ResearchPlan = field(kw_only=True)
    answer: str = ""
    findings: list[Finding] = field(default_factory=list)
    risks: list[Finding] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    conflicts: list[Conflict] = field(default_factory=list)
    comparison: Comparison | None = None
    recommendations: list[Recommendation] = field(default_factory=list)
    steps: list[ActionItem] = field(default_factory=list)
    search_failed: bool = False
    synthesis: str = "none"  # none | extractive | model

    @property
    def unanswered(self) -> list[str]:
        return [f"{task.title}: nothing relevant was found." for task in gaps(self.plan)]


def run_plan(
    ctx: RunContext,
    state: RunState,
    config: ThinkAirsonConfig,
    client: LLMClient,
    provider: LLMProvider | None,
    web: WebGatherer | None = None,
) -> None:
    """Execute the plan in order. With `web`, gaps may add a bounded number of tasks."""
    tasks = state.plan.tasks  # revised in place
    ctx.check()
    ctx.progress("index", f"Indexing {len(state.documents)} document(s)", 0, len(tasks) + 1)
    corpus = Corpus(state.documents, chunk_chars=config.chunk_chars, ctx=ctx)
    state.ledger = EvidenceLedger(
        corpus, limit=config.max_evidence, stale_after_days=config.stale_after_days
    )

    def analyze(task: ResearchTask) -> None:
        for item in state.evidence:
            if matches("risks", item.quote):
                state.risks.append(sourced_finding(item.quote, item.id))
                task.evidence_ids.append(item.id)
        if state.risks:
            state.limitations.append(LEXICAL_LIMITATION)
        if corpus.duplicates:
            state.limitations.append(f"Ignored {corpus.duplicates} duplicate document(s).")

    handlers: dict[TaskKind, Callable[[ResearchTask], None]] = {
        TaskKind.SEARCH: lambda t: _search(ctx, state, web, t),
        TaskKind.FETCH: lambda t: _fetch(ctx, state, corpus, web, t),
        TaskKind.OVERVIEW: lambda t: _overview(ctx, state, corpus, t),
        TaskKind.RETRIEVE: lambda t: _retrieve(state, corpus, t),
        TaskKind.ANALYZE: analyze,
        TaskKind.SYNTHESIZE: lambda t: _synthesize(ctx, state, config, client, provider, t),
        TaskKind.VERIFY: lambda t: _verify(ctx, state, corpus, config, client, provider, t),
        TaskKind.RECOMMEND: lambda t: _recommend(ctx, state, corpus, config, client, provider, t),
    }
    position = 0
    while position < len(tasks):  # bounded: revise_plan enforces max_tasks
        ctx.check()
        if tasks[position].kind is TaskKind.ANALYZE and web is not None:
            _fill_gaps(state, config)
        task = tasks[position]
        position += 1
        ctx.progress(task.kind.value, task.title, position, len(tasks) + 1)
        task.status = TaskStatus.RUNNING
        handlers[task.kind](task)
        if task.status is TaskStatus.RUNNING:
            task.status = TaskStatus.COMPLETED
        logger.info(
            "task finished",
            extra={"research_id": ctx.run_id, "stage": task.kind.value, "status": task.status},
        )


def _fill_gaps(state: RunState, config: ThinkAirsonConfig) -> None:
    """Search again for whatever has no evidence yet, if limits allow."""
    plan = state.plan
    if state.search_failed:
        return
    rounds = sum(task.kind is TaskKind.FETCH for task in plan.tasks)
    allowed = 1 if plan.depth is Depth.QUICK else config.max_iterations
    if rounds >= allowed:
        return
    missing = gaps(plan)
    if rounds == 0:
        # Hybrid mode goes online only when local documents miss something that was asked.
        missing = [task for task in missing if task.priority <= 2]
    if missing and revise_plan(plan, missing, config.max_tasks) == "no_room":
        state.limitations.append("The task limit prevented a follow-up search for missing topics.")


def _search(ctx: RunContext, state: RunState, web: WebGatherer | None, task: ResearchTask) -> None:
    assert web is not None  # noqa: S101
    state.searched = True
    try:
        count, warnings = web.search(ctx, task.query)
    except (RetrievalError, ProviderError) as exc:
        state.record("search", exc)
        state.search_failed = True
        task.status = TaskStatus.FAILED
        task.note = "The search failed"
        return
    task.note = f"{count} result(s)"
    state.limitations.extend(warnings)


def _fetch(
    ctx: RunContext,
    state: RunState,
    corpus: Corpus,
    web: WebGatherer | None,
    task: ResearchTask,
) -> None:
    assert web is not None  # noqa: S101
    documents, failures = web.read(ctx, _PAGES[state.plan.depth])
    state.documents.extend(documents)
    corpus.extend(documents, ctx)
    task.note = f"Read {len(documents)} page(s)"
    if failures:
        task.note += f"; {len(failures)} could not be read"
        state.limitations.append(
            f"{len(failures)} page(s) could not be read: {'; '.join(failures[:5])}."
        )
        if not documents:
            state.record("fetch", RetrievalError("None of the pages found could be read"))
            task.status = TaskStatus.FAILED


def _overview(ctx: RunContext, state: RunState, corpus: Corpus, task: ResearchTask) -> None:
    assert state.ledger is not None  # noqa: S101
    count = _OVERVIEW_SENTENCES[state.plan.depth]
    per_document = [
        central_sentences(corpus, index, count, ctx) for index in range(len(corpus.documents))
    ]
    # Round-robin, so no document is starved. Half the limit stays free for the question itself.
    quota = max(1, state.ledger.remaining // 2)
    for rank in range(count):
        for picks in per_document:
            if rank < len(picks) and len(task.evidence_ids) < quota:
                chunk, span, score = picks[rank]
                item = state.ledger.add(chunk, span, score=score)
                _attach(task, item)


def _retrieve(state: RunState, corpus: Corpus, task: ResearchTask) -> None:
    assert state.ledger is not None  # noqa: S101
    query = list(dict.fromkeys(terms(task.query)))
    limit = _fair_share(state, _HITS[state.plan.depth])
    if task.facet:
        vocabulary = sorted(FACETS[task.facet].terms)
        # Must be about the facet AND the question, unless the question has no topic words.
        topical = {id(h.chunk) for h in corpus.search(query, limit=len(corpus.chunks))}
        hits = [
            hit
            for hit in corpus.search(
                [*query, *vocabulary], limit=len(corpus.chunks), require_any=vocabulary
            )
            if not query or id(hit.chunk) in topical
        ][:limit]
        focus: Sequence[str] = [*query, *vocabulary]
    else:
        hits = corpus.search(query, limit=limit, min_coverage=_MIN_COVERAGE)
        focus = query
    for hit in hits:
        span = corpus.best_quote(hit.chunk, focus)
        _attach(
            task,
            state.ledger.add(hit.chunk, span, score=hit.score),
        )
    if not hits:
        task.note = NO_MATCH


def _fair_share(state: RunState, wanted: int) -> int:
    """Split what is left of the evidence limit between the retrieval tasks still to run."""
    assert state.ledger is not None  # noqa: S101
    waiting = sum(
        task.kind is TaskKind.RETRIEVE and task.status in (TaskStatus.PENDING, TaskStatus.RUNNING)
        for task in state.plan.tasks
    )
    return min(wanted, max(1, -(-state.ledger.remaining // max(1, waiting))))


def _priorities(state: RunState) -> dict[str, int]:
    """Rank evidence by the most important task that found it. A survey is only background."""
    ranks: dict[str, int] = {}
    for task in state.plan.tasks:
        if task.kind in (TaskKind.RETRIEVE, TaskKind.OVERVIEW):
            rank = task.priority if task.kind is TaskKind.RETRIEVE else 3
            for item in task.evidence_ids:
                ranks[item] = min(rank, ranks.get(item, rank))
    return ranks


def _attach(task: ResearchTask, item: Evidence | None) -> None:
    if item is None:
        task.note = "Evidence limit reached; some matches were not recorded"
    elif item.id not in task.evidence_ids:
        task.evidence_ids.append(item.id)


def _synthesize(
    ctx: RunContext,
    state: RunState,
    config: ThinkAirsonConfig,
    client: LLMClient,
    provider: LLMProvider | None,
    task: ResearchTask,
) -> None:
    ranked = pick_passages(state.evidence, len(state.evidence), _priorities(state), state.sources)
    if not ranked:
        task.status = TaskStatus.SKIPPED
        task.note = "No evidence to work from"
        state.answer = NO_EVIDENCE
        return
    # Written first, so a cancelled or failed model call still leaves a usable answer.
    passages = ranked[:_ANSWER_PASSAGES]
    state.answer = render_extractive(passages, state.sources)
    state.findings = [sourced_finding(e.quote, e.id) for e in ranked]
    state.synthesis = "extractive"
    task.evidence_ids = [e.id for e in passages]
    if provider is None:
        state.limitations.append("No language model was used; the answer only quotes passages.")
        return
    try:
        generated, claims, notes = generate_statements(
            ctx, client, provider, config, state.plan.understanding, ranked, state.sources
        )
    except ProviderError as exc:
        state.record("synthesize", exc)
        task.status = TaskStatus.FAILED
        task.note = "Model synthesis failed; quoted passages are returned instead"
        state.limitations.append(task.note + ".")
        return
    state.limitations.extend(notes)
    if not generated:
        state.limitations.append(
            "The model reported that the evidence does not answer the question; "
            "quoted passages are returned instead."
        )
        return
    state.answer = render_statements(generated)
    state.findings = [*generated, *state.findings]
    state.claims = claims
    state.synthesis = "model"
    task.evidence_ids = list(dict.fromkeys(i for f in generated for i in f.evidence_ids))


def _verify(
    ctx: RunContext,
    state: RunState,
    corpus: Corpus,
    config: ThinkAirsonConfig,
    client: LLMClient,
    provider: LLMProvider | None,
    task: ResearchTask,
) -> None:
    """Check generated statements, and look for sources that disagree with each other."""
    assert state.ledger is not None  # noqa: S101
    state.conflicts = find_conflicts(ctx, state.ledger)
    checked = state.claims[: config.max_claims]
    if checked:
        state.ledger.allow(EVIDENCE_PER_CLAIM * len(checked))
        ClaimChecker(ctx, state, corpus, state.ledger, config, client, provider).check_all(
            state.claims
        )
        generated = [f for f in state.findings if f.kind is StatementKind.GENERATED]
        state.answer = render_statements(generated, state.claims)
    if state.conflicts:
        state.limitations.append(f"Sources disagree in {len(state.conflicts)} place(s).")
    task.note = f"{len(checked)} statement(s) checked; {len(state.conflicts)} conflict(s)"


def _check_points(
    ctx: RunContext,
    state: RunState,
    corpus: Corpus,
    config: ThinkAirsonConfig,
    advice: Recommendation,
) -> None:
    """Say how many of a model's pros and cons no passage states."""
    assert state.ledger is not None  # noqa: S101
    points = [
        Claim(id=f"P{n}", text=p.text, evidence_ids=p.evidence_ids)
        for n, p in enumerate([*advice.pros, *advice.cons], 1)
    ]
    state.ledger.allow(EVIDENCE_PER_CLAIM * len(points))
    ClaimChecker(ctx, state, corpus, state.ledger, config).check_all(points)
    failed = (VerificationStatus.CONTRADICTED, VerificationStatus.UNSUPPORTED)
    bad = [p.text for p in points if p.status in failed]
    if bad:
        advice.limitations.append(
            f"No passage states {len(bad)} of its {len(points)} pros and cons: {'; '.join(bad)}"
        )


def _recommend(
    ctx: RunContext,
    state: RunState,
    corpus: Corpus,
    config: ThinkAirsonConfig,
    client: LLMClient,
    provider: LLMProvider | None,
    task: ResearchTask,
) -> None:
    """Compare named options (or a few documents), then ask the model if there is one."""
    assert state.ledger is not None  # noqa: S101
    understanding = state.plan.understanding
    if not state.evidence:
        task.status = TaskStatus.SKIPPED
        task.note = "No evidence to work from"
        return
    options = list(dict.fromkeys(understanding.subjects))
    if (
        not options
        and understanding.question_type is QuestionType.COMPARISON
        and not state.searched
        and not state.given_pages
        and 2 <= len(corpus.documents) <= MAX_OPTIONS
    ):
        options = list(dict.fromkeys(d.title for d in corpus.documents))
    reason = "No options were named, so nothing was compared."
    if len(options) >= 2:
        asked = [name for name in FACETS if matches(name, understanding.question)]
        criteria = [Criterion(name=name) for name in asked or ("costs", "risks", "benefits")]
        state.ledger.allow(3 * len(options) * len(criteria))
        limit = understanding.constraint("budget")
        state.comparison = compare_options(
            ctx,
            state,
            corpus,
            state.ledger,
            config,
            options,
            criteria,
            budget=next(iter(quantities(limit)), None) if limit else None,
        )
        measured, reason = recommend_from(state.comparison, state.ledger)
        if measured:
            state.recommendations.append(measured)
    if provider is not None:
        try:
            ranked = pick_passages(
                state.evidence, len(state.evidence), _priorities(state), state.sources
            )
            advice, state.steps = ask_for_advice(
                ctx, client, provider, config, understanding, ranked, state.sources
            )
            if advice:
                _check_points(ctx, state, corpus, config, advice)
                state.recommendations.append(advice)
            else:
                state.limitations.append("The model gave no recommendation backed by evidence.")
        except ProviderError as exc:
            state.record("recommend", exc)
            state.limitations.append("The model could not write a recommendation.")
            task.status = TaskStatus.FAILED
    if not state.recommendations:
        task.note = reason
        state.limitations.append(reason)
    task.evidence_ids = list(
        dict.fromkeys(i for r in state.recommendations for i in r.evidence_ids)
    )
