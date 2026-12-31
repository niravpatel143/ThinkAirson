"""Planning, plan revision and plan validation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field

from .config import ThinkAirsonConfig
from .exceptions import InvalidOutputError, WorkflowError
from .execution import RunContext
from .facets import FACETS, matches
from .models import (
    Depth,
    QuestionType,
    QuestionUnderstanding,
    ResearchPlan,
    ResearchTask,
    TaskKind,
)
from .providers.base import GenerationRequest, LLMProvider
from .providers.client import LLMClient
from .text import normalize, terms

_DEFAULT_FACETS: dict[QuestionType, tuple[str, ...]] = {
    QuestionType.DECISION: ("costs", "risks", "benefits", "demand", "competition", "requirements"),
    QuestionType.COMPARISON: ("costs", "benefits", "risks", "requirements"),
    QuestionType.HOW_TO: ("requirements", "risks", "costs"),
}
_MAX_FACETS = {Depth.QUICK: 0, Depth.STANDARD: 3, Depth.DEEP: len(FACETS)}
_MAX_SEARCHES = {Depth.QUICK: 1, Depth.STANDARD: 2, Depth.DEEP: 4}
_MAX_FOLLOW_UPS = 3
_LAST = (TaskKind.ANALYZE, TaskKind.SYNTHESIZE, TaskKind.VERIFY, TaskKind.RECOMMEND)
NO_MATCH = "No matching passages"
_TAIL = 4  # analyze, synthesize, verify, recommend
MIN_SEARCH_TASKS = _TAIL + 3  # search, fetch, retrieve

_SYSTEM = """You plan research. Break the question into 2 to 6 distinct sub-questions that together
answer it. For each, give a short title and a web search query of 3 to 10 words.
Keep the user's constraints. Do not answer the question."""


class _Step(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    query: str = Field(min_length=1, max_length=200)


class _Steps(BaseModel):
    tasks: list[_Step] = Field(min_length=1, max_length=10)


def propose_steps(
    ctx: RunContext,
    client: LLMClient,
    provider: LLMProvider,
    config: ThinkAirsonConfig,
    understanding: QuestionUnderstanding,
    depth: Depth,
) -> list[tuple[str, str]]:
    """Ask a model for sub-questions. It sees only the question, never document text."""
    limit = {Depth.QUICK: 2, Depth.STANDARD: 4, Depth.DEEP: 6}[depth]
    reply = client.generate_structured(
        ctx,
        provider,
        GenerationRequest(
            system=_SYSTEM,
            prompt=f"Question: {understanding.question}\n\n"
            "Reply as JSON: an object with a list `tasks`, each with `title` and `query`.",
            model=config.model,
            max_output_tokens=config.max_output_tokens,
            timeout_seconds=config.provider_timeout_seconds,
        ),
        _Steps,
    )
    steps: dict[tuple[str, ...], tuple[str, str]] = {}
    for step in reply.tasks:
        if key := tuple(sorted(set(terms(step.query)))):
            steps.setdefault(key, (normalize(step.title), normalize(step.query)))
    if not steps:
        raise InvalidOutputError("The model proposed no usable research steps")
    return list(steps.values())[:limit]


def build_plan(
    understanding: QuestionUnderstanding,
    depth: Depth,
    max_tasks: int,
    *,
    search: bool = False,
    steps: Sequence[tuple[str, str]] | None = None,
) -> ResearchPlan:
    """Decompose a question. Always ends with analysis, synthesis and verification.

    Decisions and comparisons also get a recommendation task.

    With `search`, the plan starts by searching and reading pages. `steps` are model-proposed
    (title, query) pairs that replace the rule-based angles.
    """
    if search and max_tasks < MIN_SEARCH_TASKS:
        raise WorkflowError(f"Searching needs max_tasks of at least {MIN_SEARCH_TASKS}")
    keywords = " ".join(understanding.keywords)
    drafts: list[ResearchTask] = []
    queries = [understanding.question]

    def draft(
        kind: TaskKind, title: str, priority: int, query: str, facet: str | None = None
    ) -> None:
        drafts.append(
            ResearchTask(id="", kind=kind, title=title, priority=priority, query=query, facet=facet)
        )

    overview = understanding.question_type in (QuestionType.SUMMARY, QuestionType.COMPARISON)
    # Surveying makes sense for documents someone chose, not for a mix of search results.
    if (overview and not search) or not keywords:
        draft(TaskKind.OVERVIEW, "Survey each document", 1, keywords)
    if keywords:
        draft(TaskKind.RETRIEVE, "Find passages answering the question", 1, keywords)
    if steps:
        for title, query in steps:
            draft(TaskKind.RETRIEVE, title, 2, query)
            queries.append(query)
    else:
        for subject in understanding.subjects:
            draft(TaskKind.RETRIEVE, f"Find passages about {subject}", 2, subject)
            queries.append(subject)
        asked = [name for name in FACETS if matches(name, understanding.question)]
        usual = _DEFAULT_FACETS.get(understanding.question_type, ())
        if depth is Depth.DEEP:
            usual = (*usual, *FACETS)
        for name in list(dict.fromkeys([*asked, *usual]))[: _MAX_FACETS[depth]]:
            priority = 2 if name in asked else 3
            draft(TaskKind.RETRIEVE, FACETS[name].title, priority, keywords, facet=name)
            if name not in asked:  # the question itself already covers asked angles
                queries.append(_facet_query(keywords, name))

    searches: list[ResearchTask] = []
    if search:
        unique = list(dict.fromkeys(queries))[: min(_MAX_SEARCHES[depth], max_tasks - _TAIL - 2)]
        searches = [_search_task(query) for query in unique]
        searches.append(_fetch_task())
    drafts.sort(key=lambda task: task.priority)  # stable
    drafts = drafts[: max_tasks - _TAIL - len(searches)]
    plan = ResearchPlan(
        understanding=understanding,
        depth=depth,
        method="model" if steps else "rules",
        tasks=[
            *searches,
            *drafts,
            ResearchTask(id="", kind=TaskKind.ANALYZE, title="Identify risks in the evidence"),
            ResearchTask(id="", kind=TaskKind.SYNTHESIZE, title="Compose the answer"),
            ResearchTask(id="", kind=TaskKind.VERIFY, title="Check statements and sources"),
            *(
                [ResearchTask(id="", kind=TaskKind.RECOMMEND, title="Compare and recommend")]
                if understanding.question_type in (QuestionType.DECISION, QuestionType.COMPARISON)
                else []
            ),
        ],
    )
    _number(plan)
    validate_plan(plan, max_tasks)
    return plan


def _facet_query(keywords: str, facet: str) -> str:
    return f"{keywords} {FACETS[facet].title.split(' and ')[0].lower()}".strip()


def _search_task(query: str) -> ResearchTask:
    return ResearchTask(id="", kind=TaskKind.SEARCH, title=f"Search for: {query}", query=query)


def _fetch_task() -> ResearchTask:
    return ResearchTask(id="", kind=TaskKind.FETCH, title="Read the best results")


def _number(plan: ResearchPlan) -> None:
    """Give new tasks ids that were never used, and set what each one depends on."""
    used = max((int(task.id[1:]) for task in plan.tasks if task.id), default=0)
    searches: list[str] = []
    fetched: str | None = None
    earlier: list[str] = []
    for task in plan.tasks:
        is_new = not task.id
        if is_new:
            used += 1
            task.id = f"T{used}"
        if task.kind is TaskKind.SEARCH:
            searches.append(task.id)
        elif task.kind is TaskKind.FETCH:
            if is_new:
                task.depends_on = list(searches)
            searches.clear()
            fetched = task.id
        elif task.kind in _LAST:
            task.depends_on = list(earlier)
        elif is_new and fetched:
            task.depends_on = [fetched]
        earlier.append(task.id)


def gaps(plan: ResearchPlan) -> list[ResearchTask]:
    """Retrieval tasks that found nothing, counting only the latest attempt.

    A task that matched but hit the evidence limit is not a gap.
    """
    latest = {t.title: t for t in plan.tasks if t.kind is TaskKind.RETRIEVE}
    return [t for t in latest.values() if t.status == "completed" and t.note == NO_MATCH]


def revise_plan(
    plan: ResearchPlan, missing: Sequence[ResearchTask], max_tasks: int
) -> Literal["revised", "no_room", "nothing_new"]:
    """Insert a search for each gap before the analysis. No query is ever repeated."""
    question = plan.understanding.question
    searched = {task.query.casefold() for task in plan.tasks if task.kind is TaskKind.SEARCH}
    fresh: list[tuple[ResearchTask, str]] = []
    for task in sorted(missing, key=lambda item: item.priority):
        if task.facet:
            options = [_facet_query(task.query, task.facet)]
        else:
            options = [question, task.query] if task.priority == 1 else [task.query, task.title]
        query = next((option for option in options if option.casefold() not in searched), None)
        if query is not None:
            searched.add(query.casefold())
            fresh.append((task, query))
    if not fresh:
        return "nothing_new"
    count = min(len(fresh), _MAX_FOLLOW_UPS, (max_tasks - len(plan.tasks) - 1) // 2)
    if count < 1:
        return "no_room"
    chosen = [task for task, _ in fresh[:count]]
    searches = [_search_task(query) for _, query in fresh[:count]]
    retries = [
        ResearchTask(
            id="",
            kind=TaskKind.RETRIEVE,
            title=task.title,
            query=task.query,
            facet=task.facet,
            priority=task.priority,
        )
        for task in chosen
    ]
    at = next(i for i, task in enumerate(plan.tasks) if task.kind is TaskKind.ANALYZE)
    plan.tasks[at:at] = [*searches, _fetch_task(), *retries]
    plan.revisions += 1
    _number(plan)
    validate_plan(plan, max_tasks)
    return "revised"


def validate_plan(plan: ResearchPlan, max_tasks: int) -> None:
    """Reject oversized plans, duplicate ids, unknown dependencies and cycles.

    Requiring dependencies to come earlier in the list rules out cycles and makes list order
    a valid execution order.
    """
    if not plan.tasks:
        raise WorkflowError("Plan has no tasks")
    if len(plan.tasks) > max_tasks:
        raise WorkflowError(f"Plan has {len(plan.tasks)} tasks; the limit is {max_tasks}")
    seen: set[str] = set()
    for task in plan.tasks:
        if task.id in seen:
            raise WorkflowError(f"Duplicate task id {task.id!r}")
        if missing := [d for d in task.depends_on if d not in seen]:
            raise WorkflowError(f"Task {task.id} depends on unknown or later tasks: {missing}")
        seen.add(task.id)
