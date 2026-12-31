from __future__ import annotations

import time

import pytest

from thinkairson import Depth, InputError, ThinkAirson, WorkflowError
from thinkairson.models import QuestionType, TaskKind
from thinkairson.planning import build_plan, validate_plan
from thinkairson.understanding import understand


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Which AI business should I start in India with ₹50,000?", QuestionType.DECISION),
        ("Compare these business proposals.", QuestionType.COMPARISON),
        ("Postgres vs MySQL for analytics", QuestionType.COMPARISON),
        ("Summarize this contract", QuestionType.SUMMARY),
        ("How do I deploy the service?", QuestionType.HOW_TO),
        ("Why did latency increase?", QuestionType.EXPLANATION),
        ("Quarterly hosting invoices", QuestionType.GENERAL),
    ],
)
def test_question_types(question, expected):
    assert understand(question).question_type is expected


def test_extracts_stated_constraints_with_their_wording():
    question = "Which AI business should I start in India with ₹50,000 within 6 months?"
    result = understand(question)
    assert result.constraint("budget") == "₹50,000"
    assert result.constraint("location") == "India"
    assert result.constraint("time_period") == "6 months"
    assert all(c.matched_text in question for c in result.constraints)
    assert result.missing_information == []


@pytest.mark.parametrize("budget", ["Rs. 2 lakh", "$10k", "50000 rupees", "INR 50,000"])
def test_budget_formats(budget):
    assert understand(f"What can I build for {budget}?").constraint("budget") == budget


def test_lowercase_country():
    assert understand("what ai business should i start in india").constraint("location") == "india"


def test_does_not_invent_constraints():
    result = understand("Which database should I use in Python?")
    assert result.constraints == []
    assert len(result.missing_information) == 3


def test_subjects():
    assert understand("Compare Redis and Memcached for caching").subjects == ["Redis", "Memcached"]
    assert understand("Postgres vs MySQL?").subjects == ["Postgres", "MySQL"]


def test_facets_are_not_mistaken_for_subjects():
    assert understand("Compare the cost and risk of these proposals").subjects == []


def test_plan_reflects_question_and_depth():
    tw = ThinkAirson()
    question = "What are the risks of starting an AI agency?"
    quick, deep = tw.plan(question, depth="quick"), tw.plan(question, depth="deep")
    assert len(quick.tasks) < len(deep.tasks) <= tw.config.max_tasks
    facets = [t.facet for t in deep.tasks if t.facet]
    assert facets[0] == "risks"  # asked for, so first
    ending = [TaskKind.ANALYZE, TaskKind.SYNTHESIZE, TaskKind.VERIFY]
    assert [t.kind for t in deep.tasks[-3:]] == ending
    decision = tw.plan("Should I start an AI agency?")
    assert decision.tasks[-1].kind is TaskKind.RECOMMEND


@pytest.mark.parametrize("limit", [5, 6, 9])
def test_plan_never_exceeds_task_limit(limit):
    plan = build_plan(understand("Compare Redis and Memcached costs"), Depth.DEEP, limit)
    assert len(plan.tasks) <= limit


def test_validation_rejects_cycles_duplicates_and_oversize():
    plan = build_plan(understand("Compare Redis and Memcached"), Depth.STANDARD, 10)
    cyclic = plan.model_copy(deep=True)
    cyclic.tasks[0].depends_on = [cyclic.tasks[-1].id]
    with pytest.raises(WorkflowError, match="later"):
        validate_plan(cyclic, 10)
    duplicate = plan.model_copy(deep=True)
    duplicate.tasks[1].id = duplicate.tasks[0].id
    with pytest.raises(WorkflowError, match="Duplicate"):
        validate_plan(duplicate, 10)
    with pytest.raises(WorkflowError, match="limit"):
        validate_plan(plan, 3)


@pytest.mark.parametrize("question", ["", "   ", None, "x" * 5000])
def test_invalid_questions(question):
    with pytest.raises(InputError):
        ThinkAirson().plan(question)


@pytest.mark.parametrize(
    "shape", ["1,", "a", "| ", "$1 ", "which ", "between ", "compare ", "x vs ", "and "]
)
def test_hostile_questions_do_not_block_the_processor(shape):
    started = time.thread_time()  # processor time, so a busy computer cannot fail this
    understand(f"What between {(shape * 30_000)[:30_000]} costs?")
    assert time.thread_time() - started < 10  # took minutes before matching was bounded


@pytest.mark.parametrize(
    ("question", "subjects"),
    [
        ("Compare Redis vs. Memcached for caching", ["Redis", "Memcached"]),
        ("We need a cache: Redis versus Memcached?", ["Redis", "Memcached"]),
        ("Is Laravel vs Django close?", ["Laravel", "Django close"]),
        ("vs what?", []),
    ],
)
def test_both_sides_of_versus(question, subjects):
    assert understand(question).subjects == subjects
