"""Scoring options and recommending one."""

from __future__ import annotations

import json
import re

import pytest

from tests.conftest import ScriptedProvider, engine_with
from tests.test_web_http import site  # noqa: F401
from tests.test_web_research import engine, web  # noqa: F401
from thinkairson import (
    Criterion,
    Document,
    InputError,
    ResearchStatus,
    StatementKind,
    ThinkAirson,
)

OPTIONS = ["proposal_a", "proposal_b"]


def docs(*texts):
    return [Document.from_text(t, title=f"d{n}") for n, t in enumerate(texts)]


def test_measured_scores_are_proportional_and_cited(proposals):
    result = ThinkAirson().compare(OPTIONS, ["startup_cost", "risk"], documents=proposals)
    table = result.comparison
    a, b = (table.cell(o, "startup_cost") for o in OPTIONS)
    assert (a.score, b.score) == (5.0, 2.22)
    assert a.method == b.method == "measured"
    assert "other amounts" in a.explanation  # the monthly hosting fee
    assert table.cell("proposal_a", "risk").score is None  # nothing to measure, so no score
    assert table.ranked_on == ["startup_cost"]
    assert [o.name for o in table.options] == OPTIONS
    assert result.recommendations[0].text == "proposal_a ranks first on startup cost."
    assert "risk" in result.recommendations[0].limitations[0]
    known = {e.id for e in result.evidence}
    assert all(set(c.evidence_ids) <= known for c in table.cells)
    assert table.methodology


def test_options_inside_one_document():
    text = "Redis hosting costs $30 per month. Memcached hosting costs $15 per month."
    result = ThinkAirson().compare(["Redis", "Memcached"], ["cost"], documents=docs(text))
    assert result.comparison.options[0].name == "Memcached"


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("Redis costs $30 per month. Memcached costs $15 per year.", "different units"),
        ("Redis costs $30. Memcached costs ₹15.", "different units"),
        ("Redis costs $30 or $90. Memcached costs $15.", "no single clear amount"),
        ("Redis costs $30. Memcached is a cache.", "not for every option"),
    ],
)
def test_incomparable_amounts_are_not_scored(text, why):
    result = ThinkAirson().compare(["Redis", "Memcached"], ["cost"], documents=docs(text))
    assert not result.comparison.ranked_on
    assert result.recommendations == []
    assert why in result.comparison.cell("Redis", "cost").explanation
    assert any("none is recommended" in x for x in result.limitations)


def test_direction_and_weight():
    text = (
        "Redis throughput is 900 requests. Memcached throughput is 300 requests. "
        "Redis costs $40. Memcached costs $10."
    )

    def winner(weight):
        criteria = [Criterion(name="throughput", lower_is_better=False, weight=weight), "cost"]
        table = ThinkAirson().compare(["Redis", "Memcached"], criteria, documents=docs(text))
        return table.comparison.options[0].name

    assert winner(1) == "Memcached"
    assert winner(10) == "Redis"


def test_unknown_direction_is_not_guessed():
    text = "Redis throughput is 900 requests. Memcached throughput is 300 requests."
    result = ThinkAirson().compare(["Redis", "Memcached"], ["throughput"], documents=docs(text))
    assert result.comparison.cell("Redis", "throughput").score is None


def test_budget_excludes_options(proposals):
    tw = ThinkAirson()
    result = tw.compare(OPTIONS, ["cost"], documents=proposals, budget="₹50,000")
    assert [o.over_budget for o in result.comparison.options] == [False, True]
    assert result.recommendations[0].alternatives == []
    nothing = tw.compare(OPTIONS, ["cost"], documents=proposals, budget="₹1,000")
    assert nothing.recommendations == []
    assert any("budget" in x for x in nothing.limitations)
    other = tw.compare(OPTIONS, ["cost"], documents=proposals, budget="$1,000")
    assert [o.over_budget for o in other.comparison.options] == [None, None]


def test_equal_options_are_not_ranked_apart():
    text = "Redis costs $30. Memcached costs $30."
    result = ThinkAirson().compare(["Redis", "Memcached"], ["cost"], documents=docs(text))
    assert [o.rank for o in result.comparison.options] == [1, 1]
    assert result.recommendations == []


def scores(cite=True):
    def reply(request):
        ids = re.findall(r"^\[(E\d+)\]", request.prompt, re.M)
        entry = {"criterion": "risk", "score": 4, "reason": "ok", "evidence_ids": ids}
        return json.dumps({"scores": [entry if cite else {**entry, "evidence_ids": ["E99"]}]})

    return reply


def test_model_scores_need_real_citations(proposals):
    tw = engine_with(ScriptedProvider(scores()))
    cell = tw.compare(OPTIONS, ["risk", "cost"], documents=proposals).comparison
    assert cell.cell("proposal_a", "risk").method == "model"
    assert cell.cell("proposal_a", "cost").method == "measured"  # arithmetic wins over opinion
    assert set(cell.ranked_on) == {"risk", "cost"}
    tw = engine_with(ScriptedProvider(scores(cite=False)))
    cell = tw.compare(OPTIONS, ["risk"], documents=proposals).comparison.cell("proposal_a", "risk")
    assert cell.score is None
    assert "dropped" in cell.explanation


def test_model_failure_is_partial(proposals):
    result = engine_with(ScriptedProvider("nope")).compare(
        OPTIONS, ["risk", "cost"], documents=proposals
    )
    assert result.status is ResearchStatus.PARTIAL
    assert result.comparison.ranked_on == ["cost"]


def test_bad_input(proposals):
    tw = ThinkAirson()
    for options, criteria in (
        (["one"], ["cost"]),
        (["a b", "A  b"], ["cost"]),
        ("ab", ["cost"]),
        (["x1", "x2"], []),
        (["x1", ""], ["cost"]),
        (["x1", 5], ["cost"]),
        ([f"x{n}" for n in range(11)], ["cost"]),
    ):
        with pytest.raises(InputError):
            tw.compare(options, criteria, documents=proposals)
    with pytest.raises(InputError):
        tw.compare(OPTIONS, ["cost"], documents=proposals, budget="cheap")


def test_research_compares_documents_and_respects_budget(proposals):
    tw = ThinkAirson()
    result = tw.research("Compare the cost of these proposals under ₹50,000", documents=proposals)
    assert result.comparison.options[0].name == "proposal_a.md"
    assert result.recommendations[0].basis == "comparison"
    assert "| proposal\\_a.md | 5 (measured) |" in tw.get_report(result.id)
    assert tw.get_research(result.id) == result


def advice(**changes):
    return json.dumps(
        {
            "statements": [{"text": "It costs ₹40,000.", "evidence_ids": ["E1"]}],
            "recommendation": "Start with document processing.",
            "evidence_ids": ["E1", "E77"],
            "pros": [{"text": "Cheap", "evidence_ids": ["E1"]}, {"text": "Famous"}],
            "cons": [{"text": "Needs a licence", "evidence_ids": ["E1"]}],
            "next_steps": [{"text": "Call three firms", "when": "first_week"}],
            **changes,
        }
    )


def test_model_advice_is_cited_and_labelled(proposals):
    tw = engine_with(ScriptedProvider(advice()))
    question = "Should I start the document processing service with ₹50,000?"
    result = tw.research(question, documents=proposals)
    best = result.recommendations[0]
    assert best.basis == "model"
    assert best.evidence_ids == ["E1"]
    assert [p.text for p in best.pros] == ["Cheap"]  # the uncited one is dropped
    assert any("Needs a licence" in x for x in best.limitations)  # no passage says so
    assert best.pros[0].kind is StatementKind.GENERATED
    assert (result.action_plan[0].kind, result.action_plan[0].when) == ("model", "first_week")
    assert "written by a model" in tw.get_report(result.id)
    for bad in ({"evidence_ids": ["E77"]}, {"recommendation": ""}):
        result = engine_with(ScriptedProvider(advice(**bad))).research(
            question, documents=proposals
        )
        assert result.recommendations == []
        assert any("no recommendation" in x for x in result.limitations)


@pytest.mark.parametrize("mode", ["online", "hybrid"])
def test_compare_searches_the_web_for_what_is_missing(web, mode):  # noqa: F811
    solar = Document.from_text("Wind turbine installation costs 5000 dollars per kilowatt.")
    result = engine(web, mode=mode).compare(
        ["solar panel", "wind turbine"], ["installation cost"], documents=[solar]
    )
    assert result.metadata["search_provider"] == "searxng"
    assert [o.name for o in result.comparison.options] == ["solar panel", "wind turbine"]
    assert result.comparison.cell("solar panel", "installation cost").method == "measured"


def test_failed_search_is_reported(web):  # noqa: F811
    web.pages["127.0.0.1/search"] = (500, {}, b"")
    result = engine(web).compare(["solar panel", "wind turbine"], ["cost"])
    assert result.status is ResearchStatus.FAILED
    assert result.errors[0].stage == "search"
