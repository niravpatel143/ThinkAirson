"""HTML reports, and checks and comparisons in history."""

from __future__ import annotations

import sqlite3
from html.parser import HTMLParser

import pytest

from thinkairson import ComparisonResult, Document, InputError, ThinkAirson, VerificationReport
from thinkairson.storage import _APPLICATION_ID, _MIGRATIONS

HOSTILE = (
    '<script>alert(1)</script> <img src=x onerror=alert(1)> [x](javascript:alert(1)) "><b> '
    "&lt;i&gt; **bold** `code` | cell https://evil.test/a_b costs 40 dollars."
)


class Page(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.tags, self.links, self.attributes, self.text = [], [], set(), ""
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.attributes |= {name for name, _ in attrs}
        self.links += [value for name, value in attrs if name == "href"]

    def handle_data(self, data):
        self.text += data


def test_html_report_shows_hostile_text_as_text():
    tw = ThinkAirson()
    document = Document.from_text(HOSTILE, title=f"Offer {HOSTILE}")
    result = tw.research("What does the <b>bold</b> cell cost?", documents=[document])
    page = Page(tw.get_report(result.id, format="html"))
    assert not {"script", "img", "b", "i"} & set(page.tags)
    assert not {a for a in page.attributes if a.startswith("on") or a == "src"}
    assert not any(link.startswith("javascript") for link in page.links)
    assert HOSTILE in page.text  # nothing lost, nothing doubled


def test_html_report_links_only_the_sources():
    tw = ThinkAirson()
    document = Document(
        title="Page",
        uri="https://example.com/a_b?x=1&y=2",
        text="Hosting costs 40 dollars. See https://evil.test/pay now.",
        sha256="0" * 64,
        source_type="html",
    )
    result = tw.research("hosting cost?", documents=[document])
    page = Page(tw.get_report(result.id, format="html"))
    assert page.links == ["https://example.com/a_b?x=1&y=2"]


def test_html_has_the_table_and_all_sections(proposals):
    tw = ThinkAirson()
    result = tw.research("Compare the cost and risk of these proposals", documents=proposals)
    page = Page(tw.get_report(result.id, format="html"))
    headings = [
        line[3:] for line in tw.get_report(result.id).splitlines() if line.startswith("## ")
    ]
    assert page.tags.count("h2") == len(headings)
    assert ("table" in page.tags) is (result.comparison is not None)


def test_checks_and_comparisons_are_in_history(tmp_path):
    documents = [
        Document.from_text("Redis hosting costs $30.", title="Redis"),
        Document.from_text("Memcached hosting costs $15.", title="Memcached"),
    ]
    path = tmp_path / "h.sqlite3"
    with ThinkAirson({"database_path": path}) as tw:
        report = tw.verify(["Redis hosting costs $30."], documents=documents)
        ranking = tw.compare(["Redis", "Memcached"], ["cost"], documents=documents)
    with ThinkAirson({"database_path": path}) as tw:
        assert [s.kind for s in tw.list_research()] == ["compare", "verify"]
        assert isinstance(tw.get_result(report.id), VerificationReport)
        assert tw.get_result(ranking.id) == ranking
        assert isinstance(tw.get_result(ranking.id), ComparisonResult)
        assert {h.kind for h in tw.search_memory("redis hosting")} == {"compare", "verify"}
        assert ranking.id in tw.get_report(ranking.id, format="json")
        with pytest.raises(InputError, match="get_result"):
            tw.get_research(report.id)
        with pytest.raises(InputError, match="already in use"):
            tw.verify(["Redis costs $30."], documents=documents, research_id=report.id)
        assert tw.delete_research(report.id)


def test_database_from_the_previous_version_is_upgraded(tmp_path, proposals):
    path = tmp_path / "old.sqlite3"
    result = ThinkAirson().research("hosting cost?", documents=proposals)
    db = sqlite3.connect(path)
    for statement in _MIGRATIONS[0]:
        db.execute(statement)
    db.execute(f"PRAGMA application_id = {_APPLICATION_ID}")
    db.execute("PRAGMA user_version = 1")
    db.execute(
        "INSERT INTO research_sessions VALUES (?, ?, 'completed', '', '2026-01-01T00:00:00+00:00')",
        (result.id, result.question),
    )
    db.execute("INSERT INTO research_reports VALUES (?, ?)", (result.id, result.model_dump_json()))
    db.commit()
    db.close()
    with ThinkAirson({"database_path": path}) as tw:
        assert tw.get_research(result.id) == result
        assert tw.list_research()[0].kind == "research"
