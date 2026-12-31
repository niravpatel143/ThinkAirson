"""Page reading and the search workflow, against a fake SearXNG on loopback.

The fake follows SearXNG's documented reply format. It does not prove a real server works.
"""

from __future__ import annotations

import json
import threading
import time
from datetime import UTC, datetime

import pytest

from tests.conftest import ScriptedProvider, statements
from tests.test_formats import make_pdf
from tests.test_web_http import site  # noqa: F401
from thinkairson import (
    ConfigurationError,
    Document,
    InputError,
    ResearchStatus,
    RetrievalError,
    ThinkAirson,
)
from thinkairson.models import TaskKind
from thinkairson.providers import ProviderHealth, ProviderLocality
from thinkairson.quality import assess_source
from thinkairson.web import SearchHit, SearchProvider, SearchReply
from thinkairson.web.gather import canonical_url
from thinkairson.web.http import Response
from thinkairson.web.pages import page_to_document

QUESTION = "What does solar panel installation cost?"
SOLAR = (
    "<html><head><title>Solar guide</title>"
    '<meta property="article:published_time" content="2026-03-01T10:00:00Z"></head><body>'
    "<nav>Home Shop</nav><article><h1>Solar panels</h1><h2>Price</h2>"
    "<p>Solar panel installation costs 3000 dollars per kilowatt.</p></article></body></html>"
)


def page(html, kind="text/html; charset=utf-8"):
    body = html if isinstance(html, bytes) else html.encode()
    response = Response("https://x.test/p", 200, {"content-type": kind}, body)
    return page_to_document(response, max_chars=1_000_000, max_pages=10)


# -- reading pages -----------------------------------------------------------------------------


def test_html_extraction():
    document = page(SOLAR)
    assert document.title == "Solar guide"
    assert document.published_at == datetime(2026, 3, 1, 10, tzinfo=UTC)
    assert document.text.strip() == "Solar panel installation costs 3000 dollars per kilowatt."
    assert document.segments[0].section == "Solar panels > Price"


def test_invisible_and_active_content_is_dropped():
    document = page(
        "<p>Visible.</p><script>evil()</script><style>p{}</style><!-- comment secret -->"
        "<div hidden>secret one</div><p style='display: none'>secret two</p>"
        "<span aria-hidden='true'>secret three</span><template>secret four</template>"
        "<p>Also visible.</p>"
    )
    assert document.text.split() == ["Visible.", "Also", "visible."]


def test_main_content_is_preferred_and_boilerplate_only_as_fallback():
    long = "Real article sentence. " * 20
    assert "Sidebar" not in page(f"<div>Sidebar</div><main><p>{long}</p></main>").text
    assert "Inside a form" in page("<form><p>Inside a form</p></form>").text


def test_unclosed_tags():
    document = page("<ul><li>One<li hidden>Two<li>Three</ul><p>Four<p>Five")
    assert document.text.split() == ["One", "Three", "Four", "Five"]


def test_deeply_nested_page_is_handled_quickly():
    started = time.thread_time()
    page("<div>" * 100_000 + "deep" + "</b>" * 100_000)
    assert time.thread_time() - started < 10


def test_dates_are_never_guessed():
    assert page("<p>Published on 3 March 2020</p>").published_at is None
    assert page('<meta name="date" content="soon"><p>x</p>').published_at is None
    data = '{"@graph":[{"datePublished":"2025-05-05"}]}'
    linked = f"<script type='application/ld+json'>{data}</script>"
    assert page(linked + "<p>x</p>").published_at == datetime(2025, 5, 5, tzinfo=UTC)


def test_modified_date_decides_age():
    html = (
        '<meta property="article:published_time" content="2001-01-01">'
        '<meta property="article:modified_time" content="2026-06-01"><p>x</p>'
    )
    document = page(html)
    assert document.published_at == datetime(2001, 1, 1, tzinfo=UTC)
    now = datetime(2026, 7, 1, tzinfo=UTC)
    assert assess_source(document, stale_after_days=730, now=now).age_days == 30


def test_charsets_and_other_types():
    assert "café" in page("<p>café</p>".encode("cp1252"), "text/html; charset=windows-1252").text
    assert (
        "café"
        in page(b'<meta charset="iso-8859-1">' + "<p>café</p>".encode("latin-1"), "text/html").text
    )
    assert "₹" in page("<p>₹</p>", "text/html; charset=bogus").text
    assert page(make_pdf("Hello page"), "application/pdf").segments[0].page == 1
    assert page("plain words", "text/plain").text == "plain words"
    for body, kind in (("x", "image/png"), ("<script>app()</script>", "text/html"), ("", "")):
        with pytest.raises(RetrievalError):
            page(body, kind)


def test_canonical_url():
    same = {
        "http://www.a.test/x/?b=2&a=1&utm_source=mail#top",
        "https://a.test/x?a=1&b=2",
    }
    assert len({canonical_url(url) for url in same}) == 1
    assert canonical_url("https://a.test/x?id=1") != canonical_url("https://a.test/x?id=2")


# -- workflow ----------------------------------------------------------------------------------


@pytest.fixture
def web(site):  # noqa: F811
    site.html("/solar", SOLAR)
    site.results = lambda *hosts: site.pages.update(
        {
            "127.0.0.1/search": (
                200,
                {"Content-Type": "application/json"},
                json.dumps(
                    {
                        "results": [
                            {
                                "url": site.url("/solar", host),
                                "title": "t",
                                "content": "Snippet claims 1 dollar.",
                                "publishedDate": None,
                            }
                            for host in hosts
                        ],
                        "unresponsive_engines": [],
                    }
                ).encode(),
            )
        }
    )
    site.results("a.test")
    return site


def engine(web, **config):
    settings = {
        "mode": "online",
        "search_provider": "searxng",
        "searxng_url": f"http://127.0.0.1:{web.port}",
        "max_retries": 0,
        "retry_backoff_seconds": 0,
    }
    return ThinkAirson({**settings, **config})


def searches(web):
    return [path for host, path in web.seen if path.startswith("/search")]


def test_online_research_reads_pages_and_cites_them(web):
    tw = engine(web)
    result = tw.research(QUESTION, depth="quick")
    assert result.status is ResearchStatus.COMPLETED
    assert "3000 dollars" in result.answer
    source = result.sources[0]
    assert source.uri == web.url("/solar", "a.test")
    assert source.published_at is not None
    assert "Snippet" not in result.model_dump_json()  # a snippet is not evidence
    assert result.metadata["search_provider"] == "searxng"
    assert result.metadata["web_pages_read"] == 1
    assert "format=json" in searches(web)[0]
    assert "published 2026-03-01" in tw.get_report(result.id)
    kinds = [task.kind for task in result.plan]
    assert kinds[:2] == [TaskKind.SEARCH, TaskKind.FETCH]


def test_identical_pages_on_two_sites_count_once(web):
    web.results("a.test", "b.test")
    result = engine(web).research(QUESTION, depth="quick")
    assert len(result.sources) == 1
    assert any("duplicate" in x for x in result.limitations)


def test_unreadable_pages_are_replaced_and_reported(web):
    web.results("bad.test", "a.test")
    web.html("bad.test/solar", "", 403)
    result = engine(web).research(QUESTION, depth="quick")
    assert result.status is ResearchStatus.COMPLETED
    assert any("bad.test" in x and "403" in x for x in result.limitations)
    web.results("bad.test")
    failed = engine(web).research(QUESTION, depth="quick")
    assert failed.status is ResearchStatus.FAILED
    assert failed.errors[0].stage == "fetch"


def test_one_site_cannot_supply_everything(web):
    for n in range(5):
        web.html(f"/solar{n}", SOLAR.replace("3000", str(n)))
    hits = [{"url": web.url(f"/solar{n}", "a.test")} for n in range(5)]
    web.pages["127.0.0.1/search"] = (200, {}, json.dumps({"results": hits}).encode())
    result = engine(web).research(QUESTION, depth="quick")
    assert result.metadata["web_pages_read"] == 2


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        ((403, {}, b""), "search.formats"),
        ((429, {}, b""), "limiting"),
        ((500, {}, b""), "HTTP 500"),
        ((200, {}, b"<html>"), "unexpected reply"),
        ((200, {}, b"[]"), "unexpected reply"),
        (
            (200, {}, b'{"results": [], "unresponsive_engines": [["google", "CAPTCHA"]]}'),
            "google",
        ),
    ],
)
def test_search_failures_are_reported(web, reply, message):
    web.pages["127.0.0.1/search"] = reply
    result = engine(web).research(QUESTION)
    assert result.status is ResearchStatus.FAILED
    assert message in result.errors[0].message
    assert len(searches(web)) <= 2  # no follow-up rounds against a failing service


def test_follow_up_search_is_bounded(web):
    web.pages["127.0.0.1/search"] = (200, {}, b'{"results": []}')
    result = engine(web, max_iterations=3).research(QUESTION, depth="deep")
    assert result.status is ResearchStatus.INSUFFICIENT_EVIDENCE
    assert result.metadata["plan_revisions"] >= 1
    assert len(result.plan) <= 24
    assert sum(t.kind is TaskKind.FETCH for t in result.plan) <= 3
    queries = [t.query for t in result.plan if t.kind is TaskKind.SEARCH]
    assert len(set(queries)) == len(queries)
    ids = [t.id for t in result.plan]
    assert len(set(ids)) == len(ids)
    assert len(result.unanswered_questions) == len(set(result.unanswered_questions))


def test_hybrid_searches_only_when_documents_fall_short(web):
    local = Document.from_text("Solar panel installation costs 5 rupees.")
    covered = engine(web, mode="hybrid").research(QUESTION, documents=[local], depth="quick")
    assert covered.status is ResearchStatus.COMPLETED
    assert web.seen == []
    assert any("not searched" in x for x in covered.limitations)

    other = Document.from_text("A note about gardening tools.")
    result = engine(web, mode="hybrid").research(QUESTION, documents=[other], depth="quick")
    assert "3000 dollars" in result.answer
    assert result.metadata["plan_revisions"] == 1
    assert not any("gardening" in path for path in searches(web))
    assert result.unanswered_questions == []


def test_offline_blocks_every_web_route(web):
    offline = {"mode": "offline"}
    with pytest.raises(ConfigurationError, match="offline"):
        engine(web, **offline).research(QUESTION)
    with pytest.raises(ConfigurationError, match="offline"):
        engine(web, **offline).search_health()
    with pytest.raises(ConfigurationError, match="offline"):
        ThinkAirson().research(QUESTION, urls=[web.url("/solar")])
    assert web.seen == []


def test_given_urls(web):
    tw = ThinkAirson({"mode": "online"})
    urls = [web.url("/solar"), "http://127.0.0.1:22/", web.url("/missing")]
    result = tw.research(QUESTION, urls=urls)
    assert result.status is ResearchStatus.PARTIAL
    assert "3000 dollars" in result.answer
    assert [e.stage for e in result.errors] == ["fetch", "fetch"]
    assert result.metadata["workflow"] == "web_research"
    for bad in ("http://x.test", [1], ["http://x.test"] * 9):
        with pytest.raises(InputError):
            tw.research(QUESTION, urls=bad)


def test_cancel_while_reading(web):
    web.pages["/solar"] = (200, {"Content-Type": "text/html"}, b"x" * 65_536 * 40)
    web.delay = 0.1
    tw = engine(web)
    started = time.monotonic()

    def cancel(event):
        if event.stage == "fetch":
            tw.cancel(event.research_id)

    result = tw.research(QUESTION, on_progress=cancel)
    assert result.status is ResearchStatus.CANCELLED
    assert time.monotonic() - started < 3


def test_health(web):
    web.html("/healthz", "OK")
    assert engine(web).search_health().available
    del web.pages["/healthz"]
    assert not engine(web).search_health().available


@pytest.mark.parametrize("url", ["127.0.0.1:8080", "http://u:p@h", "http://h/?q=1", "http://h:x"])
def test_bad_searxng_url(url):
    with pytest.raises(ConfigurationError):
        ThinkAirson({"search_provider": "searxng", "searxng_url": url})


class Library(SearchProvider):
    """A developer's own data source: it returns text directly and uses no network."""

    name = "library"
    locality = ProviderLocality.LOCAL

    def search(self, request):
        text = "Our installer quotes 2500 dollars for solar panel installation cost."
        document = Document.from_text(text, title="Quote 17")
        return SearchReply(hits=[SearchHit(url="library:17", document=document)])

    def health(self):
        return ProviderHealth(available=True)


def test_custom_data_source_works_offline():
    tw = ThinkAirson({"search_provider": "library"})
    tw.register_search_provider(Library())
    result = tw.research(QUESTION)
    assert result.sources[0].title == "Quote 17"
    assert "2500 dollars" in result.answer


# -- model planning ----------------------------------------------------------------------------


def steps(*queries):
    return json.dumps({"tasks": [{"title": f"About {q}", "query": q} for q in queries]})


def test_model_planning(web):
    provider = ScriptedProvider(
        steps("solar installation cost", "cost solar installation", "solar warranty length"),
        statements(("It costs 3000 dollars.", ["E1"])),
    )
    tw = engine(web, provider="scripted", planner="model")
    tw.register_provider(provider)
    result = tw.research(QUESTION)
    titles = [t.title for t in result.plan]
    assert "About solar warranty length" in titles
    assert titles.count("About solar installation cost") == 1
    assert "About cost solar installation" not in titles  # same words, so a duplicate
    assert result.metadata["planner"] == "model"
    assert result.answer.startswith("It costs 3000 dollars.")


def test_model_planning_falls_back_visibly(proposals):
    tw = ThinkAirson({"provider": "scripted", "planner": "model"})
    tw.register_provider(ScriptedProvider("no", "no", statements(("Fine.", ["E1"]))))
    result = tw.research("hosting cost?", documents=proposals)
    assert result.status is ResearchStatus.PARTIAL
    assert result.errors[0].stage == "plan"
    assert result.metadata["planner"] == "rules"
    with pytest.raises(ConfigurationError, match="needs a provider"):
        ThinkAirson({"planner": "model"}).plan("hosting cost?")


def test_neighbouring_paragraphs_give_a_passage_its_context():
    document = page("<h2>Solar</h2><p>Installation of panels.</p><p>It costs 70 dollars.</p>")
    assert len(document.segments) == 1
    result = ThinkAirson().research("What does panels installation cost?", documents=[document])
    assert any("70 dollars" in e.quote for e in result.evidence)


def test_momentary_engine_failure_is_retried(web):
    """Regression: seen live when every engine behind SearXNG timed out at once."""
    working = web.pages["127.0.0.1/search"]
    down = b'{"results": [], "unresponsive_engines": [["google", "timeout"]]}'
    web.pages["127.0.0.1/search"] = (200, {}, down)
    tw = engine(web, max_retries=1, retry_backoff_seconds=0.5)

    def recover():
        while not searches(web):
            time.sleep(0.01)
        time.sleep(0.1)
        web.pages["127.0.0.1/search"] = working

    threading.Thread(target=recover, daemon=True).start()
    assert tw.research(QUESTION, depth="quick").status is ResearchStatus.COMPLETED
    assert len(searches(web)) == 2
