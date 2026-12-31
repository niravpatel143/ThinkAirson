from __future__ import annotations

import json
import threading
import time

import pytest

from thinkairson import (
    CancellationError,
    Document,
    InputError,
    ResearchError,
    ResearchResult,
    ResearchStatus,
    StatementKind,
    ThinkAirson,
    ThinkAirsonTimeoutError,
    WorkflowError,
)
from thinkairson.models import TaskStatus


def assert_traceable(result: ResearchResult, texts: dict[str, str]) -> None:
    """Every citation resolves, and every quote is verbatim at its recorded position."""
    evidence = {e.id: e for e in result.evidence}
    sources = {s.id: s for s in result.sources}
    for finding in [*result.findings, *result.risks]:
        assert all(i in evidence for i in finding.evidence_ids)
        if finding.kind is StatementKind.SOURCED:
            assert finding.evidence_ids
    for item in result.evidence:
        text = texts[sources[item.source_id].title]
        assert text[item.char_start : item.char_end] == item.quote
        assert text.count("\n", 0, item.char_start) + 1 == item.line_start


def test_answers_from_documents_with_traceable_evidence(proposals):
    result = ThinkAirson().research(
        "What does the document processing service cost?", documents=proposals
    )
    assert result.status is ResearchStatus.COMPLETED
    assert "₹40,000" in result.answer
    assert "₹40,000" in result.findings[0].text
    assert result.evidence[0].section == "Proposal A > Pricing"
    assert result.metadata["synthesis"] == "extractive"
    assert result.claims == []
    assert_traceable(result, {p.name: p.read_bytes().decode() for p in proposals})
    assert ResearchResult.model_validate_json(result.model_dump_json()) == result


def test_generic_comparison_covers_every_document(proposals):
    result = ThinkAirson().research("Compare these business proposals.", documents=proposals)
    assert {s.title for s in result.sources} == {"proposal_a.md", "proposal_b.md"}
    assert any("risk" in f.text for f in result.risks)


def test_unrelated_question_gives_no_answer(proposals):
    result = ThinkAirson().research("Who won the cricket tournament?", documents=proposals)
    assert result.status is ResearchStatus.INSUFFICIENT_EVIDENCE
    assert result.findings == []
    assert result.evidence == []
    assert "no answer" in result.answer.lower()
    assert result.raise_for_status() is result


def test_no_documents():
    result = ThinkAirson().research("What AI business should I start in India?")
    assert result.status is ResearchStatus.INSUFFICIENT_EVIDENCE
    assert any("web was not searched" in x for x in result.limitations)


def test_collection_is_used_and_can_be_cleared(proposals):
    tw = ThinkAirson()
    tw.add_documents(proposals)
    assert tw.research("hosting cost?").evidence
    assert not tw.research("hosting cost?", documents=[]).evidence
    tw.clear_documents()
    assert not tw.research("hosting cost?").evidence


def test_add_documents_is_all_or_nothing(proposals, tmp_path):
    from thinkairson import DocumentProcessingError

    tw = ThinkAirson()
    with pytest.raises(DocumentProcessingError):
        tw.add_documents([proposals[0], tmp_path / "missing.txt"])
    assert not tw.research("hosting cost?").evidence


def test_one_bad_document_makes_the_result_partial(proposals, tmp_path):
    tw = ThinkAirson()
    result = tw.research("hosting cost?", documents=[*proposals, tmp_path / "missing.txt"])
    assert result.status is ResearchStatus.PARTIAL
    assert result.errors[0].stage == "load_documents"
    failed = tw.research("hosting cost?", documents=[tmp_path / "missing.txt"])
    assert failed.status is ResearchStatus.FAILED
    with pytest.raises(ResearchError):
        failed.raise_for_status()


def test_duplicates_and_evidence_limit(proposals):
    result = ThinkAirson({"max_evidence": 4}).research(
        "Summarize these proposals", documents=[*proposals, proposals[0]]
    )
    assert len(result.evidence) <= 4
    assert len({e.source_id for e in result.evidence}) == 2
    assert any("duplicate" in x for x in result.limitations)


def test_input_validation(proposals):
    tw = ThinkAirson({"max_documents": 1})
    with pytest.raises(InputError):
        tw.research("q", documents="file.txt")
    with pytest.raises(InputError):
        tw.research("q", documents=proposals)
    with pytest.raises(InputError):
        tw.research("q", documents=[42])
    with pytest.raises(InputError, match="depth"):
        tw.research("q", depth="bottomless")
    with pytest.raises(InputError, match="research_id"):
        tw.research("q", research_id="../x")


def test_progress_and_cancel_from_callback(proposals):
    tw = ThinkAirson()
    events = []

    def on_progress(event):
        events.append(event)
        if event.stage == "retrieve":
            assert tw.cancel(event.research_id)

    result = tw.research("hosting cost?", documents=proposals, on_progress=on_progress)
    assert result.status is ResearchStatus.CANCELLED
    assert [e.stage for e in events] == ["index", "retrieve", "finished"]
    assert result.plan[-1].status is TaskStatus.SKIPPED
    with pytest.raises(CancellationError):
        result.raise_for_status()
    assert not tw.cancel(result.id)


def test_cancel_from_another_thread(proposals):
    tw = ThinkAirson()
    started, release = threading.Event(), threading.Event()
    results = []

    def on_progress(event):
        started.set()
        release.wait(5)

    thread = threading.Thread(
        target=lambda: results.append(
            tw.research("cost?", documents=proposals, research_id="job-1", on_progress=on_progress)
        )
    )
    thread.start()
    assert started.wait(5)
    with pytest.raises(InputError, match="in use"):
        tw.research("cost?", research_id="job-1")
    assert tw.cancel("job-1")
    release.set()
    thread.join(5)
    assert results[0].status is ResearchStatus.CANCELLED


def test_broken_progress_callback_does_not_break_research(proposals):
    def explode(event):
        raise RuntimeError("dashboard bug")

    result = ThinkAirson().research("hosting cost?", documents=proposals, on_progress=explode)
    assert result.status is ResearchStatus.COMPLETED


def test_run_timeout(proposals):
    tw = ThinkAirson({"research_timeout_seconds": 0.05})
    result = tw.research(
        "hosting cost?", documents=proposals, on_progress=lambda e: time.sleep(0.1)
    )
    assert result.status is ResearchStatus.TIMED_OUT
    with pytest.raises(ThinkAirsonTimeoutError):
        result.raise_for_status()


def test_internal_crash_is_not_reported_as_a_result(proposals, monkeypatch):
    def crash(*args, **kwargs):
        raise KeyError("bug")

    monkeypatch.setattr("thinkairson.workflow.Corpus", crash)
    with pytest.raises(WorkflowError, match="KeyError"):
        ThinkAirson().research("cost?", documents=proposals)


def test_reports(proposals):
    tw = ThinkAirson()
    result = tw.research("What does the service cost?", documents=proposals)
    report = tw.get_report(result.id)
    assert "## Evidence and Citations" in report
    assert "₹40,000" in report
    assert json.loads(tw.get_report(result.id, format="json"))["id"] == result.id
    with pytest.raises(InputError):
        tw.get_report("unknown")
    with pytest.raises(InputError):
        tw.get_report(result.id, format="pdf")


def test_report_neutralises_markup_from_documents():
    hostile = Document.from_text(
        "The cost is high ![x](http://evil.example/p.png) <script>alert(1)</script> "
        "[click](javascript:alert(1)).",
        title="<b>t</b>",
    )
    tw = ThinkAirson()
    report = tw.get_report(tw.research("cost?", documents=[hostile]).id)
    assert "<script>" not in report
    assert "<b>" not in report
    assert "![x](" not in report
    assert "[click](" not in report


def test_result_history_is_bounded_and_isolated(proposals):
    tw = ThinkAirson({"max_stored_results": 1})
    first = tw.research("hosting cost?", documents=proposals)
    second = tw.research("hosting cost?", documents=proposals)
    second.findings.clear()
    with pytest.raises(InputError):
        tw.get_report(first.id)
    assert "₹40,000" in tw.get_report(second.id)


def test_analyze_and_summarize(proposals):
    tw = ThinkAirson()
    analysis = tw.analyze(proposals)
    sections = {k.value: " ".join(f.text for f in v) for k, v in analysis.sections.items()}
    assert "₹90,000" in sections["costs"]
    assert "slow customer adoption" in sections["risks"]
    assert "Recurring revenue" in sections["benefits"]
    assert sections["assumptions"] == ""
    summary = tw.summarize(proposals, max_sentences=1)
    assert len(summary.summary) == 2
    assert "[E1]" in summary.text
    with pytest.raises(InputError):
        tw.analyze([])
    with pytest.raises(InputError):
        tw.analyze(proposals, kinds=["vibes"])


def test_quotes_stay_in_one_paragraph_and_are_not_repeated():
    text = "The price is 500. It is paid monthly.\n\nUnrelated gardening paragraph here."
    result = ThinkAirson().research("price?", documents=[Document.from_text(text)], depth="deep")
    assert [e.quote for e in result.evidence] == ["The price is 500. It is paid monthly."]


def test_every_task_gets_a_share_of_the_evidence_limit():
    """Regression: a survey of many documents used up the limit, then nothing was 'found'."""
    documents = [
        Document.from_text(
            f"Filler{i} talks about many unrelated topics here. Another filler{i} line follows. "
            f"Redis cost is {i} dollars. Memcached risk number {i} is data loss.",
            title=f"d{i}",
        )
        for i in range(30)
    ]
    result = ThinkAirson({"max_evidence": 10}).research(
        "Compare Redis and Memcached", documents=documents, depth="deep"
    )
    assert len(result.evidence) <= 10
    primary = next(t for t in result.plan if t.title == "Find passages answering the question")
    assert primary.evidence_ids
    assert not any("answering the question" in q for q in result.unanswered_questions)
