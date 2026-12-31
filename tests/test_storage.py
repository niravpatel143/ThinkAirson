from __future__ import annotations

import sqlite3
import threading
from datetime import timedelta

import pytest

from tests.conftest import ScriptedProvider, statements
from thinkairson import ConfigurationError, InputError, ResearchStatus, StorageError, ThinkAirson
from thinkairson.models import ResearchResult, utcnow
from thinkairson.report import render_markdown
from thinkairson.storage import ResearchStore


@pytest.fixture
def path(tmp_path):
    return tmp_path / "history.sqlite3"


def raw(path, sql):
    db = sqlite3.connect(path)
    try:
        return db.execute(sql).fetchall()
    finally:
        db.close()


def test_history_survives_a_restart(path, proposals):
    with ThinkAirson({"database_path": path}) as tw:
        saved = tw.research("What does the service cost?", documents=proposals)
    with ThinkAirson({"database_path": path}) as tw:
        assert tw.get_research(saved.id) == saved
        assert "₹40,000" in tw.get_report(saved.id)
        assert [r.id for r in tw.list_research()] == [saved.id]
        with pytest.raises(InputError, match="in use"):
            tw.research("again", research_id=saved.id)


def test_nothing_is_written_to_disk_by_default(tmp_path, monkeypatch, proposals):
    monkeypatch.chdir(tmp_path)
    before = set(tmp_path.rglob("*"))
    tw = ThinkAirson()
    tw.research("What does the service cost?", documents=proposals)
    assert set(tmp_path.rglob("*")) == before
    assert len(tw.list_research()) == 1


def test_normalised_tables(path, proposals):
    provider = ScriptedProvider(statements(("It costs ₹40,000.", ["E1"])))
    with ThinkAirson({"database_path": path, "provider": "scripted"}) as tw:
        tw.register_provider(provider)
        result = tw.research("What does the service cost?", documents=proposals)
    count = {
        name: raw(path, f"SELECT count(*) FROM research_{name}")[0][0]  # noqa: S608
        for name in ("tasks", "sources", "evidence", "claims", "reports")
    }
    assert count == {
        "tasks": len(result.plan),
        "sources": len(result.sources),
        "evidence": len(result.evidence),
        "claims": 1,
        "reports": 1,
    }


def test_search_memory_ranks_and_quotes(proposals):
    tw = ThinkAirson()
    adoption = tw.research("Is customer adoption slow?", documents=proposals)
    tw.research("What does chatbot support bring?", documents=proposals)
    hits = tw.search_memory("slow adoption risks")
    assert hits[0].id == adoption.id
    assert any("slow customer adoption" in p for p in hits[0].passages)
    assert all(0 < h.score <= 1 for h in hits)
    assert tw.search_memory("volcano") == []
    assert tw.search_memory("the and of") == []
    assert len(tw.search_memory("customer support", limit=1)) == 1
    with pytest.raises(InputError):
        tw.search_memory("x", limit=0)


def test_source_history(proposals):
    tw = ThinkAirson()
    for _ in range(2):
        tw.research("Compare these proposals", documents=proposals)
    sources = tw.list_sources()
    assert {(s.title, s.times_used) for s in sources} == {
        ("proposal_a.md", 2),
        ("proposal_b.md", 2),
    }


def test_delete_removes_every_trace(path, proposals):
    with ThinkAirson({"database_path": path}) as tw:
        first = tw.research("What does the service cost?", documents=proposals)
        tw.research("Is adoption slow?", documents=proposals)
        assert tw.delete_research(first.id)
        assert not tw.delete_research(first.id)
        with pytest.raises(InputError):
            tw.get_report(first.id)
        assert tw.clear_history() == 1
        assert tw.search_memory("adoption") == []
    tables = raw(path, "SELECT name FROM sqlite_master WHERE type = 'table'")
    assert all(raw(path, f"SELECT count(*) FROM {t}")[0][0] == 0 for (t,) in tables)  # noqa: S608
    assert b"adoption" not in path.read_bytes()


def test_retention(path, proposals):
    result = ThinkAirson().research("What does the service cost?", documents=proposals)
    store = ResearchStore(path, max_sessions=None)
    store.save(result, created_at=utcnow() - timedelta(days=10))
    store.close()
    with ThinkAirson({"database_path": path, "retention_days": 30}) as tw:
        assert len(tw.list_research()) == 1
    with ThinkAirson({"database_path": path, "retention_days": 5}) as tw:
        assert tw.list_research() == []


def test_bad_databases_are_refused_and_left_alone(tmp_path):
    garbage = tmp_path / "garbage.db"
    garbage.write_bytes(b"this is not a database" * 100)
    foreign = tmp_path / "nova.db"
    raw(foreign, "CREATE TABLE conversations (id)")
    for path, message in ((garbage, "corrupted"), (foreign, "another application")):
        before = path.read_bytes()
        with pytest.raises(StorageError, match=message):
            ThinkAirson({"database_path": path})
        assert path.read_bytes() == before
    with pytest.raises(StorageError, match="Folder"):
        ThinkAirson({"database_path": tmp_path / "missing" / "a.db"})


def test_newer_schema_is_refused(path):
    ThinkAirson({"database_path": path}).close()
    raw(path, "PRAGMA user_version = 99")
    with pytest.raises(StorageError, match="newer version"):
        ThinkAirson({"database_path": path})


def test_failed_save_returns_the_result_and_says_so(path, proposals):
    tw = ThinkAirson({"database_path": path})

    def break_database(event):
        if event.stage == "synthesize":
            raw(path, "DROP TABLE research_claims")

    provider = ScriptedProvider(statements(("It costs ₹40,000.", ["E1"])))
    tw2 = ThinkAirson({"database_path": path, "provider": "scripted"})
    tw2.register_provider(provider)
    result = tw2.research("service cost?", documents=proposals, on_progress=break_database)
    assert result.status is ResearchStatus.PARTIAL
    assert result.errors[-1].stage == "save"
    assert "₹40,000" in result.answer
    assert tw2.list_research() == []  # rolled back completely
    tw.close()
    tw2.close()


def test_two_engines_share_a_file_across_threads(path, proposals):
    engines = [ThinkAirson({"database_path": path}) for _ in range(2)]
    results = []
    threads = [
        threading.Thread(
            target=lambda tw=tw: results.append(tw.research("cost?", documents=proposals))
        )
        for tw in engines * 3
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(20)
    assert [r.status for r in results] == [ResearchStatus.COMPLETED] * 6
    assert len(engines[0].list_research()) == 6
    for tw in engines:
        tw.close()


def test_network_database_path_blocked_offline():
    with pytest.raises(ConfigurationError, match="network path"):
        ThinkAirson({"database_path": "\\\\server\\share\\a.db"})


def test_results_saved_by_0_3_still_load(proposals):
    """Fields added in 0.4 must be optional."""
    data = ThinkAirson().research("hosting cost?", documents=proposals).model_dump(mode="json")
    for name in ("conflicts", "comparison", "recommendations", "action_plan"):
        del data[name]
    for source in data["sources"]:
        del source["quality"]
    data["claims"] = [{"id": "C1", "text": "x", "evidence_ids": [], "status": "not_checked"}]
    old = ResearchResult.model_validate(data)
    assert old.claims[0].method == "none"
    assert "Statement Checks" in render_markdown(old)
