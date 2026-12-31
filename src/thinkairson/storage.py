"""SQLite research history.

Nothing is written to disk unless `database_path` is configured; otherwise the same code runs
on an in-memory database that disappears with the engine.
"""

from __future__ import annotations

import math
import os
import sqlite3
import threading
import weakref
from collections import defaultdict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

from .exceptions import StorageError
from .models import (
    ComparisonResult,
    MemoryHit,
    ResearchResult,
    ResearchSummary,
    SourceRecord,
    VerificationReport,
    utcnow,
)
from .text import normalize, terms

_APPLICATION_ID = 0x54574149  # marks a file as ours; never change it, or old files are refused
_MAX_QUERY_TERMS = 50

# Append only. Never edit a released migration.
_MIGRATIONS: tuple[tuple[str, ...], ...] = (
    (
        """CREATE TABLE research_sessions (
            id TEXT PRIMARY KEY, question TEXT NOT NULL, status TEXT NOT NULL,
            answer TEXT NOT NULL, created_at TEXT NOT NULL)""",
        "CREATE INDEX research_sessions_created ON research_sessions (created_at)",
        """CREATE TABLE research_reports (
            session_id TEXT PRIMARY KEY REFERENCES research_sessions ON DELETE CASCADE,
            result_json TEXT NOT NULL)""",
        """CREATE TABLE research_tasks (
            session_id TEXT NOT NULL REFERENCES research_sessions ON DELETE CASCADE,
            id TEXT NOT NULL, kind TEXT NOT NULL, title TEXT NOT NULL, status TEXT NOT NULL,
            note TEXT, PRIMARY KEY (session_id, id))""",
        """CREATE TABLE research_sources (
            session_id TEXT NOT NULL REFERENCES research_sessions ON DELETE CASCADE,
            id TEXT NOT NULL, title TEXT NOT NULL, uri TEXT NOT NULL, sha256 TEXT NOT NULL,
            retrieved_at TEXT NOT NULL, PRIMARY KEY (session_id, id))""",
        """CREATE TABLE research_evidence (
            session_id TEXT NOT NULL REFERENCES research_sessions ON DELETE CASCADE,
            id TEXT NOT NULL, source_id TEXT NOT NULL, quote TEXT NOT NULL,
            PRIMARY KEY (session_id, id))""",
        """CREATE TABLE research_claims (
            session_id TEXT NOT NULL REFERENCES research_sessions ON DELETE CASCADE,
            id TEXT NOT NULL, text TEXT NOT NULL, status TEXT NOT NULL,
            PRIMARY KEY (session_id, id))""",
        # evidence_id is '' for terms from the question and answer.
        """CREATE TABLE research_terms (
            term TEXT NOT NULL,
            session_id TEXT NOT NULL REFERENCES research_sessions ON DELETE CASCADE,
            evidence_id TEXT NOT NULL,
            PRIMARY KEY (term, session_id, evidence_id)) WITHOUT ROWID""",
        "CREATE INDEX research_terms_session ON research_terms (session_id)",
    ),
    ("ALTER TABLE research_sessions ADD COLUMN kind TEXT NOT NULL DEFAULT 'research'",),
)

Outcome = ResearchResult | VerificationReport | ComparisonResult
_KINDS: dict[str, type[Outcome]] = {
    "research": ResearchResult,
    "verify": VerificationReport,
    "compare": ComparisonResult,
}
_SUMMARY = ("id", "question", "status", "created_at", "kind")


class ResearchStore:
    """Thread-safe. One connection guarded by a lock."""

    def __init__(
        self, path: Path | None, *, retention_days: int | None = None, max_sessions: int | None
    ) -> None:
        self._retention_days = retention_days
        self._max_sessions = max_sessions
        self._lock = threading.RLock()
        if path is not None and not path.parent.is_dir():
            raise StorageError(f"Folder for the database does not exist: {path.parent}")
        try:
            self._db = sqlite3.connect(
                ":memory:" if path is None else os.fspath(path),
                timeout=5.0,
                check_same_thread=False,
                isolation_level=None,
            )
        except sqlite3.Error as exc:
            raise StorageError(f"Cannot open the database: {exc}") from None
        self._close = weakref.finalize(self, self._db.close)
        try:
            self._db.execute("PRAGMA foreign_keys = ON")
            self._db.execute("PRAGMA secure_delete = ON")
            self._migrate()
            self.prune()
        except (sqlite3.Error, StorageError) as exc:
            self.close()
            if isinstance(exc, StorageError) and not isinstance(exc.__cause__, sqlite3.Error):
                raise
            raise StorageError(
                f"Cannot use the database, it may be corrupted or locked: {exc}"
            ) from None

    def close(self) -> None:
        with self._lock:
            self._close()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                self._db.execute("BEGIN IMMEDIATE")
                try:
                    yield self._db
                except BaseException:
                    if self._db.in_transaction:
                        self._db.execute("ROLLBACK")
                    raise
                self._db.execute("COMMIT")
            except sqlite3.Error as exc:
                if not isinstance(exc, sqlite3.ProgrammingError) and self._db.in_transaction:
                    self._db.execute("ROLLBACK")
                raise StorageError(f"Database operation failed: {exc}") from exc

    def _query(self, sql: str, parameters: Sequence[object] = ()) -> list[tuple[object, ...]]:
        with self._lock:
            try:
                return self._db.execute(sql, parameters).fetchall()
            except sqlite3.Error as exc:
                raise StorageError(f"Database operation failed: {exc}") from exc

    def _migrate(self) -> None:
        with self._transaction() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            owner = db.execute("PRAGMA application_id").fetchone()[0]
            used = db.execute("SELECT count(*) FROM sqlite_master").fetchone()[0]
            if owner != _APPLICATION_ID and (used or owner or version):
                raise StorageError("This database belongs to another application; not touching it")
            if version > len(_MIGRATIONS):
                raise StorageError("This database was created by a newer version of ThinkAirson")
            for migration in _MIGRATIONS[version:]:
                for statement in migration:
                    db.execute(statement)
            db.execute(f"PRAGMA application_id = {_APPLICATION_ID}")
            db.execute(f"PRAGMA user_version = {len(_MIGRATIONS)}")

    def prune(self) -> int:
        """Apply retention. Returns how many sessions were removed."""
        removed = 0
        if self._retention_days is None and self._max_sessions is None:
            return 0
        with self._transaction() as db:
            if self._retention_days is not None:
                cutoff = utcnow() - timedelta(days=self._retention_days)
                removed += db.execute(
                    "DELETE FROM research_sessions WHERE created_at < ?", (cutoff.isoformat(),)
                ).rowcount
            if self._max_sessions is not None:
                removed += db.execute(
                    "DELETE FROM research_sessions WHERE rowid NOT IN "
                    "(SELECT rowid FROM research_sessions ORDER BY rowid DESC LIMIT ?)",
                    (self._max_sessions,),
                ).rowcount
        return removed

    def save(
        self,
        result: Outcome,
        *,
        question: str | None = None,
        answer: str | None = None,
        created_at: datetime | None = None,
    ) -> None:
        """Checks and comparisons have no question or answer of their own, so pass both."""
        key = result.id
        kind = next(name for name, model in _KINDS.items() if isinstance(result, model))
        if isinstance(result, ResearchResult):
            question, answer = result.question, result.answer
        question, answer = question or "", answer or ""
        plan = result.plan if isinstance(result, ResearchResult) else []
        claims = [] if isinstance(result, ComparisonResult) else result.claims
        rows = {(term, key, "") for term in terms(f"{question} {answer}")}
        for item in result.evidence:
            rows |= {(term, key, item.id) for term in terms(f"{item.section or ''} {item.quote}")}
        with self._transaction() as db:
            db.execute(
                "INSERT INTO research_sessions (id, question, status, answer, created_at, kind) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    key,
                    question,
                    result.status.value,
                    answer,
                    (created_at or utcnow()).isoformat(),
                    kind,
                ),
            )
            db.execute(
                "INSERT INTO research_reports VALUES (?, ?)", (key, result.model_dump_json())
            )
            db.executemany(
                "INSERT INTO research_tasks VALUES (?, ?, ?, ?, ?, ?)",
                [(key, t.id, t.kind.value, t.title, t.status.value, t.note) for t in plan],
            )
            db.executemany(
                "INSERT INTO research_sources VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (key, s.id, s.title, s.uri, s.sha256, s.retrieved_at.isoformat())
                    for s in result.sources
                ],
            )
            db.executemany(
                "INSERT INTO research_evidence VALUES (?, ?, ?, ?)",
                [(key, e.id, e.source_id, e.quote) for e in result.evidence],
            )
            db.executemany(
                "INSERT INTO research_claims VALUES (?, ?, ?, ?)",
                [(key, c.id, c.text, c.status.value) for c in claims],
            )
            db.executemany("INSERT INTO research_terms VALUES (?, ?, ?)", sorted(rows))
        self.prune()

    def exists(self, research_id: str) -> bool:
        return bool(self._query("SELECT 1 FROM research_sessions WHERE id = ?", (research_id,)))

    def created(self, research_id: str) -> datetime | None:
        rows = self._query("SELECT created_at FROM research_sessions WHERE id = ?", (research_id,))
        return datetime.fromisoformat(str(rows[0][0])) if rows else None

    def get(self, research_id: str) -> Outcome | None:
        rows = self._query(
            "SELECT result_json, kind FROM research_reports JOIN research_sessions "
            "ON id = session_id WHERE session_id = ?",
            (research_id,),
        )
        if not rows:
            return None
        try:
            return _KINDS[str(rows[0][1])].model_validate_json(str(rows[0][0]))
        except (ValueError, KeyError):
            raise StorageError(f"Stored result {research_id!r} is unreadable") from None

    def recent(self, limit: int) -> list[ResearchSummary]:
        rows = self._query(
            "SELECT id, question, status, created_at, kind FROM research_sessions "
            "ORDER BY created_at DESC, rowid DESC LIMIT ?",
            (limit,),
        )
        return [
            ResearchSummary.model_validate(dict(zip(_SUMMARY, row, strict=True))) for row in rows
        ]

    def sources(self, limit: int) -> list[SourceRecord]:
        rows = self._query(
            "SELECT title, uri, sha256, count(*), max(retrieved_at) AS last "
            "FROM research_sources GROUP BY sha256, uri ORDER BY last DESC LIMIT ?",
            (limit,),
        )
        names = ("title", "uri", "sha256", "times_used", "last_retrieved_at")
        return [SourceRecord.model_validate(dict(zip(names, row, strict=True))) for row in rows]

    def delete(self, research_id: str | None) -> int:
        """Delete one session, or every session when given None."""
        with self._transaction() as db:
            if research_id is None:
                return db.execute("DELETE FROM research_sessions").rowcount
            return db.execute("DELETE FROM research_sessions WHERE id = ?", (research_id,)).rowcount

    def search(self, query: str, limit: int) -> list[MemoryHit]:
        """Rank past research by the rarity-weighted share of query terms each one contains."""
        wanted = list(dict.fromkeys(terms(query)))[:_MAX_QUERY_TERMS]
        if not wanted:
            return []
        with self._lock:  # one consistent view across the queries
            total = int(str(self._query("SELECT count(*) FROM research_sessions")[0][0]))
            marks = ", ".join("?" * len(wanted))
            rows = self._query(
                "SELECT term, session_id, evidence_id FROM research_terms "  # noqa: S608
                f"WHERE term IN ({marks})",
                wanted,
            )
            sessions: dict[str, set[str]] = defaultdict(set)
            passages: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
            for term, session, evidence in rows:
                sessions[str(session)].add(str(term))
                if evidence:
                    passages[str(session)][str(evidence)] += 1
            spread = {t: sum(t in found for found in sessions.values()) for t in wanted}
            weight = {t: math.log(1 + (total + 1) / (n + 0.5)) for t, n in spread.items()}
            best = sum(weight.values())
            scored = {s: sum(weight[t] for t in found) / best for s, found in sessions.items()}
            hits = []
            for summary in self._summaries(sorted(scored, key=lambda s: -scored[s])[:limit]):
                counts = passages[summary.id]
                quotes = {
                    str(key): str(quote)
                    for key, quote in self._query(
                        "SELECT id, quote FROM research_evidence WHERE session_id = ?",
                        (summary.id,),
                    )
                }
                top = sorted(counts, key=lambda e: -counts[e])[:3]
                hits.append(
                    MemoryHit(
                        **summary.model_dump(),
                        score=round(scored[summary.id], 4),
                        passages=[normalize(quotes[e]) for e in top],
                    )
                )
        return hits

    def _summaries(self, ids: Sequence[str]) -> Iterator[ResearchSummary]:
        for research_id in ids:
            row = self._query(
                "SELECT id, question, status, created_at, kind FROM research_sessions WHERE id = ?",
                (research_id,),
            )[0]
            yield ResearchSummary.model_validate(dict(zip(_SUMMARY, row, strict=True)))
