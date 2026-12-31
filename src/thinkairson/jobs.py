"""Background runs, for servers and graphical apps that must not block."""

from __future__ import annotations

import threading
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from .engine import ThinkAirson
from .exceptions import InputError, ThinkAirsonError, WorkflowError
from .execution import ProgressCallback
from .logs import logger, redact
from .models import (
    ComparisonResult,
    ProgressEvent,
    ResearchResult,
    ResearchStatus,
    StageError,
    VerificationReport,
    utcnow,
)

Outcome = ResearchResult | VerificationReport | ComparisonResult
Run = Callable[[str, ProgressCallback], Outcome]
"""Receives the id to use as `research_id` and the callback to use as `on_progress`."""


class JobState(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    FINISHED = "finished"  # it has a result; `outcome` says how the run went
    CANCELLED = "cancelled"  # stopped before it started, so there is no result
    FAILED = "failed"  # it raised, for example for bad input; see `error`


class Job(BaseModel):
    """A snapshot. Ask the manager again for newer progress."""

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: str
    state: JobState = JobState.QUEUED
    outcome: ResearchStatus | None = None
    stage: str = ""
    message: str = ""
    completed: int = 0
    total: int = 0
    created_at: datetime
    finished_at: datetime | None = None
    error: StageError | None = None

    @property
    def done(self) -> bool:
        return self.state not in (JobState.QUEUED, JobState.RUNNING)


class QueueFullError(ThinkAirsonError):
    """Too many jobs are waiting already."""


DoneCallback = Callable[[Job, Outcome | None], None]


@dataclass
class _Entry:
    job: Job
    engine: ThinkAirson
    run: Run
    on_progress: ProgressCallback | None
    on_done: DoneCallback | None
    stop: bool = False
    result: Outcome | None = None
    finished: threading.Event = field(default_factory=threading.Event)


class JobManager:
    """Runs jobs on a few daemon threads, oldest first. Thread-safe.

    Callbacks run on a worker thread, never on the caller's. The latest `keep` finished jobs
    and their results stay in memory.
    """

    def __init__(self, *, workers: int = 1, max_queued: int = 20, keep: int = 100) -> None:
        if workers < 1 or max_queued < 1 or keep < 1:
            raise InputError("workers, max_queued and keep must be at least 1")
        self._max_queued = max_queued
        self._keep = keep
        self._entries: OrderedDict[str, _Entry] = OrderedDict()
        self._waiting: deque[_Entry] = deque()
        self._changed = threading.Condition()
        self._closed = False
        self._threads = [
            threading.Thread(target=self._work, name=f"thinkairson-job-{n}", daemon=True)
            for n in range(workers)
        ]
        for thread in self._threads:
            thread.start()

    def submit(
        self,
        kind: str,
        engine: ThinkAirson,
        run: Run,
        *,
        on_progress: ProgressCallback | None = None,
        on_done: DoneCallback | None = None,
    ) -> Job:
        """Queue a run and return at once.

        Example: `jobs.submit("research", tw, lambda id, progress: tw.research("Why?",
        research_id=id, on_progress=progress))`
        """
        job = Job(id=uuid.uuid4().hex, kind=kind, created_at=utcnow())
        entry = _Entry(job, engine, run, on_progress, on_done)
        with self._changed:
            if self._closed:
                raise WorkflowError("The job manager is closed")
            if len(self._waiting) >= self._max_queued:
                raise QueueFullError(f"{self._max_queued} jobs are waiting already")
            self._entries[job.id] = entry
            self._waiting.append(entry)
            self._changed.notify()
            return job.model_copy()

    def get(self, job_id: str) -> Job | None:
        with self._changed:
            entry = self._entries.get(job_id)
            return entry.job.model_copy() if entry else None

    def result(self, job_id: str) -> Outcome | None:
        """The result, or None if there is none (yet)."""
        with self._changed:
            entry = self._entries.get(job_id)
            return entry.result if entry else None

    def wait(self, job_id: str, timeout: float | None = None) -> Job | None:
        """Block until a job is done or the timeout passes. Do not call from a GUI thread."""
        with self._changed:
            entry = self._entries.get(job_id)
        if entry is None:
            return None
        entry.finished.wait(timeout)
        with self._changed:
            return entry.job.model_copy()

    def active(self) -> list[Job]:
        """Queued and running jobs, oldest first."""
        with self._changed:
            return [e.job.model_copy() for e in self._entries.values() if not e.job.done]

    def cancel(self, job_id: str) -> bool:
        """Stop a queued or running job. Returns False if it is unknown or already done."""
        with self._changed:
            entry = self._entries.get(job_id)
            if entry is None or entry.job.done:
                return False
            entry.stop = True
            queued = entry in self._waiting
            if queued:
                self._waiting.remove(entry)
        if queued:
            self._finish(entry, JobState.CANCELLED)
        else:
            entry.engine.cancel(job_id)
        return True

    def forget(self, job_id: str) -> bool:
        """Drop a finished job and its result from memory."""
        with self._changed:
            entry = self._entries.get(job_id)
            if entry is None or not entry.job.done:
                return False
            del self._entries[job_id]
            return True

    def close(self, timeout: float = 10.0) -> None:
        """Cancel everything and stop the threads. Later submissions raise."""
        with self._changed:
            self._closed = True
            self._changed.notify_all()
        for job in self.active():
            self.cancel(job.id)
        for thread in self._threads:
            if thread is not threading.current_thread():
                thread.join(timeout)

    # -- worker ----------------------------------------------------------------------------

    def _work(self) -> None:
        while True:
            with self._changed:
                while not self._waiting and not self._closed:
                    self._changed.wait()
                if not self._waiting:
                    return
                entry = self._waiting.popleft()
                entry.job.state = JobState.RUNNING
            self._run(entry)

    def _run(self, entry: _Entry) -> None:
        def progress(event: ProgressEvent) -> None:
            if entry.stop:  # cancelled in the moment before the run had registered itself
                entry.engine.cancel(entry.job.id)
            with self._changed:
                entry.job.stage, entry.job.message = event.stage, event.message
                entry.job.completed, entry.job.total = event.completed, event.total
            if entry.on_progress is not None:
                entry.on_progress(event)

        try:
            entry.result = entry.run(entry.job.id, progress)
        except ThinkAirsonError as exc:
            self._finish(entry, JobState.FAILED, exc)
        except Exception as exc:
            logger.error(
                "job crashed",
                extra={"research_id": entry.job.id, "error_type": type(exc).__name__},
            )
            self._finish(entry, JobState.FAILED, WorkflowError("Unexpected error in the job"))
        else:
            self._finish(entry, JobState.FINISHED)

    def _finish(self, entry: _Entry, state: JobState, exc: Exception | None = None) -> None:
        with self._changed:
            job = entry.job
            job.state = state
            job.finished_at = utcnow()
            job.outcome = entry.result.status if entry.result is not None else None
            if exc is not None:
                job.error = StageError(
                    stage=job.kind, error_type=type(exc).__name__, message=redact(str(exc))
                )
            done = [key for key, e in self._entries.items() if e.job.done]
            for key in done[: -self._keep]:
                del self._entries[key]
            snapshot = job.model_copy()
        entry.finished.set()
        if entry.on_done is not None:
            try:
                entry.on_done(snapshot, entry.result)
            except Exception as error:
                logger.warning(
                    "job callback raised",
                    extra={"research_id": job.id, "error_type": type(error).__name__},
                )
