from __future__ import annotations

import subprocess
import sys
import threading

import pytest

from thinkairson import InputError, ResearchStatus, ThinkAirson, WorkflowError
from thinkairson.jobs import JobManager, JobState, QueueFullError


@pytest.fixture
def jobs():
    manager = JobManager(max_queued=2, keep=2)
    yield manager
    manager.close()


def research(tw, documents, question="hosting cost?"):
    return lambda job_id, progress: tw.research(
        question, documents=documents, research_id=job_id, on_progress=progress
    )


class Blocker:
    """A run that waits until released."""

    def __init__(self, tw, documents):
        self.started, self.release = threading.Event(), threading.Event()
        self._run = research(tw, documents)

    def __call__(self, job_id, progress):
        self.started.set()
        assert self.release.wait(10)
        return self._run(job_id, progress)


def test_job_runs_in_background_and_reports(jobs, proposals):
    tw = ThinkAirson()
    events, done = [], []
    caller = threading.get_ident()
    job = jobs.submit(
        "research",
        tw,
        research(tw, proposals),
        on_progress=lambda e: events.append(threading.get_ident()),
        on_done=lambda j, r: done.append((j, r)),
    )
    final = jobs.wait(job.id, 20)
    assert (final.state, final.outcome) == (JobState.FINISHED, ResearchStatus.COMPLETED)
    assert final.completed == final.total > 0
    assert jobs.result(job.id).id == job.id
    assert events
    assert caller not in events
    jobs.close()
    assert done[0][0].id == job.id


def test_cancel_running_and_queued(jobs, proposals):
    tw = ThinkAirson()
    blocker = Blocker(tw, proposals)
    running = jobs.submit("research", tw, blocker)
    queued = jobs.submit("research", tw, research(tw, proposals))
    assert blocker.started.wait(10)
    assert jobs.cancel(queued.id)
    assert jobs.get(queued.id).state is JobState.CANCELLED
    # The engine does not know this run yet, and the request must still not be lost.
    assert jobs.cancel(running.id)
    blocker.release.set()
    assert jobs.wait(running.id, 20).outcome is ResearchStatus.CANCELLED
    assert not jobs.cancel(running.id)
    assert not jobs.cancel("unknown")


def test_queue_limit_failures_and_forgetting(jobs, proposals):
    tw = ThinkAirson()
    blocker = Blocker(tw, proposals)
    first = jobs.submit("research", tw, blocker)
    assert blocker.started.wait(10)
    waiting = [jobs.submit("research", tw, research(tw, proposals, "")) for _ in range(2)]
    with pytest.raises(QueueFullError):
        jobs.submit("research", tw, research(tw, proposals))
    assert not jobs.forget(first.id)
    blocker.release.set()
    failed = jobs.wait(waiting[1].id, 20)
    assert failed.state is JobState.FAILED
    assert failed.error.error_type == "InputError"
    assert jobs.get(first.id) is None  # only the latest two are kept
    assert jobs.forget(waiting[1].id)


def test_crash_and_broken_callback_do_not_stop_the_worker(jobs, proposals):
    tw = ThinkAirson()

    def crash(*_):
        raise RuntimeError("secret detail")

    def broken(*_):
        raise ValueError

    bad = jobs.submit("x", tw, crash, on_done=broken)
    assert "secret" not in jobs.wait(bad.id, 10).error.message
    good = jobs.submit("research", tw, research(tw, proposals), on_progress=broken)
    assert jobs.wait(good.id, 20).outcome is ResearchStatus.COMPLETED


def test_close_cancels_and_refuses(proposals):
    tw = ThinkAirson()
    manager = JobManager()
    blocker = Blocker(tw, proposals)
    job = manager.submit("research", tw, blocker)
    assert blocker.started.wait(10)
    threading.Timer(0.2, blocker.release.set).start()
    manager.close()
    assert manager.get(job.id).outcome is ResearchStatus.CANCELLED
    with pytest.raises(WorkflowError):
        manager.submit("research", tw, blocker)
    with pytest.raises(InputError):
        JobManager(workers=0)


def test_package_and_adapter_do_not_need_the_server_extra():
    code = (
        "import sys; sys.modules['fastapi'] = sys.modules['uvicorn'] = None\n"
        "import thinkairson, thinkairson.jobs, thinkairson.integrations.nova\n"
        "try:\n    import thinkairson.server\n"
        "except ImportError as e:\n    assert 'thinkairson[server]' in str(e)\n"
        "else:\n    raise SystemExit('expected a clear error')\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)  # noqa: S603
