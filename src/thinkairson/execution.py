"""Run control: cancellation, deadlines, progress, and bounded calls."""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable, Sequence
from typing import TypeVar

from .exceptions import CancellationError, ProviderTimeoutError, ThinkAirsonTimeoutError
from .logs import logger
from .models import ProgressEvent

T = TypeVar("T")
ProgressCallback = Callable[[ProgressEvent], None]

_POLL_SECONDS = 0.05


class RunContext:
    """Shared by every stage of one run. `check()` is called at each safe stopping point."""

    def __init__(
        self,
        run_id: str,
        *,
        timeout: float,
        on_progress: ProgressCallback | None = None,
    ) -> None:
        self.run_id = run_id
        self.started = time.monotonic()
        self._timeout = timeout
        self._cancelled = threading.Event()
        self._closed = False
        self._on_progress = on_progress

    def cancel(self) -> None:
        self._cancelled.set()

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def check(self) -> None:
        if self._cancelled.is_set():
            raise CancellationError("Cancelled by caller")
        if self.elapsed >= self._timeout:
            raise ThinkAirsonTimeoutError(f"Run exceeded its {self._timeout:g}s limit")

    def is_stopped(self) -> bool:
        """For worker threads to poll. True once the run is cancelled, over time or closed."""
        return self._cancelled.is_set() or self._closed or self.elapsed >= self._timeout

    def close(self) -> None:
        """Tell abandoned workers that nobody is waiting any more."""
        self._closed = True

    def sleep(self, seconds: float) -> None:
        """Sleep that ends early on cancellation or when the run's deadline passes."""
        self._cancelled.wait(max(0.0, min(seconds, self._timeout - self.elapsed)))
        self.check()

    def progress(self, stage: str, message: str, completed: int, total: int) -> None:
        if self._on_progress is None:
            return
        event = ProgressEvent(
            research_id=self.run_id,
            stage=stage,
            message=message,
            completed=completed,
            total=total,
        )
        try:
            self._on_progress(event)
        except Exception as exc:
            # A broken dashboard must not destroy a research run.
            logger.warning(
                "progress callback raised",
                extra={"research_id": self.run_id, "error_type": type(exc).__name__},
            )

    def call(self, fn: Callable[[], T], *, timeout: float) -> T:
        """Run a blocking call, returning control on cancellation or timeout.

        Python cannot kill a thread, so an abandoned call keeps running in a daemon thread
        until it returns by itself. Its result is discarded.
        """
        done = threading.Event()
        value: list[T] = []
        error: list[BaseException] = []

        def worker() -> None:
            try:
                value.append(fn())
            except BaseException as exc:
                error.append(exc)
            finally:
                done.set()

        self.check()
        deadline = time.monotonic() + timeout
        threading.Thread(target=worker, name="thinkairson-call", daemon=True).start()
        while not done.wait(_POLL_SECONDS):
            self.check()
            if time.monotonic() >= deadline:
                raise ProviderTimeoutError(f"Provider call exceeded {timeout:g}s")
        if error:
            raise error[0]
        return value[0]

    def gather(
        self, calls: Sequence[Callable[[], T]], *, timeout: float, workers: int
    ) -> list[T | Exception]:
        """Run calls on a few threads and return each result or exception, in order.

        `timeout` limits how long to wait without any call finishing. Calls still unfinished
        then are reported as timed out.
        """
        results: list[T | Exception] = [ThinkAirsonTimeoutError("Timed out") for _ in calls]
        pending = iter(range(len(calls)))
        finished: queue.Queue[tuple[int, T | Exception]] = queue.Queue()
        lock = threading.Lock()
        stop = threading.Event()

        def worker() -> None:
            while not stop.is_set():
                with lock:
                    index = next(pending, None)
                if index is None:
                    return
                try:
                    finished.put((index, calls[index]()))
                except Exception as exc:
                    finished.put((index, exc))

        for _ in range(min(workers, len(calls))):
            threading.Thread(target=worker, name="thinkairson-gather", daemon=True).start()
        try:
            remaining = len(calls)
            deadline = time.monotonic() + timeout
            while remaining and time.monotonic() < deadline:
                self.check()
                try:
                    index, outcome = finished.get(timeout=_POLL_SECONDS)
                except queue.Empty:
                    continue
                results[index] = outcome
                remaining -= 1
                deadline = time.monotonic() + timeout
        finally:
            stop.set()
        return results
