"""One thread that owns the graph and everything it touches, for the TUI.

The embedding index's SQLite connection may only be used by the thread that opened it, and a single
GPU runs one model call at a time anyway, so every graph call runs on this one thread, in priority
order: the human's answers first, proposing ahead last. The UI thread only submits and waits.
"""

import itertools
import queue
import threading
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import ExitStack
from typing import Any

NOW = 0  # the note on screen: an answer, or starting the note the human is waiting for
AHEAD = 1  # proposing the next note while the human reviews this one

Setup = Callable[[ExitStack], Any]  # opens resources on the runner's thread, returns the graph


class Runner:
    def __init__(self, setup: Setup) -> None:
        self._setup = setup
        self._jobs: queue.PriorityQueue = queue.PriorityQueue()
        self._order = itertools.count()  # first in, first out within one priority
        self._ready: Future = Future()
        self._thread = threading.Thread(target=self._run, name="librarian-graph", daemon=True)

    def start(self) -> Future:
        """Start the thread. The returned future resolves once setup is done (or failed)."""
        self._thread.start()
        return self._ready

    def submit(self, priority: int, fn: Callable[[Any], Any]) -> Future:
        """Run `fn(graph)` on the runner thread."""
        future: Future = Future()
        self._jobs.put((priority, next(self._order), fn, future))
        return future

    def stop(self, timeout: float | None = None) -> None:
        """Drop jobs not yet started, let the running one finish (a model call can't be cut), stop.

        A dropped propose-ahead job loses nothing: that note was never started, or is paused in
        its checkpoint and resumes next time. Safe to call more than once, from any thread.
        """
        while True:
            try:
                _, _, _, future = self._jobs.get_nowait()
            except queue.Empty:
                break
            if future is not None:  # None: the stop marker from an earlier call
                future.cancel()
        # Sorts first, so it is the next thing the thread sees. Its own sequence number keeps two
        # markers (from two calls) from being compared on their None fields.
        self._jobs.put((-1, next(self._order), None, None))
        if self._thread.is_alive():
            self._thread.join(timeout)

    def _run(self) -> None:
        with ExitStack() as stack:
            try:
                graph = self._setup(stack)
            except BaseException as exc:
                self._ready.set_exception(exc)
                return
            self._ready.set_result(graph)
            while True:
                _, _, fn, future = self._jobs.get()
                if fn is None:
                    return
                if not future.set_running_or_notify_cancel():
                    continue
                try:
                    future.set_result(fn(graph))
                except BaseException as exc:  # surfaced to the UI, never kills the thread
                    future.set_exception(exc)
