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

ANSWER = -2  # submitted decisions must finish even on shutdown
STOP = -1
NOW = 0  # start the note on screen
AHEAD = 1  # proposing the next note while the human reviews this one

Setup = Callable[[ExitStack], Any]  # opens resources on the runner's thread, returns the graph


class Runner:
    def __init__(self, setup: Setup) -> None:
        self._setup = setup
        self._jobs: queue.PriorityQueue = queue.PriorityQueue()
        self._lock = threading.Lock()
        self._closing = False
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
        with self._lock:
            if self._closing:
                future.cancel()
            else:
                self._jobs.put((priority, next(self._order), fn, future))
        return future

    def stop(self, timeout: float | None = None) -> None:
        """Drain committed answers before the stop marker, drop speculative work."""
        with self._lock:
            if not self._closing:
                self._closing = True
                self._jobs.put((STOP, next(self._order), None, None))
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout)

    def _discard(self) -> None:
        while True:
            try:
                _, _, _, future = self._jobs.get_nowait()
            except queue.Empty:
                return
            if future is not None:
                future.cancel()

    def _run(self) -> None:
        with ExitStack() as stack:
            try:
                graph = self._setup(stack)
            except BaseException as exc:
                with self._lock:
                    self._closing = True
                self._discard()
                self._ready.set_exception(exc)
                return
            self._ready.set_result(graph)
            while True:
                _, _, fn, future = self._jobs.get()
                if fn is None:
                    self._discard()
                    return
                if not future.set_running_or_notify_cancel():
                    continue
                try:
                    future.set_result(fn(graph))
                except BaseException as exc:  # surfaced to the UI, never kills the thread
                    future.set_exception(exc)
