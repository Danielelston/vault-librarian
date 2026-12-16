"""The TUI's graph thread: one thread, answers before proposing ahead, clean stop."""

import threading

import pytest

from vault_librarian.runner import AHEAD, NOW, Runner


def test_setup_and_jobs_run_on_one_thread_and_resources_close_on_stop():
    seen, closed = [], []

    def setup(stack):
        seen.append(threading.current_thread().name)
        stack.callback(lambda: closed.append(threading.current_thread().name))
        return "graph"

    r = Runner(setup)
    assert r.start().result(5) == "graph"
    assert r.submit(NOW, lambda g: (g, threading.current_thread().name)).result(5) == (
        "graph",
        seen[0],
    )
    r.stop(5)
    assert closed == seen and seen[0] != threading.current_thread().name


def test_answers_jump_ahead_of_queued_proposals():
    gate, order = threading.Event(), []
    r = Runner(lambda stack: None)
    r.start().result(5)
    r.submit(NOW, lambda g: gate.wait(5))  # keep the thread busy while we queue
    ahead = r.submit(AHEAD, lambda g: order.append("ahead"))
    now = r.submit(NOW, lambda g: order.append("now"))
    gate.set()
    ahead.result(5), now.result(5)
    assert order == ["now", "ahead"]
    r.stop(5)


def test_a_failing_job_reports_and_the_thread_keeps_going():
    r = Runner(lambda stack: None)
    r.start().result(5)
    with pytest.raises(ZeroDivisionError):
        r.submit(NOW, lambda g: 1 / 0).result(5)
    assert r.submit(NOW, lambda g: "still here").result(5) == "still here"
    r.stop(5)


def test_stop_cancels_jobs_not_yet_started():
    gate, started = threading.Event(), threading.Event()
    r = Runner(lambda stack: None)
    r.start().result(5)
    running = r.submit(NOW, lambda g: started.set() or gate.wait(5))
    started.wait(5)
    queued = r.submit(AHEAD, lambda g: "never")
    threading.Timer(0.05, gate.set).start()
    r.stop(5)
    assert running.result(0) is True and queued.cancelled()


def test_setup_failure_is_reported():
    def setup(stack):
        raise RuntimeError("no ollama")

    with pytest.raises(RuntimeError, match="no ollama"):
        Runner(setup).start().result(5)


def test_stop_can_be_called_more_than_once():
    # The TUI stops it on quit, on unmount and again in the CLI once the app has returned.
    r = Runner(lambda stack: None)
    r.start().result(5)
    gate = threading.Event()
    r.submit(NOW, lambda g: gate.wait(5))  # busy, so markers pile up in the queue
    r.stop(0)
    r.stop(0)
    gate.set()
    r.stop(5)
    r.stop(5)
    assert not r._thread.is_alive()
    Runner(lambda stack: None).stop(0)  # never started: also fine


def test_stop_drains_submitted_answers_in_order_before_exit():
    from vault_librarian.runner import ANSWER

    started, gate = threading.Event(), threading.Event()
    order = []
    r = Runner(lambda stack: None)
    r.start().result(5)
    r.submit(AHEAD, lambda g: started.set() or gate.wait(5))
    assert started.wait(5)
    extra = r.submit(NOW, lambda g: order.append("speculative"))
    r.submit(ANSWER, lambda g: order.append("first"))
    r.submit(ANSWER, lambda g: order.append("second"))
    r.stop(0)
    assert r.submit(ANSWER, lambda g: None).cancelled()
    gate.set()
    r.stop(5)
    assert extra.cancelled() and order == ["first", "second"]
