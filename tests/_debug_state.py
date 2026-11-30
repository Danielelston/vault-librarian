"""TEMPORARY: diagnostics for the macOS `prepare_state_file` FileNotFoundError (PR #22).

Enabled by VL_DEBUG_STATE=1. Records filesystem audit events that touch `.librarian` (with thread
and time), and on a failed state-file open prints them with what the directory handle points at.
"""

import collections
import fcntl
import os
import sys
import threading
import time

EVENTS: collections.deque = collections.deque(maxlen=400)
_WATCH = ("os.remove", "os.rename", "os.rmdir", "os.mkdir", "shutil.rmtree", "os.link", "open")


def _fd_path(fd):
    getpath = getattr(fcntl, "F_GETPATH", None)
    try:
        if getpath is not None:
            return fcntl.fcntl(fd, getpath, b"\0" * 1024).rstrip(b"\0").decode()
        return os.readlink(f"/proc/self/fd/{fd}")
    except OSError as exc:
        return f"<{exc}>"


def _hook(event, args):
    if event not in _WATCH:
        return
    text = repr(args)
    dir_fd = args[-1] if event in ("os.remove", "os.rmdir", "os.mkdir") and args else None
    where = _fd_path(dir_fd) if isinstance(dir_fd, int) and dir_fd >= 0 else ""
    if ".librarian" in text or ".librarian" in where or "sqlite" in text:
        EVENTS.append((time.monotonic(), threading.current_thread().name, event, text[:200], where))


def dump(path, fd, exc):
    out = sys.__stderr__
    print("\n===== VL_DEBUG_STATE: state file open failed =====", file=out)
    print(f"thread={threading.current_thread().name} path={path} exc={exc!r}", file=out)
    print(f"fd points at: {_fd_path(fd)}", file=out)
    try:
        st = os.fstat(fd)
        print(f"fd: ino={st.st_ino} nlink={st.st_nlink} mode={oct(st.st_mode)}", file=out)
    except OSError as e:
        print(f"fstat fd failed: {e!r}", file=out)
    try:
        st = os.lstat(path.parent)
        print(f"path.parent: ino={st.st_ino} nlink={st.st_nlink} mode={oct(st.st_mode)}", file=out)
        print(f"listdir(path.parent)={sorted(os.listdir(path.parent))}", file=out)
    except OSError as e:
        print(f"lstat path.parent failed: {e!r}", file=out)
    try:
        print(f"listdir(fd)={sorted(os.listdir(fd))}", file=out)
    except OSError as e:
        print(f"listdir fd failed: {e!r}", file=out)
    for p in (path.parent.parent, path.parent.parent.parent):
        try:
            print(f"listdir({p})={sorted(os.listdir(p))}", file=out)
        except OSError as e:
            print(f"listdir({p}) failed: {e!r}", file=out)
    print(f"threads={[t.name for t in threading.enumerate()]}", file=out)
    print("recent .librarian events (newest last):", file=out)
    now = time.monotonic()
    for t, thread, event, text, where in list(EVENTS)[-60:]:
        print(f"  {t - now:+.3f}s {thread:<24} {event:<14} {text} {where}", file=out)
    print("===== end VL_DEBUG_STATE =====", file=out, flush=True)


def install():
    from vault_librarian import writer

    sys.addaudithook(_hook)
    original = writer._parent

    from contextlib import contextmanager

    @contextmanager
    def traced_parent(path):
        with original(path) as fd:
            try:
                yield fd
            except FileNotFoundError as exc:
                if path.name.endswith((".sqlite", ".jsonl")):
                    dump(path, fd, exc)
                raise

    writer._parent = traced_parent
