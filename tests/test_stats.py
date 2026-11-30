"""Home screen numbers, on a copy of the fixture vault with hand-written logs."""

import json
import os
import shutil
from contextlib import ExitStack
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from fakes import FIXTURE_EXCLUDES, FakeEmbedder, FakeModel
from test_approval import GOOD
from vault_librarian import stats
from vault_librarian.activity import DECISIONS, INBOX, ActivityLog
from vault_librarian.graph import build_graph
from vault_librarian.index import Index
from vault_librarian.triage import advance, discard, open_checkpointer
from vault_librarian.vault import Vault
from vault_librarian.writer import UndoLog

FIXTURE = Path(__file__).parent / "fixtures" / "vault"
NOW = datetime(2026, 11, 28, 12, 0, 0)


@pytest.fixture
def vault(tmp_path):
    root = tmp_path / "vault"
    shutil.copytree(FIXTURE, root)
    return Vault(root, FIXTURE_EXCLUDES)


def iso(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%S")


def write(log: ActivityLog, name: str, records: list[dict]) -> None:
    log.root.mkdir(parents=True, exist_ok=True)
    (log.root / name).write_text("".join(json.dumps(r) + "\n" for r in records))


def test_per_day_counts_the_last_days_oldest_first():
    times = [NOW, NOW - timedelta(hours=1), NOW - timedelta(days=1), NOW - timedelta(days=40)]
    assert stats.per_day(times, NOW, days=3) == [0, 1, 2]


def test_inbox_ages_and_arrivals(vault):
    notes = sorted(vault.resolve(n.path) for n in vault.inbox())
    for p, days in zip(notes, (0, 3, 100), strict=True):
        t = (NOW - timedelta(days=days, hours=1)).timestamp()
        os.utime(p, (t, t))
    log = ActivityLog.for_vault(vault)
    write(
        log,
        INBOX,
        [
            {"event": "arrived", "path": "Inbox/a.md", "time": iso(NOW), "mtime": iso(NOW)},
            {"event": "arrived", "path": "Inbox/b.md", "time": iso(NOW), "mtime": None},
            {"event": "left", "path": "Inbox/a.md", "time": iso(NOW)},
        ],
    )
    s = stats.inbox_stats(vault, log, NOW)
    assert s.waiting == 3
    assert dict(s.ages) == {"today": 1, "<1 wk": 1, "<1 mo": 0, "older": 1}
    assert s.arrived[-1] == 2 and sum(s.arrived) == 2


def test_history_from_the_undo_log(vault):
    log = UndoLog.for_vault(vault)
    for i, (dst, days) in enumerate(
        [
            ("Projects/alpha/Design/x.md", 0),
            ("Areas/Homelab/y.md", 2),
            ("Areas/Homelab/z.md", 10),
            ("Resources/w.md", 45),
        ]
    ):
        log.append(
            {
                "id": f"e{i}",
                "old_header": "",
                "new_header": "",
                "body_sha256": "",
                "created_dirs": [],
                "time": iso(NOW - timedelta(days=days)),
                "batch": "b",
                "src": f"Inbox/{i}.md",
                "dst": dst,
            }
        )
    log.append({"undo": "e1", "time": iso(NOW)})
    h = stats.history_stats(vault, NOW)
    assert h.this_week == 2 and h.undone == 1 and h.last == NOW
    assert [e["id"] for e in h.recent] == ["e3", "e2", "e0"]  # newest first, undone left out
    assert dict(h.where) == {"Projects/alpha": 1, "Areas/Homelab": 1}  # 30 days, not undone
    assert sum(h.filed) == 3  # e3 is older than the window


def test_trust_calibration_and_proposal_time(vault):
    log = ActivityLog.for_vault(vault)
    week_ago = NOW - timedelta(days=7)
    rows = []
    for i, (conf, decision, edited, when) in enumerate(
        [
            (0.95, "approve", False, NOW),
            (0.92, "approve", True, NOW),
            (0.85, "reject", False, NOW),
            (0.5, "approve", False, week_ago),
            (0.9, "skip", False, NOW),
        ]
    ):
        rows.append(
            {
                "event": "proposed",
                "batch": "b",
                "path": f"n{i}",
                "confidence": conf,
                "seconds": 5 + i,
                "model": "m",
                "time": iso(when),
            }
        )
        rows.append(
            {
                "event": "decided",
                "batch": "b",
                "path": f"n{i}",
                "decision": decision,
                "edited": edited,
                "time": iso(when),
            }
        )
    write(log, DECISIONS, rows)
    d = stats.decision_stats(log, NOW, weeks=2)
    assert [w[1:] for w in d.weeks] == [(1, 0, 0), (1, 1, 1)]  # skips say nothing
    assert d.calibration == [("0.9–1.0", 50, 2), ("0.8–0.9", 0, 1), ("< 0.6", 100, 1)]
    assert d.seconds == [5, 6, 7, 8, 9] and d.model == "m"


def test_paused_batches_and_discard(vault):
    assert stats.paused_batches(vault) == []  # no checkpoint database yet
    with ExitStack() as stack:
        saver = stack.enter_context(open_checkpointer(vault))
        model = FakeModel(investigate=[AIMessage(content="ready")] * 3, decide=[GOOD, GOOD])
        graph = build_graph(model, vault, approval=True, checkpointer=saver)
        advance(graph, "20261128-101500", "Inbox/already tagged.md")
        advance(graph, "20261128-101500", "Inbox/loose idea.md")
        advance(graph, "20261128-101500", "Inbox/loose idea.md", {"action": "reject"})
    (b,) = stats.paused_batches(vault)
    assert b.id == "20261128-101500" and b.paused == ["Inbox/already tagged.md"]
    assert b.started == datetime(2026, 11, 28, 10, 15)
    discard(vault, b.id, b.paused)
    assert stats.paused_batches(vault) == []


def test_index_freshness(vault):
    s = stats.index_stats(vault)
    assert not s.exists and not s.fresh and s.total > 0
    with Index(vault, FakeEmbedder(), "fake") as idx:
        idx.update()
    s = stats.index_stats(vault)
    assert s.fresh and s.indexed == s.total
    new = vault.root / "Areas/Garden"
    new.mkdir()
    (new / "Tomatoes.md").write_text("# Tomatoes\n")
    (vault.root / "Areas/Homelab/Proxmox backup.md").write_text("changed\n")
    s = stats.index_stats(vault)
    assert s.stale == 2 and s.new_folders == ["Areas/Garden"] and not s.fresh


def test_eval_runs_skip_v2_and_duplicates(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()

    def run(d, name, model, acc, arch="v1", provider=None):
        (d / name).write_text(
            json.dumps(
                {
                    "meta": {"model": model, "arch": arch, "provider": provider},
                    "summary": {"folder": {"n": 60, "accuracy": acc}},
                }
            )
        )

    run(a, "20261123-1-x.json", "qwen3:8b", 0.70)
    run(a, "20261124-1-x.json", "qwen3:8b", 0.80, arch="v2")
    run(b, "20261123-1-x.json", "qwen3:8b", 0.70)  # same file name in the other place
    run(b, "20261125-1-x.json", "gpt", 0.92, provider="chatgpt")
    (b / "20261126-broken.json").write_text("{")
    runs = stats.eval_runs([a, b, tmp_path / "missing"])
    assert [(r.date, r.folder, r.cloud) for r in runs] == [
        ("20261123", 70, False),
        ("20261125", 92, True),
    ]


def test_inbox_lists_waiting_notes_oldest_first_with_a_snippet(vault):
    for path, days in (
        ("Inbox/loose idea.md", 5),
        ("Inbox/already tagged.md", 1),
        ("Inbox/broken yaml.md", 2),
    ):
        t = (NOW - timedelta(days=days)).timestamp()
        os.utime(vault.resolve(path), (t, t))
    s = stats.inbox_stats(vault, ActivityLog.for_vault(vault), NOW)
    first = s.notes[0]
    assert first.path == "Inbox/loose idea.md" and first.title == "Loose idea"
    assert first.snippet == "A quick thought with no frontmatter."  # not the title line


def test_activity_newest_first_and_each_approve_once(vault):
    log = ActivityLog.for_vault(vault)
    t0 = NOW - timedelta(hours=3)
    write(log, INBOX, [{"event": "arrived", "path": "Inbox/a.md", "time": iso(t0)}])
    write(
        log,
        DECISIONS,
        [
            {
                "event": "proposed",
                "batch": "b",
                "path": "Inbox/a.md",
                "folder": "Areas/Homelab",
                "confidence": 0.9,
                "seconds": 6,
                "time": iso(t0 + timedelta(minutes=1)),
            },
            {
                "event": "decided",
                "batch": "b",
                "path": "Inbox/a.md",
                "decision": "approve",
                "edited": True,
                "outcome": "applied",
                "folder": "Areas/Homelab",
                "time": iso(t0 + timedelta(minutes=2)),
            },
        ],
    )
    undo = UndoLog.for_vault(vault)
    undo.append(
        {
            "id": "e1",
            "old_header": "",
            "new_header": "",
            "body_sha256": "",
            "created_dirs": [],
            "batch": "b",
            "src": "Inbox/a.md",
            "dst": "Areas/Homelab/a.md",
            "time": iso(t0 + timedelta(minutes=2)),
        }
    )  # same approve: not shown twice
    undo.append(
        {
            "id": "e0",
            "old_header": "",
            "new_header": "",
            "body_sha256": "",
            "created_dirs": [],
            "batch": "old",
            "src": "Inbox/z.md",
            "dst": "Resources/z.md",
            "time": iso(t0 - timedelta(days=1)),
        }
    )  # before the activity log existed
    undo.append({"undo": "e1", "time": iso(t0 + timedelta(minutes=5))})
    events = stats.activity(vault, log)
    assert [(e.kind, e.name) for e in events] == [
        ("undone", "a"),
        ("edited", "a"),
        ("proposed", "a"),
        ("arrived", "a"),
        ("applied", "z"),
    ]
    assert events[0].detail == "Inbox" and events[2].detail == "Areas/Homelab  (0.90, 6s)"


def test_corrections_pair_proposals_with_what_the_human_chose(vault):
    log = ActivityLog.for_vault(vault)
    rows = []
    for i, (proposed, decision, edited, final) in enumerate(
        [
            ("Resources/Ideas", "approve", True, "Areas/Career"),
            ("Resources/Ideas", "approve", True, "Areas/Career"),
            ("Projects/hades", "approve", True, "Projects/hades"),  # other fields edited
            ("Projects/hades", "reject", False, "Projects/hades"),
            ("Areas/Homelab", "approve", False, "Areas/Homelab"),  # taken as proposed: not shown
        ]
    ):
        rows.append(
            {
                "event": "proposed",
                "batch": "b",
                "path": f"n{i}",
                "folder": proposed,
                "time": iso(NOW),
            }
        )
        rows.append(
            {
                "event": "decided",
                "batch": "b",
                "path": f"n{i}",
                "decision": decision,
                "edited": edited,
                "folder": final,
                "time": iso(NOW),
            }
        )
    write(log, DECISIONS, rows)
    assert stats.corrections(log) == [
        ("Resources/Ideas", "Areas/Career", 2),
        ("Projects/hades", stats.KEPT, 1),
        ("Projects/hades", stats.REJECTED, 1),
    ]
