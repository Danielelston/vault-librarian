"""Activity logs: one `proposed` and one `decided` record per note; Inbox arrivals and exits."""

import shutil
from contextlib import ExitStack
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from typer.testing import CliRunner

import vault_librarian.config as config
from fakes import FIXTURE_EXCLUDES, FakeEmbedder, FakeModel
from test_approval import GOOD
from vault_librarian.activity import DECISIONS, INBOX, ActivityLog
from vault_librarian.cli import app
from vault_librarian.graph import build_graph
from vault_librarian.triage import advance, forget, open_checkpointer
from vault_librarian.vault import Vault

FIXTURE = Path(__file__).parent / "fixtures" / "vault"
NOTE = "Inbox/already tagged.md"


@pytest.fixture
def vault(tmp_path):
    root = tmp_path / "vault"
    shutil.copytree(FIXTURE, root)
    return Vault(root, FIXTURE_EXCLUDES)


@pytest.fixture
def graph_for(vault):
    with ExitStack() as stack:
        saver = stack.enter_context(open_checkpointer(vault))

        def make(*drafts):
            model = FakeModel(investigate=[AIMessage(content="ready")] * 3, decide=list(drafts))
            return build_graph(model, vault, approval=True, checkpointer=saver)

        yield make


def events(log, kind=None):
    return [r for r in log.records(DECISIONS) if kind is None or r["event"] == kind]


def test_one_proposed_and_one_decided_record_per_note(vault, graph_for):
    log = ActivityLog.for_vault(vault, model="m1")
    graph = graph_for(GOOD)
    step = advance(graph, "b", NOTE, log=log)
    assert step.pending is not None
    advance(graph, "b", NOTE, log=log)  # reading back a paused note: not a new proposal
    (proposed,) = events(log, "proposed")
    assert proposed["folder"] == "Projects/alpha/Design" and proposed["confidence"] == 0.8
    assert proposed["model"] == "m1" and not proposed["needs_human"] and proposed["seconds"] >= 0
    assert events(log, "decided") == []

    advance(graph, "b", NOTE, {"action": "approve"}, log=log)
    advance(graph, "b", NOTE, log=log)  # reading back a finished note logs nothing
    (decided,) = events(log, "decided")
    assert decided["decision"] == "approve" and decided["outcome"] == "applied"
    assert decided["edited"] is False and decided["folder"] == "Projects/alpha/Design"
    assert len(events(log)) == 2


def test_an_edit_is_recorded_on_the_final_decision_only(vault, graph_for):
    log = ActivityLog.for_vault(vault)
    graph = graph_for(GOOD)
    advance(graph, "b", NOTE, log=log)
    edits = {"dest_folder": "Areas/Homelab", "type": "how-to", "project": None}
    step = advance(graph, "b", NOTE, {"action": "edit", "edits": edits}, log=log)
    assert step.pending is not None and events(log, "decided") == []  # re-shown, not decided
    advance(graph, "b", NOTE, {"action": "reject"}, log=log)
    (decided,) = events(log, "decided")
    assert decided["decision"] == "reject" and decided["edited"] is True
    assert decided["outcome"] == "rejected"


def test_a_rerun_is_a_new_proposal(vault, graph_for):
    log = ActivityLog.for_vault(vault)
    graph = graph_for(GOOD, GOOD)
    advance(graph, "b", NOTE, log=log)
    advance(graph, "b", NOTE, {"action": "skip"}, log=log)
    forget(graph, "b", NOTE)
    advance(graph, "b", NOTE, log=log)
    assert [r["event"] for r in events(log)] == ["proposed", "decided", "proposed"]


def test_inbox_arrivals_and_departures(vault):
    log = ActivityLog.for_vault(vault)
    log.track_inbox(vault, ["Inbox/a.md", NOTE])
    log.track_inbox(vault, ["Inbox/a.md", NOTE])  # nothing new
    log.track_inbox(vault, [NOTE])
    log.track_inbox(vault, [NOTE, "Inbox/a.md"])  # back again: a new arrival
    seen = [(r["event"], r["path"]) for r in log.records(INBOX)]
    assert seen == [
        ("arrived", "Inbox/a.md"),  # sorted
        ("arrived", NOTE),
        ("left", "Inbox/a.md"),
        ("arrived", "Inbox/a.md"),
    ]
    missing, real = log.records(INBOX)[:2]
    assert real["mtime"] is not None  # the file's own time, so a first run still has ages
    assert missing["mtime"] is None  # no such file in the fixture


def test_a_torn_last_line_is_skipped(vault):
    log = ActivityLog.for_vault(vault)
    log.track_inbox(vault, [NOTE])
    with (log.root / INBOX).open("a") as fh:
        fh.write('{"event": "arr')
    assert log.in_inbox() == {NOTE}


def test_triage_writes_both_logs(vault, monkeypatch, tmp_path):
    monkeypatch.setenv("LIBRARIAN_VAULT_ROOT", str(vault.root))
    monkeypatch.chdir(tmp_path)
    model = FakeModel(decide=[GOOD])
    monkeypatch.setattr(config, "make_model", lambda settings, provider=None: model)
    monkeypatch.setattr(config, "make_embedder", lambda settings: FakeEmbedder())
    r = CliRunner().invoke(app, ["triage", NOTE, "--batch", "t"], input="a\n")
    assert r.exit_code == 0, r.output
    log = ActivityLog.for_vault(vault)
    assert [e["event"] for e in events(log)] == ["proposed", "decided"]
    assert NOTE in {r["path"] for r in log.records(INBOX)}  # the whole Inbox was noted
    assert {e["model"] for e in events(log)} == {config.Settings().chat_model}
