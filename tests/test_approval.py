"""The approval graph, on a temporary copy of the fixture vault (never the real one).

No write happens without an explicit approval; reject, skip and quit leave the vault byte-identical.
"""

import shutil
from contextlib import ExitStack
from pathlib import Path

import pytest

from fakes import FIXTURE_EXCLUDES, FakeModel
from test_writer import snapshot
from vault_librarian.graph import build_graph
from vault_librarian.schemas import ProposalDraft
from vault_librarian.triage import advance, open_checkpointer, status
from vault_librarian.vault import Vault
from vault_librarian.writer import UndoLog, split_header

FIXTURE = Path(__file__).parent / "fixtures" / "vault"
NOTE = "Inbox/already tagged.md"
GOOD = ProposalDraft(
    dest_folder="Projects/alpha/Design",
    type="design",
    project="alpha",
    status="draft",
    tags=["idea"],
    rationale="Reads like an alpha feature spec.",
    confidence=0.8,
)


@pytest.fixture
def vault(tmp_path):
    root = tmp_path / "vault"
    shutil.copytree(FIXTURE, root)
    return Vault(root, FIXTURE_EXCLUDES)


_open = ExitStack()


@pytest.fixture(autouse=True)
def _close_checkpointers():
    yield
    _open.close()


def graph_for(vault, model):
    saver = _open.enter_context(open_checkpointer(vault))
    return build_graph(model, vault, approval=True, checkpointer=saver)


def test_propose_and_eval_graphs_have_no_write_path(vault):
    nodes = build_graph(FakeModel(decide=[GOOD]), vault).get_graph().nodes
    assert "apply" not in nodes and "approve" not in nodes


def test_pauses_for_approval_before_any_write(vault):
    before = snapshot(vault)
    step = advance(graph_for(vault, FakeModel(decide=[GOOD])), "b", NOTE)
    assert step.pending["changes"] == {"type": "design", "tags": ["idea"]}
    assert step.pending["draft"]["dest_folder"] == "Projects/alpha/Design"
    assert snapshot(vault) == before


@pytest.mark.parametrize("action", ["reject", "skip"])
def test_reject_and_skip_leave_the_vault_byte_identical(vault, action):
    before = snapshot(vault)
    g = graph_for(vault, FakeModel(decide=[GOOD]))
    advance(g, "b", NOTE)
    step = advance(g, "b", NOTE, {"action": action})
    assert step.pending is None and step.values["decision"] == action
    assert snapshot(vault) == before and UndoLog.for_vault(vault).records() == []
    assert status(g, "b", NOTE) == "done"


def test_approve_applies_and_logs(vault):
    original = (vault.root / NOTE).read_text()
    g = graph_for(vault, FakeModel(decide=[GOOD]))
    advance(g, "b", NOTE)
    step = advance(g, "b", NOTE, {"action": "approve"})
    assert step.pending is None and step.values["applied"]["batch"] == "b"
    moved = (vault.root / "Projects/alpha/Design/already tagged.md").read_text()
    assert split_header(moved)[1] == split_header(original)[1]  # body byte-identical
    assert "type: design" in moved and "tags: [idea]" in moved
    assert not (vault.root / NOTE).exists()


def test_quit_then_resume_in_a_new_process_needs_no_model_call(vault):
    before = snapshot(vault)
    advance(graph_for(vault, FakeModel(decide=[GOOD])), "b", NOTE)  # then the user quits
    assert snapshot(vault) == before

    fresh_model = FakeModel(decide=[])  # would raise if the model were asked again
    g = graph_for(vault, fresh_model)  # new graph, new SQLite connection: like a new session
    assert status(g, "b", NOTE) == "paused"
    step = advance(g, "b", NOTE)
    assert step.pending["draft"]["dest_folder"] == "Projects/alpha/Design"
    assert fresh_model.decider.calls == 0 and fresh_model.investigator.calls == 0
    advance(g, "b", NOTE, {"action": "approve"})
    assert (vault.root / "Projects/alpha/Design/already tagged.md").exists()


def test_edit_is_revalidated_and_shown_again_before_applying(vault):
    g = graph_for(vault, FakeModel(decide=[GOOD]))
    advance(g, "b", NOTE)
    edit = {"action": "edit", "edits": {"dest_folder": "Areas/Homelab", "type": "how-to"}}
    step = advance(g, "b", NOTE, edit)
    assert step.pending is not None and step.pending["errors"] == []  # asks again
    assert step.pending["changes"]["area"] == "homelab"
    assert step.pending["changes"]["project"] is None  # stale owner removed
    assert step.pending["draft"]["rationale"] == "edited by hand"
    assert not list((vault.root / "Areas/Homelab").glob("already tagged.md"))
    advance(g, "b", NOTE, {"action": "approve"})
    assert (vault.root / "Areas/Homelab/already tagged.md").exists()


def test_edit_can_clear_a_project_outside_projects(vault):
    """Moving a project note out of Projects/ keeps its project unless the human clears it."""
    g = graph_for(vault, FakeModel(decide=[GOOD]))
    advance(g, "b", NOTE)
    keep = {"action": "edit", "edits": {"dest_folder": "Resources/Vault", "type": "note"}}
    assert "project" not in advance(g, "b", NOTE, keep).pending["changes"]  # alpha stays
    clear = {"action": "edit", "edits": {**keep["edits"], "project": None}}
    step = advance(g, "b", NOTE, clear)
    assert step.pending["errors"] == [] and step.pending["changes"]["project"] is None
    advance(g, "b", NOTE, {"action": "approve"})
    text = (vault.root / "Resources/Vault/already tagged.md").read_text()
    assert "project:" not in text and "type: note" in text and "Body text." in text


def test_invalid_edit_goes_back_to_the_human_and_cannot_be_approved(vault):
    before = snapshot(vault)
    model = FakeModel(decide=[GOOD])
    g = graph_for(vault, model)
    advance(g, "b", NOTE)
    step = advance(g, "b", NOTE, {"action": "edit", "edits": {"dest_folder": "Private"}})
    assert any("excluded" in e for e in step.pending["errors"])
    assert model.decider.calls == 1  # the model was not asked to fix a human's edit
    step = advance(g, "b", NOTE, {"action": "approve"})  # approving an invalid proposal...
    assert step.pending is not None  # ...just asks again
    assert snapshot(vault) == before


def test_an_earlier_blocked_approve_does_not_carry_over_to_an_edit(vault):
    before = snapshot(vault)
    g = graph_for(vault, FakeModel(decide=[GOOD]))
    advance(g, "b", NOTE)
    advance(g, "b", NOTE, {"action": "edit", "edits": {"dest_folder": "Private"}})
    advance(g, "b", NOTE, {"action": "approve"})  # blocked: proposal invalid
    step = advance(g, "b", NOTE, {"action": "edit", "edits": {"dest_folder": "Resources/Vault"}})
    assert step.pending is not None  # shown again; not applied on the stale "approve"
    assert snapshot(vault) == before


def test_incomplete_edit_without_a_draft_is_reported(vault):
    bad = GOOD.model_copy(update={"type": "banana"})
    g = graph_for(vault, FakeModel(decide=[bad, bad]))  # model gives up: needs human
    step = advance(g, "b", NOTE)
    assert step.pending["errors"]
    step = advance(g, "b", NOTE, {"action": "edit", "edits": {"tags": ["x"]}})
    assert step.pending is not None


def test_note_changed_while_waiting_is_not_written(vault):
    g = graph_for(vault, FakeModel(decide=[GOOD]))
    advance(g, "b", NOTE)
    (vault.root / NOTE).write_text((vault.root / NOTE).read_text() + "typed meanwhile\n")
    before = snapshot(vault)
    step = advance(g, "b", NOTE, {"action": "approve"})
    assert "changed since" in step.values["apply_error"]
    assert snapshot(vault) == before


# ---- new folders (D23): the model may suggest one, the human decides --------------------------


def test_a_structure_breaking_new_folder_is_sent_back_once_then_offered(vault):
    new = GOOD.model_copy(update={"dest_folder": "Projects/alpha/Follow-ups"})
    model = FakeModel(decide=[new, new])
    step = advance(graph_for(vault, model), "b", NOTE)
    assert model.decider.calls == 2  # told once that the folder breaks the structure
    assert step.pending["errors"] == []
    assert step.pending["draft"]["dest_folder"].endswith("Follow-ups")
    assert step.pending["new_folders"] == ["Projects/alpha/Follow-ups"]
    assert any("no other project" in w for w in step.pending["folder_warnings"])
    assert not step.values.get("needs_human")  # a suggestion, not a failure


def test_a_new_folder_that_fits_the_structure_is_offered_at_once(vault):
    before = snapshot(vault)
    ops = GOOD.model_copy(update={"dest_folder": "Projects/alpha/Ops"})  # other projects have Ops/
    model = FakeModel(decide=[ops])
    g = graph_for(vault, model)
    step = advance(g, "b", NOTE)
    assert model.decider.calls == 1 and step.pending["new_folders"] == ["Projects/alpha/Ops"]
    assert step.pending["folder_warnings"] == []
    step = advance(g, "b", NOTE, {"action": "approve"})
    assert (vault.root / "Projects/alpha/Ops/already tagged.md").exists()
    from vault_librarian.writer import undo

    undo(vault, batch="b")
    assert snapshot(vault) == before  # the created folder is gone again


def test_model_failure_is_not_reported_as_a_skip(vault):
    from vault_librarian.triage import forget, outcome

    g = graph_for(vault, FakeModel(investigate=[RuntimeError("offline")]))
    with pytest.raises(RuntimeError, match="offline"):
        advance(g, "retry", NOTE)
    assert status(g, "retry", NOTE) == "failed"
    assert outcome(advance(g, "retry", NOTE).values)[0] == "failed"
    forget(g, "retry", NOTE)
    assert advance(graph_for(vault, FakeModel(decide=[GOOD])), "retry", NOTE).pending


def test_old_checkpoint_and_undo_log_from_release_81d7d4c(vault):
    import gzip

    from vault_librarian.triage import CHECKPOINTS, compact
    from vault_librarian.writer import undo

    legacy = FIXTURE.parent / "legacy"
    before = snapshot(vault)
    db = vault.state_file(CHECKPOINTS)
    db.parent.mkdir(exist_ok=True)
    db.write_bytes(gzip.decompress((legacy / "paused.sqlite.gz").read_bytes()))
    assert compact(vault, 1, apply=True) == 0
    graph = graph_for(vault, FakeModel())
    pending = advance(graph, "resume", NOTE).pending
    assert pending and pending["draft"]["type"] == "design"
    advance(graph, "resume", NOTE, {"action": "reject"})
    (vault.root / NOTE).unlink()
    shutil.copyfile(legacy / "filed.md", vault.root / "Projects/alpha/Design/already tagged.md")
    shutil.copyfile(legacy / "undo.jsonl", UndoLog.for_vault(vault).path)
    assert undo(vault, last=1)[0][1] is None
    assert snapshot(vault) == before


def test_compact_keeps_final_state_pending_threads_and_undo(vault):
    from vault_librarian.triage import compact
    from vault_librarian.writer import undo

    before = snapshot(vault)
    g = graph_for(vault, FakeModel(decide=[GOOD]))
    advance(g, "waiting", NOTE)
    g = graph_for(vault, FakeModel(decide=[GOOD]))
    advance(g, "done", NOTE)
    advance(g, "done", NOTE, {"action": "approve"})
    assert compact(vault, 1) == 0
    from vault_librarian.triage import VaultSaver

    assert isinstance(g.checkpointer, VaultSaver)
    db = g.checkpointer.conn
    with db:
        db.execute("UPDATE completed_threads SET finished=0")
    assert compact(vault, 1) == 1
    assert compact(vault, 1, apply=True) == 1
    assert compact(vault, 1) == 0
    assert advance(g, "done", NOTE).values["applied"]["src"] == NOTE
    assert status(g, "waiting", NOTE) == "paused"
    assert undo(vault, last=1)[0][1] is None
    assert snapshot(vault) == before


def test_new_exclusions_hide_saved_proposals_and_parked_notes(vault, monkeypatch):
    from datetime import datetime

    from vault_librarian import intake, stats
    from vault_librarian.activity import DECISIONS, ActivityLog
    from vault_librarian.vault import VaultPathError

    log = ActivityLog.for_vault(vault)
    advance(graph_for(vault, FakeModel(decide=[GOOD])), "privacy", NOTE, log=log)
    intake.park(vault, NOTE, datetime.now())
    hidden = Vault(vault.root, (*FIXTURE_EXCLUDES, "Inbox"))
    monkeypatch.setattr(intake, "body_sha", lambda p: pytest.fail("read excluded note"))
    assert intake.parked(hidden, datetime.now()) == {}
    assert stats.paused_batches(hidden) == []
    assert ActivityLog.for_vault(hidden).records(DECISIONS) == []
    with pytest.raises(VaultPathError):
        advance(graph_for(hidden, FakeModel()), "privacy", NOTE)


def test_newly_private_destination_blocks_resume_and_approval(vault):
    advance(graph_for(vault, FakeModel(decide=[GOOD])), "privacy", NOTE)
    hidden = Vault(vault.root, (*FIXTURE_EXCLUDES, "Projects/alpha"))
    graph = graph_for(hidden, FakeModel())
    assert status(graph, "privacy", NOTE) == "failed"
    step = advance(graph, "privacy", NOTE, {"action": "approve"})
    assert step.pending is None and "Privacy" in step.values["interruption"]
    assert UndoLog.for_vault(vault).records() == []
