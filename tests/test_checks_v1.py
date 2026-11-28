"""The v1 fact check. One reconsider with the facts, then needs-human; edits skip it."""

import shutil
from contextlib import ExitStack
from pathlib import Path

import pytest

from fakes import FIXTURE_EXCLUDES, FakeModel
from test_approval import GOOD
from vault_librarian.graph import build_graph, run_note
from vault_librarian.triage import advance, open_checkpointer
from vault_librarian.vault import Vault

FIXTURE = Path(__file__).parent / "fixtures" / "vault"
NOTE = "Inbox/already tagged.md"
BAD_TYPE = GOOD.model_copy(update={"type": "how-to"})  # never used in GOOD's folder


@pytest.fixture
def vault(tmp_path, monkeypatch):
    monkeypatch.setattr("vault_librarian.checks.MIN_PROFILE", 1)  # fixture folders are small
    monkeypatch.setattr("vault_librarian.checks.SINGLETON_TYPE", 0)
    root = tmp_path / "vault"
    shutil.copytree(FIXTURE, root)
    return Vault(root, FIXTURE_EXCLUDES)


def ask_of(model, call):
    return model.decider.seen[call][-1].content


def test_flag_asks_the_model_to_reconsider_once_with_the_facts(vault):
    m = FakeModel(decide=[BAD_TYPE, GOOD])
    r = run_note(build_graph(m, vault), NOTE)
    assert r["draft"].type == GOOD.type and not r["needs_human"]
    ask = ask_of(m, 1)
    assert "previous proposal was folder" in ask and "`how-to`" in ask and "Keep your answer" in ask
    assert r["first_draft"].type == "how-to" and r["checked"] == 1


def test_still_flagged_after_reconsider_goes_to_the_human(vault):
    m = FakeModel(decide=[BAD_TYPE, BAD_TYPE])
    r = run_note(build_graph(m, vault), NOTE)
    assert r["needs_human"] and any(x.startswith("check: ") for x in r["reasons"])
    assert m.decider.calls == 2  # exactly one reconsider


def test_reconsider_does_not_use_up_the_retry_for_invalid_output(vault):
    invalid = GOOD.model_copy(update={"dest_folder": "Nowhere/at/all"})
    m = FakeModel(decide=[BAD_TYPE, invalid, GOOD])
    r = run_note(build_graph(m, vault), NOTE)
    assert r["draft"].type == GOOD.type and not r["errors"]


def test_checks_can_be_switched_off(vault):
    m = FakeModel(decide=[BAD_TYPE])
    r = run_note(build_graph(m, vault, checks=False), NOTE)
    assert r["draft"].type == "how-to" and m.decider.calls == 1 and not r["needs_human"]


def test_a_human_edit_is_not_checked(vault):
    with ExitStack() as s:
        saver = s.enter_context(open_checkpointer(vault))
        g = build_graph(FakeModel(decide=[GOOD]), vault, approval=True, checkpointer=saver)
        advance(g, "b", NOTE)
        edits = {"dest_folder": GOOD.dest_folder, "type": "how-to"}
        step = advance(g, "b", NOTE, {"action": "edit", "edits": edits})
        assert step.pending["draft"]["type"] == "how-to"
        assert not any(x.startswith("check: ") for x in step.pending["reasons"])
