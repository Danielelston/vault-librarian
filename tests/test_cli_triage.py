"""`librarian triage`, `undo` and `history` end to end on a copied vault, scripted model."""

import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

import vault_librarian.config as config
from fakes import FIXTURE_EXCLUDES, FakeEmbedder, FakeModel
from test_approval import GOOD
from test_writer import snapshot
from vault_librarian.cli import app
from vault_librarian.vault import Vault

FIXTURE = Path(__file__).parent / "fixtures" / "vault"
NOTE = "Inbox/already tagged.md"
runner = CliRunner()


@pytest.fixture
def vault(tmp_path, monkeypatch):
    root = tmp_path / "vault"
    shutil.copytree(FIXTURE, root)
    monkeypatch.setenv("LIBRARIAN_VAULT_ROOT", str(root))
    monkeypatch.chdir(tmp_path)  # no stray .env from the repo
    return Vault(root, FIXTURE_EXCLUDES)


def use_model(monkeypatch, *drafts):
    model = FakeModel(decide=list(drafts))
    monkeypatch.setattr(config, "make_model", lambda settings, provider=None: model)
    monkeypatch.setattr(config, "make_embedder", lambda settings: FakeEmbedder())  # no Ollama
    return model


def triage(*args, input=""):
    return runner.invoke(app, ["triage", *args], input=input)


def test_approve_then_undo_restores_the_vault(vault, monkeypatch):
    before = snapshot(vault)
    use_model(monkeypatch, GOOD)
    r = triage(NOTE, "--batch", "t1", input="a\n")
    assert r.exit_code == 0, r.output
    assert "type: note -> design" in r.output and "applied -> Projects/alpha/Design" in r.output
    assert "applied 1" in r.output
    assert "applied" in runner.invoke(app, ["history"]).output
    r = runner.invoke(app, ["undo", "--batch", "t1", "--yes"])
    assert r.exit_code == 0 and "restored Inbox/already tagged.md" in r.output
    assert snapshot(vault) == before
    assert "undone" in runner.invoke(app, ["history"]).output


def test_quit_pauses_and_the_batch_resumes_without_the_model(vault, monkeypatch):
    before = snapshot(vault)
    use_model(monkeypatch, GOOD)
    r = triage(NOTE, "--batch", "t2", input="q\n")
    assert "Paused. Resume with: librarian triage --batch t2" in r.output
    assert snapshot(vault) == before
    model = use_model(monkeypatch)  # no scripted answers left: would fail if called
    r = triage(NOTE, "--batch", "t2", input="r\n")
    assert r.exit_code == 0 and "rejected 1" in r.output and model.decider.calls == 0
    assert snapshot(vault) == before
    r = triage(NOTE, "--batch", "t2")
    assert "already handled in this batch" in r.output


def test_edit_from_the_prompt(vault, monkeypatch):
    use_model(monkeypatch, GOOD)
    r = triage(NOTE, "--batch", "t3", input="e\nAreas/Homelab | how-to | homelab\na\n")
    assert r.exit_code == 0, r.output
    assert "area: (none) -> homelab" in r.output and "project: alpha -> (removed)" in r.output
    assert (vault.root / "Areas/Homelab/already tagged.md").exists()


def test_edit_typed_with_commas_is_caught_at_the_prompt(vault, monkeypatch):
    # The first live session's typo: all three answers on one line, comma-separated.
    use_model(monkeypatch, GOOD)
    typo = "Resources/Vault, todo, vault,todo"
    r = triage(NOTE, "--batch", "t5", input=f"e\n{typo}\nResources/Vault | todo | vault\na\n")
    assert r.exit_code == 0, r.output
    assert "contains a comma" in r.output
    assert (vault.root / "Resources/Vault/already tagged.md").exists()


def test_edit_shows_the_proposal_as_the_default(vault, monkeypatch):
    use_model(monkeypatch, GOOD)
    r = triage(NOTE, "--batch", "t6", input="e\n\nq\n")  # Enter accepts the default line
    assert "[Projects/alpha/Design | design | idea | 1,2,3,4 | alpha]" in r.output


def test_undo_asks_first_and_does_nothing_if_declined(vault, monkeypatch):
    use_model(monkeypatch, GOOD)
    triage(NOTE, "--batch", "t4", input="a\n")
    after_apply = snapshot(vault)
    r = runner.invoke(app, ["undo"], input="n\n")
    assert snapshot(vault) == after_apply and "restored" not in r.output


def test_undo_with_nothing_logged(vault):
    assert "Nothing to undo." in runner.invoke(app, ["undo", "--yes"]).output


def test_triage_leaves_parked_notes_out(vault, monkeypatch):
    from datetime import datetime

    from vault_librarian import intake

    intake.park(vault, NOTE, datetime.now())
    use_model(monkeypatch, GOOD)
    r = triage("--batch", "tp", input="q\n")
    assert r.exit_code == 0, r.output
    assert NOTE not in r.output and "(2 note(s))" in r.output  # 3 in the Inbox, 1 parked


def test_retry_an_interrupted_thread(vault, monkeypatch):
    model = use_model(monkeypatch, GOOD)
    model.investigator.items = [RuntimeError("offline")]
    assert triage(NOTE, "--batch", "retry").exit_code != 0
    use_model(monkeypatch, GOOD)
    result = triage(NOTE, "--batch", "retry")
    assert "failed 1" in result.output and "--retry" in result.output
    result = triage(NOTE, "--batch", "retry", "--retry", input="r\n")
    assert "rejected 1" in result.output
