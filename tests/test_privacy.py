"""Privacy gate and ChatGPT provider wiring. Offline: no login, no network (conftest)."""

import shutil
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from typer.testing import CliRunner

import vault_librarian.config as config
from fakes import FakeEmbedder, FakeModel
from test_approval import GOOD
from vault_librarian.cli import app
from vault_librarian.config import DEFAULT_EXCLUDES, Settings
from vault_librarian.doctor import chatgpt_checks
from vault_librarian.graph import build_graph, run_note
from vault_librarian.privacy import SendRefused, gate
from vault_librarian.vault import Vault

FIXTURE = Path(__file__).parent / "fixtures" / "vault"
NOTE = "Inbox/already tagged.md"
runner = CliRunner()


def cloud(**kw) -> Settings:
    return Settings(vault_root=FIXTURE, provider="chatgpt", **kw)


def run_gate(s, targets, *, yes=False, answer=True, tmp_path):
    shown: list[str] = []
    asked: list[str] = []

    def confirm(q):
        asked.append(q)
        return answer

    log = gate(
        s,
        Vault(FIXTURE, s.excludes),
        targets,
        neighbours=True,
        yes=yes,
        echo=shown.append,
        confirm=confirm,
        log_dir=tmp_path,
    )
    return log, "\n".join(shown), asked


def test_cloud_provider_restores_default_excludes():
    """A narrowed exclude list is honoured locally, never with a cloud model."""
    assert set(DEFAULT_EXCLUDES) <= set(cloud(excludes=(".obsidian",)).excludes)
    local = Settings(vault_root=FIXTURE, excludes=(".obsidian",))
    assert local.excludes == (".obsidian", "Private")  # private folders stay excluded everywhere


def test_local_run_passes_straight_through(tmp_path):
    s = Settings(vault_root=FIXTURE)
    log, shown, asked = run_gate(s, ["Private/Business Plan.md"], tmp_path=tmp_path)
    assert log is None and shown == "" and asked == []


def test_cloud_refuses_excluded_and_escaping_targets(tmp_path):
    with pytest.raises(SendRefused) as exc:
        run_gate(cloud(), [NOTE, "Private/Business Plan.md", "../outside.md"], tmp_path=tmp_path)
    assert "Private/Business Plan.md" in str(exc.value) and "../outside.md" in str(exc.value)
    assert NOTE not in str(exc.value)
    assert not list(tmp_path.iterdir())  # refused before anything is logged


def test_cloud_lists_targets_and_asks(tmp_path):
    log, shown, asked = run_gate(cloud(), [NOTE], tmp_path=tmp_path)
    assert NOTE in shown and "Vault conventions.md" in shown and "Private" in shown
    assert "read other non-excluded" in shown
    assert asked and log is not None and NOTE in log.path.read_text()


def test_cloud_declined_sends_nothing(tmp_path):
    with pytest.raises(SendRefused):
        run_gate(cloud(), [NOTE], answer=False, tmp_path=tmp_path)
    assert not list(tmp_path.iterdir())


def test_yes_skips_the_question_but_still_shows_the_list(tmp_path):
    log, shown, asked = run_gate(cloud(), [NOTE], yes=True, tmp_path=tmp_path)
    assert asked == [] and NOTE in shown and "--yes" in log.path.read_text()


def test_tool_reads_are_logged(tmp_path):
    s = cloud()
    log, _, _ = run_gate(s, [NOTE], yes=True, tmp_path=tmp_path)
    read = AIMessage(
        content="",
        tool_calls=[
            {"name": "read_note", "args": {"path": "Projects/alpha/Alpha — Index.md"}, "id": "r1"},
            {"name": "read_note", "args": {"path": "Private/Business Plan.md"}, "id": "r2"},
        ],
    )
    m = FakeModel(investigate=[read, AIMessage(content="done")], decide=[GOOD])
    vault = Vault(FIXTURE, s.excludes)
    run_note(build_graph(m, vault, on_read=log.read), NOTE)
    text = log.path.read_text()
    assert "tool read_note: Projects/alpha/Alpha — Index.md" in text
    assert "tool read_note: Private" not in text  # refused by the vault, so never sent


def test_doctor_chatgpt_checks(tmp_path):
    token = tmp_path / "auth.json"
    missing = {c.name: c for c in chatgpt_checks(cloud(), version="", store=token)}
    assert not missing["chatgpt backend"].ok and not missing["chatgpt login"].ok
    token.write_text("{}")
    ok = {c.name: c for c in chatgpt_checks(cloud(), version="1.8.5", store=token)}
    assert ok["chatgpt backend"].ok and ok["chatgpt login"].ok and ok["cloud excludes"].ok


@pytest.fixture
def copied(tmp_path, monkeypatch):
    root = tmp_path / "vault"
    shutil.copytree(FIXTURE, root)
    monkeypatch.setenv("LIBRARIAN_VAULT_ROOT", str(root))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "make_model", lambda s, provider=None: FakeModel(decide=[GOOD]))
    monkeypatch.setattr(config, "make_embedder", lambda s: FakeEmbedder())
    return tmp_path


def test_cli_propose_cloud_declined_never_builds_the_model(copied, monkeypatch):
    built = []
    monkeypatch.setattr(config, "make_model", lambda s, provider=None: built.append(s))
    r = runner.invoke(app, ["propose", NOTE, "--provider", "chatgpt"], input="n\n")
    assert r.exit_code == 1 and NOTE in r.output and "declined" in r.output
    assert built == []


def test_cli_propose_cloud_with_yes_writes_a_send_log(copied):
    r = runner.invoke(app, ["propose", NOTE, "--provider", "chatgpt", "--yes"])
    assert r.exit_code == 0, r.output
    logs = list((copied / ".librarian" / "sent").iterdir())
    assert len(logs) == 1 and NOTE in logs[0].read_text()


def test_cli_eval_cloud_refuses_v2(copied):
    r = runner.invoke(app, ["eval", "--provider", "chatgpt", "--arch", "v2", "--yes"])
    assert r.exit_code != 0 and "v1 only" in r.output
