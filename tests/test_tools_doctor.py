import json
from pathlib import Path

import httpx
from typer.testing import CliRunner

from fakes import FIXTURE_EXCLUDES
from vault_librarian.cli import app
from vault_librarian.config import Settings
from vault_librarian.doctor import all_required_ok, run_checks
from vault_librarian.hardware import Gpu
from vault_librarian.tools import MAX_NOTE_CHARS, make_tools
from vault_librarian.vault import Vault

FIXTURE = Path(__file__).parent / "fixtures" / "vault"


def tools():
    return {t.name: t for t in make_tools(Vault(FIXTURE, FIXTURE_EXCLUDES))}


def test_list_notes_tool_returns_summaries():
    out = json.loads(tools()["list_notes"].invoke({"folder": "Inbox"}))
    assert {n["path"] for n in out} >= {"Inbox/loose idea.md"}
    assert all("body" not in n for n in out)


def test_list_notes_tool_refuses_excluded_folder():
    assert tools()["list_notes"].invoke({"folder": "Private"}).startswith("error:")


def test_read_note_tool_guards_paths():
    t = tools()["read_note"]
    assert t.invoke({"path": "../x.md"}).startswith("error:")
    assert t.invoke({"path": "Private/Business Plan.md"}).startswith("error:")
    assert "A quick thought" in t.invoke({"path": "Inbox/loose idea.md"})


def test_read_note_tool_truncates(tmp_path):
    (tmp_path / "Inbox").mkdir()
    (tmp_path / "Inbox" / "big.md").write_text("x" * (MAX_NOTE_CHARS + 500))
    t = {t.name: t for t in make_tools(Vault(tmp_path, ()))}["read_note"]
    assert "[...truncated]" in t.invoke({"path": "Inbox/big.md"})


def test_read_conventions_tool():
    assert "Fixture copy" in tools()["read_conventions"].invoke({})


def settings(**kw) -> Settings:
    return Settings(vault_root=FIXTURE, excludes=FIXTURE_EXCLUDES, **kw)


def test_doctor_ok_when_models_present():
    fake = lambda url: ["qwen3:8b", "nomic-embed-text:latest"]  # noqa: E731
    checks = run_checks(settings(), list_models=fake, env={}, gpus=list)
    assert all_required_ok(checks)
    assert not any(c.name == "anthropic key" for c in checks)  # set aside: pay-per-token


def test_doctor_fails_when_chat_model_missing():
    fake = lambda url: ["nomic-embed-text:latest"]  # noqa: E731
    checks = run_checks(settings(), list_models=fake, env={}, gpus=list)
    assert not all_required_ok(checks)
    assert "ollama pull qwen3:8b" in next(c for c in checks if c.name == "ollama chat model").detail


def test_doctor_fails_when_ollama_down():
    def boom(url):
        raise httpx.ConnectError("down")

    assert not all_required_ok(run_checks(settings(), list_models=boom, env={}))


def test_doctor_requires_key_for_anthropic():
    fake = lambda url: []  # noqa: E731
    s = settings(provider="anthropic")
    assert not all_required_ok(run_checks(s, list_models=fake, env={}))
    assert all_required_ok(run_checks(s, list_models=fake, env={"ANTHROPIC_API_KEY": "x"}))


def test_doctor_reports_private_folders():
    checks = run_checks(settings(), list_models=lambda u: ["qwen3:8b"], env={}, gpus=list)
    private = next(c for c in checks if c.name == "private folders")
    assert private.ok and private.detail == "Private"


def test_doctor_without_vault_fails_and_says_how(monkeypatch):
    checks = run_checks(Settings(), list_models=lambda u: ["qwen3:8b"], env={}, gpus=list)
    root = next(c for c in checks if c.name == "vault root")
    assert not root.ok and "LIBRARIAN_VAULT_ROOT" in root.detail


def test_doctor_suggests_a_model_for_the_gpu():
    small = lambda: [Gpu("Small GPU", 6.0, 5.0)]  # noqa: E731
    checks = run_checks(settings(), list_models=lambda u: ["qwen3:8b"], env={}, gpus=small)
    tip = next(c for c in checks if c.name == "suggested model")
    assert not tip.ok and not tip.required
    assert "ollama pull qwen3:4b" in tip.detail and "LIBRARIAN_OLLAMA_MODEL=qwen3:4b" in tip.detail
    assert all_required_ok(checks)  # advice never fails doctor


def test_cli_list_inbox_on_fixture(monkeypatch):
    monkeypatch.setenv("LIBRARIAN_VAULT_ROOT", str(FIXTURE))
    result = CliRunner().invoke(app, ["list-inbox"])
    assert result.exit_code == 0
    assert "loose idea.md" in result.stdout and "3 note(s)" in result.stdout
    assert "Private" not in result.stdout
