import pytest
from typer.testing import CliRunner

from vault_librarian.cli import app
from vault_librarian.config import DEFAULT_EXCLUDES, Settings, make_model


def test_default_excludes_name_nothing_personal(monkeypatch):
    monkeypatch.delenv("LIBRARIAN_PRIVATE_FOLDERS")
    assert Settings().excludes == DEFAULT_EXCLUDES
    assert Settings().vault_root is None  # no guessed vault path


def test_private_folders_from_env_are_always_excluded(monkeypatch):
    monkeypatch.setenv("LIBRARIAN_PRIVATE_FOLDERS", "Work, Family")
    monkeypatch.setenv("LIBRARIAN_EXCLUDES", ".obsidian")
    s = Settings()
    assert s.private_folders == ("Work", "Family")
    assert set(DEFAULT_EXCLUDES) | {"Work", "Family"} <= set(s.excludes)


def test_model_and_ollama_url_from_env(monkeypatch):
    monkeypatch.setenv("LIBRARIAN_OLLAMA_MODEL", "qwen3:14b")
    monkeypatch.setenv("LIBRARIAN_OLLAMA_URL", "http://gpu-box:11434")
    s = Settings()
    m = make_model(s)
    assert s.chat_model == "qwen3:14b" and m.model == "qwen3:14b"
    assert m.base_url == "http://gpu-box:11434"


def test_settings_read_the_user_config_file(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("LIBRARIAN_VAULT_ROOT=/notes\nLIBRARIAN_PRIVATE_FOLDERS=Shared\n")
    monkeypatch.delenv("LIBRARIAN_PRIVATE_FOLDERS")
    monkeypatch.setitem(Settings.model_config, "env_file", (env,))
    s = Settings()
    assert str(s.vault_root) == "/notes" and "Shared" in s.excludes


def test_commands_need_a_vault():
    result = CliRunner().invoke(app, ["list-inbox"])
    assert result.exit_code == 1 and "LIBRARIAN_VAULT_ROOT" in result.output


def test_unknown_provider_rejected():
    with pytest.raises(ValueError):
        make_model(Settings(), provider="nope")


def test_cli_version():
    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == "0.1.0"


def test_ollama_output_is_capped_and_requests_time_out():
    # A looping model once generated 43k tokens for one note and hung an eval.
    m = make_model(Settings())
    assert m.num_predict == Settings().ollama_num_predict == 2048
    assert m.client_kwargs["timeout"] == Settings().ollama_timeout_s
