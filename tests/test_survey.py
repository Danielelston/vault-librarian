from datetime import date
from pathlib import Path

from typer.testing import CliRunner

from fakes import FIXTURE_EXCLUDES
from vault_librarian.cli import app
from vault_librarian.schemas import _backticked
from vault_librarian.survey import survey
from vault_librarian.vault import Vault

FIXTURE = Path(__file__).parent / "fixtures" / "vault"


def test_survey_drafts_conventions_the_librarian_can_read():
    vault = Vault(FIXTURE, FIXTURE_EXCLUDES)
    text = survey(vault, today=date(2026, 11, 28))
    assert "from" in text and "2026-11-28" in text
    assert "- `Projects/`" in text and "  - `alpha/`" in text
    assert "Private" not in text and "Business" not in text  # excluded folders stay unseen
    # The type and status rows parse back with the same reader the agent uses.
    assert {"reference", "design"} <= _backticked(text, "| `type`", "In use:")
    assert _backticked(text, "| `status`", "prefer")


def test_survey_notes_a_vault_without_inbox_or_para(tmp_path):
    (tmp_path / "Journal").mkdir()
    (tmp_path / "Journal" / "day.md").write_text("---\ntype: Daily Log\ntags: [life]\n---\nhi\n")
    text = survey(Vault(tmp_path, FIXTURE_EXCLUDES))
    assert "not a PARA vault" in text
    assert "no `Inbox/` folder" in text
    assert "`Daily Log`" in text  # unreadable type value flagged for renaming
    assert "`life`" in text


def test_cli_survey(monkeypatch):
    monkeypatch.setenv("LIBRARIAN_VAULT_ROOT", str(FIXTURE))
    result = CliRunner().invoke(app, ["survey"])
    assert result.exit_code == 0 and result.stdout.startswith("---\ntype: reference")
