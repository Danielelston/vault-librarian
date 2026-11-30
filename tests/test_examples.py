"""The example vault in `examples/` (read only) must stay a vault the librarian can use."""

from pathlib import Path

from vault_librarian.vault import Vault

EXAMPLES = Path(__file__).parent.parent / "examples"
EXCLUDES = (".obsidian", ".trash", "Attachments", ".librarian", "Private")


def test_example_vault_parses_and_has_its_rules():
    vault = Vault(EXAMPLES / "vault", EXCLUDES)
    notes = vault.list_notes(limit=1000)
    assert len(notes) >= 50
    assert not [n.path for n in notes if n.parse_error]
    assert not any(n.path.startswith("Private/") for n in notes)  # the private folder stays out
    assert "NOT FOUND" not in vault.conventions()  # both convention docs are there
    assert len(vault.inbox()) >= 5


def test_every_arrival_is_a_plain_unfiled_note():
    arrivals = sorted((EXAMPLES / "arrivals").glob("*.md"))
    assert len(arrivals) >= 15
    for path in arrivals:
        text = path.read_text(encoding="utf-8")
        assert text.startswith(f"# {path.stem}\n"), path.name  # no frontmatter: it is new
