from pathlib import Path

import pytest

from fakes import FIXTURE_EXCLUDES
from vault_librarian.vault import Vault, VaultPathError

FIXTURE = Path(__file__).parent / "fixtures" / "vault"


@pytest.fixture
def vault() -> Vault:
    return Vault(FIXTURE, FIXTURE_EXCLUDES)


def test_inbox_lists_only_inbox_notes(vault):
    paths = [n.path for n in vault.inbox()]
    assert paths == ["Inbox/already tagged.md", "Inbox/broken yaml.md", "Inbox/loose idea.md"]


def test_excluded_folders_never_listed(vault):
    everything = [vault.rel(p) for p in vault.iter_notes()]
    assert not any(p.startswith(("Private", ".obsidian", "Attachments")) for p in everything)
    assert "Projects/alpha/Alpha — Index.md" in everything


@pytest.mark.parametrize(
    "bad", ["Private/Business Plan.md", ".obsidian/internal.md", "Attachments"]
)
def test_excluded_paths_rejected(vault, bad):
    with pytest.raises(VaultPathError):
        vault.resolve(bad)


@pytest.mark.parametrize("bad", ["../outside.md", "Inbox/../../outside.md", "/etc/passwd"])
def test_path_traversal_rejected(vault, bad):
    with pytest.raises(VaultPathError):
        vault.resolve(bad)


def test_symlink_escape_rejected(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.md").write_text("# secret\n")
    root = tmp_path / "vault"
    (root / "Inbox").mkdir(parents=True)
    (root / "Inbox" / "link.md").symlink_to(outside / "secret.md")
    v = Vault(root, FIXTURE_EXCLUDES)
    with pytest.raises(VaultPathError):
        v.read_note("Inbox/link.md")
    assert list(v.iter_notes()) == []


def test_frontmatter_parsed_and_summarised(vault):
    n = vault.read_note("Inbox/already tagged.md")
    assert n.meta["project"] == "alpha"
    s = n.summary()
    assert s["type"] == "note" and s["status"] == "draft" and s["has_frontmatter"]
    assert "body" not in s


def test_note_without_frontmatter(vault):
    n = vault.read_note("Inbox/loose idea.md")
    assert n.meta == {} and n.title == "Loose idea" and not n.summary()["has_frontmatter"]


def test_broken_yaml_is_flagged_not_fatal(vault):
    n = vault.read_note("Inbox/broken yaml.md")
    assert n.parse_error is not None and "Bad yaml" in n.body


def test_read_missing_note(vault):
    with pytest.raises(FileNotFoundError):
        vault.read_note("Inbox/nope.md")


def test_conventions_loaded_from_vault(vault):
    text = vault.conventions()
    assert "Fixture copy of the rules" in text and "Fixture layout doc" in text


def test_missing_conventions_reported_inline(tmp_path):
    assert "NOT FOUND" in Vault(tmp_path, ()).conventions()


def test_reads_do_not_modify_the_vault(vault):
    before = {p: p.stat().st_mtime_ns for p in FIXTURE.rglob("*") if p.is_file()}
    vault.inbox()
    vault.conventions()
    after = {p: p.stat().st_mtime_ns for p in FIXTURE.rglob("*") if p.is_file()}
    assert before == after


def test_inbox_has_no_discovery_limit_and_inventory_expires(tmp_path):
    root = tmp_path / "Inbox"
    root.mkdir()
    for i in range(201):
        (root / f"{i}.md").touch()
    vault = Vault(tmp_path)
    with vault.inventory():
        assert len(vault.inbox()) == 201
        assert list(vault.iter_dirs()) == [root]
    (root / "later.md").touch()
    assert len(vault.inbox()) == 202
