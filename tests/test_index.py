"""The embedding index on a temporary copy of the fixture vault, with a fake embedder."""

import shutil
from pathlib import Path

import pytest

from fakes import FIXTURE_EXCLUDES, FakeEmbedder
from vault_librarian.index import Index, chunk_note
from vault_librarian.vault import Note, Vault

FIXTURE = Path(__file__).parent / "fixtures" / "vault"


@pytest.fixture
def vault(tmp_path):
    root = tmp_path / "vault"
    shutil.copytree(FIXTURE, root)
    return Vault(root, FIXTURE_EXCLUDES)


@pytest.fixture
def index(vault):
    with Index(vault, FakeEmbedder(), "fake") as idx:
        yield idx


def indexed_paths(index):
    return {p for (p,) in index.conn.execute("SELECT path FROM notes")}


def test_chunks_follow_headings_and_carry_the_title():
    body = "# Title\nintro\n## Setup\nstep one\n### Detail\nfine print\n```\n# not a heading\n```\n"
    chunks = chunk_note(Note("x/T.md", {}, body))
    assert [h for h, _ in chunks] == ["Title", "Title > Setup", "Title > Setup > Detail"]
    assert chunks[1][1] == "Title > Setup\nstep one"
    untitled = chunk_note(Note("x/Plain.md", {}, "## Setup\nstep one\n"))
    assert untitled == [("Setup", "Plain > Setup\nstep one")]
    assert "# not a heading" in chunks[2][1]  # fenced code is not split


def test_long_sections_are_split_on_paragraphs():
    para = "word " * 200  # ~1000 chars
    chunks = chunk_note(Note("x/T.md", {}, f"# T\n{para}\n\n{para}\n\n{para}"))
    assert len(chunks) == 3 and all(len(t) <= 1500 + 20 for _, t in chunks)


def test_build_skips_inbox_and_excluded_folders(index):
    counts = index.update()
    paths = indexed_paths(index)
    assert counts["added"] == len(paths) and counts["chunks"] > 0
    assert not any(p.startswith(("Inbox/", "Private/", "Attachments/")) for p in paths)
    assert "Areas/Homelab/Proxmox backup.md" in paths


def test_second_update_embeds_nothing_and_edits_reembed_one_note(vault, index):
    index.update()
    embedder = index.embedder
    before = embedder.documents
    assert index.update()["unchanged"] == len(indexed_paths(index))
    assert embedder.documents == before
    note = vault.root / "Areas/Homelab/Proxmox backup.md"
    note.write_text(note.read_text() + "\nMore about snapshots.\n")
    counts = index.update()
    assert counts["updated"] == 1 and counts["added"] == 0
    assert embedder.documents == before + counts["chunks"]


def test_moved_and_deleted_notes_leave_the_index(vault, index):
    index.update()
    (vault.root / "Projects/beta/Ops/Beta deploy.md").unlink()
    src = vault.root / "Areas/Homelab/Proxmox backup.md"
    src.rename(vault.root / "Projects/beta/Proxmox backup.md")
    counts = index.update()
    paths = indexed_paths(index)
    assert counts["removed"] == 2 and counts["added"] == 1
    assert "Projects/beta/Proxmox backup.md" in paths
    assert "Areas/Homelab/Proxmox backup.md" not in paths


def test_search_ranks_the_matching_note_first(index):
    index.update()
    hits = index.search("proxmox backup", k=3)
    assert hits[0].path == "Areas/Homelab/Proxmox backup.md"
    assert hits[0].folder == "Areas/Homelab" and hits[0].type == "how-to"
    assert len({h.path for h in hits}) == len(hits)  # one hit per note, not per chunk


def test_search_never_returns_held_out_or_excluded_notes(vault, index):
    index.update()
    target = "Areas/Homelab/Proxmox backup.md"
    with vault.held_out(target):
        assert target not in {h.path for h in index.search("proxmox backup", k=10)}
    assert target not in {h.path for h in index.search("proxmox backup", k=10, exclude=[target])}


def test_update_refuses_while_a_note_is_held_out(vault, index):
    with vault.held_out("Areas/Homelab/Proxmox backup.md"), pytest.raises(RuntimeError):
        index.update()


def test_changing_the_embedding_model_rebuilds(vault):
    with Index(vault, FakeEmbedder(), "fake-a") as idx:
        idx.update()
    embedder = FakeEmbedder()
    with Index(vault, embedder, "fake-b") as idx:
        assert idx.update()["added"] > 0 and embedder.documents > 0


def test_search_skips_notes_moved_since_the_last_update(vault, index):
    index.update()
    src = vault.root / "Areas/Homelab/Proxmox backup.md"
    src.rename(vault.root / "Areas/Homelab/Moved.md")
    assert "Areas/Homelab/Proxmox backup.md" not in {h.path for h in index.search("proxmox", k=10)}


def test_newly_hidden_paths_need_cleanup_without_displaying_their_names(vault, index):
    from vault_librarian.stats import index_stats

    index.update()
    hidden = Vault(vault.root, (*FIXTURE_EXCLUDES, "Areas"))
    stats = index_stats(hidden)
    assert not stats.fresh and stats.removed > 0
    assert not stats.removed_notes and not stats.gone_folders


def test_index_identifies_the_failed_note_and_clears_it_after_retry(index, monkeypatch):
    def fail(texts):
        raise RuntimeError("offline")

    with monkeypatch.context() as patch:
        patch.setattr(index.embedder, "embed_documents", fail)
        with pytest.raises(RuntimeError, match="offline"):
            index.update()
    assert index.failed_path == "Areas/Homelab/Proxmox backup.md"
    index.update()
    assert index.failed_path is None
