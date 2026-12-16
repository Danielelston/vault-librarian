"""The write path: apply and undo, always on a temporary copy of the fixture vault."""

import shutil
from pathlib import Path

import pytest

from fakes import FIXTURE_EXCLUDES
from vault_librarian import writer
from vault_librarian.vault import Vault
from vault_librarian.writer import (
    ApplyError,
    UndoLog,
    apply_change,
    edit_header,
    planned_changes,
    sha256,
    split_header,
    undo,
)

FIXTURE = Path(__file__).parent / "fixtures" / "vault"


@pytest.fixture
def vault(tmp_path):
    root = tmp_path / "vault"
    shutil.copytree(FIXTURE, root)
    return Vault(root, FIXTURE_EXCLUDES)


def snapshot(vault: Vault) -> dict[str, bytes]:
    """Every file and folder in the vault except the librarian's own state."""
    out: dict[str, bytes] = {}
    for p in sorted(vault.root.rglob("*")):
        rel = p.relative_to(vault.root).as_posix()
        if rel.startswith(writer.STATE_DIR):
            continue
        out[rel] = p.read_bytes() if p.is_file() else b"<dir>"
    return out


def apply(vault, src, dest, changes, batch="b1"):
    text = (vault.root / src).read_text()
    return apply_change(vault, src, dest, changes, expected_sha=sha256(text), batch=batch)


# ---- frontmatter text edits ----------------------------------------------------


def test_split_header():
    assert split_header("---\na: 1\n---\nbody\n") == ("---\na: 1\n---\n", "body\n")
    assert split_header("no header\n") == ("", "no header\n")
    assert split_header("---\nnever closed\n") == ("", "---\nnever closed\n")
    assert split_header("---\na: 1\n---") == ("---\na: 1\n---", "")


def test_edit_header_touches_only_changed_keys():
    header = (
        "---\n"
        'title: "Keep: me"   # a comment\n'
        "type: note\n"
        "tags:\n"
        "  - old\n"
        "  - other\n"
        "area: homelab\n"
        "created: 2026-11-01\n"
        "---\n"
    )
    out = edit_header(header, {"type": "design", "tags": ["old", "other", "new"], "area": None})
    assert out == (
        "---\n"
        'title: "Keep: me"   # a comment\n'
        "type: design\n"
        "tags: [old, other, new]\n"
        "created: 2026-11-01\n"
        "---\n"
    )


def test_edit_header_adds_missing_keys_and_creates_a_header():
    assert edit_header("---\na: 1\n---\n", {"type": "idea"}) == "---\na: 1\ntype: idea\n---\n"
    assert edit_header("", {"type": "idea", "area": None}) == "---\ntype: idea\n---\n"
    assert edit_header("", {}) == ""


def test_odd_values_are_quoted():
    assert edit_header("", {"status": "in progress: blocked"}) == (
        '---\nstatus: "in progress: blocked"\n---\n'
    )


def test_planned_changes_merges_tags_and_drops_stale_owner():
    meta = {"type": "note", "area": "homelab", "status": "draft", "tags": ["session-handoff"]}
    proposal = {
        "type": "handoff",
        "project": "alpha",
        "area": None,
        "status": "draft",
        "tags": ["delivery"],
    }
    assert planned_changes(meta, proposal) == {
        "type": "handoff",
        "project": "alpha",
        "area": None,
        "tags": ["session-handoff", "delivery"],
    }
    assert planned_changes({"type": "x"}, {"type": "x", "project": None, "tags": []}) == {}


# ---- apply -------------------------------------------------------------------------


def test_apply_moves_the_note_and_keeps_the_body_byte_identical(vault):
    before = (vault.root / "Inbox/already tagged.md").read_text()
    entry = apply(vault, "Inbox/already tagged.md", "Projects/alpha/Design", {"type": "design"})
    assert not (vault.root / "Inbox/already tagged.md").exists()
    after = (vault.root / "Projects/alpha/Design/already tagged.md").read_text()
    assert split_header(after)[1] == split_header(before)[1]
    assert after == before.replace("type: note\n", "type: design\n")
    assert entry["dst"] == "Projects/alpha/Design/already tagged.md"
    assert UndoLog.for_vault(vault).applied() == [entry]


def test_apply_adds_frontmatter_to_a_note_without_any(vault):
    before = (vault.root / "Inbox/loose idea.md").read_text()
    apply(vault, "Inbox/loose idea.md", "Resources/Vault", {"type": "idea", "tags": ["x"]})
    after = (vault.root / "Resources/Vault/loose idea.md").read_text()
    assert after == "---\ntype: idea\ntags: [x]\n---\n" + before


def test_apply_in_place(vault):
    apply(vault, "Areas/Homelab/Proxmox backup.md", "Areas/Homelab", {"status": "done"})
    text = (vault.root / "Areas/Homelab/Proxmox backup.md").read_text()
    assert "status: done" in text


def test_apply_creates_one_new_folder(vault):
    entry = apply(vault, "Inbox/loose idea.md", "Projects/alpha/Ops", {"type": "ops"})
    assert entry["created_dirs"] == ["Projects/alpha/Ops"]
    assert (vault.root / "Projects/alpha/Ops/loose idea.md").is_file()


@pytest.mark.parametrize(
    "src,dest,why",
    [
        ("Inbox/broken yaml.md", "Resources/Vault", "unreadable frontmatter"),
        ("Inbox/loose idea.md", "Private", "excluded"),
        ("Inbox/loose idea.md", "../outside", "escapes"),
        ("Inbox/ghost.md", "Resources/Vault", "no longer exists"),
        ("Inbox/loose idea.md", "Resources/Vault/note structure.md", "is a file"),
    ],
)
def test_refused_applies_change_nothing(vault, src, dest, why):
    before = snapshot(vault)
    path = vault.root / src
    sha = sha256(path.read_text()) if path.exists() else "x"
    with pytest.raises(ApplyError, match=why):
        apply_change(vault, src, dest, {"type": "idea"}, expected_sha=sha, batch="b")
    assert snapshot(vault) == before and UndoLog.for_vault(vault).records() == []


def test_apply_refuses_a_note_changed_since_it_was_proposed(vault):
    sha = sha256((vault.root / "Inbox/loose idea.md").read_text())
    (vault.root / "Inbox/loose idea.md").write_text("# Loose idea\nEdited meanwhile.\n")
    before = snapshot(vault)
    with pytest.raises(ApplyError, match="changed since"):
        apply_change(
            vault, "Inbox/loose idea.md", "Resources/Vault", {}, expected_sha=sha, batch="b"
        )
    assert snapshot(vault) == before


def test_apply_never_overwrites(vault):
    (vault.root / "Resources/Vault/loose idea.md").write_text("someone else's note\n")
    before = snapshot(vault)
    with pytest.raises(ApplyError, match="already exists"):
        apply(vault, "Inbox/loose idea.md", "Resources/Vault", {"type": "idea"})
    assert snapshot(vault) == before


# ---- undo --------------------------------------------------------------------------


def test_apply_creates_several_new_folders_and_undo_removes_them(vault):
    before = snapshot(vault)
    entry = apply(vault, "Inbox/loose idea.md", "Projects/alpha/New/Deeper", {"type": "idea"})
    assert entry["created_dirs"] == ["Projects/alpha/New", "Projects/alpha/New/Deeper"]
    assert (vault.root / "Projects/alpha/New/Deeper/loose idea.md").exists()
    undo(vault, last=1)
    assert snapshot(vault) == before  # both folders gone again


def test_undo_batch_restores_the_vault_byte_identical(vault):
    before = snapshot(vault)
    apply(vault, "Inbox/already tagged.md", "Projects/alpha/Design", {"type": "design"})
    apply(vault, "Inbox/loose idea.md", "Projects/alpha/Ops", {"type": "ops", "project": "alpha"})
    apply(vault, "Areas/Homelab/Proxmox backup.md", "Areas/Homelab", {"status": "done"})
    apply(vault, "Projects/beta/Beta — Index.md", "Projects/beta", {"tags": ["x"]}, batch="other")
    assert snapshot(vault) != before
    results = undo(vault, batch="b1")
    assert [err for _, err in results] == [None, None, None]
    undo(vault, batch="other")
    assert snapshot(vault) == before  # including removal of the created Projects/alpha/Ops
    assert UndoLog.for_vault(vault).applied() == []


def test_undo_last_n_is_newest_first(vault):
    apply(vault, "Inbox/already tagged.md", "Projects/alpha/Design", {"type": "design"})
    second = apply(vault, "Inbox/loose idea.md", "Resources/Vault", {"type": "idea"})
    [(entry, err)] = undo(vault, last=1)
    assert entry["id"] == second["id"] and err is None
    assert (vault.root / "Inbox/loose idea.md").exists()
    assert (vault.root / "Projects/alpha/Design/already tagged.md").exists()


def test_undo_keeps_body_edits_made_after_apply(vault):
    apply(vault, "Inbox/already tagged.md", "Projects/alpha/Design", {"type": "design"})
    moved = vault.root / "Projects/alpha/Design/already tagged.md"
    moved.write_text(moved.read_text() + "Added later.\n")
    assert undo(vault, last=1)[0][1] is None
    restored = (vault.root / "Inbox/already tagged.md").read_text()
    assert restored.startswith("---\ntype: note\n") and restored.endswith("Added later.\n")


def test_undo_refuses_when_frontmatter_was_edited_after_apply(vault):
    apply(vault, "Inbox/already tagged.md", "Projects/alpha/Design", {"type": "design"})
    moved = vault.root / "Projects/alpha/Design/already tagged.md"
    moved.write_text(moved.read_text().replace("status: draft", "status: done"))
    before = snapshot(vault)
    [(_, err)] = undo(vault, last=1)
    assert "edited after apply" in err and snapshot(vault) == before
    assert len(UndoLog.for_vault(vault).applied()) == 1  # still undoable once fixed by hand


def test_undo_refuses_when_the_original_path_is_taken(vault):
    apply(vault, "Inbox/loose idea.md", "Resources/Vault", {"type": "idea"})
    (vault.root / "Inbox/loose idea.md").write_text("a new note with the same name\n")
    [(_, err)] = undo(vault, last=1)
    assert "occupied" in err


def test_crash_after_logging_is_recoverable(vault, monkeypatch):
    before = snapshot(vault)

    def boom(path, text, mode=0o600):
        raise OSError("disk full")

    monkeypatch.setattr(writer, "_write_new", boom)
    with pytest.raises(OSError):
        apply(vault, "Inbox/loose idea.md", "Projects/alpha/Ops", {"type": "ops"})
    monkeypatch.undo()
    assert len(UndoLog.for_vault(vault).applied()) == 1  # logged before writing
    assert undo(vault, last=1)[0][1] is None
    assert snapshot(vault) == before  # including the folder created before the crash


def test_crash_between_copy_and_remove_is_recoverable(vault, monkeypatch):
    before = snapshot(vault)
    real_write = writer._write_new

    def interrupted(path, text, mode=0o600):
        if path.name == "loose idea.md":
            raise OSError("killed before publication")
        return real_write(path, text, mode)

    monkeypatch.setattr(writer, "_write_new", interrupted)
    with pytest.raises(OSError):
        apply(vault, "Inbox/loose idea.md", "Resources/Vault", {"type": "idea"})
    monkeypatch.undo()
    assert undo(vault, last=1)[0][1] is None
    assert snapshot(vault) == before


# ---- appended links -----------------------------------------------------------------

from vault_librarian.writer import link_target, links_block  # noqa: E402


def test_links_block_adds_a_related_section():
    assert links_block("# T\nbody\n", ["A", "B"]) == "\n## Related\n\n- [[A]]\n- [[B]]\n"
    assert links_block("# T\nno newline", ["A"]) == "\n\n## Related\n\n- [[A]]\n"
    assert links_block("", ["A"]) == "## Related\n\n- [[A]]\n"


def test_links_block_extends_an_existing_final_related_section():
    body = "# T\n## Related\n\n- [[Old]]\n"
    assert links_block(body, ["Old", "New"]) == "- [[New]]\n"


def test_links_block_skips_targets_already_linked_anywhere():
    body = "# T\nSee [[A|the a note]] and [[b#Heading]].\n"
    assert links_block(body, ["A", "B"]) == ""
    assert links_block(body, ["A", "C", "C"]) == "\n## Related\n\n- [[C]]\n"


def test_related_heading_earlier_in_the_note_is_not_reused():
    body = "# T\n## Related\n- [[X]]\n## Later\ntext\n"
    assert links_block(body, ["Y"]).startswith("\n## Related")


def test_link_target_uses_the_path_when_the_name_is_not_unique(vault):
    (vault.root / "Projects/beta/Proxmox backup.md").write_text("# dup\n")
    assert link_target(vault, "Projects/alpha/Design/Alpha feature.md") == "Alpha feature"
    assert link_target(vault, "Areas/Homelab/Proxmox backup.md") == "Areas/Homelab/Proxmox backup"


def apply_links(vault, src, dest, links, changes=None):
    text = (vault.root / src).read_text()
    return apply_change(
        vault, src, dest, changes or {}, expected_sha=sha256(text), batch="b1", links=links
    )


def test_apply_with_links_keeps_the_original_body_as_a_prefix(vault):
    before = (vault.root / "Inbox/already tagged.md").read_text()
    entry = apply_links(
        vault, "Inbox/already tagged.md", "Projects/alpha/Design", ["Alpha feature"]
    )
    after = (vault.root / "Projects/alpha/Design/already tagged.md").read_text()
    assert split_header(after)[1].startswith(split_header(before)[1])
    assert after.endswith("\n## Related\n\n- [[Alpha feature]]\n")
    assert entry["appended"] == "\n## Related\n\n- [[Alpha feature]]\n"


def test_undo_removes_exactly_the_appended_links(vault):
    before = snapshot(vault)
    apply_links(
        vault, "Inbox/loose idea.md", "Resources/Vault", ["Vault conventions"], {"type": "idea"}
    )
    apply_links(vault, "Areas/Homelab/Proxmox backup.md", "Areas/Homelab", ["Alpha feature"])
    assert [err for _, err in undo(vault, batch="b1")] == [None, None]
    assert snapshot(vault) == before


def test_undo_keeps_body_edits_above_the_links(vault):
    apply_links(vault, "Areas/Homelab/Proxmox backup.md", "Areas/Homelab", ["Alpha feature"])
    note = vault.root / "Areas/Homelab/Proxmox backup.md"
    text = note.read_text()
    note.write_text(text.replace("\n## Related", "Typed later.\n\n## Related"))
    assert undo(vault, last=1)[0][1] is None
    restored = note.read_text()
    assert "Typed later." in restored and "[[Alpha feature]]" not in restored


def test_undo_refuses_if_the_appended_links_were_edited(vault):
    apply_links(vault, "Areas/Homelab/Proxmox backup.md", "Areas/Homelab", ["Alpha feature"])
    note = vault.root / "Areas/Homelab/Proxmox backup.md"
    note.write_text(note.read_text().replace("[[Alpha feature]]", "[[Alpha feature]] (good)"))
    before = snapshot(vault)
    [(_, err)] = undo(vault, last=1)
    assert "appended links were edited" in err and snapshot(vault) == before


def test_crash_between_copy_and_remove_with_links_is_recoverable(vault, monkeypatch):
    before = snapshot(vault)
    real_write = writer._write_new

    def interrupted(path, text, mode=0o600):
        if path.name == "loose idea.md":
            raise OSError("killed before publication")
        return real_write(path, text, mode)

    monkeypatch.setattr(writer, "_write_new", interrupted)
    with pytest.raises(OSError):
        apply_links(vault, "Inbox/loose idea.md", "Resources/Vault", ["Vault conventions"])
    monkeypatch.undo()
    assert undo(vault, last=1)[0][1] is None
    assert snapshot(vault) == before


def test_link_targets_take_one_fresh_inventory(vault, monkeypatch):
    from vault_librarian.writer import link_targets

    calls = []
    walk = vault.iter_notes

    def counted():
        calls.append(1)
        return walk()

    monkeypatch.setattr(vault, "iter_notes", counted)
    paths = ["Areas/Homelab/Proxmox backup.md", "Projects/alpha/Design/Alpha feature.md"]
    assert link_targets(vault, paths) == ["Proxmox backup", "Alpha feature"]
    assert len(calls) == 1
    (vault.root / "Inbox/Alpha feature.md").touch()
    assert link_targets(vault, paths)[1] == "Projects/alpha/Design/Alpha feature"
