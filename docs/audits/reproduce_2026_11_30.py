"""Offline evidence for the 2026-11-30 audit; all data is invented and temporary.

These assertions confirm the reviewed defects, not desired product behavior. A fix should
make its corresponding check fail; convert it to an ordinary regression test when fixing it.
No models, network services, user configuration files, or real vaults are used.
"""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from vault_librarian.config import DEFAULT_EXCLUDES, Settings
from vault_librarian.index import Index
from vault_librarian.schemas import VaultFacts
from vault_librarian.vault import Vault
from vault_librarian.writer import UndoLog, apply_change, sha256, undo


def fixture(base: Path) -> Vault:
    root = base / "vault"
    (root / "Inbox").mkdir(parents=True)
    (root / "Filed").mkdir()
    (root / "Inbox/Test.md").write_text("---\ntype: note\n---\nOriginal body.\n")
    return Vault(root, DEFAULT_EXCLUDES)


def apply(vault: Vault, folder: str = "Filed", log=None):
    return apply_change(
        vault,
        "Inbox/Test.md",
        folder,
        {"type": "idea"},
        expected_sha=sha256((vault.root / "Inbox/Test.md").read_text()),
        batch="audit",
        log=log,
    )


def nested_exclusion(base: Path):
    vault = fixture(base)
    private = vault.root / "Areas/Restricted/Secret.md"
    private.parent.mkdir(parents=True)
    private.write_text("synthetic private marker")
    settings = Settings(
        _env_file=None,
        provider="ollama",
        vault_root=vault.root,
        private_folders=("Areas/Restricted",),
        excludes=DEFAULT_EXCLUDES,
    )
    assert settings.open_vault().read_note("Areas/Restricted/Secret.md").body == private.read_text()


def conventions_exclusion(base: Path):
    vault = fixture(base)
    rules = vault.root / "Resources/Vault/Vault conventions.md"
    rules.parent.mkdir(parents=True)
    rules.write_text("synthetic excluded convention")
    guarded = Vault(vault.root, (*DEFAULT_EXCLUDES, "Resources"))
    assert "synthetic excluded convention" in guarded.conventions()
    rules.unlink()
    external = base / "outside.md"
    external.write_text("synthetic outside convention")
    rules.symlink_to(external)
    assert "synthetic outside convention" in vault.conventions()


def defaults_can_be_removed(base: Path):
    vault = fixture(base)
    settings = Settings(
        _env_file=None, provider="ollama", vault_root=vault.root, private_folders=(), excludes=()
    )
    assert not settings.excludes
    attachment = vault.root / "Attachments/Secret.md"
    attachment.parent.mkdir()
    attachment.write_text("synthetic attachment marker")
    assert "synthetic attachment marker" in settings.open_vault().read_note(attachment).body


def crlf_roundtrip(base: Path):
    vault = fixture(base)
    note = vault.root / "Inbox/Test.md"
    before = b"---\r\ntype: note\r\n---\r\nBody one.\r\nBody two.\r\n"
    note.write_bytes(before)
    apply(vault, "Inbox")
    assert b"\r\n" not in note.read_bytes()
    assert undo(vault, last=1)[0][1] is None
    assert note.read_bytes() != before


def undo_escape(base: Path):
    vault = fixture(base)
    apply(vault)
    external = base / "outside"
    external.mkdir()
    (vault.root / "Inbox").rmdir()
    (vault.root / "Inbox").symlink_to(external, target_is_directory=True)
    assert undo(vault, last=1)[0][1] is None
    assert (external / "Test.md").is_file()
    assert not (vault.root / "Filed/Test.md").exists()


def temp_symlink(base: Path):
    vault = fixture(base)
    victim = base / "outside.md"
    victim.write_text("synthetic unrelated content")
    (vault.root / "Inbox/.Test.md.librarian-tmp").symlink_to(victim)
    apply(vault, "Inbox")
    assert victim.read_text() != "synthetic unrelated content"
    assert (vault.root / "Inbox/Test.md").is_symlink()


def concurrent_edit(base: Path):
    vault = fixture(base)

    class InterleavedLog(UndoLog):
        def append(self, record):
            super().append(record)
            # Simulates an editor save after the initial SHA check, before the move.
            (vault.root / "Inbox/Test.md").write_text("Latest user edit.\n")

    apply(vault, log=InterleavedLog(UndoLog.for_vault(vault).path))
    assert "Latest user edit" not in (vault.root / "Filed/Test.md").read_text()
    assert not (vault.root / "Inbox/Test.md").exists()
    assert undo(vault, last=1)[0][1] is None
    assert "Latest user edit" not in (vault.root / "Inbox/Test.md").read_text()


def torn_log(base: Path):
    vault = fixture(base)
    apply(vault)
    log = UndoLog.for_vault(vault)
    with log.path.open("a") as stream:
        stream.write('{"id":')
    try:
        log.applied()
    except json.JSONDecodeError:
        return
    raise AssertionError("incomplete final record unexpectedly tolerated")


def stale_index(base: Path):
    vault = fixture(base)
    (vault.root / "Filed/Secret.md").write_text("synthetic searchable marker")

    class Embedder:
        def embed_documents(self, texts):
            return [[1.0, 0.0] for _ in texts]

        def embed_query(self, text):
            return [1.0, 0.0]

    with Index(vault, Embedder(), "fake") as index:
        index.update()
    guarded = Vault(vault.root, (*DEFAULT_EXCLUDES, "Filed"))
    with Index(guarded, Embedder(), "fake") as index:
        assert any(hit.path == "Filed/Secret.md" for hit in index.search("marker"))


def outside_directory(base: Path):
    vault = fixture(base)
    outside = base / "outside"
    outside.mkdir()
    (vault.root / "External").symlink_to(outside, target_is_directory=True)
    try:
        VaultFacts.from_vault(vault)
    except ValueError:
        return
    raise AssertionError("outside directory symlink unexpectedly tolerated")


def file_permissions(base: Path):
    vault = fixture(base)
    note = vault.root / "Inbox/Test.md"
    note.chmod(0o600)
    previous = os.umask(0o022)
    try:
        apply(vault, "Inbox")
        assert note.stat().st_mode & 0o777 == 0o644
        assert undo(vault, last=1)[0][1] is None
        assert note.stat().st_mode & 0o777 == 0o644
    finally:
        os.umask(previous)


if __name__ == "__main__":
    for check in (
        nested_exclusion,
        conventions_exclusion,
        defaults_can_be_removed,
        crlf_roundtrip,
        undo_escape,
        temp_symlink,
        concurrent_edit,
        torn_log,
        stale_index,
        outside_directory,
        file_permissions,
    ):
        with TemporaryDirectory(prefix="vault-librarian-audit-") as directory:
            check(Path(directory))
        print(f"CONFIRMED {check.__name__}")
