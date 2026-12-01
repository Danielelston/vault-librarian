"""Regression cases for the November 2026 audit; all data is synthetic and temporary."""

import json
import os
from stat import S_IMODE

import pytest

from fakes import FakeEmbedder
from vault_librarian import writer
from vault_librarian.config import DEFAULT_EXCLUDES, Settings
from vault_librarian.index import Index
from vault_librarian.privacy import SendRefused, check_targets, gate
from vault_librarian.schemas import VaultFacts
from vault_librarian.vault import CONVENTION_FILES, Vault, VaultPathError
from vault_librarian.writer import ApplyError, UndoLog, apply_change, sha256, undo


@pytest.fixture
def vault(tmp_path):
    root = tmp_path / "vault"
    (root / "Inbox").mkdir(parents=True)
    (root / "Inbox/Test.md").write_text("---\ntype: note\n---\n# Synthetic\nBody.\n")
    return Vault(root)


def apply(vault, dest="Filed", log=None):
    return apply_change(
        vault,
        "Inbox/Test.md",
        dest,
        {"type": "idea"},
        expected_sha=sha256((vault.root / "Inbox/Test.md").read_text()),
        batch="security",
        log=log,
    )


def test_nested_policy_all_read_boundaries(vault):
    for folder in ("Areas/Restricted", "Areas/Public"):
        p = vault.root / folder / "Test.md"
        p.parent.mkdir(parents=True)
        p.write_text("# Synthetic\n")
    v = Vault(vault.root, ("Areas/Restricted",))
    with pytest.raises(VaultPathError):
        v.read_note("Areas/Restricted/Test.md")
    assert v.read_note("Areas/Public/Test.md").body
    assert "Areas/Restricted/Test.md" not in [v.rel(p) for p in v.iter_notes()]
    with pytest.raises(SendRefused):
        check_targets(v, ["Areas/Restricted/Test.md"])
    with Index(v, FakeEmbedder(), "fake") as idx:
        idx.update()
        assert {r[0] for r in idx.conn.execute("SELECT path FROM notes")} == {
            "Areas/Public/Test.md"
        }


@pytest.mark.parametrize(
    "value",
    [
        "/Private",
        ".",
        "..",
        "Areas/../Private",
        "Areas//Private",
        "Areas/",
        "",
        "Areas/./Private",
        "A\\Private",
    ],
)
def test_invalid_folder_settings(value):
    with pytest.raises(ValueError):
        Settings(private_folders=(value,))


def test_defaults_cannot_be_removed(vault):
    v = Vault(vault.root, ())
    for folder in DEFAULT_EXCLUDES:
        p = vault.root / folder / "Test.md"
        p.parent.mkdir()
        p.write_text("# Synthetic private\n")
        with pytest.raises(VaultPathError):
            v.read_note(p)
    assert set(DEFAULT_EXCLUDES) <= set(Settings(excludes=(), private_folders=()).excludes)


@pytest.mark.parametrize("external", [False, True])
def test_conventions_and_cloud_gate_refuse_forbidden_rules(vault, tmp_path, external):
    p = vault.root / CONVENTION_FILES[0]
    p.parent.mkdir(parents=True)
    if external:
        outside = tmp_path / "outside.md"
        outside.write_text("synthetic outside marker")
        p.symlink_to(outside)
        v = vault
    else:
        p.write_text("synthetic private marker")
        v = Vault(vault.root, ("Resources/Vault",))
    with pytest.raises(VaultPathError):
        v.conventions()
    with pytest.raises(SendRefused):
        gate(
            Settings(provider="anthropic"),
            v,
            ["Inbox/Test.md"],
            neighbours=False,
            yes=True,
            echo=lambda _: None,
            confirm=lambda _: True,
            log_dir=tmp_path / "sent",
        )
    assert not (tmp_path / "sent").exists()


def test_directory_links_are_skipped(vault, tmp_path):
    (vault.root / "Outside").symlink_to(tmp_path, target_is_directory=True)
    (vault.root / "Broken").symlink_to(tmp_path / "missing")
    (vault.root / "Loop").symlink_to(vault.root, target_is_directory=True)
    (vault.root / "Projects").mkdir()
    (vault.root / "Projects/Outside").symlink_to(tmp_path, target_is_directory=True)
    facts = VaultFacts.from_vault(vault)
    assert "Outside" not in facts.folders and "Loop" not in facts.folders
    assert not facts.projects


@pytest.mark.parametrize("mutation", ["symlink", "private", "traversal", "created_dir"])
def test_undo_refuses_unsafe_paths_and_keeps_history(vault, tmp_path, mutation):
    entry = apply(vault)
    if mutation == "symlink":
        (vault.root / "Inbox").rmdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        (vault.root / "Inbox").symlink_to(outside, target_is_directory=True)
    elif mutation == "private":
        vault = Vault(vault.root, ("Inbox",))
    elif mutation == "traversal":
        entry["src"] = "../outside/Test.md"
    else:
        entry["created_dirs"] = ["../outside"]
    with pytest.raises(ApplyError):
        writer.undo_entry(vault, entry)
    assert (vault.root / "Filed/Test.md").is_file()
    assert len(UndoLog.for_vault(vault).applied()) == 1
    assert not (tmp_path / "outside/Test.md").exists()


def test_predictable_temp_symlink_is_untouched(vault, tmp_path):
    outside = tmp_path / "outside.md"
    outside.write_bytes(b"untouched")
    link = vault.root / "Inbox/.Test.md.librarian-tmp"
    link.symlink_to(outside)
    apply(vault, "Inbox")
    assert outside.read_bytes() == b"untouched" and link.is_symlink()
    assert not (vault.root / "Inbox/Test.md").is_symlink()


@pytest.mark.parametrize("target", [".librarian", ".librarian/undo.jsonl", ".librarian/recovery"])
def test_state_symlinks_never_redirect_writes(vault, tmp_path, target):
    outside = tmp_path / "outside"
    outside.mkdir()
    link = vault.root / target
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(outside, target_is_directory=True)
    with pytest.raises(OSError):
        apply(vault)
    assert not list(outside.iterdir())
    assert (vault.root / "Inbox/Test.md").exists()


@pytest.mark.parametrize(
    "data",
    [b"# T\r\nbody\r\n", b"---\r\ntype: note\r\n---\r\nbody", b"---\ntype: note\n---\nbody\r\n"],
)
def test_crlf_and_mixed_endings_are_refused_without_changing_bytes(vault, data):
    p = vault.root / "Inbox/Test.md"
    p.write_bytes(data)
    with pytest.raises(ApplyError):
        apply(vault, "Inbox")
    assert p.read_bytes() == data and not UndoLog.for_vault(vault).records()


@pytest.mark.parametrize(
    "data",
    [
        "body",
        "body\n",
        "---\ntype: note\n---\nλ 🐈\n",
        "---\ntype: note\n---",
        "---\n# comment\n---\nbody",
    ],
)
def test_exact_utf8_roundtrip(vault, data):
    p = vault.root / "Inbox/Test.md"
    p.write_bytes(data.encode())
    apply(vault)
    assert undo(vault, last=1)[0][1] is None
    assert p.read_bytes() == data.encode()


@pytest.mark.parametrize("dest", ["Filed", "Inbox"])
def test_save_after_logging_is_preserved(vault, monkeypatch, dest):
    real_append = UndoLog.append
    later = "# Later editor save\nNever lose this.\n"

    def append(log, entry):
        real_append(log, entry)
        (vault.root / "Inbox/Test.md").write_text(later)

    monkeypatch.setattr(UndoLog, "append", append)
    with pytest.raises(ApplyError, match="changed during"):
        apply(vault, dest)
    assert (vault.root / "Inbox/Test.md").read_text() == later
    entry = UndoLog.for_vault(vault).applied()[0]
    assert (vault.root / entry["recovery"]).read_text() == later


def test_open_editor_descriptor_can_still_save_retained_inode(vault):
    p = vault.root / "Inbox/Test.md"
    with p.open("r+") as editor:
        entry = apply(vault, "Inbox")
        editor.seek(0)
        editor.write("# Later write through open descriptor\n")
        editor.truncate()
    assert "Later write" in (vault.root / entry["recovery"]).read_text()


@pytest.mark.parametrize("dest", ["Inbox", "Filed"])
def test_permissions_survive_apply_and_undo(vault, dest):
    p = vault.root / "Inbox/Test.md"
    p.chmod(0o600)
    old = os.umask(0o022)
    try:
        apply(vault, dest)
        assert S_IMODE((vault.root / dest / "Test.md").stat().st_mode) == 0o600
        assert undo(vault, last=1)[0][1] is None
        assert S_IMODE(p.stat().st_mode) == 0o600
        assert S_IMODE(UndoLog.for_vault(vault).path.stat().st_mode) == 0o600
    finally:
        os.umask(old)


def test_torn_tail_retains_evidence_and_earlier_undo(vault):
    apply(vault)
    log = UndoLog.for_vault(vault)
    with log.path.open("ab") as f:
        f.write(b'{"id":')
    with pytest.warns(RuntimeWarning):
        assert undo(vault, last=1)[0][1] is None
    evidence = list(log.path.parent.glob("undo-torn-*.json"))
    assert len(evidence) == 1 and evidence[0].read_bytes() == b'{"id":'
    assert not log.applied()


def test_corrupt_middle_record_has_controlled_error(vault):
    apply(vault)
    log = UndoLog.for_vault(vault)
    with log.path.open("a") as f:
        f.write("invalid\n{}\n")
    with pytest.raises(ApplyError, match="line 2"):
        log.applied()


def test_old_log_entries_remain_undoable(vault):
    entry = apply(vault)
    for field in ("mode", "recovery", "original_text"):
        entry.pop(field)
    UndoLog.for_vault(vault).path.write_text(json.dumps(entry) + "\n")
    assert undo(vault, last=1)[0][1] is None


def test_stale_search_and_failed_update_enforce_current_policy(vault):
    (vault.root / "Filed").mkdir()
    secret = vault.root / "Filed/Secret.md"
    secret.write_text("# Synthetic secret\nA secret paragraph.\n")
    with Index(vault, FakeEmbedder(), "fake") as idx:
        idx.update()
    v = Vault(vault.root, ("Filed",))
    with Index(v, FakeEmbedder(), "fake") as idx:
        assert not idx.search("synthetic")
        (vault.root / "Public").mkdir()
        (vault.root / "Public/New.md").write_text("# Synthetic public\nA public paragraph.\n")

        def fail(texts: list[str]) -> list[list[float]]:
            raise RuntimeError("embedding unavailable")

        idx.embedder.embed_documents = fail
        with pytest.raises(RuntimeError):
            idx.update()
        assert not list(idx.conn.execute("SELECT * FROM notes WHERE path=?", ("Filed/Secret.md",)))
        assert not list(idx.conn.execute("SELECT * FROM chunks WHERE path=?", ("Filed/Secret.md",)))


@pytest.mark.parametrize("dest", ["Inbox", "Filed"])
def test_undo_resumes_after_interrupted_publication_with_body_edits(vault, monkeypatch, dest):
    apply(vault, dest)
    p = vault.root / dest / "Test.md"
    p.write_text(p.read_text() + "Later body edit.\n")
    real_write = writer._write_new

    def fail(path, text, mode=0o600):
        if path.name == "Test.md":
            raise OSError("publication interrupted")
        return real_write(path, text, mode)

    monkeypatch.setattr(writer, "_write_new", fail)
    with pytest.raises(OSError):
        undo(vault, last=1)
    monkeypatch.undo()
    assert undo(vault, last=1)[0][1] is None
    assert (vault.root / "Inbox/Test.md").read_text().endswith("Later body edit.\n")


@pytest.mark.parametrize("dest", ["Inbox", "Filed"])
@pytest.mark.parametrize("operation", ["apply", "undo"])
@pytest.mark.parametrize("boundary", range(1, 7))
def test_interruption_at_each_note_persistence_boundary(
    vault, monkeypatch, dest, operation, boundary
):
    original = (vault.root / "Inbox/Test.md").read_bytes()
    if operation == "undo":
        apply(vault, dest)
    real_rename, real_sync = os.rename, os.fsync
    active, calls = False, 0

    def rename(*args, **kwargs):
        nonlocal active
        result = real_rename(*args, **kwargs)
        active = True
        return result

    def sync(fd):
        nonlocal calls
        if active:
            calls += 1
            if calls == boundary:
                raise OSError("simulated persistence interruption")
        return real_sync(fd)

    monkeypatch.setattr(os, "rename", rename)
    monkeypatch.setattr(os, "fsync", sync)
    with pytest.raises(OSError, match="persistence interruption"):
        apply(vault, dest) if operation == "apply" else undo(vault, last=1)
    monkeypatch.undo()
    assert undo(vault, last=1)[0][1] is None
    assert (vault.root / "Inbox/Test.md").read_bytes() == original


def test_multiple_writers_serialize(vault):
    from concurrent.futures import ThreadPoolExecutor

    text = (vault.root / "Inbox/Test.md").read_text()

    def change():
        try:
            return apply_change(
                vault,
                "Inbox/Test.md",
                "Inbox",
                {"type": "idea"},
                expected_sha=sha256(text),
                batch="concurrent",
            )
        except ApplyError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: change(), range(2)))
    assert sum(r is not None for r in results) == 1
    assert len(UndoLog.for_vault(vault).applied()) == 1


def test_index_rejects_symlinked_state(vault, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (vault.root / ".librarian").symlink_to(outside, target_is_directory=True)
    with pytest.raises(VaultPathError):
        Index(vault, FakeEmbedder(), "fake")
    assert not list(outside.iterdir())


def test_torn_utf8_tail_is_preserved_exactly(vault):
    apply(vault)
    log = UndoLog.for_vault(vault)
    tail = b'{"id":"\xf0\x9f'
    with log.path.open("ab") as f:
        f.write(tail)
    with pytest.warns(RuntimeWarning):
        assert undo(vault, last=1)[0][1] is None
    assert next(log.path.parent.glob("undo-torn-*.json")).read_bytes() == tail


def test_future_bookkeeping_records_are_preserved(vault):
    apply(vault)
    log = UndoLog.for_vault(vault)
    record = {"future_record": {"version": 2, "data": "synthetic"}}
    log.append(record)
    assert undo(vault, last=1)[0][1] is None
    assert record in log.records()


def test_existing_exclusive_temp_file_cannot_be_overwritten(vault, monkeypatch):
    class FixedId:
        hex = "fixed"

    monkeypatch.setattr(writer.uuid, "uuid4", lambda: FixedId())
    existing = vault.root / "Inbox/.librarian-fixed.tmp"
    existing.write_text("do not overwrite")
    with pytest.raises(FileExistsError):
        writer._write_new(vault.root / "Inbox/New.md", "new content")
    assert existing.read_text() == "do not overwrite"
    assert not (vault.root / "Inbox/New.md").exists()


def test_undo_concurrent_save_is_retained(vault, monkeypatch):
    apply(vault)
    p = vault.root / "Filed/Test.md"
    real_append = UndoLog.append

    def append(log, record):
        real_append(log, record)
        if "recovery_for" in record:
            p.write_text(p.read_text() + "Later undo-time save.\n")

    monkeypatch.setattr(UndoLog, "append", append)
    assert "changed during undo" in (undo(vault, last=1)[0][1] or "")
    assert p.read_text().endswith("Later undo-time save.\n")
    log = UndoLog.for_vault(vault)
    retained = [r for r in log.records() if "recovery_for" in r][-1]
    assert (vault.root / retained["recovery"]).read_text().endswith("Later undo-time save.\n")
    assert len(log.applied()) == 1


def test_existing_recovery_directory_is_never_overwritten(vault, monkeypatch):
    real_append = UndoLog.append

    def append(log, record):
        real_append(log, record)
        if "id" in record:
            existing = vault.root / record["recovery"]
            existing.parent.mkdir(parents=True)
            existing.write_text("preexisting recovery data")

    monkeypatch.setattr(UndoLog, "append", append)
    with pytest.raises(FileExistsError):
        apply(vault)
    entry = UndoLog.for_vault(vault).applied()[0]
    assert (vault.root / entry["recovery"]).read_text() == "preexisting recovery data"
    assert (vault.root / "Inbox/Test.md").is_file()


def test_resumed_undo_keeps_later_permission_restrictions(vault, monkeypatch):
    p = vault.root / "Inbox/Test.md"
    p.chmod(0o644)
    apply(vault)
    (vault.root / "Filed/Test.md").chmod(0o600)
    real_write = writer._write_new

    def fail(path, text, mode=0o600):
        if path.name == "Test.md":
            raise OSError("interrupted publication")
        return real_write(path, text, mode)

    monkeypatch.setattr(writer, "_write_new", fail)
    with pytest.raises(OSError):
        undo(vault, last=1)
    monkeypatch.undo()
    assert undo(vault, last=1)[0][1] is None
    assert S_IMODE(p.stat().st_mode) == 0o600


def test_index_state_permissions_are_private_under_permissive_umask(vault):
    old = os.umask(0o022)
    try:
        with Index(vault, FakeEmbedder(), "fake") as idx:
            idx.update()
            assert S_IMODE(idx.path.stat().st_mode) == 0o600
        assert S_IMODE((vault.root / ".librarian").stat().st_mode) == 0o700
    finally:
        os.umask(old)


@pytest.mark.parametrize("dest", ["Inbox", "Filed"])
def test_resumed_undo_restores_ledger_state(vault, monkeypatch, dest):
    from vault_librarian.ledger import Ledger

    source = "Inbox/Test.md"
    ledger = Ledger.for_vault(vault)
    ledger.record(source, "baseline")
    apply_change(
        vault,
        source,
        dest,
        {"type": "idea"},
        expected_sha=sha256((vault.root / source).read_text()),
        batch="security",
        ledger_how="audited",
    )
    real_write = writer._write_new

    def fail(path, text, mode=0o600):
        if path.name == "Test.md":
            raise OSError("interrupted publication")
        return real_write(path, text, mode)

    monkeypatch.setattr(writer, "_write_new", fail)
    with pytest.raises(OSError):
        undo(vault, last=1)
    monkeypatch.undo()
    assert undo(vault, last=1)[0][1] is None
    assert ledger.how(source) == "baseline"


def test_inherited_destination_acl_is_refused(vault):
    import shutil
    import subprocess

    setfacl = shutil.which("setfacl")
    if not setfacl:
        pytest.skip("setfacl is needed to create a real inherited POSIX ACL")
    destination = vault.root / "Filed"
    destination.mkdir()
    result = subprocess.run(
        [setfacl, "-m", "d:u:65534:r-x", str(destination)], capture_output=True, text=True
    )
    if result.returncode and any(
        reason in result.stderr for reason in ("Invalid argument", "Operation not supported")
    ):
        pytest.skip("filesystem does not support creating POSIX ACLs")
    result.check_returncode()
    original = (vault.root / "Inbox/Test.md").read_bytes()
    with pytest.raises(ApplyError, match="destination adds ACLs"):
        apply(vault)
    assert not (destination / "Test.md").exists()
    entry = UndoLog.for_vault(vault).applied()[0]
    assert (vault.root / entry["recovery"]).read_bytes() == original
    assert undo(vault, last=1)[0][1] is None
    assert (vault.root / "Inbox/Test.md").read_bytes() == original


@pytest.mark.parametrize("asked", ["areas/restricted/Test.md", "AREAS/Restricted/Test.md"])
def test_exclusions_ignore_case(vault, asked):
    """Case-insensitive filesystems open `areas/…` as `Areas/…`; the policy must match it too."""
    p = vault.root / "Areas/Restricted/Test.md"
    p.parent.mkdir(parents=True)
    p.write_text("# Synthetic\n")
    v = Vault(vault.root, ("Areas/Restricted", "Private"))
    assert v.is_excluded(vault.root / asked)
    assert v.is_excluded(vault.root / "private/Test.md")
    assert v.is_excluded(vault.root / "Nested/PRIVATE/Test.md")
    assert not v.is_excluded(vault.root / "Areas/Public/Test.md")


def test_exclusions_ignore_unicode_normalization(vault):
    decomposed = "Café"
    v = Vault(vault.root, ("Café",))
    assert v.is_excluded(vault.root / decomposed / "Test.md")


def test_selinux_label_is_not_an_access_xattr(monkeypatch):
    monkeypatch.setattr(os, "listxattr", lambda fd: ["security.selinux"], raising=False)
    assert writer._access_xattrs(0) == []
    monkeypatch.setattr(
        os, "listxattr", lambda fd: ["security.selinux", "system.posix_acl_access"], raising=False
    )
    assert writer._access_xattrs(0) == ["system.posix_acl_access"]


def test_apply_works_without_listxattr(vault, monkeypatch):
    """Platforms without os.listxattr (macOS) must not crash every apply."""
    monkeypatch.delattr(os, "listxattr", raising=False)
    apply(vault)
    assert (vault.root / "Filed/Test.md").read_text().startswith("---\ntype: idea\n")


def test_parked_and_send_logs_refuse_symlinks_and_stay_private(vault, tmp_path):
    from datetime import datetime

    from vault_librarian import intake
    from vault_librarian.privacy import SendLog

    outside = tmp_path / "outside.txt"
    outside.write_text("untouched\n")
    state = vault.root / ".librarian"
    state.mkdir()
    (state / intake.PARKED).symlink_to(outside)
    with pytest.raises((OSError, VaultPathError)):
        intake.park(vault, "Inbox/Test.md", datetime.now())
    sent = tmp_path / "sent"
    sent.mkdir()
    (sent / "run.txt").symlink_to(outside)
    with pytest.raises(OSError):
        SendLog(sent / "run.txt")
    assert outside.read_text() == "untouched\n"

    (state / intake.PARKED).unlink()
    old = os.umask(0o022)
    try:
        intake.park(vault, "Inbox/Test.md", datetime.now())
        log = SendLog(tmp_path / "fresh" / "run.txt")
        log.write("tool read_note: Inbox/Test.md")
    finally:
        os.umask(old)
    assert S_IMODE((state / intake.PARKED).stat().st_mode) == 0o600
    assert S_IMODE(log.path.stat().st_mode) == 0o600
    assert S_IMODE(log.path.parent.stat().st_mode) == 0o700
    assert "Inbox/Test.md" in intake.parked(vault, datetime.now())


def test_eval_results_refuse_symlinks_and_stay_private(vault, tmp_path):
    from vault_librarian.evaluation import save

    outside = tmp_path / "outside"
    outside.mkdir()
    eval_dir = vault.root / ".librarian" / "eval"
    eval_dir.parent.mkdir()
    eval_dir.symlink_to(outside)
    meta = {"model": "fake", "seed": 1}
    with pytest.raises(OSError):
        save(eval_dir, meta, {}, [])
    assert not any(outside.iterdir())
    eval_dir.unlink()
    path = save(eval_dir, meta, {}, [])
    assert S_IMODE(path.stat().st_mode) == 0o600


def test_case_insensitive_filesystem_cannot_read_private_notes(vault):
    """Runs where the filesystem ignores case (macOS by default); skipped elsewhere."""
    p = vault.root / "Private/Secret.md"
    p.parent.mkdir()
    p.write_text("# Synthetic secret\n")
    if not (vault.root / "private/secret.md").exists():
        pytest.skip("filesystem is case-sensitive")
    v = Vault(vault.root, ("Private",))
    for asked in ("private/secret.md", "PRIVATE/Secret.md"):
        with pytest.raises(VaultPathError):
            v.read_note(asked)
    with pytest.raises(SendRefused):
        check_targets(v, ["private/Secret.md"])


def test_concurrent_first_open_of_a_state_file(tmp_path):
    """Home and the Inbox page open the ledger at the same moment on first run (seen failing on
    macOS with FileNotFoundError from an O_CREAT open)."""
    import threading

    errors = []
    for n in range(200):
        path = tmp_path / str(n) / ".librarian" / "ledger.sqlite"
        barrier = threading.Barrier(8)

        def open_it(path=path, barrier=barrier):
            barrier.wait()
            try:
                writer.prepare_state_file(path)
            except Exception as exc:  # noqa: BLE001
                errors.append(repr(exc))

        threads = [threading.Thread(target=open_it) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert not errors, f"{len(errors)} failures, e.g. {errors[:3]}"


def test_create_open_retries_a_transient_not_found(tmp_path, monkeypatch):
    """The macOS race, injected: the first create-open fails, the retry succeeds."""
    real_open, calls = os.open, []

    def flaky(name, flags, *args, **kwargs):
        if name == "ledger.sqlite" and flags & os.O_CREAT and not calls:
            calls.append(name)
            raise FileNotFoundError(2, "No such file or directory")
        return real_open(name, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", flaky)
    path = tmp_path / ".librarian" / "ledger.sqlite"
    writer.prepare_state_file(path)
    assert calls and path.is_file()


def test_create_open_gives_up_when_the_directory_is_gone(tmp_path, monkeypatch):
    state = tmp_path / ".librarian"
    state.mkdir()

    def always_missing(name, flags, *args, **kwargs):
        raise FileNotFoundError(2, "No such file or directory")

    with writer._parent(state / "x") as fd:
        monkeypatch.setattr(os, "open", always_missing)
        with pytest.raises(FileNotFoundError):
            writer._open_shared("x", os.O_CREAT | os.O_RDWR, dir_fd=fd)
