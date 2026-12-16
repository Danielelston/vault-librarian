"""The only code that changes vault files: apply one approved proposal, undo it, log both.

Rules:
- Frontmatter is edited line by line; only the keys being changed are touched.
- Everything after the closing `---` is copied byte for byte. Bodies are never rewritten; the one
  exception is a `## Related` link list appended at the end, recorded so undo can remove it.
- Every apply is logged before any file changes; undo restores the old header and location.
- Capture the original inode in durable recovery storage before publishing a replacement.
"""

import errno
import fcntl
import functools
import hashlib
import json
import os
import re
import time
import uuid
import warnings
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from stat import S_IMODE
from typing import Any

import yaml

from vault_librarian.vault import Vault, VaultPathError

STATE_DIR = ".librarian"
LOG_NAME = "undo.jsonl"
# Keys the librarian may set. Anything else in a note's frontmatter is left exactly as it is.
MANAGED_KEYS = ("type", "project", "area", "status", "tags")
_PLAIN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _./-]*$")


class ApplyError(RuntimeError):
    """The operation needs attention; its log and retained versions remain available."""


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---- frontmatter, as text -----------------------------------------------------


def split_header(text: str) -> tuple[str, str]:
    """(header, body): header is the whole `---` block including its closing line, or ''."""
    if not text.startswith("---\n"):
        return "", text
    end = text.find("\n---\n", 3)
    if end != -1:
        return text[: end + 5], text[end + 5 :]
    if text.endswith("\n---"):
        return text, ""
    return "", text  # an opening fence with no close is body text, not frontmatter


def parse_header(header: str) -> dict[str, Any]:
    if not header:
        return {}
    data = yaml.safe_load(header[4 : -4 if header.endswith("---") else -5])
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError("frontmatter is not a mapping")
    return data


def _scalar(value: Any) -> str:
    text = str(value)
    if _PLAIN.match(text) and text.strip() == text and ": " not in text:
        return text
    return json.dumps(text, ensure_ascii=False)  # a JSON string is a valid YAML scalar


def _line(key: str, value: Any) -> str:
    if isinstance(value, list):
        return f"{key}: [" + ", ".join(_scalar(v) for v in value) + "]"
    return f"{key}: {_scalar(value)}"


def edit_header(header: str, changes: dict[str, Any]) -> str:
    """Apply `changes` (None removes a key) to a header, touching only those keys' lines."""
    if not header:
        added = [_line(k, v) for k, v in changes.items() if v is not None]
        return "---\n" + "".join(line + "\n" for line in added) + "---\n" if added else ""
    closing = "---" if header.endswith("\n---") else "---\n"
    inner = header[4 : len(header) - len(closing)].split("\n")
    if inner and inner[-1] == "":
        inner.pop()
    for key, value in changes.items():
        start = next(
            (i for i, ln in enumerate(inner) if re.match(rf"^{re.escape(key)}:(\s|$)", ln)), None
        )
        if start is None:
            if value is not None:
                inner.append(_line(key, value))
            continue
        end = start + 1  # the key's block: following indented lines or block-list items
        while end < len(inner) and (inner[end][:1] in (" ", "\t") or inner[end].startswith("- ")):
            end += 1
        inner[start:end] = [] if value is None else [_line(key, value)]
    return "---\n" + "".join(line + "\n" for line in inner) + closing


def planned_changes(meta: dict[str, Any], proposal: dict[str, Any]) -> dict[str, Any]:
    """Which managed keys change, given current frontmatter and a proposal's properties.

    `project`/`area` follow the proposal exactly (the folder decides them), so a stale one is
    removed. Tags are merged: existing tags are kept and new ones appended.
    """
    out: dict[str, Any] = {}
    for key in ("type", "status"):
        if proposal.get(key) is not None and proposal[key] != meta.get(key):
            out[key] = proposal[key]
    for key in ("project", "area"):
        new = proposal.get(key)
        if new != meta.get(key) and not (new is None and key not in meta):
            out[key] = new
    old_tags = as_tags(meta.get("tags"))
    merged = merge_tags(old_tags, proposal.get("tags") or [])
    if merged != old_tags:
        out["tags"] = merged
    return out


def as_tags(value: Any) -> list[str]:
    """A note's `tags` property as a list, whether it was a list, one string or missing."""
    if not value:
        return []
    return [value] if isinstance(value, str) else [str(t) for t in value]


def merge_tags(existing: list[str], proposed: list[str]) -> list[str]:
    """Existing tags are always kept (never drop what the owner wrote); new ones are appended."""
    return existing + [t for t in proposed if t not in existing]


# ---- appended links -----------------------------------------------------------

_LINK = re.compile(r"\[\[([^\]|#]+)")
_H2 = re.compile(r"^##\s+(.+?)\s*$")


def linked_targets(body: str) -> set[str]:
    """Wikilink targets already in a body, lowercased (`[[A|alias]]` and `[[A#h]]` count as A)."""
    return {m.strip().lower() for m in _LINK.findall(body)}


def link_targets(vault: Vault, paths: list[str]) -> list[str]:
    """Resolve all links against one fresh inventory, including newly ambiguous names."""
    if not paths:
        return []
    counts = Counter(p.stem for p in vault.iter_notes())
    return [
        Path(rel).stem if counts[Path(rel).stem] <= 1 else rel.removesuffix(".md") for rel in paths
    ]


def link_target(vault: Vault, rel: str) -> str:
    """How to write a link to `rel`: the file name, or the path when the name is not unique."""
    return link_targets(vault, [rel])[0]


def glob_escape(text: str) -> str:
    return re.sub(r"([*?\[])", r"[\1]", text)


def links_block(body: str, targets: list[str]) -> str:
    """Text to append so `body` ends with a `## Related` list holding `targets` (new ones only)."""
    have = linked_targets(body)
    new = [t for t in dict.fromkeys(targets) if t.lower() not in have]
    if not new:
        return ""
    lines = "".join(f"- [[{t}]]\n" for t in new)
    lead = "\n" if body and not body.endswith("\n") else ""
    last_h2, fenced = None, False
    for line in body.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        elif not fenced and (m := _H2.match(line)):
            last_h2 = m.group(1)
    if last_h2 is not None and last_h2.lower() == "related":
        return lead + lines  # the note already ends with a Related section: extend it
    gap = "\n" if body.strip() else ""
    return lead + gap + "## Related\n\n" + lines


def _original(body: str, entry: dict[str, Any]) -> str | None:
    """The body as it was before apply, if `body` is exactly what apply wrote; else None."""
    appended = entry.get("appended", "")
    if appended and not body.endswith(appended):
        return None
    original = body[: len(body) - len(appended)] if appended else body
    return original if sha256(original) == entry["body_sha256"] else None


# ---- the undo log -------------------------------------------------------------


@dataclass
class UndoLog:
    path: Path

    @classmethod
    def for_vault(cls, vault: Vault) -> "UndoLog":
        return cls(vault.root / STATE_DIR / LOG_NAME)

    def append(self, record: dict[str, Any]) -> None:
        _mkdir(self.path.parent, parents=True)
        # A torn tail is retained verbatim in a separate evidence file before resuming appends.
        self.records()
        with _parent(self.path) as fd:
            flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW
            file_fd = _open_shared(self.path.name, flags, dir_fd=fd)
            if os.fstat(file_fd).st_nlink != 1:
                os.close(file_fd)
                raise ApplyError("undo log has multiple hard links; use a private state file")
            os.fchmod(file_fd, 0o600)
            with os.fdopen(file_fd, "r+b") as fh:
                data = fh.read()
                if data and not data.endswith(b"\n"):
                    tail = data.rsplit(b"\n", 1)[-1]
                    try:
                        json.loads(tail)
                    except (ValueError, UnicodeDecodeError):
                        evidence = self.path.with_name(f"undo-torn-{uuid.uuid4().hex}.json")
                        _write_new(evidence, tail)
                        fh.seek(len(data) - len(tail))
                        fh.truncate()
                    else:
                        fh.write(b"\n")
                fh.seek(0, os.SEEK_END)
                fh.write((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))
                fh.flush()
                os.fsync(fh.fileno())
            os.fsync(fd)

    def records(self) -> list[dict[str, Any]]:
        try:
            data = _read_bytes(self.path)
        except FileNotFoundError:
            return []
        lines = data.splitlines()
        records = []
        for n, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("expected an object")
                if "id" in record and not all(
                    k in record
                    for k in (
                        "src",
                        "dst",
                        "old_header",
                        "new_header",
                        "body_sha256",
                        "created_dirs",
                        "batch",
                    )
                ):
                    raise ValueError("incomplete apply record")
                for key in (
                    "id",
                    "undo",
                    "src",
                    "dst",
                    "old_header",
                    "new_header",
                    "body_sha256",
                    "batch",
                    "appended",
                    "recovery",
                    "recovery_for",
                ):
                    if key in record and not isinstance(record[key], str):
                        raise ValueError(f"invalid {key}")
                if "created_dirs" in record and (
                    not isinstance(record["created_dirs"], list)
                    or not all(isinstance(p, str) for p in record["created_dirs"])
                ):
                    raise ValueError("invalid created_dirs")
                if "mode" in record and (
                    type(record["mode"]) is not int or not 0 <= record["mode"] <= 0o777
                ):
                    raise ValueError("invalid mode")
                records.append(record)
            except (ValueError, TypeError) as exc:
                if (
                    isinstance(exc, (json.JSONDecodeError, UnicodeDecodeError))
                    and n == len(lines) - 1
                    and not data.endswith(b"\n")
                ):
                    warnings.warn(
                        "Incomplete undo-log tail preserved; earlier history is available",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    break
                raise ApplyError(
                    f"Corrupt undo log at line {n + 1}; preserve it and repair a copy"
                ) from exc
        return records

    def visible(self, vault: Vault) -> list[dict[str, Any]]:
        """Filter the presentation of history without altering recovery records."""
        records = self.records()
        hidden = {
            r["id"]
            for r in records
            if "id" in r and any(vault.is_excluded(vault.root / r[k]) for k in ("src", "dst"))
        }
        return [r for r in records if r.get("id", r.get("undo")) not in hidden]

    def applied(self) -> list[dict[str, Any]]:
        """Apply entries not yet undone, oldest first."""
        records = self.records()
        undone = {r["undo"] for r in records if "undo" in r}
        return [r for r in records if "id" in r and r["id"] not in undone]


# ---- apply and undo -------------------------------------------------------------


@contextmanager
def _parent(path: Path) -> Iterator[int]:
    """Pin each directory without following links; mutations use the final directory fd."""
    fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in path.absolute().parent.parts[1:]:
            new = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = new
        yield fd
    finally:
        os.close(fd)


def _mkdir(path: Path, *, parents: bool = False) -> None:
    if parents:
        # Traverse existing ancestors without following links, creating one component at a time.
        current = Path(path.absolute().anchor)
        for part in path.absolute().parts[1:]:
            current /= part
            _mkdir(current)
        return
    with _parent(path) as fd:
        try:
            os.mkdir(path.name, 0o700, dir_fd=fd)
        except FileExistsError:
            child = os.open(path.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(child)
        os.fsync(fd)


def _open_shared(name: str, flags: int, *, dir_fd: int) -> int:
    """`os.open` with O_CREAT of a file other threads or processes may be creating at once.

    macOS can fail one of several simultaneous create-opens of the same new file with ENOENT, though
    the directory is intact and the file exists a moment later (seen when home and the Inbox page
    open the ledger together on first run). Retry while the pinned directory still exists; the
    retry uses the same directory descriptor and flags, so it cannot follow a link or escape.
    """
    for attempt in range(_CREATE_RETRIES):
        try:
            return os.open(name, flags, 0o600, dir_fd=dir_fd)
        except FileNotFoundError:
            if attempt == _CREATE_RETRIES - 1 or os.fstat(dir_fd).st_nlink == 0:
                raise  # out of retries, or the directory itself was removed
            time.sleep(0.001 * (attempt + 1))
    raise AssertionError("unreachable")


_CREATE_RETRIES = 5


def prepare_state_file(path: Path) -> None:
    """Create or tighten a private state file without following filesystem links."""
    _mkdir(path.parent, parents=True)
    with _parent(path) as fd:
        if path.parent.name == STATE_DIR:
            os.fchmod(fd, 0o700)
        file_fd = _open_shared(path.name, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, dir_fd=fd)
        try:
            if os.fstat(file_fd).st_nlink != 1:
                raise ApplyError("state file has multiple hard links")
            os.fchmod(file_fd, 0o600)
        finally:
            os.close(file_fd)


# A mandatory-access-control label, present on every file under SELinux and inherited from the
# directory like any new file's; it grants no discretionary access, so it is not refused.
_IGNORED_XATTRS = frozenset({"security.selinux"})


def _access_xattrs(fd: int) -> list[str]:
    """Extended attributes (including POSIX ACLs) that could change who can access a file.

    `os.listxattr` exists only on Linux; elsewhere ACLs cannot be inspected from the standard
    library and this returns nothing (documented in the README)."""
    if not hasattr(os, "listxattr"):
        return []
    return [name for name in os.listxattr(fd) if name not in _IGNORED_XATTRS]


def append_state(path: Path, line: str) -> None:
    """Append one line to a private state file without following links or widening its mode."""
    prepare_state_file(path)
    with _parent(path) as fd:
        file_fd = os.open(path.name, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW, dir_fd=fd)
        with os.fdopen(file_fd, "a", encoding="utf-8") as fh:
            fh.write(line if line.endswith("\n") else line + "\n")


def write_state(path: Path, text: str) -> None:
    """Replace a private state file (under `.librarian/`) without following links."""
    _mkdir(path.parent, parents=True)
    with _parent(path) as fd:
        try:
            os.unlink(path.name, dir_fd=fd)
        except FileNotFoundError:
            pass
    _write_new(path, text)


def _read(path: Path) -> str:
    return _read_bytes(path).decode("utf-8")


def _read_bytes(path: Path) -> bytes:
    with _parent(path) as fd:
        file_fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd)
        with os.fdopen(file_fd, "rb") as fh:
            return fh.read()


def _write_new(path: Path, text: str | bytes, mode: int = 0o600) -> None:
    """Exclusive private temporary inode, durable bytes, then no-overwrite publication."""
    with _parent(path) as fd:
        name = f".librarian-{uuid.uuid4().hex}.tmp"
        file_fd = os.open(
            name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=fd
        )
        try:
            with os.fdopen(file_fd, "wb") as fh:
                fh.write(text.encode("utf-8") if isinstance(text, str) else text)
                fh.flush()
                os.fchown(fh.fileno(), -1, os.getgid())
                os.fchmod(fh.fileno(), mode)
                if _access_xattrs(fh.fileno()):
                    raise ApplyError("destination adds ACLs or extended attributes; edit by hand")
                os.fsync(fh.fileno())
            os.link(name, path.name, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
            os.fsync(fd)
        finally:
            os.unlink(name, dir_fd=fd)
            os.fsync(fd)


def _replace(path: Path, text: str, mode: int = 0o600) -> None:
    # Callers first retain the displaced inode in recovery; publication must never overwrite.
    _write_new(path, text, mode)


def _retain(path: Path, backup: Path) -> None:
    """Atomically capture the current inode, including editor saves since our initial read.

    Keep it indefinitely: open editor descriptors may still write this inode after commit.
    """
    # Reserve an exclusive private directory so an existing recovery file is never replaced.
    _mkdir(backup.parent.parent, parents=True)
    with _parent(backup.parent) as fd:
        os.mkdir(backup.parent.name, 0o700, dir_fd=fd)
        os.fsync(fd)
    with _parent(path) as source_fd, _parent(backup) as backup_fd:
        os.rename(path.name, backup.name, src_dir_fd=source_fd, dst_dir_fd=backup_fd)
        captured = os.open(backup.name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=backup_fd)
        try:
            os.fsync(captured)
        finally:
            os.close(captured)
        os.fsync(backup_fd)
        os.fsync(source_fd)


def _valid_recovery(vault: Vault, path: Path) -> bool:
    base = vault.root / STATE_DIR / "recovery"
    return ".." not in path.parts and (path.parent == base or path.parent.parent == base)


def _restore_link(backup: Path, path: Path) -> None:
    """Restore a captured inode without overwriting a new editor save or changing its metadata."""
    with _parent(backup) as backup_fd, _parent(path) as source_fd:
        os.link(
            backup.name,
            path.name,
            src_dir_fd=backup_fd,
            dst_dir_fd=source_fd,
            follow_symlinks=False,
        )
        os.fsync(source_fd)


def _note_mode(path: Path) -> int:
    with _parent(path) as fd:
        note_fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd)
        try:
            info = os.fstat(note_fd)
            if (
                info.st_uid != os.getuid()
                or info.st_gid != os.getgid()
                or _access_xattrs(note_fd)
                or info.st_mode & 0o7000
            ):
                raise ApplyError(
                    "note has another owner, ACLs or extended attributes; edit by hand"
                )
            return S_IMODE(info.st_mode)
        finally:
            os.close(note_fd)


def _serialized(fn):
    @functools.wraps(fn)
    def locked(vault, *args, **kwargs):
        state = vault.root / STATE_DIR
        _mkdir(state, parents=True)
        with _parent(state / "writer.lock") as fd:
            os.fchmod(fd, 0o700)
            lock = _open_shared("writer.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, dir_fd=fd)
            try:
                fcntl.flock(lock, fcntl.LOCK_EX)
                return fn(vault, *args, **kwargs)
            finally:
                os.close(lock)

    return locked


def _checked(vault: Vault, rel: str) -> Path:
    p = Path(rel)
    if p.is_absolute() or ".." in p.parts:
        raise ApplyError(f"path escapes the vault or is unsafe: {rel}")
    try:
        result = vault.resolve(rel)
        # Refuse internal symlinks too: permission and mutation targets must be unambiguous.
        lexical = vault.root / rel
        for parent in (lexical, *lexical.parents):
            if parent == vault.root:
                break
            if parent.is_symlink():
                raise ApplyError(f"symlink in mutation path: {rel}")
        return result
    except VaultPathError as exc:
        raise ApplyError(str(exc)) from exc


@_serialized
def apply_change(
    vault: Vault,
    src: str,
    dest_folder: str,
    changes: dict[str, Any],
    *,
    expected_sha: str,
    batch: str,
    links: list[str] | None = None,
    log: UndoLog | None = None,
    ledger_how: str | None = None,
) -> dict[str, Any]:
    """Move one note, edit its frontmatter, append links. Returns the undo entry or raises.

    `ledger_how` records the note in the ledger with that state (default: `applied`, or
    `in-place` when it stays put) and remembers its earlier state, which undo puts back."""
    log = log or UndoLog.for_vault(vault)
    try:
        src_path = _checked(vault, src)
        dst_dir = _checked(vault, dest_folder)
    except VaultPathError as exc:
        raise ApplyError(str(exc)) from exc
    if not src_path.is_file():
        raise ApplyError(f"{src} no longer exists")
    text = _read(src_path)
    mode = _note_mode(src_path)
    if "\r" in text:
        raise ApplyError(f"{src} has unsupported carriage-return line endings; edit it by hand")
    if sha256(text) != expected_sha:
        raise ApplyError(f"{src} changed since it was proposed; propose it again")
    header, body = split_header(text)
    try:
        old_meta = parse_header(header)
    except (yaml.YAMLError, ValueError) as exc:
        raise ApplyError(f"{src} has unreadable frontmatter ({exc}); fix it by hand") from exc

    new_header = edit_header(header, changes)
    appended = links_block(body, links or [])
    new_body = body + appended  # the original body stays a byte-identical prefix
    expected = {k: v for k, v in {**old_meta, **changes}.items() if v is not None}
    if parse_header(new_header) != expected:  # the text edit must mean exactly the planned change
        raise ApplyError(f"frontmatter edit for {src} did not round-trip; nothing written")

    dst_path = dst_dir / src_path.name
    if dst_dir.exists() and not dst_dir.is_dir():
        raise ApplyError(f"{dest_folder} is a file, not a folder")
    if dst_path != src_path and dst_path.exists():
        raise ApplyError(f"{vault.rel(dst_path)} already exists; not overwriting")
    created: list[str] = []  # outermost first; undo removes them innermost first, if empty
    missing = dst_dir
    while not missing.exists():
        if missing == vault.root:
            raise ApplyError(f"{dest_folder}: the vault itself is missing")
        created.insert(0, vault.rel(missing))
        missing = missing.parent
    if not missing.is_dir():
        raise ApplyError(f"{vault.rel(missing)} is a file, not a folder")

    entry = {
        "id": uuid.uuid4().hex,
        "batch": batch,
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "src": vault.rel(src_path),
        "dst": vault.rel(dst_path),
        "old_header": header,
        "new_header": new_header,
        "body_sha256": sha256(body),
        "appended": appended,
        "created_dirs": created,
        "mode": mode,
        "original_text": text,
    }
    entry["recovery"] = f"{STATE_DIR}/recovery/{entry['id']}/original"
    if ledger_how:
        entry["ledger"] = {"how": ledger_how, "before": _ledger_state(vault, entry["src"])}
    log.append(entry)  # persist intent and original bytes before capture/publication
    for rel in created:
        _mkdir(_checked(vault, rel))
    src_path = _checked(vault, src)
    dst_path = _checked(vault, entry["dst"])
    backup = vault.root / entry["recovery"]
    _retain(src_path, backup)
    captured = _read(backup)
    try:
        mode &= _note_mode(backup)
    except ApplyError:
        if not src_path.exists():
            _restore_link(backup, src_path)
        raise
    if captured != text:
        # Put the later save back if the path remains free; the captured inode is also retained.
        if not src_path.exists():
            _restore_link(backup, src_path)
        raise ApplyError(f"{src} changed during apply; later save retained in {entry['recovery']}")
    if dst_path == src_path:
        _replace(src_path, new_header + new_body, mode)
    else:
        _write_new(dst_path, new_header + new_body, mode)
    if _read(backup) != text:
        raise ApplyError(f"{src} changed during publication; retained in {entry['recovery']}")
    _ledger(vault, entry["dst"], ledger_how or ("in-place" if dst_path == src_path else "applied"))
    return entry


def _ledger(vault: Vault, rel: str, how: str | None) -> None:
    """Note in the ledger that we filed or vetted `rel` (or, with how=None, that we no longer
    have). Bookkeeping only: if it fails, the note is reviewed again later; nothing is lost."""
    from vault_librarian.ledger import Ledger  # the ledger imports this module

    try:
        if how is None:
            Ledger.for_vault(vault).forget(rel)
        else:
            Ledger.for_vault(vault).record(rel, how)
    except Exception:  # noqa: BLE001
        pass


def _ledger_state(vault: Vault, rel: str) -> str | None:
    """The note's ledger state, or None (also when the ledger cannot be read)."""
    from vault_librarian.ledger import Ledger  # the ledger imports this module

    try:
        return Ledger.for_vault(vault).how(rel)
    except Exception:  # noqa: BLE001
        return None


def _complete_undo(vault: Vault, entry: dict[str, Any], log: UndoLog) -> None:
    """Finish normal and resumed undo with the same cleanup and ledger bookkeeping."""
    _remove_empty_dirs(vault, entry)
    log.append({"undo": entry["id"], "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
    before = entry.get("ledger", {}).get("before")
    if before:
        _ledger(vault, entry["src"], before)
    else:
        _ledger(vault, entry["dst"], None)


@_serialized
def undo_entry(vault: Vault, entry: dict[str, Any], log: UndoLog | None = None) -> None:
    """Restore one applied change; refuse conflicts and keep retained versions for recovery."""
    log = log or UndoLog.for_vault(vault)
    src, dst = _checked(vault, entry["src"]), _checked(vault, entry["dst"])
    for rel in entry["created_dirs"]:
        _checked(vault, rel)
    # Resume an interrupted undo from its retained destination (including later body edits).
    pending = [r for r in log.records() if r.get("recovery_for") == entry["id"]]
    if pending:
        retained = vault.root / pending[-1]["recovery"]
        if not _valid_recovery(vault, retained):
            raise ApplyError("unsafe recovery path")
        retained_mode = 0o600
        try:
            retained_text = _read(retained)
            retained_mode = _note_mode(retained)
        except FileNotFoundError:
            retained_text = None
        if retained_text is not None and (not dst.exists() or src == dst):
            h, b = split_header(retained_text)
            appended = entry.get("appended", "")
            if h != entry["new_header"] or (appended and not b.endswith(appended)):
                raise ApplyError("retained undo version changed; recover it by hand")
            restored = entry["old_header"] + (b[: -len(appended)] if appended else b)
            if src.exists():
                if _read(src) != restored:
                    if src == dst:
                        retained_text = (
                            None  # publication did not start; use the current note below
                        )
                    else:
                        raise ApplyError("original path occupied; retained undo version preserved")
            else:
                _write_new(src, restored, retained_mode & entry.get("mode", retained_mode))
            if retained_text is not None:
                _complete_undo(vault, entry, log)
                return
    # An interrupted capture/publication can leave only the retained original.
    if not src.exists() and not dst.exists() and entry.get("recovery"):
        recovery = vault.root / entry["recovery"]
        if not _valid_recovery(vault, recovery):
            raise ApplyError("unsafe recovery path")
        try:
            original = _read(recovery)
            recovery_mode = _note_mode(recovery)
        except FileNotFoundError:
            original = entry["original_text"]
            recovery_mode = entry.get("mode", 0o600)
        _write_new(src, original, recovery_mode & entry.get("mode", recovery_mode))
    if src == dst and src.is_file():
        h, b = split_header(_read(src))
        if h == entry["old_header"] and sha256(b) == entry["body_sha256"]:
            _complete_undo(vault, entry, log)
            return
    if not dst.is_file():
        if src.is_file():
            old_header, old_body = split_header(_read(src))
            if old_header == entry["old_header"] and sha256(old_body) == entry["body_sha256"]:
                _complete_undo(vault, entry, log)
                return
        raise ApplyError(f"{entry['dst']} is gone; cannot undo {entry['id']}")
    current = _read(dst)
    header, body = split_header(current)
    if src != dst and src.exists():
        src_body = split_header(_read(src))[1]
        ours = header == entry["new_header"] and _original(body, entry) is not None
        if ours and sha256(src_body) == entry["body_sha256"]:
            backup = vault.root / STATE_DIR / "recovery" / uuid.uuid4().hex / "original"
            log.append(
                {"recovery_for": entry["id"], "recovery": backup.relative_to(vault.root).as_posix()}
            )
            _retain(dst, backup)
            if _read(backup) != current:
                if not dst.exists():
                    _restore_link(backup, dst)
                raise ApplyError("destination changed during undo; captured version retained")
            _complete_undo(vault, entry, log)
            return
        raise ApplyError(f"{entry['src']} is occupied by another note; not overwriting")
    if header != entry["new_header"]:
        raise ApplyError(f"{entry['dst']}: frontmatter was edited after apply; undo it by hand")
    appended = entry.get("appended", "")
    if appended and not body.endswith(appended):
        raise ApplyError(
            f"{entry['dst']}: the appended links were edited after apply; undo by hand"
        )
    body = body[: len(body) - len(appended)] if appended else body  # body edits above it are kept
    current_mode = _note_mode(dst)
    mode = current_mode & entry.get("mode", current_mode)
    backup = vault.root / STATE_DIR / "recovery" / uuid.uuid4().hex / "original"
    log.append({"recovery_for": entry["id"], "recovery": backup.relative_to(vault.root).as_posix()})
    _retain(dst, backup)
    if _read(backup) != current or _note_mode(backup) != current_mode:
        if not dst.exists():
            _restore_link(backup, dst)
        raise ApplyError(f"{entry['dst']} changed during undo; retained in {backup.name}")
    if src == dst:
        _replace(dst, entry["old_header"] + body, mode)
    else:
        _write_new(src, entry["old_header"] + body, mode)
    if _read(backup) != current:
        raise ApplyError(f"note changed during undo publication; retained in {backup.name}")
    _complete_undo(vault, entry, log)


def _remove_empty_dirs(vault: Vault, entry: dict[str, Any]) -> None:
    for rel in reversed(entry["created_dirs"]):
        d = _checked(vault, rel)
        if d.is_dir():
            with _parent(d) as fd:
                try:
                    os.rmdir(d.name, dir_fd=fd)
                    os.fsync(fd)
                except OSError as exc:
                    if exc.errno not in (errno.ENOTEMPTY, errno.ENOENT):
                        raise


def undo(
    vault: Vault, *, last: int | None = None, batch: str | None = None
) -> list[tuple[dict[str, Any], str | None]]:
    """Undo the newest `last` entries, or a whole batch, newest first. Returns (entry, error)."""
    entries = UndoLog.for_vault(vault).applied()
    if batch is not None:
        entries = [e for e in entries if e["batch"] == batch]
    elif last is not None:
        entries = entries[-last:] if last > 0 else []
    return undo_entries(vault, [e["id"] for e in entries])


def undo_entries(vault: Vault, ids: list[str]) -> list[tuple[dict[str, Any], str | None]]:
    """Undo the chosen entries, newest first (a later change to the same note goes first).
    Ids already undone or unknown are left out. Returns (entry, error) per entry tried."""
    log = UndoLog.for_vault(vault)
    wanted = set(ids)
    out: list[tuple[dict[str, Any], str | None]] = []
    for entry in reversed(log.applied()):
        if entry["id"] not in wanted:
            continue
        try:
            undo_entry(vault, entry, log)
            out.append((entry, None))
        except ApplyError as exc:
            out.append((entry, str(exc)))
    return out
