"""The only code that changes vault files: apply one approved proposal, undo it, log both.

Rules:
- Frontmatter is edited line by line; only the keys being changed are touched.
- Everything after the closing `---` is copied byte for byte. Bodies are never rewritten; the one
  exception is a `## Related` link list appended at the end, recorded so undo can remove it.
- Every apply is logged before any file changes; undo restores the old header and location.
- Never overwrite a file or delete a note: a move removes the source only once the copy exists.
"""

import hashlib
import json
import os
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from vault_librarian.vault import Vault, VaultPathError

STATE_DIR = ".librarian"
LOG_NAME = "undo.jsonl"
# Keys the librarian may set. Anything else in a note's frontmatter is left exactly as it is.
MANAGED_KEYS = ("type", "project", "area", "status", "tags")
_PLAIN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _./-]*$")


class ApplyError(RuntimeError):
    """The change was refused; nothing was written."""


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


def link_target(vault: Vault, rel: str) -> str:
    """How to write a link to `rel`: the file name, or the path when the name is not unique."""
    stem = Path(rel).stem
    same = [
        p
        for p in vault.root.rglob(f"{glob_escape(stem)}.md")
        if not any(
            part in (".trash", ".obsidian", STATE_DIR) for part in p.relative_to(vault.root).parts
        )
    ]
    return stem if len(same) <= 1 else rel.removesuffix(".md")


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
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def records(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]

    def applied(self) -> list[dict[str, Any]]:
        """Apply entries not yet undone, oldest first."""
        records = self.records()
        undone = {r["undo"] for r in records if "undo" in r}
        return [r for r in records if "id" in r and r["id"] not in undone]


# ---- apply and undo -------------------------------------------------------------


def _write_new(path: Path, text: str) -> None:
    """Create `path` with `text`; fail if it already exists (never overwrite)."""
    tmp = path.with_name(f".{path.name}.librarian-tmp")
    tmp.write_text(text, encoding="utf-8")
    try:
        os.link(tmp, path)  # atomic, and raises FileExistsError instead of overwriting
    finally:
        tmp.unlink()


def _replace(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.librarian-tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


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
        src_path = vault.resolve(src)
        dst_dir = vault.resolve(dest_folder.strip("/"))
    except VaultPathError as exc:
        raise ApplyError(str(exc)) from exc
    if not src_path.is_file():
        raise ApplyError(f"{src} no longer exists")
    text = src_path.read_text(encoding="utf-8")
    if sha256(text) != expected_sha:
        raise ApplyError(f"{src} changed since it was proposed; propose it again")
    if "\r\n" in text[:4096] and text.startswith("---"):
        raise ApplyError(f"{src} has Windows line endings in its frontmatter; edit it by hand")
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
        "id": uuid.uuid4().hex[:12],
        "batch": batch,
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "src": vault.rel(src_path),
        "dst": vault.rel(dst_path),
        "old_header": header,
        "new_header": new_header,
        "body_sha256": sha256(body),
        "appended": appended,
        "created_dirs": created,
    }
    if ledger_how:
        entry["ledger"] = {"how": ledger_how, "before": _ledger_state(vault, entry["src"])}
    log.append(entry)  # logged before anything changes, so a crash is always recoverable
    for rel in created:
        (vault.root / rel).mkdir()
    if dst_path == src_path:
        _replace(src_path, new_header + new_body)
    else:
        _write_new(dst_path, new_header + new_body)
        src_path.unlink()
    _ledger(vault, entry["dst"],
            ledger_how or ("in-place" if dst_path == src_path else "applied"))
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


def undo_entry(vault: Vault, entry: dict[str, Any], log: UndoLog | None = None) -> None:
    """Restore one applied change. Raises ApplyError (and changes nothing) if it is unsafe."""
    log = log or UndoLog.for_vault(vault)
    src, dst = vault.root / entry["src"], vault.root / entry["dst"]
    if not dst.is_file():
        if src.is_file():
            old_header, old_body = split_header(src.read_text(encoding="utf-8"))
            if old_header == entry["old_header"] and sha256(old_body) == entry["body_sha256"]:
                _remove_empty_dirs(vault, entry)  # the apply crashed before writing anything
                log.append({"undo": entry["id"], "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
                return
        raise ApplyError(f"{entry['dst']} is gone; cannot undo {entry['id']}")
    header, body = split_header(dst.read_text(encoding="utf-8"))
    if src != dst and src.exists():
        src_body = split_header(src.read_text(encoding="utf-8"))[1]
        ours = header == entry["new_header"] and _original(body, entry) is not None
        if ours and sha256(src_body) == entry["body_sha256"]:
            dst.unlink()  # the apply crashed after copying; the original is still in place
            log.append({"undo": entry["id"], "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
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
    if src == dst:
        _replace(dst, entry["old_header"] + body)
    else:
        _write_new(src, entry["old_header"] + body)
        dst.unlink()
    _remove_empty_dirs(vault, entry)
    log.append({"undo": entry["id"], "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
    before = entry.get("ledger", {}).get("before")
    if before:  # e.g. an audit fix: the note goes back to the state it had (`baseline`)
        _ledger(vault, entry["src"], before)
    else:
        _ledger(vault, entry["dst"], None)  # not vetted any more: reviewed again if it is filed


def _remove_empty_dirs(vault: Vault, entry: dict[str, Any]) -> None:
    for rel in reversed(entry["created_dirs"]):
        d = vault.root / rel
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()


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
