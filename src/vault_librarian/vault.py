"""Read-only vault access: path safety, exclusions, frontmatter parsing.

Nothing in this module writes to disk; the single write path is `writer.py`.
"""

import os
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import frontmatter

# Locations of the rule documents, relative to the vault root.
# The agent reads its rules from these at runtime rather than hard-coding them.
CONVENTION_FILES = (
    "Resources/Vault/Vault conventions.md",
    "Resources/Vault/note structure.md",
)
INBOX = "Inbox"


DEFAULT_EXCLUDES = (".obsidian", ".trash", "Attachments", ".librarian")


def validate_exclusion(value: str) -> str:
    """Bare names match anywhere; slash-separated paths name a vault-rooted subtree."""
    if (
        not value
        or value.startswith("/")
        or "\\" in value
        or any(part in ("", ".", "..") for part in value.split("/"))
    ):
        raise ValueError(f"invalid excluded folder: {value!r}; use a vault-relative folder")
    return value


class VaultPathError(ValueError):
    """A path escaped the vault root or points into an excluded folder."""


@dataclass(frozen=True)
class Note:
    path: str  # relative to the vault root, posix style
    meta: dict[str, Any]
    body: str
    parse_error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def title(self) -> str:
        for line in self.body.splitlines():
            if line.startswith("# "):
                return line[2:].strip()
        return Path(self.path).stem

    def summary(self) -> dict[str, Any]:
        """Small, JSON-friendly view for listings. Never includes the body."""
        return {
            "path": self.path,
            "title": self.title,
            "type": _s(self.meta.get("type")),
            "project": _s(self.meta.get("project")),
            "area": _s(self.meta.get("area")),
            "status": _s(self.meta.get("status")),
            "has_frontmatter": bool(self.meta),
        }


def _fold(name: str) -> str:
    return unicodedata.normalize("NFC", name).casefold()


def _s(value: Any) -> str | None:
    return None if value is None else str(value)


class Vault:
    def __init__(self, root: Path, excludes: tuple[str, ...] = ()) -> None:
        self.root = Path(root).expanduser().resolve()
        self.excludes = frozenset(validate_exclusion(e) for e in (*DEFAULT_EXCLUDES, *excludes))
        # Matched case- and normalization-insensitively: on case-insensitive filesystems (macOS by
        # default) `private/x.md` opens `Private/x.md`, so an exact match would let it through.
        self._bare = frozenset(_fold(e) for e in self.excludes if "/" not in e)
        self._trees = frozenset(
            tuple(_fold(p) for p in e.split("/")) for e in self.excludes if "/" in e
        )
        self._inventory: ContextVar[tuple[list[Path], list[Path]] | None] = ContextVar(
            "inventory", default=None
        )
        self._held_out: set[str] = set()  # rel paths hidden from every read (used by the eval)

    # ---- path safety -------------------------------------------------

    def resolve(self, path: str | Path) -> Path:
        """Absolute path for a vault-relative (or absolute) path, or raise VaultPathError."""
        p = Path(path)
        lexical = p if p.is_absolute() else self.root / p
        if self.is_excluded(lexical):
            raise VaultPathError(f"path is in an excluded folder or escapes the vault: {path}")
        try:
            candidate = lexical.resolve()
        except (OSError, RuntimeError) as exc:
            raise VaultPathError(f"cannot resolve path: {path}") from exc
        if not candidate.is_relative_to(self.root):
            raise VaultPathError(f"path escapes the vault: {path}")
        if self.is_excluded(candidate):
            raise VaultPathError(f"path is in an excluded folder: {path}")
        return candidate

    def is_excluded(self, path: Path) -> bool:
        try:
            for candidate in (path.absolute(), path.resolve()):
                if not candidate.is_relative_to(self.root):
                    return True
                parts = tuple(_fold(p) for p in candidate.relative_to(self.root).parts)
                if any(name in parts for name in self._bare) or any(
                    parts[: len(tree)] == tree for tree in self._trees
                ):
                    return True
        except (OSError, RuntimeError):
            return True
        return False

    def rel(self, path: Path) -> str:
        return path.resolve().relative_to(self.root).as_posix()

    def state_file(self, name: str) -> Path:
        """Reject existing state-directory, database and SQLite sidecar symlinks."""
        state = self.root / ".librarian"
        path = state / name
        if path.parent != state:
            raise VaultPathError("state filenames must be direct children of .librarian")
        for candidate in (
            state,
            path,
            Path(str(path) + "-wal"),
            Path(str(path) + "-shm"),
            Path(str(path) + "-journal"),
        ):
            if candidate.is_symlink():
                raise VaultPathError(f"symlink in librarian state: {candidate.name}")
        return path

    # ---- reading -----------------------------------------------------

    @contextmanager
    def held_out(self, path: str | Path) -> Iterator[None]:
        """Hide one note from listings and reads, so an eval cannot look up its own answer."""
        rel = self.rel(self.resolve(path))
        self._held_out.add(rel)
        try:
            yield
        finally:
            self._held_out.discard(rel)

    @property
    def held_out_paths(self) -> frozenset[str]:
        return frozenset(self._held_out)

    @contextmanager
    def inventory(self) -> Iterator[None]:
        """Share a single directory walk within one read-only refresh, local to this task."""
        if self._inventory.get() is not None:
            yield
            return
        dirs: list[Path] = []
        notes = list(self._walk(self.root, dirs))
        token = self._inventory.set((notes, dirs))
        try:
            yield
        finally:
            self._inventory.reset(token)

    def iter_notes(self, folder: str = "") -> Iterator[Path]:
        """Markdown files under `folder`, skipping excluded folders. Sorted for stable output."""
        base = self.resolve(folder) if folder else self.root
        cached = self._inventory.get()
        if cached is not None:
            for p in cached[0]:
                if p.is_relative_to(base) and (
                    not self._held_out or self.rel(p) not in self._held_out
                ):
                    yield p
            return
        yield from self._walk(base)

    def _walk(self, base: Path, folders: list[Path] | None = None) -> Iterator[Path]:
        if not base.is_dir():
            return
        for directory, dirs, files in os.walk(base, followlinks=False):
            dirs[:] = sorted(
                d
                for d in dirs
                if not self.is_excluded(Path(directory) / d)
                and not (Path(directory) / d).is_symlink()
            )
            if folders is not None:
                folders.extend(Path(directory) / name for name in dirs)
            for name in sorted(files):
                p = Path(directory) / name
                if (
                    p.suffix == ".md"
                    and not self.is_excluded(p)
                    and (not self._held_out or self.rel(p) not in self._held_out)
                ):
                    yield p

    def iter_dirs(self) -> Iterator[Path]:
        """Enumerate permitted directories without traversing symlinks or private subtrees."""
        cached = self._inventory.get()
        if cached is not None:
            yield from cached[1]
            return
        for directory, dirs, _ in os.walk(self.root, followlinks=False):
            dirs[:] = sorted(
                d
                for d in dirs
                if not self.is_excluded(Path(directory) / d)
                and not (Path(directory) / d).is_symlink()
            )
            for name in dirs:
                yield Path(directory) / name

    def read_note(self, path: str | Path) -> Note:
        return self.read_source(path)[1]

    def read_source(self, path: str | Path) -> tuple[str, Note]:
        p = self.resolve(path)
        if not p.is_file() or self.rel(p) in self._held_out:
            raise FileNotFoundError(f"no such note: {path}")
        text = p.read_text(encoding="utf-8")
        return text, self.parse(self.rel(p), text)

    @staticmethod
    def parse(rel: str, text: str) -> Note:
        try:
            post = frontmatter.loads(text)
            return Note(rel, dict(post.metadata), post.content)
        except Exception as exc:  # malformed YAML: keep the note readable, flag it
            return Note(rel, {}, text, parse_error=f"{type(exc).__name__}: {exc}")

    def list_notes(self, folder: str = "", limit: int = 200) -> list[Note]:
        notes: list[Note] = []
        for p in self.iter_notes(folder):
            notes.append(self.read_note(p))
            if len(notes) >= limit:
                break
        return notes

    def inbox(self) -> list[Note]:
        if self.is_excluded(self.root / INBOX):
            return []
        return [self.read_note(p) for p in self.iter_notes(INBOX)]

    def conventions(self) -> str:
        """The vault's own rule documents, concatenated. Missing files are reported inline."""
        parts = []
        for rel in CONVENTION_FILES:
            p = self.resolve(rel)
            if p.is_file():
                parts.append(f"<!-- {rel} -->\n{p.read_text(encoding='utf-8')}")
            else:
                parts.append(f"<!-- {rel}: NOT FOUND -->")
        return "\n\n".join(parts)
