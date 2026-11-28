"""Read-only vault access: path safety, exclusions, frontmatter parsing.

Nothing in this module writes to disk; the single write path is `writer.py`.
"""

from collections.abc import Iterator
from contextlib import contextmanager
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


def _s(value: Any) -> str | None:
    return None if value is None else str(value)


class Vault:
    def __init__(self, root: Path, excludes: tuple[str, ...] = ()) -> None:
        self.root = Path(root).expanduser().resolve()
        self.excludes = frozenset(excludes)
        self._held_out: set[str] = set()  # rel paths hidden from every read (used by the eval)

    # ---- path safety -------------------------------------------------

    def resolve(self, path: str | Path) -> Path:
        """Absolute path for a vault-relative (or absolute) path, or raise VaultPathError."""
        p = Path(path)
        candidate = (p if p.is_absolute() else self.root / p).resolve()
        if not candidate.is_relative_to(self.root):
            raise VaultPathError(f"path escapes the vault: {path}")
        if self.is_excluded(candidate):
            raise VaultPathError(f"path is in an excluded folder: {path}")
        return candidate

    def is_excluded(self, path: Path) -> bool:
        rel = path.resolve().relative_to(self.root)
        return any(part in self.excludes for part in rel.parts)

    def rel(self, path: Path) -> str:
        return path.resolve().relative_to(self.root).as_posix()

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

    def iter_notes(self, folder: str = "") -> Iterator[Path]:
        """Markdown files under `folder`, skipping excluded folders. Sorted for stable output."""
        base = self.resolve(folder) if folder else self.root
        if not base.is_dir():
            return
        for p in sorted(base.rglob("*.md")):
            # rglob can traverse symlinks out of the vault; resolve() in is_excluded guards the
            # exclusion check, and the relative_to check below guards the root.
            try:
                inside = p.resolve().is_relative_to(self.root)
                if inside and not self.is_excluded(p) and self.rel(p) not in self._held_out:
                    yield p
            except OSError:
                continue

    def read_note(self, path: str | Path) -> Note:
        p = self.resolve(path)
        if not p.is_file() or self.rel(p) in self._held_out:
            raise FileNotFoundError(f"no such note: {path}")
        text = p.read_text(encoding="utf-8")
        try:
            post = frontmatter.loads(text)
            return Note(self.rel(p), dict(post.metadata), post.content)
        except Exception as exc:  # malformed YAML: keep the note readable, flag it
            return Note(self.rel(p), {}, text, parse_error=f"{type(exc).__name__}: {exc}")

    def list_notes(self, folder: str = "", limit: int = 200) -> list[Note]:
        notes: list[Note] = []
        for p in self.iter_notes(folder):
            notes.append(self.read_note(p))
            if len(notes) >= limit:
                break
        return notes

    def inbox(self) -> list[Note]:
        return self.list_notes(INBOX)

    def conventions(self) -> str:
        """The vault's own rule documents, concatenated. Missing files are reported inline."""
        parts = []
        for rel in CONVENTION_FILES:
            p = self.root / rel
            if p.is_file():
                parts.append(f"<!-- {rel} -->\n{p.read_text(encoding='utf-8')}")
            else:
                parts.append(f"<!-- {rel}: NOT FOUND -->")
        return "\n\n".join(parts)
