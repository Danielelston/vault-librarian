"""Read-only LangChain tools bound to a Vault. Output is capped to protect the context window."""

import json
from collections.abc import Callable
from typing import TYPE_CHECKING

from langchain_core.tools import BaseTool, tool

from vault_librarian.vault import Vault, VaultPathError

if TYPE_CHECKING:
    from vault_librarian.index import Index

MAX_NOTE_CHARS = 12_000


def make_tools(
    vault: Vault,
    index: "Index | None" = None,
    current: dict | None = None,
    on_read: Callable[[str], None] | None = None,
) -> list[BaseTool]:
    """`current["path"]`, if set, is the note being filed; search never returns it. `on_read` is
    told the path of every note whose body `read_note` hands the model (the cloud send log)."""
    current = current if current is not None else {}

    @tool
    def list_notes(folder: str = "Inbox", limit: int = 50) -> str:
        """List notes in a vault folder (recursive) as JSON.

        Each entry has path, title, type, project, area, status.

        `folder` is relative to the vault root. Excluded folders are never listed.
        """
        try:
            notes = vault.list_notes(folder, limit=min(limit, 200))
        except VaultPathError as exc:
            return f"error: {exc}"
        return json.dumps([n.summary() for n in notes], ensure_ascii=False)

    @tool
    def read_note(path: str) -> str:
        """Read one note by vault-relative path: frontmatter as JSON, then the body."""
        try:
            note = vault.read_note(path)
        except (VaultPathError, FileNotFoundError) as exc:
            return f"error: {exc}"
        if on_read is not None:
            on_read(note.path)
        body = note.body
        truncated = len(body) > MAX_NOTE_CHARS
        if truncated:
            body = body[:MAX_NOTE_CHARS] + "\n[...truncated]"
        header = json.dumps(note.meta, default=str, ensure_ascii=False)
        warn = f"\n[frontmatter parse error: {note.parse_error}]" if note.parse_error else ""
        return f"path: {note.path}\nfrontmatter: {header}{warn}\n---\n{body}"

    @tool
    def read_conventions() -> str:
        """Return the vault's conventions and per-project folder layout.

        Read these before classifying a note.
        """
        return vault.conventions()

    tools = [list_notes, read_note, read_conventions]
    if index is None:
        return tools

    @tool
    def search_related(text: str, k: int = 5) -> str:
        """Find filed notes similar to `text` (semantic search).

        Returns JSON: path, title, folder, type, score.
        """
        hits = index.search(text, k=min(k, 10), exclude=[current.get("path") or ""])
        return json.dumps(
            [
                {
                    "path": h.path,
                    "title": h.title,
                    "folder": h.folder,
                    "type": h.type,
                    "score": h.score,
                }
                for h in hits
            ],
            ensure_ascii=False,
        )

    return [*tools, search_related]
