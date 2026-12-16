"""Local embedding index of filed notes. Read-only with respect to notes.

Stored in `<vault>/.librarian/index.sqlite`.
Notes are chunked by heading, embedded with a local model, and re-embedded only when their SHA-256
changes. Excluded folders and the Inbox are never indexed. Search never returns a note the eval
is holding out.
"""

import json
import re
import sqlite3
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from vault_librarian.schemas import vault_folders
from vault_librarian.vault import INBOX, Note, Vault
from vault_librarian.writer import prepare_state_file, sha256

INDEX_NAME = "index.sqlite"
MAX_CHUNK_CHARS = 1500
MAX_QUERY_CHARS = 4000
BATCH = 32
DOC_PREFIX = "search_document: "  # nomic-embed-text task prefixes (model card)
QUERY_PREFIX = "search_query: "
_HEADING = re.compile(r"^(#{1,3})\s+(.+?)\s*#*\s*$")

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS notes (
    path TEXT PRIMARY KEY, sha TEXT, title TEXT, folder TEXT, type TEXT
);
CREATE TABLE IF NOT EXISTS chunks (
    path TEXT, n INTEGER, heading TEXT, text TEXT, vec BLOB, PRIMARY KEY (path, n)
);
"""


class Cancelled(Exception):
    """Raised by a progress callback to stop an update. Notes embedded so far are kept."""


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


@dataclass(frozen=True)
class Hit:
    path: str
    score: float  # cosine similarity of the best-matching chunk
    title: str
    folder: str
    type: str | None
    heading: str  # where in the note the best match is


# ---- chunking ------------------------------------------------------------------


def _pieces(text: str, limit: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split a section on blank lines into pieces of <= `limit` chars (hard split if too long)."""
    out: list[str] = []
    current = ""
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        while len(para) > limit:
            if current:
                out.append(current)
                current = ""
            out.append(para[:limit])
            para = para[limit:]
        if current and len(current) + 2 + len(para) > limit:
            out.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        out.append(current)
    return out


def chunk_note(note: Note) -> list[tuple[str, str]]:
    """(heading path, text) chunks. Each text starts with the note title and heading path."""
    title = note.title
    stack: list[str] = []
    sections: list[tuple[str, list[str]]] = [("", [])]
    fenced = False
    for line in note.body.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        m = None if fenced else _HEADING.match(line)
        if m:
            level, name = len(m.group(1)), m.group(2)
            stack = [*stack[: level - 1], name]
            sections.append((" > ".join(stack), []))
        else:
            sections[-1][1].append(line)
    chunks: list[tuple[str, str]] = []
    for heading, lines in sections:
        if not heading or heading == title or heading.startswith(f"{title} > "):
            label = heading or title  # the top heading is usually the title itself
        else:
            label = f"{title} > {heading}"
        for piece in _pieces("\n".join(lines)):
            chunks.append((heading, f"{label}\n{piece}"))
    return chunks


# ---- the index ------------------------------------------------------------------


def indexable(vault: Vault) -> Iterable[str]:
    """Vault-relative paths of notes that belong in the index: filed notes only."""
    for p in vault.iter_notes():
        rel = vault.rel(p)
        if "/" in rel and rel.split("/", 1)[0] != INBOX:
            yield rel


class Index:
    def __init__(self, vault: Vault, embedder: Embedder, model_name: str, path: Path | None = None):
        self.vault = vault
        self.embedder = embedder
        self.model_name = model_name
        self.path = path or vault.state_file(INDEX_NAME)
        prepare_state_file(self.path)
        self.conn = sqlite3.connect(self.path)
        self.conn.executescript(SCHEMA)
        self.failed_path: str | None = None
        self._matrix: np.ndarray | None = None
        self._rows: list[tuple[str, str]] = []  # (path, heading) per matrix row

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "Index":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- building --------------------------------------------------------------

    def update(
        self, *, rebuild: bool = False, progress: Callable[[str], None] | None = None
    ) -> dict[str, int]:
        """Bring the index in line with the vault. Returns counts of what changed.

        Each note is committed on its own, so a `progress` callback may raise `Cancelled` to stop:
        what is embedded stays, and the next update carries on. Only a finished update records
        the vault's folders and the time (what "new since the last update" is measured from).
        """
        if self.vault.held_out_paths:
            raise RuntimeError("update the index before holding notes out, not during")
        stored_model = self.conn.execute("SELECT value FROM meta WHERE key='model'").fetchone()
        if rebuild or (stored_model and stored_model[0] != self.model_name):
            self.conn.executescript("DELETE FROM notes; DELETE FROM chunks;")
        self.conn.execute("INSERT OR REPLACE INTO meta VALUES ('model', ?)", (self.model_name,))

        known = dict(self.conn.execute("SELECT path, sha FROM notes"))
        counts = {"added": 0, "updated": 0, "removed": 0, "unchanged": 0, "chunks": 0}
        # Purge forbidden rows before embeddings or callbacks can fail/cancel this update.
        forbidden = {rel for rel in known if self.vault.is_excluded(self.vault.root / rel)}
        with self.conn:
            for rel in forbidden:
                self.conn.execute("DELETE FROM notes WHERE path=?", (rel,))
                self.conn.execute("DELETE FROM chunks WHERE path=?", (rel,))
        self._matrix = None
        seen: set[str] = set()
        for rel in indexable(self.vault):
            seen.add(rel)
            self.failed_path = rel
            text = self.vault.resolve(rel).read_text(encoding="utf-8")
            sha = sha256(text)
            if known.get(rel) == sha:
                counts["unchanged"] += 1
                continue
            note = self.vault.parse(rel, text)
            chunks = chunk_note(note)
            vectors = self._embed([text for _, text in chunks])
            with self.conn:
                self.conn.execute("DELETE FROM chunks WHERE path=?", (rel,))
                self.conn.executemany(
                    "INSERT INTO chunks VALUES (?, ?, ?, ?, ?)",
                    [
                        (rel, i, heading, text, vec.tobytes())
                        for i, ((heading, text), vec) in enumerate(
                            zip(chunks, vectors, strict=True)
                        )
                    ],
                )
                kind = note.meta.get("type")
                self.conn.execute(
                    "INSERT OR REPLACE INTO notes VALUES (?, ?, ?, ?, ?)",
                    (rel, sha, note.title, rel.rsplit("/", 1)[0], str(kind) if kind else None),
                )
            counts["updated" if rel in known else "added"] += 1
            counts["chunks"] += len(chunks)
            if progress:
                progress(rel)
        self.failed_path = None
        gone = set(known) - seen
        with self.conn:
            for rel in gone:
                self.conn.execute("DELETE FROM notes WHERE path=?", (rel,))
                self.conn.execute("DELETE FROM chunks WHERE path=?", (rel,))
        counts["removed"] = len(gone)
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO meta VALUES ('folders', ?)",
                (json.dumps(vault_folders(self.vault)),),
            )
            self.conn.execute(
                "INSERT OR REPLACE INTO meta VALUES ('updated', ?)",
                (time.strftime("%Y-%m-%dT%H:%M:%S"),),
            )
        self._matrix = None
        return counts

    def _embed(self, texts: list[str]) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for i in range(0, len(texts), BATCH):
            batch = [DOC_PREFIX + t for t in texts[i : i + BATCH]]
            out.extend(_unit(v) for v in self.embedder.embed_documents(batch))
        return out

    # -- searching -------------------------------------------------------------

    def _load(self) -> None:
        rows = self.conn.execute(
            "SELECT path, heading, vec FROM chunks ORDER BY path, n"
        ).fetchall()
        self._rows = [(p, h) for p, h, _ in rows]
        self._matrix = (
            np.vstack([np.frombuffer(v, dtype=np.float32) for _, _, v in rows])
            if rows
            else np.zeros((0, 1), dtype=np.float32)
        )

    def stats(self) -> dict[str, int]:
        notes = self.conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0]
        chunks = self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return {"notes": notes, "chunks": chunks}

    def search(self, text: str, k: int = 5, exclude: Iterable[str] = ()) -> list[Hit]:
        """The `k` notes most similar to `text`, best first. Never a held-out or excluded path."""
        if self._matrix is None:
            self._load()
        assert self._matrix is not None
        if not self._rows:
            return []
        q = _unit(self.embedder.embed_query(QUERY_PREFIX + text[:MAX_QUERY_CHARS]))
        sims = self._matrix @ q
        skip = set(exclude) | self.vault.held_out_paths
        best: dict[str, tuple[float, str]] = {}
        for (path, heading), score in zip(self._rows, sims.tolist(), strict=True):
            if path in skip:
                continue
            if path not in best or score > best[path][0]:
                best[path] = (score, heading)
        ranked = sorted(best.items(), key=lambda kv: -kv[1][0])
        hits: list[Hit] = []
        for path, (score, heading) in ranked:
            if (
                self.vault.is_excluded(self.vault.root / path)
                or not (self.vault.root / path).is_file()
            ):
                continue
            row = self.conn.execute(
                "SELECT title, folder, type FROM notes WHERE path=?", (path,)
            ).fetchone()
            if row is None:
                continue
            title, folder, kind = row
            hits.append(Hit(path, round(score, 4), title, folder, kind, heading))
            if len(hits) >= k:
                break
        return hits


def _unit(vector: Any) -> np.ndarray:
    v = np.asarray(vector, dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n else v
