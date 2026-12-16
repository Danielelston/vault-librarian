"""Which notes the librarian has filed or vetted, so a note made somewhere else can be found fast.

One SQLite table in `<vault>/.librarian/ledger.sqlite`: path, size, mtime_ns, body hash, how, when.
Notes themselves are never marked. `how` is one of:

- `applied`: filed by the librarian (written next to the undo-log entry)
- `in-place`: a note made outside the Inbox, reviewed and approved where it is
- `hydrated`: a note made outside the Inbox whose frontmatter already passed the checks
- `baseline`: already in the vault when the ledger was created (the backlog Audit reviews)
- `audited`: a baseline note Audit reviewed (fixed, or kept as it is)

A scan stats every filed note and compares size and mtime with its row. Only notes with no row are
hashed, to tell a note moved by hand (its body hash matches a row whose path is gone) from a new
one.
"""

import os
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from vault_librarian.index import indexable
from vault_librarian.vault import Vault
from vault_librarian.writer import UndoLog, prepare_state_file, sha256, split_header

LEDGER = "ledger.sqlite"
SCHEMA = """
CREATE TABLE IF NOT EXISTS notes (
    path TEXT PRIMARY KEY, size INTEGER, mtime_ns INTEGER, body_sha TEXT, how TEXT, at TEXT
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


def body_sha(path: Path) -> str:
    return sha256(split_header(path.read_text(encoding="utf-8"))[1])


@dataclass
class Scan:
    new: list[str] = field(default_factory=list)  # filed notes the ledger has never seen
    moved: int = 0  # moved by hand since the last scan (rows updated)
    known: int = 0  # notes with a row
    started: bool = False  # this scan created the ledger (everything was baselined)


class Ledger:
    def __init__(self, vault: Vault) -> None:
        self.vault = vault
        self.path = vault.state_file(LEDGER)

    @classmethod
    def for_vault(cls, vault: Vault) -> "Ledger":
        return cls(vault)

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        """One exclusive transaction: home and the Inbox page may scan at the same moment (on the
        first run both would otherwise start the ledger), and `apply` records from its thread."""
        prepare_state_file(self.path)
        conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        try:
            conn.executescript(SCHEMA)
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")
        finally:
            conn.close()

    # ---- writing -------------------------------------------------------

    def record(self, rel: str, how: str) -> None:
        p = self.vault.resolve(rel)
        st = p.stat()
        with self._db() as db:
            db.execute(
                "INSERT OR REPLACE INTO notes VALUES (?, ?, ?, ?, ?, ?)",
                (
                    rel,
                    st.st_size,
                    st.st_mtime_ns,
                    body_sha(p),
                    how,
                    time.strftime("%Y-%m-%dT%H:%M:%S"),
                ),
            )

    def forget(self, rel: str) -> None:
        with self._db() as db:
            db.execute("DELETE FROM notes WHERE path = ?", (rel,))

    def how(self, rel: str) -> str | None:
        with self._db() as db:
            row = db.execute("SELECT how FROM notes WHERE path = ?", (rel,)).fetchone()
        return row[0] if row else None

    def states(self) -> dict[str, str]:
        """Every note's state, by path."""
        with self._db() as db:
            return dict(db.execute("SELECT path, how FROM notes"))

    def paths(self, how: str) -> list[str]:
        """Notes in one state, by path."""
        with self._db() as db:
            return [
                r[0]
                for r in db.execute("SELECT path FROM notes WHERE how = ? ORDER BY path", (how,))
            ]

    # ---- scanning ------------------------------------------------------

    def scan(self) -> Scan:
        with self._db() as db:
            started = db.execute("SELECT value FROM meta WHERE key = 'started'").fetchone()
            if started is None:
                return self._start(db)
            rows = {
                path: (size, mtime, sha)
                for path, size, mtime, sha in db.execute(
                    "SELECT path, size, mtime_ns, body_sha FROM notes"
                )
            }
            seen, unknown = set(), []
            for rel in indexable(self.vault):
                seen.add(rel)
                row = rows.get(rel)
                if row is None:
                    unknown.append(rel)
                    continue
                st = os.stat(self.vault.root / rel)
                if (st.st_size, st.st_mtime_ns) != row[:2]:
                    # Edited since it was vetted: keep it vetted, follow the new size and mtime.
                    # (Re-checking edited notes is Audit's job, not intake's.)
                    db.execute(
                        "UPDATE notes SET size = ?, mtime_ns = ? WHERE path = ?",
                        (st.st_size, st.st_mtime_ns, rel),
                    )
            gone = {rows[p][2]: p for p in rows if p not in seen}
            result = Scan(known=len(seen) - len(unknown))
            for rel in unknown:
                old = gone.pop(body_sha(self.vault.resolve(rel)), None) if gone else None
                if old is None:
                    result.new.append(rel)
                    continue
                st = os.stat(self.vault.root / rel)  # moved by hand: the row follows the note
                db.execute(
                    "UPDATE notes SET path = ?, size = ?, mtime_ns = ? WHERE path = ?",
                    (rel, st.st_size, st.st_mtime_ns, old),
                )
                result.moved += 1
                result.known += 1
            for path in gone.values():
                db.execute("DELETE FROM notes WHERE path = ?", (path,))  # deleted by hand
            return result

    def _start(self, db: sqlite3.Connection) -> Scan:
        """First scan: notes the undo log says we filed are `applied`, everything else `baseline`,
        so only notes created from now on count as new."""
        ours = {
            e["dst"]
            for e in UndoLog.for_vault(self.vault).applied()
            if not self.vault.is_excluded(self.vault.root / e["dst"])
            and (self.vault.root / e["dst"]).is_file()
        }
        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        count = 0
        for rel in indexable(self.vault):
            p = self.vault.resolve(rel)
            st = p.stat()
            db.execute(
                "INSERT OR REPLACE INTO notes VALUES (?, ?, ?, ?, ?, ?)",
                (
                    rel,
                    st.st_size,
                    st.st_mtime_ns,
                    body_sha(p),
                    "applied" if rel in ours else "baseline",
                    now,
                ),
            )
            count += 1
        db.execute("INSERT INTO meta VALUES ('started', ?)", (now,))
        return Scan(known=count, started=True)
