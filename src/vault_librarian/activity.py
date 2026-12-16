"""The librarian's own activity logs, for the home screen's charts.

Append-only JSON lines in `<vault>/.librarian/`, next to the undo log. Notes are never touched.

- `decisions.jsonl`: a `proposed` record when the model has proposed a note (folder, type,
  confidence, seconds, model) and a `decided` record when the human finishes it (decision, edited
  or not, outcome). Joined on batch and path they answer "how often is the proposal taken as is?"
  and "does the model's confidence mean anything?".
- `inbox.jsonl`: `arrived` the first time a note is seen in the Inbox (with its file time, so the
  first run still gets real ages) and `left` once it is gone.

Only `triage.advance()` and the triage commands write here, and only for steps that really ran, so
resuming a paused or finished note never logs it twice.
"""

import json
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vault_librarian.vault import Vault
from vault_librarian.writer import append_state

DECISIONS = "decisions.jsonl"
INBOX = "inbox.jsonl"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


@dataclass
class ActivityLog:
    root: Path  # the vault's state folder
    model: str = ""

    vault: Vault | None = None

    @classmethod
    def for_vault(cls, vault: Vault, model: str = "") -> "ActivityLog":
        return cls(vault.state_file("decisions.jsonl").parent, model, vault)

    # ---- reading and writing -----------------------------------------

    def _append(self, name: str, record: dict[str, Any]) -> None:
        append_state(self.root / name, json.dumps(record, ensure_ascii=False))

    def records(self, name: str) -> list[dict[str, Any]]:
        path = self.vault.state_file(name) if self.vault else self.root / name
        if not path.exists():
            return []
        out = []
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
                if self.vault and any(
                    self.vault.is_excluded(self.vault.root / record[key])
                    for key in ("path", "folder")
                    if record.get(key)
                ):
                    continue
                out.append(record)
            except json.JSONDecodeError:  # a torn last line after a crash: skip it, keep the rest
                continue
        return out

    # ---- decisions ---------------------------------------------------

    def proposed(self, batch: str, path: str, pending: dict[str, Any], seconds: float) -> None:
        draft = pending.get("draft") or {}
        self._append(
            DECISIONS,
            {
                "event": "proposed",
                "time": _now(),
                "batch": batch,
                "path": path,
                "model": self.model,
                "folder": draft.get("dest_folder"),
                "type": draft.get("type"),
                "confidence": draft.get("confidence"),
                "needs_human": bool(pending.get("errors")) or not draft,
                "links": len(pending.get("links", [])),
                "seconds": round(seconds, 2),
            },
        )

    def decided(self, batch: str, path: str, values: dict[str, Any], outcome: str) -> None:
        draft = values.get("draft")
        self._append(
            DECISIONS,
            {
                "event": "decided",
                "time": _now(),
                "batch": batch,
                "path": path,
                "model": self.model,
                "decision": values.get("decision"),
                "edited": bool(values.get("edited")),
                "outcome": outcome,
                "folder": draft.dest_folder if draft else None,
            },
        )

    # ---- inbox -------------------------------------------------------

    def in_inbox(self) -> set[str]:
        """Paths that arrived and have not left, per the log."""
        present: set[str] = set()
        for r in self.records(INBOX):
            (present.add if r.get("event") == "arrived" else present.discard)(r.get("path"))
        return present

    def track_inbox(self, vault: Vault, paths: Iterable[str]) -> None:
        """Log arrivals and departures since the last look. `paths`: the whole Inbox now."""
        now, known, current = _now(), self.in_inbox(), set(paths)
        for path in sorted(current - known):
            try:
                mtime = vault.resolve(path).stat().st_mtime
            except (OSError, ValueError):
                mtime = None
            self._append(
                INBOX,
                {
                    "event": "arrived",
                    "time": now,
                    "path": path,
                    "mtime": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(mtime))
                    if mtime is not None
                    else None,
                },
            )
        for path in sorted(known - current):
            self._append(INBOX, {"event": "left", "time": now, "path": path})
