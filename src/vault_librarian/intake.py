"""What comes in besides the Inbox, and what waits: notes made in place, and parked notes.

- **In place.** A note created straight in a project or area folder is found by the ledger scan.
  The point of truth (`LIBRARIAN_INTAKE`) decides what happens to it: `strict` queues every one for
  review; `hydrated` lets one through, recorded as vetted, when its frontmatter and folder already
  pass the checks a proposal must pass.
- **Parked.** A note that can't be placed yet stays where it is and is left out of batches until it
  changes or the snooze ends. Kept in `<vault>/.librarian/parked.jsonl`; the note is not touched.
"""

import json
import time
from datetime import datetime, timedelta
from typing import Any, Literal

from vault_librarian.ledger import Ledger, body_sha
from vault_librarian.schemas import ProposalDraft, VaultFacts, validate_draft
from vault_librarian.vault import Vault
from vault_librarian.writer import append_state, as_tags

Intake = Literal["strict", "hydrated"]
PARKED = "parked.jsonl"
SNOOZE_DAYS = 14


# ---- in place --------------------------------------------------------------------------


def hydrated(vault: Vault, facts: VaultFacts, rel: str) -> bool:
    """True if the note's own frontmatter and folder would pass as an approved proposal."""
    note = vault.read_note(rel)
    meta = note.meta
    if note.parse_error or not meta.get("type") or not meta.get("status"):
        return False
    if str(meta["status"]) not in facts.statuses:
        return False
    try:
        draft = ProposalDraft(
            dest_folder=rel.rsplit("/", 1)[0],
            type=str(meta["type"]),
            status=str(meta["status"]),
            tags=as_tags(meta.get("tags")),
            project=meta.get("project"),
            area=meta.get("area"),
            rationale="written elsewhere",
            confidence=1.0,
        )
    except (ValueError, TypeError):
        return False
    return not validate_draft(draft, facts, vault, meta)


def in_place(vault: Vault, mode: Intake) -> list[str]:
    """Notes made outside the Inbox that need a review, after the point-of-truth setting."""
    ledger = Ledger.for_vault(vault)
    found = ledger.scan().new
    if mode != "hydrated" or not found:
        return found
    facts = VaultFacts.from_vault(vault)
    waiting = []
    for rel in found:
        if hydrated(vault, facts, rel):
            ledger.record(rel, "hydrated")
        else:
            waiting.append(rel)
    return waiting


# ---- parked ----------------------------------------------------------------------------


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _append(vault: Vault, record: dict[str, Any]) -> None:
    append_state(vault.state_file(PARKED), json.dumps(record, ensure_ascii=False))


def records(vault: Vault) -> list[dict[str, Any]]:
    path = vault.state_file(PARKED)
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
            if (
                isinstance(record, dict)
                and isinstance(record.get("path"), str)
                and not vault.is_excluded(vault.root / record["path"])
            ):
                out.append(record)
        except json.JSONDecodeError:
            continue
    return out


def park(vault: Vault, rel: str, now: datetime, days: int = SNOOZE_DAYS) -> None:
    until = (now + timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%S")
    _append(
        vault,
        {
            "event": "parked",
            "path": rel,
            "time": _now(),
            "body_sha": body_sha(vault.resolve(rel)),
            "until": until,
        },
    )


def unpark(vault: Vault, rel: str) -> None:
    _append(vault, {"event": "unparked", "path": rel, "time": _now()})


def parked(vault: Vault, now: datetime) -> dict[str, dict[str, Any]]:
    """Notes parked now: the latest record says parked, the snooze has not ended, and the note
    still exists with the same body (an edit brings it back)."""
    latest: dict[str, dict[str, Any]] = {}
    for r in records(vault):
        latest[r.get("path", "")] = r
    out = {}
    for rel, r in latest.items():
        if r.get("event") != "parked":
            continue
        try:
            p = vault.resolve(rel)
            if datetime.fromisoformat(r["until"]) <= now or not p.is_file():
                continue
            if body_sha(p) != r.get("body_sha"):
                continue
        except (KeyError, ValueError, OSError, UnicodeDecodeError):
            continue
        out[rel] = r
    return out
