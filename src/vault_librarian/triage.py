"""Drive the approval graph one note at a time.

Each note is one LangGraph thread (`<batch>:<path>`) checkpointed in SQLite, so quitting or crashing
leaves the note paused at `approve`; running the batch again resumes it without a new model call.
"""

import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from vault_librarian.vault import Vault

if TYPE_CHECKING:
    from vault_librarian.activity import ActivityLog
from vault_librarian.writer import merge_tags, prepare_state_file

CHECKPOINTS = "checkpoints.sqlite"
# Our own types stored in checkpoints. An explicit allowlist switches LangGraph from "load anything,
# warn" to "load listed types", merged with the types in the graph's State schema. Tests run with
# LANGGRAPH_STRICT_MSGPACK=true so an unlisted type in state fails a test instead of a resume.
CHECKPOINT_TYPES = [("vault_librarian.schemas", "ProposalDraft")]

Status = Literal["new", "paused", "done", "interrupted", "failed"]


@dataclass
class Step:
    values: dict[str, Any]  # the note's graph state
    pending: dict[str, Any] | None  # what `approve` is asking, or None once the note is finished


EDIT_HELP = (
    "folder | type | tags | links | project   (leave a part empty to keep it; tags "
    "comma-separated and existing tags are always kept; links: numbers to keep, e.g. 1,3, or - "
    "for none; project: a project slug, or - to clear it. Under Projects/ and Areas/ the folder "
    "decides the project)"
)

Defaults = tuple[str, str, list[str], list[int], str]


def edit_defaults(pending: dict[str, Any]) -> Defaults:
    """What the edit line starts from: the proposal, with the tags that would really be written."""
    draft = pending.get("draft") or {}
    tags = merge_tags(pending.get("existing_tags", []), draft.get("tags", []))
    links = list(range(1, len(pending.get("links", [])) + 1))
    project = draft.get("project") or ""
    return draft.get("dest_folder", ""), draft.get("type", ""), tags, links, project


def format_edit(
    folder: str, kind: str, tags: list[str], links: list[int], project: str = ""
) -> str:
    line = f"{folder} | {kind} | {', '.join(tags)}"
    if links or project:
        line += f" | {','.join(map(str, links))}"
    return f"{line} | {project}" if project else line


def parse_edit(
    line: str, defaults: Defaults, links: list[dict[str, Any]] | None = None
) -> dict[str, Any] | str:
    """Parse `folder | type | tags | links | project` into proposal edits, or an error to show.

    `links` are the suggested links as shown at the prompt (numbered from 1); only those can be
    kept or dropped here.
    """
    links = links or []
    parts = [p.strip() for p in line.split("|")]
    if len(parts) > 5:
        return "too many parts: use  folder | type | tags | links | project"
    parts += [""] * (5 - len(parts))
    folder, kind, tags, keep, project = parts
    if "," in folder:
        return f"folder {folder!r} contains a comma: separate folder, type and tags with |"
    if " " in kind:
        return f"type {kind!r} has a space: separate folder, type and tags with |"
    if " " in project or "," in project:
        return f"project {project!r}: give one project slug, or - to clear it"
    if keep in ("", None):
        chosen = defaults[3]
    elif keep == "-":
        chosen = []
    else:
        try:
            chosen = [int(n) for n in keep.replace(" ", "").split(",") if n]
        except ValueError:
            return f"links {keep!r}: give link numbers like 1,3, or - for none"
        bad = [n for n in chosen if not 1 <= n <= len(links)]
        if bad:
            return f"no suggested link numbered {bad[0]}; there are {len(links)}"
    edits: dict[str, Any] = {
        "dest_folder": folder or defaults[0],
        "type": kind or defaults[1],
        "tags": [t.strip() for t in tags.split(",") if t.strip()] if tags else defaults[2],
        "related": [
            {"path": links[n - 1]["path"], "reason": links[n - 1]["reason"]}
            for n in dict.fromkeys(chosen)
        ],
    }
    if project == "-":
        edits["project"] = None  # the writer then removes the `project` line
    elif project:
        edits["project"] = project.lower()
    return edits


def form_edits(
    folder: str,
    kind: str,
    tags: list[str],
    keep: list[int],
    project: str,
    links: list[dict[str, Any]],
) -> dict[str, Any]:
    """Proposal edits from the TUI's edit form. Unlike the typed line every field is filled in,
    so an empty project means "none" (the writer removes the line) rather than "keep"."""
    return {
        "dest_folder": folder.strip().strip("/"),
        "type": kind.strip(),
        "tags": list(dict.fromkeys(t.strip() for t in tags if t.strip())),
        "related": [
            {"path": links[n - 1]["path"], "reason": links[n - 1]["reason"]}
            for n in dict.fromkeys(keep)
            if 1 <= n <= len(links)
        ],
        "project": project.strip().lower() or None,
    }


def can_approve(pending: dict[str, Any]) -> bool:
    return pending.get("draft") is not None and not pending.get("errors")


def pending_lines(pending: dict[str, Any]) -> list[str]:
    """What `approve` is asking, as plain lines: reasons, errors, then the change if it is valid."""
    lines = []
    for reason in pending["reasons"]:
        if reason not in pending["errors"]:  # give_up repeats the errors as reasons
            lines.append(f"! {reason}")
    lines += [f"x {error}" for error in pending["errors"]]
    draft = pending["draft"]
    if draft and not pending["errors"]:
        name = pending["note_path"].rsplit("/", 1)[-1]
        lines.append(f"move  -> {draft['dest_folder'].strip('/')}/{name}")
        for folder in pending.get("new_folders", []):
            lines.append(f"new folder  {folder}/  (created on approve)")
        lines += [f"! folder: {w}" for w in pending.get("folder_warnings", [])]
        for key, new in pending["changes"].items():
            old = pending["current"].get(key)
            lines.append(f"{key}: {_shown(old)} -> {'(removed)' if new is None else _shown(new)}")
        for n, link in enumerate(pending.get("links", []), 1):
            lines.append(f"link {n} + [[{link['link']}]]  {link['reason']}".rstrip())
        lines.append(f"confidence {draft['confidence']:.2f}: {draft['rationale']}")
    return lines


def _shown(value: Any) -> str:
    if value is None:
        return "(none)"
    return ", ".join(map(str, value)) if isinstance(value, list) else str(value)


Outcome = Literal["applied", "rejected", "skipped", "parked", "kept", "failed"]


def outcome(values: dict[str, Any]) -> tuple[Outcome, str]:
    """How a finished note ended, and a line saying so."""
    if values.get("interruption"):
        return "failed", values["interruption"]
    if values.get("error"):
        return "failed", f"could not read: {values['error']}"
    if values.get("applied"):
        return "applied", f"applied -> {values['applied']['dst']}"
    if values.get("apply_error"):
        return "failed", f"not applied: {values['apply_error']}"
    if values.get("decision") == "reject":
        return "rejected", "rejected"
    if values.get("decision") == "park":
        return "parked", "parked: left out of batches until it changes or the snooze ends"
    if values.get("decision") == "keep":
        return "kept", "kept as it is: recorded as reviewed, nothing written"
    return "skipped", "skipped"


def new_batch_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


class VaultSaver(SqliteSaver):
    def __init__(self, conn: sqlite3.Connection, vault: Vault):
        super().__init__(conn, serde=JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_TYPES))
        self.vault = vault

    def completed(self, thread: str, checkpoint: str) -> None:
        # Opt-in compaction can identify terminal checkpoints without guessing at old schemas.
        with self.lock, self.conn:
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS completed_threads ("
                "thread_id TEXT PRIMARY KEY, checkpoint_id TEXT, finished INTEGER)"
            )
            self.conn.execute(
                "INSERT OR REPLACE INTO completed_threads VALUES (?, ?, ?)",
                (thread, checkpoint, int(time.time())),
            )


def compact(vault: Vault, days: int, *, apply: bool = False) -> int:
    """Keep each terminal snapshot and all unfinished or unrecognized threads."""
    path = vault.state_file(CHECKPOINTS)
    if days < 1:
        raise ValueError("keep at least one day")
    if not path.exists():
        return 0
    conn = sqlite3.connect(path)
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE" if apply else "BEGIN")
            if not conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='completed_threads'"
            ).fetchone():
                return 0
            rows = conn.execute(
                """
                SELECT t.thread_id,t.checkpoint_id FROM completed_threads t
                JOIN checkpoints c ON c.thread_id=t.thread_id AND c.checkpoint_ns=''
                WHERE t.finished < ?
                GROUP BY t.thread_id,t.checkpoint_id
                HAVING MAX(c.checkpoint_id)=t.checkpoint_id AND COUNT(*)>1
            """,
                (int(time.time()) - days * 86400,),
            ).fetchall()
            count = 0
            for thread, checkpoint in rows:
                if vault.is_excluded(vault.root / thread.partition(":")[2]):
                    continue
                count += 1
                if apply:
                    for table in ("writes", "checkpoints"):
                        conn.execute(
                            f"DELETE FROM {table} WHERE thread_id=? "
                            "AND checkpoint_ns='' AND checkpoint_id < ?",
                            (thread, checkpoint),
                        )
                    conn.execute(
                        "UPDATE checkpoints SET parent_checkpoint_id=NULL "
                        "WHERE thread_id=? AND checkpoint_ns='' AND checkpoint_id=?",
                        (thread, checkpoint),
                    )
            return count
    finally:
        conn.close()


@contextmanager
def open_checkpointer(vault: Vault) -> Iterator[SqliteSaver]:
    path = vault.state_file(CHECKPOINTS)
    prepare_state_file(path)
    conn = sqlite3.connect(path, check_same_thread=False)
    try:
        yield VaultSaver(conn, vault)
    finally:
        conn.close()


def _config(batch: str, note_path: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": f"{batch}:{note_path}"}, "recursion_limit": 60}


def _status(saver, snap) -> Status:
    if snap.interrupts:
        if isinstance(saver, VaultSaver):
            pending = snap.interrupts[0].value
            paths = [link["path"] for link in pending.get("links", [])]
            paths.extend(candidate["path"] for candidate in snap.values.get("candidates", []))
            if pending.get("draft") and not pending.get("errors"):
                paths.append(pending["draft"]["dest_folder"])
            if any(saver.vault.is_excluded(saver.vault.root / p) for p in paths):
                return "failed"
        return "paused"
    if snap.next:
        return "failed" if any(t.error for t in snap.tasks) else "interrupted"
    return "done" if snap.values else "new"


def status(graph, batch: str, note_path: str) -> Status:
    if isinstance(graph.checkpointer, VaultSaver):
        graph.checkpointer.vault.resolve(note_path)
    return _status(graph.checkpointer, graph.get_state(_config(batch, note_path)))


def forget(graph, batch: str, note_path: str) -> None:
    """Drop the note's checkpoints in this batch, so the next `advance` proposes it afresh.

    Only for notes nothing was written for: the undo log, not the checkpoint, records what was
    applied.
    """
    graph.checkpointer.delete_thread(_config(batch, note_path)["configurable"]["thread_id"])


def discard(vault: Vault, batch: str, paths: list[str]) -> None:
    """Forget a batch's paused proposals (nothing was written for them)."""
    with open_checkpointer(vault) as saver:
        for path in paths:
            saver.delete_thread(_config(batch, path)["configurable"]["thread_id"])


def advance(
    graph,
    batch: str,
    note_path: str,
    answer: dict[str, Any] | None = None,
    log: "ActivityLog | None" = None,
    keep_folder: str | None = None,
) -> Step:
    """Start a note, or resume it with the human's answer. Returns where it stopped.

    With a `log`, a fresh proposal and a finished decision are recorded, once each: a call that
    only reads back a paused or finished note logs nothing."""
    cfg = _config(batch, note_path)
    saver = graph.checkpointer
    if isinstance(saver, VaultSaver):
        saver.vault.resolve(note_path)
    prior = graph.get_state(cfg)
    current = _status(saver, prior)
    if current in ("failed", "interrupted"):
        reason = "Privacy settings changed" if prior.interrupts else f"Step {current}"
        return Step(
            {
                "interruption": f"{reason}. Check History first. "
                "Retry with Ctrl+R or triage --retry."
            },
            None,
        )
    if current == "done":
        return Step(dict(prior.values), None)
    if answer is not None and current != "paused":
        return Step({"interruption": "Proposal is no longer pending. Rerun this note."}, None)
    started = time.monotonic()
    proposed = False
    if answer is not None:
        graph.invoke(Command(resume=answer), cfg)
    elif current == "new":
        start: dict[str, Any] = {"note_path": note_path, "batch": batch}
        if keep_folder:
            start["keep_folder"] = keep_folder  # made in place: keep it where it is by default
        graph.invoke(start, cfg)
        proposed = True
    snap = graph.get_state(cfg)
    pending = snap.interrupts[0].value if snap.interrupts else None
    step = Step(dict(snap.values), pending)
    if isinstance(saver, VaultSaver) and answer is not None and not snap.next and snap.config:
        saver.completed(
            cfg["configurable"]["thread_id"], snap.config["configurable"]["checkpoint_id"]
        )
    if log is not None:
        if proposed and pending is not None:
            log.proposed(batch, note_path, pending, time.monotonic() - started)
        elif answer is not None and pending is None:
            log.decided(batch, note_path, step.values, outcome(step.values)[0])
    return step
