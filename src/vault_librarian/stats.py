"""Numbers for the home screen, from cheap reads only: no model, no embedding. The only note bodies
read are the Inbox's, for a one-line preview each.

Sources: the Inbox listing and file times, the undo log, the activity logs, the checkpoint and
index databases (opened read-only) and saved eval results. Everything takes `now` so tests are
deterministic.
"""

import json
import sqlite3
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from vault_librarian.activity import DECISIONS, INBOX, ActivityLog
from vault_librarian.index import INDEX_NAME, indexable
from vault_librarian.schemas import vault_folders
from vault_librarian.triage import CHECKPOINTS
from vault_librarian.vault import Note, Vault
from vault_librarian.writer import UndoLog, sha256

DAYS = 30  # the window of the per-day charts
AGE_BUCKETS = (("today", 1), ("<1 wk", 7), ("<1 mo", 30), ("older", None))
CONFIDENCE_BANDS = (
    (0.9, "0.9–1.0"),
    (0.8, "0.8–0.9"),
    (0.7, "0.7–0.8"),
    (0.6, "0.6–0.7"),
    (0.0, "< 0.6"),
)


def _time(value: str | None) -> datetime | None:
    try:
        return datetime.fromisoformat(value) if value else None
    except ValueError:
        return None


def per_day(times: Iterable[datetime], now: datetime, days: int = DAYS) -> list[int]:
    """Counts per calendar day for the last `days` days, oldest first, today last."""
    counts = [0] * days
    today = now.date()
    for t in times:
        back = (today - t.date()).days
        if 0 <= back < days:
            counts[days - 1 - back] += 1
    return counts


# ---- inbox -----------------------------------------------------------------------


@dataclass
class Waiting:
    path: str
    title: str
    days: float  # since the file last changed
    snippet: str  # the first line of text that is not the title
    in_place: bool = False  # made outside the Inbox, found by the ledger scan


@dataclass
class InboxStats:
    waiting: int  # Inbox notes, parked ones left out
    ages: list[tuple[str, int]]  # (bucket, notes)
    arrived: list[int]  # per day, last DAYS days
    notes: list[Waiting] = field(default_factory=list)  # oldest first, in-place notes included
    in_place: int = 0
    parked: int = 0


def _snippet(body: str, title: str) -> str:
    for line in body.splitlines():
        line = line.strip().lstrip("-*>").strip()
        if line and not line.startswith("#") and line != title and not line.startswith("```"):
            return line
    return ""


def inbox_stats(
    vault: Vault,
    log: ActivityLog,
    now: datetime,
    parked: Iterable[str] = (),
    in_place: Iterable[str] = (),
    notes: list[Note] | None = None,
) -> InboxStats:
    parked = set(parked)
    inbox = [n for n in (notes if notes is not None else vault.inbox()) if n.path not in parked]
    inbox_paths = {n.path for n in inbox}
    made_here = [vault.read_note(rel) for rel in in_place if rel not in parked]
    ages = Counter()
    waiting = []
    for note in inbox + made_here:
        here = note.path not in inbox_paths
        p = vault.resolve(note.path)
        days = (now - datetime.fromtimestamp(p.stat().st_mtime)).total_seconds() / 86400
        waiting.append(Waiting(note.path, note.title, days, _snippet(note.body, note.title), here))
        if here:
            continue
        for name, limit in AGE_BUCKETS:
            if limit is None or days < limit:
                ages[name] += 1
                break
    # When it arrived: the file's own time if logged (close to creation for a quick capture),
    # otherwise when the librarian first saw it.
    arrivals = [
        _time(r.get("mtime")) or _time(r.get("time"))
        for r in log.records(INBOX)
        if r.get("event") == "arrived"
    ]
    return InboxStats(
        waiting=len(inbox),
        ages=[(name, ages[name]) for name, _ in AGE_BUCKETS],
        arrived=per_day([t for t in arrivals if t], now),
        notes=sorted(waiting, key=lambda w: -w.days),
        in_place=len(made_here),
        parked=len(parked),
    )


# ---- history (undo log) ------------------------------------------------------------


@dataclass
class HistoryStats:
    filed: list[int]  # per day, last DAYS days (still applied or not)
    this_week: int
    last: datetime | None
    undone: int
    recent: list[dict[str, Any]]  # newest first, still applied
    where: list[tuple[str, int]]  # destination folder (two levels) -> notes, last DAYS days


def history_stats(vault: Vault, now: datetime, recent: int = 5) -> HistoryStats:
    records = UndoLog.for_vault(vault).visible(vault)
    applied = [r for r in records if "id" in r]
    undone = {r["undo"] for r in records if "undo" in r}
    times = [t for r in applied if (t := _time(r.get("time")))]
    where = Counter()
    for r in applied:
        t = _time(r.get("time"))
        if t and (now - t).days < DAYS and r["id"] not in undone:
            where["/".join(r["dst"].split("/")[:-1][:2]) or "(top)"] += 1
    live = [r for r in applied if r["id"] not in undone]
    return HistoryStats(
        filed=per_day(times, now),
        this_week=sum(1 for t in times if (now - t) < timedelta(days=7)),
        last=max(times, default=None),
        undone=len(undone),
        recent=list(reversed(live))[:recent],
        where=where.most_common(20),
    )


# ---- decisions (activity log) --------------------------------------------------------


@dataclass
class DecisionStats:
    weeks: list[tuple[str, int, int, int]]  # (label, as proposed, edited, rejected)
    calibration: list[tuple[str, int, int]]  # (band, % approved as proposed, n)
    seconds: list[float]  # latest proposals, oldest first
    model: str | None


def _kind(decided: dict[str, Any]) -> str | None:
    if decided.get("decision") == "reject":
        return "rejected"
    if decided.get("decision") == "approve":
        return "edited" if decided.get("edited") else "as proposed"
    return None  # skips say nothing about the proposal


def decision_stats(
    log: ActivityLog, now: datetime, weeks: int = 5, last: int = 40
) -> DecisionStats:
    records = log.records(DECISIONS)
    proposals: dict[tuple[str, str], dict[str, Any]] = {}
    by_week: dict[str, Counter] = {}
    bands: dict[str, list[bool]] = {label: [] for _, label in CONFIDENCE_BANDS}
    for r in records:
        key = (r.get("batch", ""), r.get("path", ""))
        if r.get("event") == "proposed":
            proposals[key] = r
            continue
        kind = _kind(r)
        t = _time(r.get("time"))
        if kind is None or t is None:
            continue
        year, week, _ = t.isocalendar()
        by_week.setdefault(f"{year}-W{week:02d}", Counter())[kind] += 1
        conf = (proposals.get(key) or {}).get("confidence")
        if isinstance(conf, int | float):
            label = next(lab for low, lab in CONFIDENCE_BANDS if conf >= low)
            bands[label].append(kind == "as proposed")
    week_rows = []
    for back in range(weeks - 1, -1, -1):
        y, w, _ = (now - timedelta(weeks=back)).isocalendar()
        c = by_week.get(f"{y}-W{w:02d}", Counter())
        week_rows.append((f"W{w:02d}", c["as proposed"], c["edited"], c["rejected"]))
    proposed = [r for r in records if r.get("event") == "proposed"]
    return DecisionStats(
        weeks=week_rows,
        calibration=[
            (label, round(100 * sum(v) / len(v)), len(v)) for label, v in bands.items() if v
        ],
        seconds=[float(r.get("seconds") or 0) for r in proposed[-last:]],
        model=proposed[-1].get("model") if proposed else None,
    )


KEPT = "(kept folder)"
REJECTED = "(rejected)"


def corrections(log: ActivityLog) -> list[tuple[str, str, int]]:
    """Where the human disagreed with the agent: (proposed folder, final folder, times), most
    frequent first. An edit that kept the folder counts as KEPT, a rejection as REJECTED."""
    proposed: dict[tuple[str, str], str] = {}
    pairs: Counter = Counter()
    for r in log.records(DECISIONS):
        key = (r.get("batch", ""), r.get("path", ""))
        if r.get("event") == "proposed":
            proposed[key] = r.get("folder") or "?"
            continue
        was = proposed.get(key)
        if was is None:
            continue
        if r.get("decision") == "reject":
            pairs[(was, REJECTED)] += 1
        elif r.get("decision") == "approve" and r.get("edited"):
            final = r.get("folder") or "?"
            pairs[(was, KEPT if final == was else final)] += 1
    return [(a, b, n) for (a, b), n in pairs.most_common()]


# ---- paused batches (checkpoints) ------------------------------------------------------


@dataclass
class Batch:
    id: str
    paused: list[str] = field(default_factory=list)  # note paths waiting at approval
    started: datetime | None = None


def _connect_ro(path: Path) -> sqlite3.Connection | None:
    if not path.exists():
        return None
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


# The latest checkpoint of each thread; a thread is paused if that checkpoint has a pending
# interrupt (the `approve` node waiting for the human).
PAUSED_SQL = """
SELECT c.thread_id FROM checkpoints c
JOIN (SELECT thread_id, MAX(checkpoint_id) AS last FROM checkpoints
      WHERE checkpoint_ns = '' GROUP BY thread_id) l
  ON c.thread_id = l.thread_id AND c.checkpoint_id = l.last AND c.checkpoint_ns = ''
WHERE EXISTS (SELECT 1 FROM writes w WHERE w.thread_id = c.thread_id
              AND w.checkpoint_id = c.checkpoint_id AND w.channel = '__interrupt__')
"""


def paused_batches(vault: Vault) -> list[Batch]:
    """Batches with notes paused at approval, newest first. Thread ids are `<batch>:<path>`."""
    conn = _connect_ro(vault.state_file(CHECKPOINTS))
    if conn is None:
        return []
    try:
        rows = [r[0] for r in conn.execute(PAUSED_SQL)]
    except sqlite3.Error:  # an empty or foreign database: nothing paused
        return []
    finally:
        conn.close()
    batches: dict[str, Batch] = {}
    for thread in rows:
        batch, _, path = thread.partition(":")
        if not path or vault.is_excluded(vault.root / path):
            continue
        b = batches.setdefault(batch, Batch(batch))
        b.paused.append(path)
    for b in batches.values():
        b.paused.sort()
        try:
            b.started = datetime.strptime(b.id, "%Y%m%d-%H%M%S")
        except ValueError:
            b.started = None  # a batch id given by hand
    return sorted(batches.values(), key=lambda b: (b.started or datetime.min, b.id), reverse=True)


# ---- index -----------------------------------------------------------------------------


@dataclass
class IndexStats:
    indexed: int  # notes in the index that are current
    total: int  # notes that belong in the index
    new_notes: list[str] = field(default_factory=list)  # not in the index yet
    changed_notes: list[str] = field(default_factory=list)  # changed since they were embedded
    removed_notes: list[str] = field(default_factory=list)  # in the index, gone from the vault
    new_folders: list[str] = field(default_factory=list)  # appeared since the last update
    gone_folders: list[str] = field(default_factory=list)  # gone since the last update
    exists: bool = False
    model: str | None = None  # embedding model the index was built with
    updated: datetime | None = None  # when the last update finished
    chunks: int = 0
    hidden_removed: int = 0

    @property
    def stale(self) -> int:
        return len(self.new_notes) + len(self.changed_notes)

    @property
    def removed(self) -> int:
        return len(self.removed_notes) + self.hidden_removed

    @property
    def fresh(self) -> bool:
        return self.exists and not self.stale and not self.removed and not self.new_folders


def index_stats(vault: Vault) -> IndexStats:
    """How current the related-notes index is. Reads the index read-only and hashes each note."""
    known: dict[str, str] = {}
    meta: dict[str, str] = {}
    chunks = 0
    conn = _connect_ro(vault.state_file(INDEX_NAME))
    if conn is not None:
        try:
            known = dict(conn.execute("SELECT path, sha FROM notes"))
            meta = dict(conn.execute("SELECT key, value FROM meta"))
            chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        except sqlite3.Error:
            pass
        finally:
            conn.close()
    paths = list(indexable(vault))
    new, changed = [], []
    for rel in paths:
        if rel not in known:
            new.append(rel)
            continue
        try:
            sha = sha256(vault.resolve(rel).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError):
            continue
        if known[rel] != sha:
            changed.append(rel)
    if "folders" in meta:  # folders recorded by the last finished update
        seen, now = set(json.loads(meta["folders"])), set(vault_folders(vault))
        new_folders, gone_folders = (
            sorted(now - seen),
            sorted(f for f in seen - now if not vault.is_excluded(vault.root / f)),
        )
    else:  # an index from before folders were recorded: folders with notes, none indexed
        folders = {rel.rsplit("/", 1)[0] for rel in paths}
        indexed = {rel.rsplit("/", 1)[0] for rel in paths if rel in known}
        new_folders, gone_folders = (sorted(folders - indexed) if known else []), []
    gone = set(known) - set(paths)
    visible = sorted(p for p in gone if not vault.is_excluded(vault.root / p))
    return IndexStats(
        indexed=len(paths) - len(new) - len(changed),
        total=len(paths),
        new_notes=new,
        changed_notes=changed,
        removed_notes=visible,
        hidden_removed=len(gone) - len(visible),
        new_folders=new_folders,
        gone_folders=gone_folders,
        exists=conn is not None,
        model=meta.get("model"),
        updated=_time(meta.get("updated")),
        chunks=chunks,
    )


# ---- eval results ------------------------------------------------------------------------


@dataclass
class EvalRun:
    date: str
    model: str
    folder: int  # exact-folder accuracy, %
    n: int
    cloud: bool


def best_eval(dirs: Iterable[Path]) -> dict[str, int]:
    """The best exact-folder % per model across every saved v1 run."""
    best: dict[str, int] = {}
    for r in eval_runs(dirs, last=0):
        best[r.model] = max(best.get(r.model, 0), r.folder)
    return best


def eval_runs(dirs: Iterable[Path], last: int = 6) -> list[EvalRun]:
    """Saved `eval` results (v1 only), oldest first. The same file in two places counts once."""
    seen, runs = set(), []
    for d in dirs:
        for path in sorted(Path(d).glob("2*.json")) if Path(d).is_dir() else []:
            if path.name in seen:
                continue
            seen.add(path.name)
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                meta, folder = data["meta"], data["summary"]["folder"]
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if meta.get("arch", "v1") != "v1" or not folder.get("n"):
                continue
            runs.append(
                EvalRun(
                    date=path.name[:8],
                    model=str(meta.get("model")),
                    folder=round(100 * folder["accuracy"]),
                    n=int(folder["n"]),
                    cloud=meta.get("provider") not in (None, "ollama"),
                )
            )
    runs.sort(key=lambda r: r.date)
    return runs[-last:] if last else runs


# ---- activity timeline -------------------------------------------------------------


@dataclass
class Event:
    time: datetime
    kind: str  # arrived, proposed, approved, edited, rejected, skipped, failed, applied, undone,
    # parked, unparked
    name: str  # the note's file name
    detail: str = ""  # where it went, or the proposal's confidence and time


def _name(path: str) -> str:
    return path.rsplit("/", 1)[-1].removesuffix(".md")


def activity(vault: Vault, log: ActivityLog, limit: int = 200) -> list[Event]:
    """What happened, newest first: Inbox arrivals, proposals, decisions, applies and undos.

    An approve is shown once: by its decision when one was logged, else (changes made before the
    activity log existed) by its undo-log entry."""
    events: list[Event] = []
    for r in log.records(INBOX):
        if r.get("event") == "arrived" and (t := _time(r.get("time"))):
            events.append(Event(t, "arrived", _name(r.get("path", ""))))
    decided: set[tuple[str, str]] = set()
    for r in log.records(DECISIONS):
        t = _time(r.get("time"))
        if t is None:
            continue
        name = _name(r.get("path", ""))
        if r.get("event") == "proposed":
            conf, secs = r.get("confidence"), r.get("seconds")
            info = f"{conf:.2f}, {secs:.0f}s" if isinstance(conf, int | float) and secs else ""
            events.append(Event(t, "proposed", name, f"{r.get('folder') or '?'}  ({info})"))
            continue
        decided.add((r.get("batch", ""), r.get("path", "")))
        decision, outcome = r.get("decision"), r.get("outcome")
        if outcome == "failed":
            kind = "failed"
        elif decision == "approve":
            kind = "edited" if r.get("edited") else "approved"
        elif decision == "park":
            continue  # the parking log has the parked event, with its snooze
        else:
            kind = {"reject": "rejected", "skip": "skipped", "keep": "kept"}.get(
                decision, str(decision)
            )
        events.append(Event(t, kind, name, "" if kind == "skipped" else r.get("folder") or ""))
    records = UndoLog.for_vault(vault).visible(vault)
    by_id = {r["id"]: r for r in records if "id" in r}
    for r in records:
        t = _time(r.get("time"))
        if t is None:
            continue
        if "undo" in r and (entry := by_id.get(r["undo"])):
            events.append(Event(t, "undone", _name(entry["dst"]), entry["src"].rsplit("/", 1)[0]))
        elif "id" in r and (r.get("batch", ""), r.get("src", "")) not in decided:
            events.append(Event(t, "applied", _name(r["dst"]), r["dst"].rsplit("/", 1)[0]))
    from vault_librarian.intake import records as parking

    for r in parking(vault):
        if (t := _time(r.get("time"))) and r.get("event") in ("parked", "unparked"):
            until = r.get("until", "")[:10] if r.get("event") == "parked" else ""
            events.append(
                Event(t, r["event"], _name(r.get("path", "")), f"until {until}" if until else "")
            )
    events.sort(key=lambda e: e.time, reverse=True)
    return events[:limit]
