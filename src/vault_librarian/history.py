"""The History page: applied changes from the undo log, grouped by batch, and undo.

Reads the undo log only. Every undo goes through `writer.undo_entries` after a confirm that lists
what will be restored; this page has no write path of its own.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.screen import Screen
from textual.widgets import Footer, OptionList, Static
from textual.widgets.option_list import Option

from vault_librarian.tui import ConfirmScreen, page_bar
from vault_librarian.vault import Vault
from vault_librarian.writer import UndoLog, parse_header, undo_entries

CONFIRM_LIST = 12  # changes listed by name in a confirm; the rest are counted


@dataclass
class Change:
    record: dict[str, Any]
    undone: str | None = None  # when it was undone

    @property
    def id(self) -> str:
        return self.record["id"]

    @property
    def name(self) -> str:
        return self.record["dst"].rsplit("/", 1)[-1].removesuffix(".md")

    @property
    def time(self) -> datetime | None:
        return _time(self.record.get("time"))


@dataclass
class Batch:
    id: str
    changes: list[Change] = field(default_factory=list)  # newest first

    @property
    def applied(self) -> list[Change]:
        return [c for c in self.changes if not c.undone]


def _time(value: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def batches(records: list[dict[str, Any]]) -> list[Batch]:
    """Undo-log records as batches, the one with the newest change first; changes newest first."""
    undone = {r["undo"]: r.get("time", "") for r in records if "undo" in r}
    by_id: dict[str, Batch] = {}
    for r in reversed([r for r in records if "id" in r]):
        batch = by_id.setdefault(r["batch"], Batch(r["batch"]))
        batch.changes.append(Change(r, undone.get(r["id"])))
    return list(by_id.values())


def frontmatter_diff(record: dict[str, Any]) -> list[tuple[str, str, str]]:
    """What apply changed in the frontmatter, as (key, before, after); '' for absent."""
    try:
        old = parse_header(record.get("old_header", ""))
        new = parse_header(record.get("new_header", ""))
    except ValueError:
        return []
    return [
        (k, show(old.get(k)), show(new.get(k)))
        for k in dict.fromkeys([*old, *new])
        if old.get(k) != new.get(k)
    ]


def show(value: Any) -> str:
    """A frontmatter value on one line ('' for absent)."""
    if value is None:
        return ""
    return ", ".join(map(str, value)) if isinstance(value, list) else str(value)


def _ago(t: datetime | None, now: datetime) -> str:
    if t is None:
        return "?"
    s = max(0, int((now - t).total_seconds()))
    for size, unit in ((86400, "d"), (3600, "h"), (60, "m")):
        if s >= size:
            return f"{s // size}{unit} ago"
    return "just now"


def restore_lines(changes: list[Change]) -> str:
    """The confirm's list: each note and where it goes back to."""
    lines = []
    for c in changes[:CONFIRM_LIST]:
        r = c.record
        where = "back to " + r["src"] if r["src"] != r["dst"] else "in place"
        lines.append(f"  {r['dst']}\n      → {where}")
    if len(changes) > CONFIRM_LIST:
        lines.append(f"  … and {len(changes) - CONFIRM_LIST} more")
    return "\n".join(lines)


UNDO_NOTE = (
    "\n\nFrontmatter is restored and the appended Related links removed. Edits to the "
    "note body since are kept. A note edited in its frontmatter or links since is left "
    "alone and reported."
)


class HistoryPage(Screen):
    DEFAULT_CSS = """
    HistoryPage #bar { height: 1; padding: 0 1; background: $panel; }
    HistoryPage #changes { width: 3fr; min-width: 50; height: 1fr; border: none;
                           border-right: solid $panel; }
    HistoryPage #detail { width: 2fr; min-width: 36; height: 1fr; padding: 0 1; }
    HistoryPage #detail Static { height: auto; }
    """
    BINDINGS = [
        Binding("enter", "undo_here", "Undo this"),
        Binding("space", "mark", "Mark"),
        Binding("ctrl+s", "undo_marked", "Undo marked"),
        Binding("u", "undo_newest", "Undo newest"),
        Binding("r", "reload", "Refresh"),
    ]

    def __init__(
        self,
        vault: Vault,
        now: Callable[[], datetime] = datetime.now,
        busy: Callable[[], bool] = lambda: False,
    ) -> None:
        super().__init__()
        self.vault, self.now = vault, now
        self.busy = busy  # True while the Inbox page is applying: undo waits for it
        self.batches: list[Batch] = []
        self.changes: dict[str, Change] = {}
        self.marked: set[str] = set()

    def compose(self) -> ComposeResult:
        yield Static(page_bar("history"), id="bar")
        with Horizontal():
            yield OptionList(id="changes")
            with VerticalScroll(id="detail"):
                yield Static(id="info")
        yield Footer()

    def on_mount(self) -> None:
        self.load()

    def on_screen_resume(self) -> None:
        self.load()

    def action_reload(self) -> None:
        self.load()

    # ---- the list ----------------------------------------------------

    def load(self) -> None:
        """Read the undo log again and redraw, keeping the highlighted row where it can."""
        self.batches = batches(UndoLog.for_vault(self.vault).visible(self.vault))
        self.changes = {c.id: c for b in self.batches for c in b.changes}
        self.marked &= {c.id for c in self.changes.values() if not c.undone}
        applied = sum(len(b.applied) for b in self.batches)
        undone = len(self.changes) - applied
        self.query_one("#bar", Static).update(
            page_bar(
                "history", f"{applied} applied · {undone} undone · {len(self.batches)} batch(es)"
            )
        )
        self._redraw()

    def _redraw(self) -> None:
        options = self.query_one("#changes", OptionList)
        keep = options.highlighted_option.id if options.highlighted_option else None
        now = self.now()
        rows: list[Option] = []
        for b in self.batches:
            head = Text.assemble(
                ("batch ", "dim"), (b.id, "bold"), (f"  {len(b.applied)} applied", "")
            )
            if len(b.applied) < len(b.changes):
                head.append(f" · {len(b.changes) - len(b.applied)} undone", "dim")
            rows.append(Option(head, id=f"b:{b.id}"))
            for c in b.changes:
                rows.append(Option(self._row(c, now), id=f"c:{c.id}"))
        options.clear_options()
        options.add_options(rows)
        if not rows:
            self.query_one("#info", Static).update(
                Text(
                    "No changes applied yet. Notes filed from the Inbox show up here, and can be "
                    "undone.",
                    style="dim",
                )
            )
            return
        ids = [r.id for r in rows]
        options.highlighted = ids.index(keep) if keep in ids else (1 if len(rows) > 1 else 0)
        self._highlighted()  # the same row stays highlighted without an event: redraw its detail

    def _row(self, c: Change, now: datetime) -> Text:
        mark = ("■ ", "bold yellow") if c.id in self.marked else ("  ", "")
        folder = c.record["dst"].rsplit("/", 1)[0] if "/" in c.record["dst"] else ""
        if c.undone:
            return Text.assemble(
                "  ",
                mark,
                (f"{_ago(c.time, now):>8}  ", "dim"),
                ("↶ ", "red"),
                (c.name, "dim strike"),
                (f" → {folder}", "dim"),
            )
        return Text.assemble(
            "  ",
            mark,
            (f"{_ago(c.time, now):>8}  ", "dim"),
            ("✓ ", "green"),
            c.name,
            (f" → {folder}", "dim"),
        )

    def _here(self) -> Batch | Change | None:
        options = self.query_one("#changes", OptionList)
        option = options.highlighted_option
        if option is None or option.id is None:
            return None
        kind, key = option.id.split(":", 1)
        if kind == "b":
            return next(b for b in self.batches if b.id == key)
        return self.changes[key]

    @on(OptionList.OptionHighlighted, "#changes")
    def _highlighted(self) -> None:
        self.query_one("#info", Static).update(self._detail(self._here()))

    @on(OptionList.OptionSelected, "#changes")
    def _selected(self) -> None:
        self.action_undo_here()

    # ---- the detail pane ---------------------------------------------

    def _detail(self, here: Batch | Change | None) -> Text:
        if here is None:
            return Text("")
        now = self.now()
        if isinstance(here, Batch):
            out = Text.assemble(("Batch ", "bold"), (here.id, "bold"), "\n")
            out.append(
                f"{len(here.applied)} applied, {len(here.changes) - len(here.applied)} undone\n\n",
                "dim",
            )
            for c in here.changes:
                out.append("↶ " if c.undone else "✓ ", "red" if c.undone else "green")
                out.append(f"{c.name}\n", "dim strike" if c.undone else "")
            if here.applied:
                out.append("\nenter undoes the whole batch", "dim")
            return out
        r = here.record
        out = Text.assemble((here.name, "bold"), "\n")
        if r["src"] != r["dst"]:
            out.append("from ", "dim").append(f"{r['src']}\n").append("to   ", "dim")
            out.append(f"{r['dst']}\n")
        else:
            out.append("in place ", "dim").append(f"{r['dst']}\n")
        out.append(f"{_ago(here.time, now)} · {r.get('time', '?')} · batch {r['batch']}\n", "dim")
        if here.undone:
            out.append(f"undone {here.undone}\n", "red")
        diff = frontmatter_diff(r)
        if diff:
            out.append("\nfrontmatter\n", "bold")
            for key, before, after in diff:
                out.append(f"  {key}: ")
                if before:
                    out.append(before, "red strike").append(" → ", "dim")
                out.append(after or "(removed)", "green" if after else "dim")
                out.append("\n")
        links = [line[2:] for line in r.get("appended", "").splitlines() if line.startswith("- ")]
        if links:
            out.append("\nRelated links added\n", "bold")
            for link in links:
                out.append(f"  {link}\n", "cyan")
        if not here.undone:
            out.append("\nenter undoes this change · space marks it", "dim")
        return out

    # ---- undo --------------------------------------------------------

    def action_mark(self) -> None:
        here = self._here()
        if isinstance(here, Batch):
            ids = {c.id for c in here.applied}
            self.marked = self.marked - ids if ids <= self.marked else self.marked | ids
        elif here is not None and not here.undone:
            self.marked ^= {here.id}
        else:
            return
        self._redraw()

    def action_undo_here(self) -> None:
        here = self._here()
        if isinstance(here, Batch):
            if not here.applied:
                self.notify("Everything in this batch is already undone.")
                return
            self._confirm(here.applied, f"Undo batch {here.id}?")
        elif here is not None:
            if here.undone:
                self.notify("Already undone.")
                return
            self._confirm([here], "Undo this change?")

    def action_undo_marked(self) -> None:
        chosen = [c for b in self.batches for c in b.applied if c.id in self.marked]
        if not chosen:
            self.notify("Nothing marked: space marks a change (or a whole batch).")
            return
        self._confirm(chosen, f"Undo {len(chosen)} marked change(s)?")

    def action_undo_newest(self) -> None:
        applied = [e for e in UndoLog.for_vault(self.vault).applied() if e["id"] in self.changes]
        if not applied:
            self.notify("Nothing to undo.")
            return
        self._confirm([self.changes[applied[-1]["id"]]], "Undo the newest change?")

    def _confirm(self, changes: list[Change], title: str) -> None:
        if self.busy():
            self.notify(
                "The Inbox page is applying a change; undo when it has finished.",
                severity="warning",
            )
            return

        def done(yes: bool | None) -> None:
            if yes:
                self.undo([c.id for c in changes])

        self.app.push_screen(ConfirmScreen(title, Text(restore_lines(changes) + UNDO_NOTE)), done)

    def undo(self, ids: list[str]) -> None:
        if self.busy():  # it may have started while the confirm was open
            self.notify(
                "The Inbox page is applying a change; nothing was undone.", severity="warning"
            )
            return
        results = undo_entries(self.vault, ids)
        failed = [(e, err) for e, err in results if err]
        done = len(results) - len(failed)
        if done:
            self.notify(f"restored {done} note(s)")
        for _, error in failed:
            self.notify(f"not undone: {error}", severity="error", timeout=10)
        self.marked -= set(ids)
        self.load()
