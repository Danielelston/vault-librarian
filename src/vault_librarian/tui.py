"""The Inbox page of the TUI: triage with a note preview, an edit form and propose-ahead.

A front end only. It builds the same answers the `triage` prompt does and hands them to
`triage.advance()`; approval, validation, checks and the single write path stay in the graph. Graph
calls run on one `Runner` thread, so the next note is proposed while you review this one.

The page lives in the app from `home.py`. Messages from the runner thread go to the app (always
running) which hands them to the page, so a page can be prepared before it is first shown.
"""

from collections import Counter
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any, Literal

from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.screen import ModalScreen, Screen
from textual.suggester import SuggestFromList
from textual.widgets import (
    Button,
    Footer,
    Input,
    Label,
    ListItem,
    ListView,
    Markdown,
    OptionList,
    Select,
    SelectionList,
    Static,
)
from textual.widgets.option_list import Option

from vault_librarian.activity import ActivityLog
from vault_librarian.runner import AHEAD, NOW, Runner, Setup
from vault_librarian.schemas import VaultFacts, check_dest, folder_check
from vault_librarian.triage import (
    Step,
    advance,
    can_approve,
    edit_defaults,
    forget,
    form_edits,
    outcome,
    pending_lines,
)
from vault_librarian.vault import Vault

State = Literal[
    "new",
    "proposing",
    "ready",
    "needs-human",
    "working",
    "applied",
    "rejected",
    "skipped",
    "parked",
    "kept",
    "failed",
]
FINISHED = frozenset({"applied", "rejected", "skipped", "parked", "kept", "failed"})
WAITING = frozenset({"ready", "needs-human"})  # paused at `approve`, waiting for the human
STAGED = {
    "approve": ("✓", "bold green"),
    "reject": ("✗", "bold red"),
    "skip": ("–", "bold"),
    "park": ("⏸", "bold cyan"),
    "keep": ("=", "bold green"),
}
RERUNNABLE = frozenset({"ready", "needs-human", "rejected", "skipped", "failed"})  # not applied
MARK = {
    "new": ("·", "dim"),
    "proposing": ("…", "cyan"),
    "working": ("…", "cyan"),
    "ready": ("?", "bold"),
    "needs-human": ("!", "yellow"),
    "applied": ("✓", "green"),
    "rejected": ("✗", "red"),
    "skipped": ("–", "dim"),
    "parked": ("⏸", "cyan"),
    "kept": ("=", "green"),
    "failed": ("!", "red"),
}


@dataclass
class Item:
    path: str
    state: State = "new"
    pending: dict[str, Any] | None = None
    message: str = ""
    future: Future | None = None
    answered: bool = False  # the last step was the human's answer, not a start
    staged: str | None = None  # approve / reject / skip / park, marked but not yet submitted
    in_place: bool = False  # made outside the Inbox: proposed with its own folder kept


@dataclass
class Result:
    """What the app hands back to the CLI on exit."""

    batch: str
    counts: Counter = field(default_factory=Counter)
    unfinished: int = 0


class Stepped(Message):
    """A graph call finished on the runner thread. Posted to the app, handed to `page`."""

    def __init__(self, page: "InboxScreen", path: str, future: Future) -> None:
        super().__init__()
        self.page = page
        self.path = path
        self.future = future


class Stopped(Message):
    """The runner threads have finished; safe to exit."""


class RunnerReady(Message):
    def __init__(self, page: "InboxScreen", error: BaseException | None) -> None:
        super().__init__()
        self.page = page
        self.error = error


PAGES = (
    ("1", "inbox", "Inbox"),
    ("2", "history", "History"),
    ("3", "index", "Index"),
    ("4", "audit", "Audit"),
)


def page_bar(current: str, detail: str = "") -> Text:
    """The line at the top of every page: where you are and where the number keys go."""
    out = Text.assemble(("vault-librarian  ", "bold"), ("0 ", "bold yellow"))
    out.append("Home", "reverse" if current == "home" else "")
    for key, name, title in PAGES:
        out.append(" · ", "dim")
        out.append(f"{key} ", "bold yellow").append(title, "reverse" if current == name else "")
    if detail:
        out.append(f"    {detail}", "dim")
    return out


class Lines(Static):
    """Rows that are each cut to the widget's width, never wrapped, redrawn when it resizes."""

    def __init__(self, id: str) -> None:
        super().__init__("", id=id)
        self.lines: list[Text] = []

    def show(self, lines: list[Text]) -> None:
        self.lines = lines
        self.refresh(layout=True)

    def render(self) -> Text:
        width = max(20, self.content_size.width)
        return Text("\n").join(one_line(line, width) for line in self.lines)

    def on_resize(self) -> None:
        self.refresh()


def one_line(text: Text, width: int) -> Text:
    """Cut to `width` with an ellipsis. Textual wraps long lines even when told not to."""
    text = text.copy()
    text.truncate(width, overflow="ellipsis")
    return text


class ConfirmScreen(ModalScreen[bool]):
    """Yes or no, with what will happen spelled out."""

    DEFAULT_CSS = """
    ConfirmScreen { align: center middle; }
    ConfirmScreen #box { width: 80; height: auto; padding: 1 2; border: thick $warning;
                         background: $surface; }
    ConfirmScreen #buttons { height: auto; margin-top: 1; }
    """
    BINDINGS = [Binding("y", "answer(True)", "Yes"), Binding("n,escape", "answer(False)", "No")]

    def __init__(self, title: str, body: str | Text) -> None:
        super().__init__()
        self.title_text, self.body = title, body  # Text: shown as is, never read as markup

    def compose(self) -> ComposeResult:
        with Vertical(id="box"):
            yield Label(Text(self.title_text, style="bold"))
            yield Static(self.body)
            with Horizontal(id="buttons"):
                yield Button("Yes (y)", variant="warning", id="yes")
                yield Button("No (n)", id="no")

    def action_answer(self, yes: bool) -> None:
        self.dismiss(yes)

    @on(Button.Pressed)
    def _pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "yes")


def folder_level(folders: tuple[str, ...] | list[str], typed: str) -> tuple[str, list[str]]:
    """The folders to list under the folder field: one level of the tree, filtered by what is typed.

    A complete folder name lists its subfolders; otherwise its parent's subfolders that start with
    the last part typed (case-insensitive). Returns (a heading for the level, the folders)."""
    typed = typed.strip().lstrip("/")
    exact = {f.lower(): f for f in folders}
    if typed.rstrip("/").lower() in exact and (typed.endswith("/") or _children(folders, typed)):
        parent, part = exact[typed.rstrip("/").lower()], ""
    else:
        parent, _, part = typed.rpartition("/")
    kids = [
        f
        for f in _children(folders, parent)
        if f.rsplit("/", 1)[-1].lower().startswith(part.lower())
    ]
    return (parent + "/" if parent else "top level"), kids


def _children(folders, parent: str) -> list[str]:
    parent = parent.strip("/").lower()
    depth = parent.count("/") + 1 if parent else 0
    return [
        f
        for f in folders
        if f.count("/") == depth and (not parent or f.lower().startswith(parent + "/"))
    ]


class Form(VerticalScroll, can_focus=False):
    """Scrolls when the terminal is short; never takes focus itself, so a field always has it."""


class FolderInput(Input):
    """The folder field: ↓ moves into the list of folders under it."""

    BINDINGS = [Binding("down", "to_list", show=False)]

    def action_to_list(self) -> None:
        options = self.screen.query_one("#folders", OptionList)
        if options.display and options.option_count:
            options.focus()
            options.highlighted = 0


class EditScreen(ModalScreen[dict[str, Any] | None]):
    """The edit form: real choices from the vault instead of a typed line."""

    BINDINGS = [Binding("escape", "cancel", "Cancel"), Binding("ctrl+s", "save", "Save")]

    def __init__(self, pending: dict[str, Any], facts: VaultFacts, vault: Vault) -> None:
        super().__init__()
        self.pending = pending
        self.facts = facts
        self.vault = vault
        self.existing = list(pending.get("existing_tags", []))
        self.links = list(pending.get("links", []))

    def compose(self) -> ComposeResult:
        folder, kind, tags, keep, project = edit_defaults(self.pending)
        added = [t for t in tags if t not in self.existing]
        types = sorted(self.facts.types)
        with Form(id="form"):
            yield Label(Text.assemble(("Edit  ", "bold"), self.pending["note_path"]))
            yield Label("folder")
            yield FolderInput(
                folder,
                id="folder",
                suggester=SuggestFromList(self.facts.folders, case_sensitive=False),
            )
            yield Label("", id="level")
            yield OptionList(id="folders")
            yield Label("type")
            yield Select(
                [(t, t) for t in types],
                value=kind if kind in types else Select.NULL,
                id="type",
            )
            kept = ", ".join(self.existing) or "none"
            yield Label(f"tags to add, comma-separated  (existing, always kept: {kept})")
            yield Input(", ".join(added), id="tags")
            yield Label("project  (empty for none; under Projects/ and Areas/ the folder decides)")
            yield Input(
                project,
                id="project",
                suggester=SuggestFromList(sorted(self.facts.projects), case_sensitive=False),
            )
            if self.links:
                yield Label("related links")
                yield SelectionList[int](
                    *[
                        (f"[[{link['link']}]]  {link['reason']}", n, n in keep)
                        for n, link in enumerate(self.links, 1)
                    ],
                    id="links",
                )
            yield Static("", id="error")
            yield Label(Text("enter save · esc cancel · tab next · ↓ folder list", style="dim"))
            with Horizontal(id="buttons"):
                yield Button("Save", variant="primary", id="save")
                yield Button("Cancel", id="cancel")

    def on_mount(self) -> None:
        self._list_folders(self._value("#folder"))
        self.query_one("#folder", Input).focus()

    @on(Input.Changed, "#folder")
    def _folder_changed(self, event: Input.Changed) -> None:
        self._list_folders(event.value)

    def _list_folders(self, typed: str) -> None:
        heading, kids = folder_level(self.facts.folders, typed)
        shown = Text.assemble(("folders in ", "dim"), heading)
        if not kids:
            shown.append("  (none match)" if typed.strip() else "", "dim")
        self.query_one("#level", Label).update(shown)
        options = self.query_one("#folders", OptionList)
        options.clear_options()
        options.add_options([Option(k.rsplit("/", 1)[-1] + "/", id=k) for k in kids])
        options.display = bool(kids)
        self._folder_hint(typed)

    def _folder_hint(self, typed: str) -> None:
        """Under the folder field: what a new folder would break. A warning, not a refusal (D23)."""
        dest = folder_check(typed, self.vault) if typed.strip().strip("/") else None
        hint = Text()
        if dest and dest.new and not dest.errors:
            hint.append(f"new folder: {dest.new[-1]}/ (you confirm it on submit)\n", "cyan")
            for w in dest.warnings:
                hint.append(f"! {w}\n", "yellow")
        elif dest and dest.warnings and not dest.errors:
            hint.append("".join(f"! {w}\n" for w in dest.warnings), "yellow")
        self.query_one("#error", Static).update(hint)

    @on(OptionList.OptionSelected, "#folders")
    def _folder_picked(self, event: OptionList.OptionSelected) -> None:
        field = self.query_one("#folder", Input)
        field.value = event.option.id or field.value
        field.cursor_position = len(field.value)
        field.focus()

    def _value(self, selector: str) -> str:
        return self.query_one(selector, Input).value

    def edits(self) -> dict[str, Any] | str:
        """The edits to send, or an error to show (the form stays open)."""
        folder = self._value("#folder").strip().strip("/")
        problems = check_dest(folder, self.vault)
        if problems:
            return problems[0]
        kind = self.query_one("#type", Select).value
        if kind is Select.NULL:
            return "choose a type"
        added = [t for t in self._value("#tags").split(",")]
        keep = self.query_one("#links", SelectionList).selected if self.links else []
        return form_edits(
            folder,
            str(kind),
            self.existing + added,
            sorted(keep),
            self._value("#project"),
            self.links,
        )

    def action_save(self) -> None:
        result = self.edits()
        if isinstance(result, str):
            self.query_one("#error", Static).update(Text(f"x {result}", style="red"))
            return
        self.dismiss(result)

    def action_cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#save")
    def _save_pressed(self) -> None:
        self.action_save()

    @on(Button.Pressed, "#cancel")
    def _cancel_pressed(self) -> None:
        self.action_cancel()

    @on(Input.Submitted)
    def _submitted(self, event: Input.Submitted) -> None:
        self.action_save()


class InboxScreen(Screen):
    DEFAULT_CSS = """
    InboxScreen #bar { height: 1; padding: 0 1; background: $panel; }
    InboxScreen #side { width: 42; border-right: solid $panel; }
    InboxScreen #queue { height: 1fr; }
    InboxScreen #tally { height: auto; padding: 1 1 0 1; border-top: solid $panel; }
    InboxScreen #review { padding: 0 1; }
    InboxScreen #proposal { height: auto; max-height: 50%; padding-bottom: 1;
                            border-bottom: solid $panel; }
    InboxScreen #body { height: 1fr; }
    EditScreen { align: center middle; }
    #form { width: 90; height: auto; max-height: 95%; padding: 0 2; border: thick $primary;
            background: $surface; }
    #form Label { margin-top: 1; }
    #form Input, #form Select { margin: 0; }
    #form SelectionList { height: auto; max-height: 8; }
    #form #folders { height: auto; max-height: 6; }
    #form #level { margin-top: 0; }
    #buttons { height: auto; margin-top: 1; }
    #error { height: auto; }
    """
    BINDINGS = [
        Binding("a", "answer('approve')", "Approve"),
        Binding("e", "edit", "Edit"),
        Binding("r", "answer('reject')", "Reject"),
        Binding("s", "answer('skip')", "Skip"),
        Binding("p", "answer('park')", "Park"),
        Binding("k", "answer('keep')", "Keep as is"),
        Binding("ctrl+s", "submit", "Submit marked"),
        Binding("ctrl+r", "rerun", "Rerun"),
    ]

    def __init__(
        self,
        vault: Vault,
        targets: list[str],
        batch: str,
        setup: Setup,
        log: ActivityLog | None = None,
        in_place: set[str] | frozenset[str] = frozenset(),
    ) -> None:
        super().__init__()
        self.log_activity = log  # written on the runner thread only (inside advance)
        self.vault = vault
        self.batch_id = batch  # not `batch`: Textual's Widget.batch() is a method it calls
        self.items = [Item(path, in_place=path in in_place) for path in targets]
        self.runner = Runner(setup)
        self.facts = VaultFacts.from_vault(vault)  # the edit form's choices, read now (not code)
        self.current = 0
        self.ready = False
        self.closing = False
        self.started = False
        self.shown = False  # composed and on screen at least once (is_mounted lags in on_mount)
        self.start_error: str | None = None
        self.index_warning = ""  # shown in the bar; see check_index

    # ---- layout ------------------------------------------------------

    def compose(self) -> ComposeResult:
        yield Static(self._bar(), id="bar")
        with Horizontal():
            rows = [ListItem(Label(self._row(it)), id=f"n{i}") for i, it in enumerate(self.items)]
            with Vertical(id="side"):
                yield ListView(*rows, id="queue", initial_index=self.current)
                yield Static(self._tally(), id="tally")
            with Vertical(id="review"):
                yield Static("", id="proposal")
                with VerticalScroll(id="body"):
                    yield Markdown("", id="note")
        yield Footer()

    def _bar(self) -> Text:
        bar = page_bar("inbox", f"batch {self.batch_id} · {len(self.items)} note(s)")
        if self.index_warning:
            bar.append(f"    ⚠ {self.index_warning} · 3 Index", "yellow")
        return bar

    @work(thread=True, exclusive=True, group="index-check")
    def check_index(self) -> None:
        """Warn in the bar when related-note suggestions would miss notes (the index is behind).
        A session updates the index as it starts, so this mostly catches notes changed since."""
        from vault_librarian.stats import index_stats  # stats reads triage, which this page uses

        s = index_stats(self.vault)
        if not s.exists:
            warning = "no related-notes index"
        elif s.stale or s.removed:
            warning = f"index behind: {s.stale + s.removed} note(s) new, changed or gone"
        else:
            warning = ""
        self.app.call_from_thread(self._index_checked, warning)

    def _index_checked(self, warning: str) -> None:
        self.index_warning = warning
        if self.shown:
            self.query_one("#bar", Static).update(self._bar())

    def on_screen_resume(self) -> None:
        self.check_index()

    def start(self, app: App) -> None:
        """Start the graph thread (index, checkpoints). Safe before the page is first shown:
        nothing is proposed until it is."""
        if self.started:
            return
        self.started = True
        self._post_to = app  # the runner thread posts here; the app is always running
        self.runner.start().add_done_callback(
            lambda f: app.post_message(RunnerReady(self, f.exception()))
        )

    def on_mount(self) -> None:
        self.shown = True
        self.start(self.app)
        for item in self.items:
            self._refresh_row(item)
        self._show()
        self._schedule()

    def focus_note(self, path: str) -> None:
        """Put `path` on screen (from home's Inbox list)."""
        n = next((i for i, it in enumerate(self.items) if it.path == path), None)
        if n is None:
            return
        if self.shown:
            self.query_one("#queue", ListView).index = n
        else:
            self.current = n

    def runner_ready(self, error: BaseException | None) -> None:
        if error is not None:
            self.start_error = f"could not start: {type(error).__name__}: {error}"
            self._show()
            return
        self.ready = True
        self._show()
        self._schedule()
        if self.shown:  # the session has just updated the index; anything still behind?
            self.check_index()  # (a page prepared in the background checks when first shown)

    # ---- scheduling --------------------------------------------------

    def _start(self, i: int, priority: int) -> None:
        item = self.items[i]
        item.state, item.answered = "proposing", False
        self._submit(item, priority, lambda g: self._advance(g, item))

    def _advance(self, graph, item: Item, answer: dict[str, Any] | None = None) -> Step:
        """Runs on the runner thread; the activity log is only ever written from there."""
        keep = item.path.rsplit("/", 1)[0] if item.in_place else None
        return advance(
            graph, self.batch_id, item.path, answer, log=self.log_activity, keep_folder=keep
        )

    def _submit(self, item: Item, priority: int, fn) -> None:
        item.future = self.runner.submit(priority, fn)
        app = self._post_to
        item.future.add_done_callback(lambda f: app.post_message(Stepped(self, item.path, f)))
        self._refresh_row(item)

    def _schedule(self) -> None:
        """Start the note on screen if needed, then propose at most one note ahead of it."""
        if not self.ready or self.closing or not self.shown:
            return  # prepared in the background: propose nothing until the page is shown
        if self.items and self.items[self.current].state == "new":
            self._start(self.current, NOW)
        if any(it.state == "proposing" for n, it in enumerate(self.items) if n != self.current):
            return
        ahead = next(
            (n for n in range(self.current + 1, len(self.items)) if self.items[n].state == "new"),
            None,
        )
        if ahead is not None:
            self._start(ahead, AHEAD)

    def stepped(self, message: Stepped) -> None:
        i = next(n for n, it in enumerate(self.items) if it.path == message.path)
        item = self.items[i]
        if message.future is not item.future or message.future.cancelled():
            return  # superseded: the note was moved off screen before its start ran
        error = message.future.exception()
        if error is not None:
            item.state, item.pending = "failed", None
            item.message = f"{type(error).__name__}: {error}"
        else:
            self._take(item, message.future.result())
        self._refresh_row(item)
        if i == self.current:
            if item.state in FINISHED:
                self._next_open()
            self._show()
        self._schedule()

    def _take(self, item: Item, step: Step) -> None:
        if step.pending is not None:
            item.pending = step.pending
            item.state = "ready" if can_approve(step.pending) else "needs-human"
            return
        item.pending = None
        item.state, item.message = outcome(step.values)

    def _next_open(self) -> None:
        order = list(range(self.current + 1, len(self.items))) + list(range(self.current))
        for n in order:
            if self.items[n].state not in FINISHED and self.items[n].staged is None:
                if self.shown:
                    self.query_one("#queue", ListView).index = n
                else:
                    self.current = n
                return

    # ---- view --------------------------------------------------------

    def _row(self, item: Item) -> Text:
        """The icon shows the note's state, or your marked choice; finished notes are dimmed."""
        folder, _, name = item.path.rpartition("/")
        if item.staged:
            mark, style = STAGED[item.staged]
            label = Text(name)
        else:
            mark, style = MARK[item.state]
            label = Text(name, style="dim" if item.state in FINISHED else style)
        if item.in_place:
            label.append(f"  in {folder}", "dim")
        return Text.assemble((f"{mark} ", style), label)

    def _tally(self) -> Text:
        """The footer of the queue: what is marked and waiting for ctrl+s, and what is done."""
        marked = Counter(it.staged for it in self.items if it.staged and it.state in WAITING)
        done = Counter(it.state for it in self.items if it.state in FINISHED)
        out = Text()
        if marked:
            out.append("marked  ", "bold")
            out.append(" · ".join(f"{n} {k}" for k, n in sorted(marked.items())))
            out.append("\nctrl+s to submit\n", "dim")
        else:
            out.append("nothing marked\n", "dim")
        if done:
            out.append("done    ", "bold")
            out.append(" · ".join(f"{n} {k}" for k, n in sorted(done.items())))
            out.append("\n")
        left = sum(1 for it in self.items if it.state not in FINISHED)
        out.append(f"{left} of {len(self.items)} open", "dim")
        return out

    def _refresh_row(self, item: Item) -> None:
        if not self.shown:
            return
        i = self.items.index(item)
        self.query_one(f"#n{i} Label", Label).update(self._row(item))
        self.query_one("#tally", Static).update(self._tally())
        self.refresh_bindings()

    def _show(self) -> None:
        if not self.items or not self.shown:
            return
        item = self.items[self.current]
        out = Text.assemble((item.path, "bold"), "  ", (item.state, MARK[item.state][1]), "\n")
        if self.start_error:
            out.append(self.start_error, "red")
        elif not self.ready:
            out.append("starting: loading the index and model…", "cyan")
        elif item.state in ("new", "proposing"):
            out.append("proposing…", "cyan")
        elif item.state == "working":
            out.append("working…", "cyan")
        elif item.pending is not None:
            for line in pending_lines(item.pending):
                style = {"x": "red", "!": "yellow", "n": "cyan"}.get(line[:1], "")
                out.append(line + "\n", style)
            if item.staged:
                out.append(f"\nmarked: {item.staged}", STAGED[item.staged][1])
                out.append("   ctrl+s submits marked notes · same key again unmarks", "dim")
        else:
            out.append(item.message)
        self.query_one("#proposal", Static).update(out)
        try:
            body = self.vault.read_note(item.path).body
        except Exception as exc:  # moved by an approve, or unreadable: say so, don't crash
            body = f"*(note not readable here: {exc})*"
        self.query_one("#note", Markdown).update(body)
        self.refresh_bindings()

    @on(ListView.Highlighted, "#queue")
    def _moved(self, event: ListView.Highlighted) -> None:
        if event.list_view.index is None or event.list_view.index == self.current:
            return
        left = self.items[self.current]
        if left.state == "proposing" and left.future and left.future.cancel():
            left.state = "new"  # never started; frees the thread for the note now on screen
            self._refresh_row(left)
        self.current = event.list_view.index
        self._show()
        self._schedule()

    # ---- actions -----------------------------------------------------

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if action == "submit":
            return self.marked() > 0 or None
        if action == "rerun":
            return bool(self.items) and self.items[self.current].state in RERUNNABLE or None
        if not self.items:
            return False
        item = self.items[self.current]
        if item.state not in WAITING:
            return None  # shown greyed out
        if action == "answer" and parameters == ("approve",):
            return can_approve(item.pending) or None
        return True

    def action_answer(self, action: str) -> None:
        """Mark the note; nothing is sent until submit, so a slip is undone by another key."""
        item = self.items[self.current]
        if item.state not in WAITING or (action == "approve" and not can_approve(item.pending)):
            return
        if action == "keep" and not item.in_place:
            self.notify(
                "Keep as is is for notes made in place; an Inbox note is filed, skipped or parked."
            )
            return
        item.staged = None if item.staged == action else action
        self.app.quit_armed = False
        self._refresh_row(item)
        if item.staged:
            self._next_open()
        self._show()

    def action_submit(self) -> None:
        """Submit the marks, after a confirm naming any folder an approve would create (D23)."""
        new: dict[str, list[str]] = {}
        for item in self.items:
            if item.staged == "approve" and item.state in WAITING and item.pending:
                for folder in item.pending.get("new_folders") or []:
                    new.setdefault(folder, []).extend(item.pending.get("folder_warnings") or [])
        if not new:
            self.send_marked()
            return
        body = Text()
        for folder, warnings in new.items():
            body.append(f"{folder}/\n", "bold")
            for w in dict.fromkeys(warnings):
                body.append(f"    ! {w}\n", "yellow")
        body.append(
            "\nThe folders are created with the notes; undo removes them again if they are "
            "empty. No: nothing is sent, and your marks stay.",
            "dim",
        )

        def done(yes: bool | None) -> None:
            if yes:
                self.send_marked()

        self.app.push_screen(ConfirmScreen(f"Create {len(new)} new folder(s)?", body), done)

    def send_marked(self) -> None:
        """Send every marked note's answer, in queue order. Approves are applied now. A park is
        recorded (the note is not touched) and leaves the batch; keep as is records a note made in
        place as reviewed where it is, without writing to it. Neither reaches `apply`."""
        from datetime import datetime

        from vault_librarian.intake import park
        from vault_librarian.ledger import Ledger

        for item in self.items:
            if item.staged and item.state in WAITING:
                action, item.staged = item.staged, None
                if action == "park":
                    park(self.vault, item.path, datetime.now())
                elif action == "keep":
                    Ledger.for_vault(self.vault).record(item.path, "in-place")
                self._send(item, {"action": action})
        self.app.quit_armed = False
        self._show()

    def action_rerun(self) -> None:
        """Forget this note's proposal in the batch and ask the model again (re-reads the note)."""
        item = self.items[self.current]
        if item.state not in RERUNNABLE:
            return
        item.staged, item.pending, item.message = None, None, ""
        item.state, item.answered = "proposing", False

        def rerun(graph):
            forget(graph, self.batch_id, item.path)
            return self._advance(graph, item)

        self._submit(item, NOW, rerun)
        self._show()

    def marked(self) -> int:
        return sum(1 for it in self.items if it.staged and it.state in WAITING)

    def action_edit(self) -> None:
        item = self.items[self.current]
        if item.state not in WAITING:
            return

        def done(edits: dict[str, Any] | None) -> None:
            if edits is not None and item.state in WAITING:
                item.staged = None  # a changed proposal needs a fresh decision
                self._send(item, {"action": "edit", "edits": edits})

        self.app.push_screen(EditScreen(item.pending, self.facts, self.vault), done)

    def _send(self, item: Item, answer: dict[str, Any]) -> None:
        item.state, item.answered = "working", True
        self._submit(item, NOW, lambda g: self._advance(g, item, answer))
        self._show()

    def result(self) -> Result:
        result = Result(self.batch_id)
        for item in self.items:
            if item.state in FINISHED:
                result.counts[item.state] += 1
            else:
                result.unfinished += 1
        return result
