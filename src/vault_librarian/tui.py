"""`librarian tui`: triage in a terminal UI.

A front end only. It builds the same answers the `triage` prompt does and hands them to
`triage.advance()`; approval, validation, checks and the single write path stay in the graph. Graph
calls run on one `Runner` thread, so the next note is proposed while you review this one.
"""

import threading
from collections import Counter
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any, Literal

from rich.text import Text
from textual import on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.screen import ModalScreen
from textual.suggester import SuggestFromList
from textual.widgets import (
    Button,
    Footer,
    Header,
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
from vault_librarian.schemas import VaultFacts, check_dest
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
    "new", "proposing", "ready", "needs-human", "working",
    "applied", "rejected", "skipped", "failed",
]
FINISHED = frozenset({"applied", "rejected", "skipped", "failed"})
WAITING = frozenset({"ready", "needs-human"})  # paused at `approve`, waiting for the human
STAGED = {"approve": ("✓", "bold green"), "reject": ("✗", "bold red"), "skip": ("–", "bold")}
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
    staged: str | None = None  # approve / reject / skip, marked but not yet submitted


@dataclass
class Result:
    """What the app hands back to the CLI on exit."""

    batch: str
    counts: Counter = field(default_factory=Counter)
    unfinished: int = 0


class Stepped(Message):
    """A graph call finished on the runner thread."""

    def __init__(self, path: str, future: Future) -> None:
        super().__init__()
        self.path = path
        self.future = future


class Stopped(Message):
    """The runner thread has finished; safe to exit."""


class RunnerReady(Message):
    def __init__(self, error: BaseException | None) -> None:
        super().__init__()
        self.error = error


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
    kids = [f for f in _children(folders, parent) if f.rsplit("/", 1)[-1].lower().startswith(
        part.lower())]
    return (parent + "/" if parent else "top level"), kids


def _children(folders, parent: str) -> list[str]:
    parent = parent.strip("/").lower()
    depth = parent.count("/") + 1 if parent else 0
    return [
        f for f in folders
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


class TriageApp(App[Result]):
    TITLE = "vault-librarian"
    CSS = """
    #side { width: 42; border-right: solid $panel; }
    #queue { height: 1fr; }
    #tally { height: auto; padding: 1 1 0 1; border-top: solid $panel; }
    #review { padding: 0 1; }
    #proposal { height: auto; max-height: 50%; padding-bottom: 1; border-bottom: solid $panel; }
    #body { height: 1fr; }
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
        Binding("ctrl+s", "submit", "Submit marked"),
        Binding("ctrl+r", "rerun", "Rerun"),
        Binding("q", "quit_batch", "Quit (pause)"),
    ]

    def __init__(
        self,
        vault: Vault,
        targets: list[str],
        batch: str,
        setup: Setup,
        log: ActivityLog | None = None,
    ) -> None:
        super().__init__()
        self.log_activity = log  # written on the runner thread only (inside advance)
        self.vault = vault
        self.batch = batch
        self.items = [Item(path) for path in targets]
        self.runner = Runner(setup)
        self.facts = VaultFacts.from_vault(vault)  # the edit form's choices, read now (not code)
        self.current = 0
        self.ready = False
        self.closing = False
        self.quit_armed = False  # q pressed once with marked notes not submitted

    # ---- layout ------------------------------------------------------

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal():
            rows = [ListItem(Label(self._row(it)), id=f"n{i}") for i, it in enumerate(self.items)]
            with Vertical(id="side"):
                yield ListView(*rows, id="queue")
                yield Static(self._tally(), id="tally")
            with Vertical(id="review"):
                yield Static("", id="proposal")
                with VerticalScroll(id="body"):
                    yield Markdown("", id="note")
        yield Footer()

    def on_mount(self) -> None:
        self.sub_title = f"batch {self.batch} · {len(self.items)} note(s)"
        self.query_one("#proposal", Static).update("starting: loading the index and model…")
        self.runner.start().add_done_callback(
            lambda f: self.post_message(RunnerReady(f.exception()))
        )

    def on_unmount(self) -> None:
        self.runner.stop(timeout=0)

    def on_runner_ready(self, message: RunnerReady) -> None:
        if message.error is not None:
            self.exit(self._result(), return_code=1, message=f"could not start: {message.error}")
            return
        self.ready = True
        self._show()
        self._schedule()

    # ---- scheduling --------------------------------------------------

    def _start(self, i: int, priority: int) -> None:
        item = self.items[i]
        item.state, item.answered = "proposing", False
        self._submit(item, priority, lambda g: self._advance(g, item))

    def _advance(self, graph, item: Item, answer: dict[str, Any] | None = None) -> Step:
        """Runs on the runner thread; the activity log is only ever written from there."""
        return advance(graph, self.batch, item.path, answer, log=self.log_activity)

    def _submit(self, item: Item, priority: int, fn) -> None:
        item.future = self.runner.submit(priority, fn)
        item.future.add_done_callback(lambda f: self.post_message(Stepped(item.path, f)))
        self._refresh_row(item)

    def _schedule(self) -> None:
        """Start the note on screen if needed, then propose at most one note ahead of it."""
        if not self.ready or self.closing:
            return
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

    def on_stepped(self, message: Stepped) -> None:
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
                self.query_one("#queue", ListView).index = n
                return

    # ---- view --------------------------------------------------------

    def _row(self, item: Item) -> Text:
        """The icon shows the note's state, or your marked choice; finished notes are dimmed."""
        name = item.path.rsplit("/", 1)[-1]
        if item.staged:
            mark, style = STAGED[item.staged]
            return Text.assemble((f"{mark} ", style), name)
        mark, style = MARK[item.state]
        if item.state in FINISHED:
            return Text.assemble((f"{mark} ", style), (name, "dim"))
        return Text.assemble((f"{mark} ", style), (name, style))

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
        i = self.items.index(item)
        self.query_one(f"#n{i} Label", Label).update(self._row(item))
        self.query_one("#tally", Static).update(self._tally())
        self.refresh_bindings()

    def _show(self) -> None:
        if not self.items:
            return
        item = self.items[self.current]
        out = Text.assemble((item.path, "bold"), "  ", (item.state, MARK[item.state][1]), "\n")
        if item.state in ("new", "proposing"):
            out.append("proposing…", "cyan")
        elif item.state == "working":
            out.append("working…", "cyan")
        elif item.pending is not None:
            for line in pending_lines(item.pending):
                style = {"x": "red", "!": "yellow"}.get(line[:1], "")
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
        if isinstance(self.screen, EditScreen):
            return False
        if action == "quit_batch":
            return True
        if action == "submit":
            return self._marked() > 0 or None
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
        item.staged = None if item.staged == action else action
        self.quit_armed = False
        self._refresh_row(item)
        if item.staged:
            self._next_open()
        self._show()

    def action_submit(self) -> None:
        """Send every marked note's answer, in queue order. Approves are applied now."""
        for item in self.items:
            if item.staged and item.state in WAITING:
                answer, item.staged = {"action": item.staged}, None
                self._send(item, answer)
        self.quit_armed = False
        self._show()

    def action_rerun(self) -> None:
        """Forget this note's proposal in the batch and ask the model again (re-reads the note)."""
        item = self.items[self.current]
        if item.state not in RERUNNABLE:
            return
        item.staged, item.pending, item.message = None, None, ""
        item.state, item.answered = "proposing", False

        def rerun(graph):
            forget(graph, self.batch, item.path)
            return self._advance(graph, item)

        self._submit(item, NOW, rerun)
        self._show()

    def _marked(self) -> int:
        return sum(1 for it in self.items if it.staged and it.state in WAITING)

    def action_edit(self) -> None:
        item = self.items[self.current]
        if item.state not in WAITING:
            return

        def done(edits: dict[str, Any] | None) -> None:
            if edits is not None and item.state in WAITING:
                item.staged = None  # a changed proposal needs a fresh decision
                self._send(item, {"action": "edit", "edits": edits})

        self.push_screen(EditScreen(item.pending, self.facts, self.vault), done)

    def _send(self, item: Item, answer: dict[str, Any]) -> None:
        item.state, item.answered = "working", True
        self._submit(item, NOW, lambda g: self._advance(g, item, answer))
        self._show()

    async def action_quit(self) -> None:  # ctrl+q: pause the same way, never cut a step short
        self.action_quit_batch()

    def action_quit_batch(self) -> None:
        if self.closing:
            return
        marked = self._marked()
        if marked and not self.quit_armed:
            self.quit_armed = True
            self.notify(
                f"{marked} marked note(s) not submitted: ctrl+s to submit, or q again to quit "
                "without them (they stay paused).",
                severity="warning",
            )
            return
        self.closing = True
        self.query_one("#proposal", Static).update("pausing: finishing the step in progress…")

        def shutdown() -> None:
            self.runner.stop()  # waits for a running model call; nothing is left half-done
            self.post_message(Stopped())

        threading.Thread(target=shutdown, name="librarian-stop", daemon=True).start()

    def on_stopped(self, message: Stopped) -> None:
        self.exit(self._result())

    def _result(self) -> Result:
        result = Result(self.batch)
        for item in self.items:
            if item.state in FINISHED:
                result.counts[item.state] += 1
            else:
                result.unfinished += 1
        return result
