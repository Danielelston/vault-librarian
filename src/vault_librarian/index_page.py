"""The Index page: how current the related-notes index is, the folders the agent sees, and update.

Updating runs the same `Index.update()` as `librarian index`, on a worker thread, with progress and
cancel. It writes only the index in `.librarian/`; notes are never changed.
"""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING

from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import Footer, Input, ProgressBar, Static, Tree

from vault_librarian import stats
from vault_librarian.index import Cancelled
from vault_librarian.schemas import FOLDER_DEPTH, folder_profiles, note_types, vault_folders
from vault_librarian.tui import ConfirmScreen, Lines, page_bar
from vault_librarian.vault import Vault

if TYPE_CHECKING:
    from vault_librarian.index import Index

LIST = 12  # paths listed per section; the rest are counted


@dataclass
class Folder:
    path: str
    notes: int = 0  # notes in this folder and below
    types: Counter[str] = field(default_factory=Counter)  # the agent's type hint for it
    below: Counter[str] = field(default_factory=Counter)  # types in it and its subfolders


def folder_tree(vault: Vault) -> dict[str, Folder]:
    """Every folder the agent is shown, with its note count (subfolders included) and `type`
    profile. Reads every note's frontmatter: run it off the UI thread."""
    folders = {f: Folder(f) for f in vault_folders(vault)}
    for p in vault.iter_notes():
        parts = vault.rel(p).split("/")[:-1]
        for depth in range(1, min(len(parts), FOLDER_DEPTH) + 1):
            if (f := "/".join(parts[:depth])) in folders:
                folders[f].notes += 1
    for f, counts in folder_profiles(note_types(vault)).items():
        if f in folders:
            folders[f].types = counts
        parts = f.split("/")
        for depth in range(1, len(parts) + 1):
            if (up := "/".join(parts[:depth])) in folders:
                folders[up].below.update(counts)
    return folders


def _ago(t: datetime | None, now: datetime) -> str:
    if t is None:
        return "never"
    s = max(0, int((now - t).total_seconds()))
    for size, unit in ((86400, "d"), (3600, "h"), (60, "m")):
        if s >= size:
            return f"{s // size}{unit} ago"
    return "just now"


def _section(out: list[Text], title: str, paths: list[str], style: str) -> None:
    """A heading and up to LIST notes or folders: the name, then where it is."""
    if not paths:
        return
    out += [Text(""), Text(f"{title} ({len(paths)})", style="bold")]
    for p in paths[:LIST]:
        where, _, name = p.rpartition("/")
        out.append(
            Text.assemble(
                "  ", (name.removesuffix(".md"), style), (f"  {where}" if where else "", "dim")
            )
        )
    if len(paths) > LIST:
        out.append(Text(f"  … and {len(paths) - LIST} more", style="dim"))


class IndexPage(Screen):
    DEFAULT_CSS = """
    IndexPage #bar { height: 1; padding: 0 1; background: $panel; }
    IndexPage #status { width: 1fr; padding: 0 1; border-right: solid $panel; }
    IndexPage #status Static { height: auto; }
    IndexPage #progress { display: none; margin: 1 0 0 0; }
    IndexPage.-running #progress { display: block; }
    IndexPage #side { width: 1fr; }
    IndexPage #find { margin: 0 1; }
    IndexPage #folders { height: 1fr; padding: 0 1; }
    IndexPage #folder-info { height: auto; max-height: 8; padding: 0 1; border-top: solid $panel; }
    """
    BINDINGS = [
        Binding("u", "update", "Update"),
        Binding("R", "rebuild", "Rebuild"),
        Binding("c", "cancel", "Cancel update"),
        Binding("slash", "find", "Find folder"),
        Binding("r", "reload", "Refresh"),
    ]

    def __init__(
        self,
        vault: Vault,
        open_index: Callable[[], Index] | None,
        now: Callable[[], datetime] = datetime.now,
    ) -> None:
        super().__init__()
        self.vault, self.open_index, self.now = vault, open_index, now
        self.stats: stats.IndexStats | None = None
        self.folders: dict[str, Folder] = {}
        self.running = False
        self.cancel = threading.Event()

    def compose(self) -> ComposeResult:
        yield Static(page_bar("index"), id="bar")
        with Horizontal():
            with VerticalScroll(id="status"):
                yield Static(Text("reading the index…", style="dim"), id="summary")
                yield ProgressBar(id="progress", show_eta=False)
                yield Lines(id="changes")
            with Vertical(id="side"):
                yield Input(placeholder="find a folder (/)", id="find")
                tree: Tree[str] = Tree("vault", id="folders")
                tree.show_root = False
                yield tree
                yield Static(id="folder-info")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#folders", Tree).focus()  # arrows browse folders; / jumps to find
        self.load()

    def on_screen_resume(self) -> None:
        if not self.running:
            self.load()

    def on_unmount(self) -> None:
        self.cancel.set()  # the app is closing: stop after the note being embedded

    def action_reload(self) -> None:
        if not self.running:
            self.load()

    # ---- reading -----------------------------------------------------

    @work(thread=True, exclusive=True, group="load")
    def load(self) -> None:
        with self.vault.inventory():
            index, folders = stats.index_stats(self.vault), folder_tree(self.vault)
        self.app.call_from_thread(self.show, index, folders)

    def show(self, index: stats.IndexStats, folders: dict[str, Folder]) -> None:
        self.stats, self.folders = index, folders
        self.query_one("#bar", Static).update(
            page_bar("index", f"{index.indexed}/{index.total} notes indexed")
        )
        self.query_one("#summary", Static).update(self._summary(index))
        self.query_one("#changes", Lines).show(self._changes(index))
        self._fill_tree(self.query_one("#find", Input).value)

    def _summary(self, s: stats.IndexStats) -> Text:
        if not s.exists:
            return Text.assemble(
                ("No index yet. ", "bold yellow"),
                "u builds it: every filed note is embedded locally, which takes a "
                "few minutes the first time.",
            )
        out = Text.assemble(("Related-notes index", "bold"), "\n")
        out.append(f"{s.indexed} of {s.total} notes current · {s.chunks} chunks\n")
        when = _ago(s.updated, self.now()) if s.updated else "(time not recorded yet)"
        out.append(f"model {s.model or '?'} · updated {when}\n", "dim")
        if s.fresh:
            out.append("\n✓ up to date\n", "green")
        else:
            parts = []
            if s.stale:
                parts.append(f"{s.stale} note(s) to embed")
            if s.removed:
                parts.append(f"{s.removed} to drop")
            if s.new_folders:
                parts.append(f"{len(s.new_folders)} new folder(s)")
            out.append("\n⚠ " + " · ".join(parts) + "\n", "yellow")
            out.append("u updates (only what changed) · R rebuilds from scratch\n", "dim")
        return out

    def _changes(self, s: stats.IndexStats) -> list[Text]:
        out: list[Text] = []
        _section(out, "New notes", s.new_notes, "green")
        _section(out, "Changed since embedded", s.changed_notes, "yellow")
        _section(out, "Gone from the vault", s.removed_notes, "red")
        _section(out, "New folders since the last update", s.new_folders, "cyan")
        _section(out, "Folders gone since the last update", s.gone_folders, "dim")
        return out

    # ---- the folder tree ---------------------------------------------

    def _label(self, f: Folder) -> Text:
        name = f.path.rsplit("/", 1)[-1]
        new = self.stats is not None and f.path in self.stats.new_folders
        out = Text.assemble((name, "bold cyan" if new else "bold"), (f"  {f.notes}", "dim"))
        if new:
            out.append("  new", "cyan")
        return out

    def _fill_tree(self, find: str) -> None:
        tree = self.query_one("#folders", Tree)
        tree.clear()
        find = find.strip().lower()
        shown = set(self.folders)
        if find:  # matches, and the folders above them so they can be reached
            hits = [f for f in self.folders if find in f.lower()]
            shown = {"/".join(h.split("/")[:i]) for h in hits for i in range(1, h.count("/") + 2)}
        nodes = {"": tree.root}
        for path in sorted(shown):
            parent = nodes.get(path.rsplit("/", 1)[0] if "/" in path else "")
            if parent is None:
                continue
            nodes[path] = parent.add(
                self._label(self.folders[path]), data=path, expand=bool(find) or "/" not in path
            )
        if find and not shown:
            self.query_one("#folder-info", Static).update(Text("no folder matches", style="dim"))

    @on(Tree.NodeHighlighted, "#folders")
    def _folder(self, event: Tree.NodeHighlighted) -> None:
        f = self.folders.get(event.node.data or "")
        if f is None:
            return
        out = Text.assemble((f.path, "bold"), (f"  {f.notes} note(s)\n", "dim"))
        if f.types:
            out.append("the agent's type hint here: ", "dim")
            out.append(" · ".join(f"{t} {n}" for t, n in f.types.most_common(6)))
        elif f.below:
            out.append("no typed notes directly here; below it: ", "dim")
            out.append(" · ".join(f"{t} {n}" for t, n in f.below.most_common(6)))
        else:
            out.append("no typed notes yet: the agent has no type hint for it", "dim")
        self.query_one("#folder-info", Static).update(out)

    def action_find(self) -> None:
        self.query_one("#find", Input).focus()

    @on(Input.Changed, "#find")
    def _find(self, event: Input.Changed) -> None:
        self._fill_tree(event.value)

    @on(Input.Submitted, "#find")
    def _found(self) -> None:
        self.query_one("#folders", Tree).focus()

    # ---- updating ----------------------------------------------------

    def action_update(self) -> None:
        self._start(rebuild=False)

    def action_rebuild(self) -> None:
        if self.running:
            return

        def done(yes: bool | None) -> None:
            if yes:
                self._start(rebuild=True)

        self.app.push_screen(
            ConfirmScreen(
                "Rebuild the index from scratch?",
                Text(
                    "Drops every embedding and embeds all filed notes again. That takes a few "
                    "minutes and uses the embedding model the whole time. Cancelling part way "
                    "leaves a partial index; the next update finishes it. Notes are not changed."
                ),
            ),
            done,
        )

    def action_cancel(self) -> None:
        if self.running:
            self.cancel.set()
            self.notify("Cancelling after the note being embedded…")

    def _start(self, rebuild: bool) -> None:
        if self.running:
            self.notify("An update is already running.")
            return
        if self.open_index is None:
            self.notify("No index available here: run `vlib index`.", severity="warning")
            return
        s = self.stats
        total = (s.total if rebuild or not s or not s.exists else s.stale) if s else None
        if not rebuild and s is not None and s.fresh:
            self.notify("The index is up to date.")
            return
        self.running = True
        self.cancel.clear()
        self.add_class("-running")
        bar = self.query_one("#progress", ProgressBar)
        bar.update(total=total or None, progress=0)
        self._run(rebuild)

    @work(thread=True, exclusive=True, group="update")
    def _run(self, rebuild: bool) -> None:
        bar = self.query_one("#progress", ProgressBar)

        def progress(rel: str) -> None:
            self.app.call_from_thread(bar.advance, 1)
            if self.cancel.is_set():
                raise Cancelled

        idx = None
        try:
            with self.open_index() as idx:  # type: ignore[misc]
                counts = idx.update(rebuild=rebuild, progress=progress)
            done = (
                ", ".join(
                    f"{k} {v}" for k, v in counts.items() if v and k not in ("unchanged", "chunks")
                )
                or "nothing to do"
            )
            message, severity = f"index updated: {done}", "information"
        except Cancelled:
            message, severity = "Update cancelled; what was embedded is kept.", "warning"
        except Exception as exc:  # noqa: BLE001 - e.g. Ollama down or the model not pulled
            path = getattr(idx, "failed_path", None)
            where = (
                f" for {path}"
                if path and not self.vault.is_excluded(self.vault.root / path)
                else ""
            )
            message, severity = (
                f"index update failed{where}: {type(exc).__name__}: {exc}. Press u to retry.",
                "error",
            )
        self.app.call_from_thread(self._finished, message, severity)

    def _finished(self, message: str, severity: str) -> None:
        self.running = False
        self.remove_class("-running")
        self.notify(message, severity=severity, timeout=8)  # type: ignore[arg-type]
        self.load()
