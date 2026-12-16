"""The Audit page: findings on notes the librarian never filed or checked, and fixing them.

Fixes are written by `audit.apply` (through `writer.apply_change`) only after a confirm that lists
every note and what changes in its frontmatter. Marked fixes go out as one undo batch, which the
History page can undo.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.widgets import Button, Footer, Input, Label, OptionList, Select, Static
from textual.widgets.option_list import Option

from vault_librarian import audit
from vault_librarian.audit import Finding, NoteFindings, Report
from vault_librarian.schemas import VaultFacts
from vault_librarian.tui import ConfirmScreen, page_bar
from vault_librarian.vault import Vault
from vault_librarian.writer import as_tags

CONFIRM_LIST = 10  # notes listed by name in a confirm; the rest are counted


def _show(value: Any) -> str:
    if value is None:
        return "(removed)"
    return ", ".join(map(str, value)) if isinstance(value, list) else str(value)


def change_lines(changes: dict[str, dict[str, Any]], before: dict[str, dict[str, Any]]) -> Text:
    """Each note and what changes in its frontmatter, for the confirm and the detail pane."""
    out = Text()
    for rel, change in list(changes.items())[:CONFIRM_LIST]:
        out.append(f"{rel}\n", "bold")
        for key, new in change.items():
            old = before.get(rel, {}).get(key)
            out.append(f"    {key}: ")
            if old is not None:
                out.append(_show(old), "red").append(" → ", "dim")
            out.append(_show(new), "dim" if new is None else "green")
            out.append("\n")
    if len(changes) > CONFIRM_LIST:
        out.append(f"… and {len(changes) - CONFIRM_LIST} more note(s)\n", "dim")
    return out


FIX_NOTE = (
    "\nOnly these frontmatter lines change; the note body and location stay as they are. "
    "Each note is written with an undo-log entry first, all in one batch (History, `2`, "
    "undoes it)."
)


class EditScreen(ModalScreen[dict[str, Any] | None]):
    """Set a note's `type` and tags by hand, for findings the facts cannot decide."""

    DEFAULT_CSS = """
    EditScreen { align: center middle; }
    EditScreen #form { width: 80; height: auto; padding: 1 2; border: thick $primary;
                       background: $surface; }
    EditScreen Label { margin-top: 1; }
    EditScreen #buttons { height: auto; margin-top: 1; }
    """
    BINDINGS = [Binding("escape", "cancel", "Cancel"), Binding("ctrl+s", "save", "Save")]

    def __init__(self, note: NoteFindings, types: list[str]) -> None:
        super().__init__()
        self.note, self.types = note, types

    def compose(self) -> ComposeResult:
        kind = self.note.meta.get("type")
        with Vertical(id="form"):
            yield Label(Text(self.note.path, style="bold"))
            yield Label("type")
            yield Select(
                [(t, t) for t in self.types],
                id="type",
                allow_blank=True,
                value=kind if kind in self.types else Select.NULL,
            )
            yield Label("tags (comma-separated; kebab-case)")
            yield Input(", ".join(as_tags(self.note.meta.get("tags"))), id="tags")
            with Horizontal(id="buttons"):
                yield Button("Save (ctrl+s)", variant="primary", id="save")
                yield Button("Cancel (esc)", id="cancel")

    def action_cancel(self) -> None:
        self.dismiss(None)

    def action_save(self) -> None:
        kind = self.query_one("#type", Select).value
        tags = [audit.kebab(t) for t in self.query_one("#tags", Input).value.split(",")]
        out: dict[str, Any] = {}
        if kind is not Select.NULL and kind != self.note.meta.get("type"):
            out["type"] = kind
        tags = list(dict.fromkeys(t for t in tags if t))
        if tags != as_tags(self.note.meta.get("tags")):
            out["tags"] = tags or None
        self.dismiss(out)

    @on(Button.Pressed)
    def _pressed(self, event: Button.Pressed) -> None:
        self.action_save() if event.button.id == "save" else self.action_cancel()

    @on(Input.Submitted)
    def _submitted(self) -> None:
        self.action_save()


class AuditPage(Screen):
    DEFAULT_CSS = """
    AuditPage #bar { height: 1; padding: 0 1; background: $panel; }
    AuditPage #findings { width: 3fr; min-width: 50; height: 1fr; border: none;
                          border-right: solid $panel; }
    AuditPage #detail { width: 2fr; min-width: 36; height: 1fr; padding: 0 1; }
    AuditPage #detail Static { height: auto; }
    """
    BINDINGS = [
        Binding("enter", "fix_here", "Fix this"),
        Binding("space", "mark", "Mark"),
        Binding("ctrl+s", "fix_marked", "Fix marked"),
        Binding("e", "edit", "Edit"),
        Binding("k", "keep", "Keep as is"),
        Binding("r", "reload", "Refresh"),
    ]

    def __init__(self, vault: Vault, busy: Callable[[], bool] = lambda: False) -> None:
        super().__init__()
        self.vault, self.busy = vault, busy
        self.fixing = False
        self.report: Report | None = None
        self.rows: dict[str, tuple[NoteFindings | None, Finding | None]] = {}
        self.marked: set[str] = set()  # row ids of fixable findings

    def compose(self) -> ComposeResult:
        yield Static(page_bar("audit"), id="bar")
        with Horizontal():
            yield OptionList(id="findings")
            with VerticalScroll(id="detail"):
                yield Static(Text("checking notes…", style="dim"), id="info")
        yield Footer()

    def on_mount(self) -> None:
        self.load()

    def on_screen_resume(self) -> None:
        self.load()

    def action_reload(self) -> None:
        self.load()

    # ---- the list ----------------------------------------------------

    @work(thread=True, exclusive=True, group="audit")
    def load(self) -> None:
        found = audit.report(self.vault)
        self.app.call_from_thread(self.show, found)

    def show(self, found: Report) -> None:
        if self.fixing:
            return
        self.report = found
        self.query_one("#bar", Static).update(
            page_bar(
                "audit",
                f"{found.backlog} note(s) not yet audited · {found.audited} audited · "
                f"{found.count} finding(s)",
            )
        )
        options = self.query_one("#findings", OptionList)
        keep = options.highlighted_option.id if options.highlighted_option else None
        self.rows = {}
        rows: list[Option] = []
        if found.tags:
            rows.append(
                Option(
                    Text("Tags spelled more than one way", style="bold"), id="h:tags", disabled=True
                )
            )
            for i, f in enumerate(found.tags):
                self.rows[f"t:{i}"] = (None, f)
                rows.append(Option(self._row(f"t:{i}", f), id=f"t:{i}"))
        for n in found.notes:
            self.rows[f"n:{n.path}"] = (n, None)
            folder, _, name = n.path.rpartition("/")
            rows.append(
                Option(
                    Text.assemble((name.removesuffix(".md"), "bold"), (f"  {folder}", "dim")),
                    id=f"n:{n.path}",
                )
            )
            for i, f in enumerate(n.findings):
                rid = f"f:{i}:{n.path}"
                self.rows[rid] = (n, f)
                rows.append(Option(self._row(rid, f), id=rid))
        self.marked &= {r for r, (_, f) in self.rows.items() if f and f.fixable}
        options.clear_options()
        options.add_options(rows)
        if not rows:
            self.query_one("#info", Static).update(
                Text.assemble(
                    ("Nothing to fix. ", "bold green"),
                    f"{found.backlog} note(s) from before the librarian are left to review "
                    "and pass the checks."
                    if found.backlog
                    else "Every note has been filed or audited.",
                )
            )
            return
        ids = [r.id for r in rows]
        first = next(i for i, r in enumerate(rows) if not r.disabled)
        options.highlighted = ids.index(keep) if keep in ids else first
        self._highlighted()

    def _row(self, rid: str, f: Finding) -> Text:
        mark = ("■ ", "bold yellow") if rid in self.marked else ("  ", "")
        sign = ("✎ ", "cyan") if f.fixable else ("? ", "yellow")
        return Text.assemble("  ", mark, sign, (f.message, "" if f.fixable else "dim"))

    def _here(self) -> tuple[str, NoteFindings | None, Finding | None] | None:
        option = self.query_one("#findings", OptionList).highlighted_option
        if option is None or option.id not in self.rows:
            return None
        note, finding = self.rows[option.id]
        return option.id, note, finding

    @on(OptionList.OptionHighlighted, "#findings")
    def _highlighted(self) -> None:
        here = self._here()
        self.query_one("#info", Static).update(self._detail(here) if here else Text(""))

    @on(OptionList.OptionSelected, "#findings")
    def _selected(self) -> None:
        self.action_fix_here()

    def _before(self, changes: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        metas = {n.path: n.meta for n in (self.report.notes if self.report else [])}
        out = {}
        for rel in changes:
            if rel not in metas:  # a tag rename's note with no finding of its own
                metas[rel] = self.vault.read_note(rel).meta
            out[rel] = metas[rel]
        return out

    def _detail(self, here: tuple[str, NoteFindings | None, Finding | None]) -> Text:
        _, note, finding = here
        if finding is None and note is not None:
            out = Text.assemble((note.path, "bold"), "\n\n")
            for f in note.findings:
                out.append("✎ " if f.fixable else "? ", "cyan" if f.fixable else "yellow")
                out.append(f"{f.message}\n")
            fixes = audit.merge([f.changes for f in note.findings if f.fixable])
            if fixes:
                out.append("\nenter fixes what the facts decide:\n", "dim")
                out.append_text(change_lines(fixes, self._before(fixes)))
            out.append(
                "\ne sets type and tags by hand · k keeps it as it is (marks it audited)", "dim"
            )
            return out
        assert finding is not None
        out = Text.assemble((finding.message, "bold"), "\n\n")
        if finding.fixable:
            out.append_text(change_lines(finding.changes, self._before(finding.changes)))
            out.append("\nenter fixes this · space marks it", "dim")
        else:
            out.append("The facts don't decide this one: e sets it by hand.", "dim")
        return out

    # ---- fixing ------------------------------------------------------

    def action_mark(self) -> None:
        here = self._here()
        if here is None:
            return
        rid, note, finding = here
        if finding is None and note is not None:  # a note row: all its fixable findings
            ids = {r for r, (n, f) in self.rows.items() if n is note and f and f.fixable}
            self.marked = self.marked - ids if ids <= self.marked else self.marked | ids
        elif finding is not None and finding.fixable:
            self.marked ^= {rid}
        else:
            self.notify("Nothing to fix automatically here: e sets it by hand.")
            return
        if self.report:
            self.show(self.report)

    def action_fix_here(self) -> None:
        here = self._here()
        if here is None:
            return
        _, note, finding = here
        if finding is None and note is not None:
            fixes = audit.merge([f.changes for f in note.findings if f.fixable])
            title = f"Fix {note.path.rsplit('/', 1)[-1]}?"
        elif finding is not None and finding.fixable:
            fixes, title = finding.changes, "Apply this fix?"
        else:
            self.notify("The facts don't decide this one: e sets it by hand.")
            return
        if not fixes:
            self.notify("Nothing here is fixed automatically: e sets it by hand.")
            return
        self._confirm(fixes, title)

    def action_fix_marked(self) -> None:
        chosen = [self.rows[r][1].changes for r in self.rows if r in self.marked]  # type: ignore[union-attr]
        if not chosen:
            self.notify("Nothing marked: space marks a fix (or every fix of a note).")
            return
        fixes = audit.merge(chosen)
        self._confirm(fixes, f"Apply {len(chosen)} fix(es) to {len(fixes)} note(s)?")

    def action_edit(self) -> None:
        here = self._here()
        note = here[1] if here else None
        if note is None:
            self.notify("Choose a note (or one of its findings) to edit.")
            return
        types = sorted(VaultFacts.from_vault(self.vault).types)

        def done(changes: dict[str, Any] | None) -> None:
            if changes:
                self._confirm({note.path: changes}, f"Change {note.path.rsplit('/', 1)[-1]}?")
            elif changes == {}:
                self.notify("No change.")

        self.app.push_screen(EditScreen(note, types), done)

    def action_keep(self) -> None:
        here = self._here()
        note = here[1] if here else None
        if note is None:
            self.notify("Choose a note to keep as it is.")
            return

        def done(yes: bool | None) -> None:
            if yes:
                audit.keep_as_is(self.vault, [note.path])
                self.notify(f"kept {note.path.rsplit('/', 1)[-1]} as it is")
                self.load()

        self.app.push_screen(
            ConfirmScreen(
                "Keep this note as it is?",
                Text(
                    f"{note.path}\n\nMarks it audited, so it is no longer flagged. Nothing in the "
                    "note changes (this is recorded in .librarian/ only)."
                ),
            ),
            done,
        )

    def _confirm(self, fixes: dict[str, dict[str, Any]], title: str) -> None:
        if self.busy():
            self.notify(
                "The Inbox page is applying a change; fix when it has finished.", severity="warning"
            )
            return
        checked = self.report
        body = change_lines(fixes, self._before(fixes))
        body.append(FIX_NOTE, "dim")

        def done(yes: bool | None) -> None:
            if yes:
                self.fix(fixes, checked)

        self.app.push_screen(ConfirmScreen(title, body), done)

    def fix(self, fixes: dict[str, dict[str, Any]], checked: Report | None) -> None:
        if checked is None or self.fixing or self.busy():
            self.notify(
                "The Inbox page is applying a change; nothing was written.", severity="warning"
            )
            return
        self.fixing = True
        self._progress(0, len(fixes))
        self._apply(fixes, checked)

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool:
        return not self.fixing

    def _progress(self, count: int, total: int) -> None:
        self.query_one("#bar", Static).update(
            page_bar("audit", f"Applying fixes · {count}/{total}")
        )

    @work(thread=True, group="fix")
    def _apply(self, fixes: dict[str, dict[str, Any]], checked: Report) -> None:
        def progress(count: int) -> None:
            self.app.call_from_thread(self._progress, count, len(fixes))

        try:
            results = audit.apply(self.vault, fixes, checked, progress=progress)
        except Exception as exc:
            results = [("Audit stopped. Check History", str(exc))]
        self.app.call_from_thread(self._finished, results)

    def _finished(self, results: list[tuple[str, str | None]]) -> None:
        self.fixing = False
        failed = [(rel, err) for rel, err in results if err]
        if len(results) > len(failed):
            self.notify(f"fixed {len(results) - len(failed)} note(s) · undo from History (2)")
        for rel, err in failed:
            self.notify(f"{rel}: {err}", severity="error", timeout=10)
        self.marked.clear()
        self.load()
