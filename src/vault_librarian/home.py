"""The TUI app: a home screen that shows what needs attention, and the pages it opens.

`vlib` opens home. Home reads only cheap things (see `stats.py`): it never calls the model or
embeds, so it opens at once. The Inbox page's graph thread is prepared in the background once home
is shown, so the Inbox opens warm; nothing is proposed until you open it.

Pages are Textual modes: 1 Inbox, 2 History, 3 Index, 4 Audit; h or escape returns home.
"""

import re
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.widgets import Footer, OptionList, Sparkline, Static
from textual.widgets.option_list import Option

from vault_librarian import audit, charts, intake, stats
from vault_librarian.activity import ActivityLog
from vault_librarian.audit_page import AuditPage
from vault_librarian.history import HistoryPage
from vault_librarian.index import Index
from vault_librarian.index_page import IndexPage
from vault_librarian.intake import Intake
from vault_librarian.models import ModelStatus
from vault_librarian.runner import Runner, Setup
from vault_librarian.triage import discard, new_batch_id
from vault_librarian.tui import (
    ConfirmScreen,
    InboxScreen,
    Lines,
    Result,
    RunnerReady,
    Stepped,
    Stopped,
    one_line,
    page_bar,
)
from vault_librarian.vault import CONVENTION_FILES, INBOX, Vault


@dataclass
class Context:
    """What the app needs from outside; the CLI builds it, tests pass fakes."""

    vault: Vault
    setup: Callable[[], Setup]  # a fresh graph setup for an Inbox session
    log: ActivityLog
    eval_dirs: list[Path] = field(default_factory=list)
    checks: Callable[[], list[Any]] = list  # doctor checks; run off the UI thread
    models: Callable[[], ModelStatus] | None = None  # Ollama status; run off the UI thread
    intake: Intake = "strict"  # point of truth for notes made outside the Inbox
    open_index: Callable[[], Index] | None = None  # the related-notes index, for the Index page
    now: Callable[[], datetime] = datetime.now


# ---- small widgets -----------------------------------------------------------------


class Chart(Static):
    """A chart drawn at the width it is given, and redrawn when that changes. Never wraps.

    `draw(width, rows)` gets how many list rows to show: `short` / `tall` by terminal height, or,
    with `fill`, as many as the widget has room for when the layout gives it the spare height."""

    def __init__(self, id: str, short: int = 6, tall: int = 12, fill: bool = False) -> None:
        super().__init__("", id=id)
        self.draw: Callable[[int, int], Text] | None = None
        self.short, self.tall, self.fill = short, tall, fill

    def plot(self, draw: Callable[[int, int], Text]) -> None:
        self.draw = draw
        self.refresh(layout=True)

    def rows(self) -> int:
        tall = self.screen.has_class("-tall")
        if self.fill and tall and self.screen.has_class("-large"):
            return max(self.short, self.content_size.height)
        return self.tall if tall else self.short

    def render(self) -> Text:
        if self.draw is None:
            return Text("")
        width = max(20, self.content_size.width)
        return charts.cropped(self.draw(width, self.rows()), width)

    def on_resize(self, event) -> None:
        # The height was measured at the old width (a narrow first measure wraps the legend):
        # measure again when the width changes, not just repaint.
        if event.size.width != getattr(self, "_drawn_width", None):
            self._drawn_width = event.size.width
            self.refresh(layout=True)


EVENT_MARK = {
    "arrived": ("+", "cyan"),
    "proposed": ("…", "dim"),
    "approved": ("✓", "green"),
    "applied": ("✓", "green"),
    "edited": ("✎", "yellow"),
    "rejected": ("✗", "red"),
    "skipped": ("–", "dim"),
    "failed": ("!", "red"),
    "undone": ("↶", "magenta"),
    "parked": ("⏸", "cyan"),
    "unparked": ("▶", "cyan"),
    "kept": ("=", "green"),
}


class Timeline(Static):
    """Recent activity, newest first: as many lines as the widget is tall."""

    def __init__(self, id: str) -> None:
        super().__init__("", id=id)
        self.events: list[stats.Event] = []
        self.now = datetime.now()

    def show_events(self, events: list[stats.Event], now: datetime) -> None:
        self.events, self.now = events, now
        self.refresh()

    def render(self) -> Text:
        if not self.events:
            return Text("nothing yet: arrivals, proposals and decisions appear here", style="dim")
        rows = max(1, self.content_size.height)
        width = max(20, self.content_size.width)
        lines = []
        for e in self.events[:rows]:
            mark, style = EVENT_MARK.get(e.kind, ("·", ""))
            line = Text.assemble(
                (f"{_ago(e.time, self.now):>8}  ", "dim"),
                (f"{mark} ", style),
                (f"{e.kind:<9}", style),
                e.name,
            )
            if e.detail:
                line.append(f" → {e.detail}", "dim")
            lines.append(one_line(line, width))
        return Text("\n").join(lines)

    def on_resize(self) -> None:
        self.refresh()


ACTIVITY_MIN = 8  # rows the activity panel needs to be worth showing in a column
SPOTS = ("left", "col1", "col2")


def place_activity(
    free: dict[str, int], current: str, need: int = ACTIVITY_MIN, margin: int = 3
) -> str:
    """Which column the activity panel goes in: under the cards while they leave it `need` rows,
    else the chart column with the most spare rows, if any has `need`. `free` holds the spare rows
    of each column with activity taken out; a missing column is not on screen. A move needs
    `margin` rows more than staying, so resizing does not make it flicker."""

    def room(spot: str) -> int:
        return free.get(spot, -1) - (0 if spot == current else margin)

    if room("left") >= need:
        return "left"
    best = max((s for s in ("col1", "col2") if s in free), key=room, default=None)
    if best is not None and room(best) >= need:
        return best
    return current if free.get(current, -1) >= need else "left"


def card(key: str, title: str, *children, cls: str = "", id: str | None = None) -> Vertical:
    head = Static(Text.assemble((f"{key} ", "bold yellow"), (title, "bold")), classes="head")
    return Vertical(head, *children, classes=f"card {cls}".strip(), id=id)


def panel(title: str, *children, cls: str = "", id: str | None = None) -> Vertical:
    box = Vertical(*children, classes=f"panel {cls}".strip(), id=id)
    box.border_title = title
    return box


def _ago(t: datetime | None, now: datetime) -> str:
    if t is None:
        return "never"
    s = max(0, (now - t).total_seconds())
    if s < 60:
        return "just now"
    if s < 3600:
        return f"{int(s // 60)}m ago"
    if s < 86400:
        return f"{int(s // 3600)}h ago"
    return f"{int(s // 86400)}d ago"


def health_line(checks: list[Any]) -> Text:
    """One line of `doctor`: the model, conventions, private folders and GPU always, then anything
    else that is failing. (The index has its own card.)"""
    by = {c.name: c for c in checks}
    shown: set[str] = set()
    items: list[tuple[str, str]] = []  # (mark style, text)

    def add(ok: bool | None, text: str, *names: str) -> None:
        shown.update(names)
        style = "green" if ok else ("yellow" if ok is None else "red")
        items.append((style, f"{'✓' if ok else ('⚠' if ok is None else '✗')} {text}"))

    reach, chat = by.get("ollama reachable"), by.get("ollama chat model")
    if reach and not reach.ok:
        add(False, "ollama not reachable", "ollama reachable", "ollama chat model")
    elif chat:
        add(
            chat.ok,
            f"ollama {chat.detail.split(' ')[0]}" + ("" if chat.ok else " missing"),
            "ollama reachable",
            "ollama chat model",
        )
    conventions = [c for name, c in by.items() if name.startswith("conventions: ")]
    if conventions:
        missing = [c.name.split("/")[-1].removesuffix(".md") for c in conventions if not c.ok]
        required_missing = any(c.required and not c.ok for c in conventions)
        add(
            False if required_missing else (None if missing else True),
            "conventions" + (f" ({', '.join(missing)} missing)" if missing else ""),
            *(c.name for c in conventions),
        )
    if private := by.get("private folders"):
        count = 0 if private.detail.startswith("none") else len(private.detail.split(","))
        add(private.ok, f"private: {count}", "private folders")
    if hardware := by.get("hardware"):
        free = re.search(r"\(([\d.]+) GB free\)", hardware.detail)
        gpu = f"GPU {free.group(1)} GB free" if free else hardware.detail.split(";")[0]
        add(True if "GPU" not in gpu or free else None, gpu, "hardware")
    for c in checks:
        if c.name not in shown and not c.ok:
            add(False if c.required else None, f"{c.name}: {c.detail[:50]}", c.name)
    out = Text("health  ", style="dim")
    for i, (style, text) in enumerate(items):
        mark, _, rest = text.partition(" ")
        out.append(mark + " ", style).append(rest)
        if i < len(items) - 1:
            out.append("   ")
    return out


def _days(days: float) -> str:
    if days < 1:
        return f"{max(1, int(days * 24))}h"
    return f"{int(days)}d" if days < 60 else f"{int(days // 30)}mo"


FIT = {
    "fits": ("✓ fits", "green"),
    "tight": ("~ tight", "yellow"),
    "no": ("✗ too big", "red"),
    "?": ("? no GPU", "dim"),
}


def model_lines(status: ModelStatus, now: datetime) -> Text:
    """Loaded now, then the installed chat models: size, whether it fits the GPU, best eval."""
    if status.error:
        return Text(f"Ollama not reachable ({status.error})", style="red")
    out = Text()
    if status.loaded:
        for m in status.loaded:
            left = ""
            if m.expires:
                mins = int((m.expires - now).total_seconds() // 60)
                left = f" · unloads in {mins}m" if mins >= 0 else ""
            out.append("loaded  ", "dim").append(m.name, "bold green").append(
                f"  {m.vram_gb:g} GB VRAM{left}\n", "dim"
            )
    else:
        out.append("nothing loaded (the first proposal loads the model)\n", "dim")
    if not status.installed:
        return out.append("no chat models installed: ollama pull qwen3:8b", "yellow")
    width = max(len(m.name) for m in status.installed)
    out.append(f"{'installed':<{width + 2}}{'size':>7}  {'gpu':<9}  best eval\n", "dim")
    for m in status.installed:
        label, style = FIT[m.fit]
        out.append("▸ " if m.current else "  ", "bold yellow")
        out.append(f"{m.name:<{width}}", "bold" if m.current else "")
        out.append(f"{m.size_gb:>6g}G  ", "dim").append(f"{label:<9}", style)
        out.append(f"  {m.best_eval}%" if m.best_eval is not None else "  –", "")
        out.append("\n")
    out.append("▸ in use · fit estimated from size + context", "dim")
    return out


# ---- home ----------------------------------------------------------------------------


class HomeScreen(Screen):
    DEFAULT_CSS = """
    HomeScreen #bar, HomeScreen #health { height: 1; padding: 0 1; background: $panel; }
    HomeScreen #main { height: 1fr; }
    HomeScreen #left { width: 1fr; }
    /* The cards column grows with the terminal so History and Activity rows fit on one line,
       leaving the charts what they need: ~52 columns stacked, ~50 each side by side. */
    HomeScreen.-medium #left { width: 50%; min-width: 58; max-width: 88; }
    HomeScreen.-large #left { width: 38%; min-width: 64; max-width: 88; }
    /* Height never hides a panel: the cards take what they need (scrolling past 80%), activity
       takes the rest, and the chart column scrolls if it runs out of room. */
    HomeScreen #cards { height: auto; max-height: 80%; padding: 0 1; }
    HomeScreen #activity { height: 1fr; min-height: 5; margin: 0 1; }
    HomeScreen #timeline { height: 1fr; }
    HomeScreen #charts { display: none; width: 1fr; height: 1fr; overflow-y: auto; }
    HomeScreen.-medium #charts { display: block; layout: vertical; }
    HomeScreen.-large #charts { display: block; layout: horizontal; }
    HomeScreen .col { display: none; width: 1fr; height: auto; padding-right: 1; }
    HomeScreen.-medium #col1, HomeScreen.-large #col1, HomeScreen.-large #col2 { display: block; }
    HomeScreen .wide-only { display: none; }
    HomeScreen.-large .wide-only { display: block; }
    /* medium width: every chart, stacked in one column that scrolls when short */
    HomeScreen.-medium #col2, HomeScreen.-medium .wide-only { display: block; }
    HomeScreen #inbox-list { height: auto; max-height: 4; border: none; padding: 0; }
    HomeScreen #parked { height: auto; max-height: 5; border: none; padding: 0; }
    /* Activity sits under the cards, or at the bottom of a chart column with room (see
       place_activity). One panel per spot, all showing the same events; one is visible. */
    HomeScreen .card.activity-away { display: none; height: 1fr; min-height: 8; margin: 0; }
    HomeScreen .card.activity-away Timeline { height: 1fr; }  /* beats `.card Static` below */
    HomeScreen.act-col1 #activity, HomeScreen.act-col2 #activity { display: none; }
    HomeScreen.act-col1 #cards, HomeScreen.act-col2 #cards { max-height: 100%; }
    HomeScreen.act-col1 #activity-col1, HomeScreen.act-col2 #activity-col2 { display: block; }
    HomeScreen.act-col1 #col1, HomeScreen.act-col2 #col2 { height: 1fr; }
    HomeScreen.act-col1 #corrections-panel, HomeScreen.act-col1 #corrections { height: auto; }
    HomeScreen.-large.-tall #col1 { height: 1fr; }
    HomeScreen.-large.-tall #corrections-panel { height: 1fr; min-height: 6; }
    HomeScreen.-large.-tall #corrections { height: 1fr; }
    HomeScreen.-tall #inbox-list { max-height: 12; }
    HomeScreen .card { height: auto; border: round $panel-lighten-2; padding: 0 1; }
    HomeScreen .card.warn { border: round $warning; }
    HomeScreen .chart { display: none; height: auto; }
    HomeScreen.-medium .chart, HomeScreen.-large .chart { display: block; }
    HomeScreen Sparkline, HomeScreen .card Sparkline.chart { height: 2; }  /* beats `.chart` */
    HomeScreen Sparkline.lat { height: 3; }
    HomeScreen .panel { border: round $panel-lighten-2; padding: 0 1; height: auto; }
    HomeScreen .panel Static, HomeScreen .card Static { height: auto; }
    HomeScreen #batches { height: auto; max-height: 6; border: none; padding: 0; }
    """
    BINDINGS = [
        Binding("i", "inbox_list", "Inbox notes", show=False),
        Binding("p", "parked", "Parked", show=False),
        Binding("b", "batches", "Batches", show=False),
        Binding("u", "undo_last", "Undo last"),
        Binding("r", "reload", "Refresh"),
    ]

    def __init__(self, ctx: Context) -> None:
        super().__init__()
        self.ctx = ctx
        self.batches: list[stats.Batch] = []
        self.parked: dict[str, dict[str, Any]] = {}
        self.history: stats.HistoryStats | None = None

    def compose(self) -> ComposeResult:
        yield Static(page_bar("home", str(self.ctx.vault.root)), id="bar")
        with Horizontal(id="main"):
            with Vertical(id="left"):
                with VerticalScroll(id="cards"):
                    root = self.ctx.vault.root
                    if missing := [f for f in CONVENTION_FILES if not (root / f).is_file()]:
                        yield card(
                            "!",
                            "No conventions doc",
                            Static(
                                Text(
                                    f"missing: {', '.join(missing)}\nDraft one with "
                                    "`vlib survey > draft.md`, review it, and save it there. "
                                    "The agent reads its rules from it."
                                )
                            ),
                            cls="warn",
                        )
                    yield card(
                        "1",
                        "Inbox",
                        Static(id="inbox-line"),
                        OptionList(id="inbox-list"),
                        Static(Text("arrived per day, 30 days", style="dim"), classes="chart"),
                        Sparkline([], id="arrived", classes="chart"),
                        Static(id="ages", classes="chart"),
                    )
                    yield card(
                        "2",
                        "History",
                        Static(id="history-line"),
                        Static(Text("filed per day, 30 days", style="dim"), classes="chart"),
                        Sparkline([], id="filed", classes="chart"),
                        Lines(id="recent"),
                    )
                    yield card(
                        "3",
                        "Index",
                        Static(id="index-line"),
                        Static(id="index-meter", classes="chart"),
                        id="index-card",
                    )
                    yield card("4", "Audit", Static(id="audit-line"), id="audit-card")
                    yield card(
                        "p",
                        "Parked",
                        Static(id="parked-line"),
                        OptionList(id="parked"),
                        Static(Text("↑↓ choose · enter unpark", style="dim")),
                    )
                    yield card(
                        "b",
                        "Paused batches",
                        Static(id="batches-line"),
                        OptionList(id="batches"),
                        Static(Text("↑↓ choose · enter resume · x discard", style="dim")),
                    )
                yield card("·", "Activity", Timeline(id="timeline"), id="activity")
            with Vertical(id="charts"):
                with Vertical(id="col1", classes="col"):
                    yield panel("agent trust, per week", Chart(id="trust"))
                    yield panel("where filed notes went · 30 days", Chart(id="where"))
                    yield panel("confidence vs reality", Chart(id="calibration"), cls="wide-only")
                    yield panel(
                        "corrections · proposed → final",
                        Chart(id="corrections", fill=True),
                        id="corrections-panel",
                    )
                    yield card(
                        "·",
                        "Activity",
                        Timeline(id="timeline-col1"),
                        id="activity-col1",
                        cls="activity-away",
                    )
                with Vertical(id="col2", classes="col"):
                    yield panel("eval · exact folder", Chart(id="eval-cols"))
                    yield panel(
                        "proposal time",
                        Static(id="latency-line"),
                        Sparkline([], id="latency", classes="lat"),
                    )
                    yield panel("models", Static(id="models"))
                    yield card(
                        "·",
                        "Activity",
                        Timeline(id="timeline-col2"),
                        id="activity-col2",
                        cls="activity-away",
                    )
        yield Static(Text("health: checking…", style="dim"), id="health")
        yield Footer()

    def on_mount(self) -> None:
        self.load()
        self.check_health()
        self.check_models()
        self.set_interval(15, self.check_models)  # what Ollama has loaded changes as you work

    def on_resize(self) -> None:
        self.call_after_refresh(self.place_activity)

    def _spare(self, column: str) -> int | None:
        """Spare rows in a chart column, activity left out (None if the column is hidden)."""
        col = self.query_one(f"#{column}")
        if not col.display or not self.query_one("#charts").display:
            return None
        used = 0
        for child in col.children:
            if not child.display or child.has_class("activity-away"):
                continue
            if child.id == "corrections-panel":  # it stretches to fill: count what it shows
                used += len(self.query_one("#corrections", Chart).render().plain.splitlines()) + 2
            else:
                used += child.outer_size.height
        charts_h = self.query_one("#charts").size.height
        if self.has_class("-medium"):  # stacked: both columns share the height
            other = "col2" if column == "col1" else "col1"
            used += sum(
                c.outer_size.height
                for c in self.query_one(f"#{other}").children
                if c.display and not c.has_class("activity-away")
            )
        return charts_h - used

    def place_activity(self) -> None:
        cards = self.query_one("#cards")
        free = {"left": self.query_one("#left").size.height - cards.virtual_size.height - 2}
        for column in ("col1", "col2"):
            spare = self._spare(column)
            if spare is not None:
                free[column] = spare
        if self.has_class("-medium"):
            free.pop("col1", None)  # stacked: the bottom of the column is col2's
        current = next((s for s in SPOTS[1:] if self.has_class(f"act-{s}")), "left")
        spot = place_activity(free, current)
        if spot != current:
            for s in SPOTS[1:]:
                self.set_class(s == spot, f"act-{s}")

    def on_screen_resume(self) -> None:
        self.load()  # back from a page: counts may have changed

    def action_reload(self) -> None:
        self.load()
        self.check_health()
        self.check_models()

    @work(thread=True, exclusive=True, group="models")
    def check_models(self) -> None:
        if self.ctx.models is None:
            return
        try:
            status = self.ctx.models()
        except Exception as exc:  # a hint, never a crash
            status = ModelStatus(error=f"{type(exc).__name__}")
        self.app.call_from_thread(self.show_models, status)

    def show_models(self, status: ModelStatus) -> None:
        self.query_one("#models", Static).update(model_lines(status, self.ctx.now()))

    # ---- data, read off the UI thread ----------------------------------

    @work(thread=True, exclusive=True, group="load")
    def load(self) -> None:
        ctx, now = self.ctx, self.ctx.now()
        # Find notes made in place and note arrivals first, so the timeline shows them at once.
        with ctx.vault.inventory():
            made_here = intake.in_place(ctx.vault, ctx.intake)
            notes = ctx.vault.inbox()
            index = stats.index_stats(ctx.vault)
        parked = intake.parked(ctx.vault, now)
        paths = [n.path for n in notes] + made_here
        ctx.log.track_inbox(ctx.vault, paths)
        data = {
            "inbox": stats.inbox_stats(ctx.vault, ctx.log, now, parked, made_here, notes),
            "targets": [p for p in paths if p not in parked],
            "parked": parked,
            "history": stats.history_stats(ctx.vault, now),
            "decisions": stats.decision_stats(ctx.log, now),
            "batches": stats.paused_batches(ctx.vault),
            "index": index,
            "evals": stats.eval_runs(ctx.eval_dirs),
            "activity": stats.activity(ctx.vault, ctx.log),
            "corrections": stats.corrections(ctx.log),
        }
        self.app.call_from_thread(self.show, data, now)

    @work(thread=True, exclusive=True, group="health")
    def check_health(self) -> None:
        try:
            checks = self.ctx.checks()
        except Exception as exc:  # health is a hint, never a crash
            checks = [
                type(
                    "C", (), {"name": "doctor", "ok": False, "detail": str(exc), "required": True}
                )()
            ]
        self.app.call_from_thread(self.show_health, checks)

    def show_health(self, checks: list[Any]) -> None:
        self.query_one("#health", Static).update(health_line(checks))

    def show(self, d: dict[str, Any], now: datetime) -> None:
        q = self.query_one
        inbox: stats.InboxStats = d["inbox"]
        hist: stats.HistoryStats = d["history"]
        dec: stats.DecisionStats = d["decisions"]
        idx: stats.IndexStats = d["index"]
        self.batches, self.history = d["batches"], hist

        app = self.app
        assert isinstance(app, LibrarianApp)
        app.sync_queue(d["targets"], self.batches, d["parked"])
        paused = sum(len(b.paused) for b in self.batches)
        line = Text.assemble((str(inbox.waiting), "bold"), " waiting")
        if app.inbox and (marked := app.inbox.marked()):
            line.append(f" · {marked} marked · Ctrl+S in Inbox", "bold yellow")
        if inbox.in_place:
            line.append(" · ").append(str(inbox.in_place), "bold").append(" made in place")
        if inbox.parked:
            line.append(" · ").append(str(inbox.parked), "bold").append(" parked")
        if self.batches:
            line.append(
                f" · resumes batch {self.batches[0].id} ({len(self.batches[0].paused)} paused)",
                "dim",
            )
        q("#inbox-line", Static).update(line)
        waiting = q("#inbox-list", OptionList)
        waiting.clear_options()
        room = max(20, q("#left").size.width - 8)  # the card's border, padding and scrollbar
        waiting.add_options(
            [
                Option(
                    one_line(
                        Text.assemble(
                            (f"{_days(w.days):>4}  ", "dim"),
                            (w.title, "bold"),
                            (f"  in {w.path.rsplit('/', 1)[0]}" if w.in_place else "", "cyan"),
                            (f"  {w.snippet}" if w.snippet else "", "dim"),
                        ),
                        room,
                    ),
                    id=w.path,
                )
                for w in inbox.notes
            ]
        )
        waiting.display = bool(inbox.notes)
        for timeline in self.query(Timeline):
            timeline.show_events(d["activity"], now)
        self.call_after_refresh(self.place_activity)
        self.parked = d["parked"]
        q("#parked-line", Static).update(
            Text.assemble(
                (str(len(self.parked)), "bold"), " parked · back when edited or the snooze ends"
            )
            if self.parked
            else Text("none parked", style="dim")
        )
        parked_list = q("#parked", OptionList)
        parked_list.clear_options()
        parked_list.add_options(
            [
                Option(
                    one_line(
                        Text.assemble(
                            (rel.rsplit("/", 1)[-1].removesuffix(".md"), "bold"),
                            (f"  until {r['until'][:10]}", "dim"),
                        ),
                        room,
                    ),
                    id=rel,
                )
                for rel, r in self.parked.items()
            ]
        )
        parked_list.display = bool(self.parked)
        q("#arrived", Sparkline).data = inbox.arrived
        q("#ages", Static).update(
            Text("waiting for\n", style="dim").append_text(charts.hbars(inbox.ages, 18, "yellow"))
            if inbox.waiting
            else Text("")
        )

        q("#history-line", Static).update(
            Text.assemble(
                (str(hist.this_week), "bold"),
                " applied this week · last ",
                _ago(hist.last, now),
                f" · {hist.undone} undone",
            )
        )
        q("#filed", Sparkline).data = hist.filed
        recent = []
        for e in hist.recent[:3]:
            t = stats._time(e.get("time"))
            folder, _, name = e["dst"].rpartition("/")
            recent.append(
                Text.assemble((f"{_ago(t, now):>8}  ", "dim"), name, (f" → {folder}", "dim"))
            )
        if hist.recent:
            recent.append(Text("u undo the newest", style="dim"))
        q("#recent", Lines).show(recent)

        card3 = q("#index-card")
        card3.set_class(not idx.fresh, "warn")
        if not idx.exists:
            q("#index-line", Static).update(Text("no index yet: run `vlib index`", style="yellow"))
        elif idx.fresh:
            q("#index-line", Static).update(
                Text.assemble(("up to date", "green"), f" · {idx.indexed} notes")
            )
        else:
            parts = [f"{idx.stale} notes new or changed"]
            if idx.new_folders:
                parts.append(f"{len(idx.new_folders)} new folder(s)")
            if idx.removed:
                parts.append(f"{idx.removed} removed")
            q("#index-line", Static).update(
                Text("⚠ " + " · ".join(parts) + " since last update", style="yellow")
            )
        q("#index-meter", Static).update(charts.meter("indexed", idx.indexed, idx.total))

        self.load_audit()

        q("#batches-line", Static).update(
            Text.assemble(
                (str(len(self.batches)), "bold"),
                " paused · ",
                (str(paused), "bold"),
                " notes waiting",
            )
            if self.batches
            else Text("none paused", style="dim")
        )
        options = q("#batches", OptionList)
        options.clear_options()
        options.add_options(
            [
                Option(
                    Text.assemble(
                        (b.id, "bold"),
                        f"   {len(b.paused)} paused · started ",
                        _ago(b.started, now),
                    ),
                    id=b.id,
                )
                for b in self.batches
            ]
        )
        options.display = bool(self.batches)

        q("#trust", Chart).plot(lambda w, rows: charts.stacked(dec.weeks, 0, fit=w))
        q("#where", Chart).plot(lambda w, rows: charts.hbars(hist.where, 0, fit=w, limit=rows))
        fixes = d["corrections"]

        def corrections(w: int, rows: int) -> Text:
            if not fixes:
                return Text("no corrections yet: edits and rejections show here", style="dim")
            lines = [
                Text.assemble(
                    (f"×{n:<3}", "bold"),
                    (was, "yellow"),
                    (" → ", "dim"),
                    (now_, "red" if now_ == stats.REJECTED else "green"),
                )
                for was, now_, n in fixes[:rows]
            ]
            more = len(fixes) - rows
            if more > 0:
                lines.append(Text(f"… {more} more", style="dim"))
            return Text("\n").join(lines)

        q("#corrections", Chart).plot(corrections)

        def calibration(w: int, rows: int) -> Text:
            if not dec.calibration:
                return Text("no decisions logged yet", style="dim")
            return charts.hbars(
                dec.calibration, 0, "green", fit=w, suffix=lambda r: f" {r[1]}%  n={r[2]}"
            ).append("\napproved as proposed, by confidence", "dim")

        q("#calibration", Chart).plot(calibration)
        evals = d["evals"]

        cols = [(r.model, f"{r.date[4:6]}-{r.date[6:]}", r.folder, r.cloud) for r in evals]
        q("#eval-cols", Chart).plot(lambda w, rows: charts.columns(cols, fit=w))
        if dec.seconds:
            med = sorted(dec.seconds)[len(dec.seconds) // 2]
            q("#latency-line", Static).update(
                Text.assemble(
                    (f"last {len(dec.seconds)} proposals · median ", "dim"),
                    f"{med:.0f}s",
                    (" · max ", "dim"),
                    f"{max(dec.seconds):.0f}s",
                    (f" · {dec.model}", "dim"),
                )
            )
        else:
            q("#latency-line", Static).update(Text("no proposals logged yet", style="dim"))
        q("#latency", Sparkline).data = dec.seconds

    @work(thread=True, exclusive=True, group="audit")
    def load_audit(self) -> None:
        """The Audit card, on its own: checking every older note takes longer than the rest."""
        found = audit.report(self.ctx.vault)
        self.app.call_from_thread(self.show_audit, found)

    def show_audit(self, found: audit.Report) -> None:
        q = self.query_one
        q("#audit-card").set_class(bool(found.count), "warn")
        if found.count:
            line = Text.assemble(
                ("⚠ ", "yellow"),
                (str(found.count), "bold"),
                " finding(s) in ",
                (str(len(found.notes) + len(found.tags)), "bold"),
                " note(s) or tag(s) · ",
                (str(found.backlog), "bold"),
                " note(s) from before the librarian left to audit",
            )
        elif found.backlog:
            line = Text.assemble(
                (str(found.backlog), "bold"),
                " note(s) from before the librarian, all passing the checks",
            )
        else:
            line = Text("every note filed or audited", style="green")
        q("#audit-line", Static).update(line)

    # ---- actions -------------------------------------------------------

    def action_inbox_list(self) -> None:
        options = self.query_one("#inbox-list", OptionList)
        if options.option_count:
            options.focus()
            options.highlighted = 0

    @on(OptionList.OptionSelected, "#inbox-list")
    def _open_note(self, event: OptionList.OptionSelected) -> None:
        self.app.open_inbox(focus=event.option.id)

    def action_parked(self) -> None:
        options = self.query_one("#parked", OptionList)
        if options.option_count:
            options.focus()
            options.highlighted = 0

    @on(OptionList.OptionSelected, "#parked")
    def _unpark(self, event: OptionList.OptionSelected) -> None:
        intake.unpark(self.ctx.vault, event.option.id)
        self.notify(f"unparked {event.option.id}: back in the queue")
        self.load()

    def action_batches(self) -> None:
        if self.batches:
            q = self.query_one("#batches", OptionList)
            q.focus()
            q.highlighted = 0

    @on(OptionList.OptionSelected, "#batches")
    def _resume(self, event: OptionList.OptionSelected) -> None:
        self.app.open_inbox(batch=event.option.id)

    def key_x(self) -> None:
        options = self.query_one("#batches", OptionList)
        if self.focused is not options or options.highlighted is None:
            return
        batch = next(
            b for b in self.batches if b.id == options.get_option_at_index(options.highlighted).id
        )
        if (
            self.app.inbox is not None
            and self.app.inbox.batch_id == batch.id
            and self.app.inbox.shown
        ):
            self.notify("That batch is open in the Inbox page.", severity="warning")
            return

        def done(yes: bool) -> None:
            if yes:
                self.app.forget_inbox(batch.id)
                discard(self.ctx.vault, batch.id, batch.paused)
                self.notify(f"discarded batch {batch.id}")
                self.load()

        self.app.push_screen(
            ConfirmScreen(
                f"Discard batch {batch.id}?",
                f"Forgets the paused proposals for {len(batch.paused)} note(s). Nothing was "
                "written for them, and the notes stay in the Inbox to be proposed again.",
            ),
            done,
        )

    def action_undo_last(self) -> None:
        if not self.history or not self.history.recent:
            self.notify("Nothing to undo.")
            return
        if self.app.applying():
            self.notify(
                "The Inbox page is applying a change; undo when it has finished.",
                severity="warning",
            )
            return
        e = self.history.recent[0]

        def done(yes: bool) -> None:
            if yes:
                from vault_librarian.writer import undo_entries

                for entry, error in undo_entries(self.ctx.vault, [e["id"]]):
                    if error:
                        self.notify(f"not undone: {error}", severity="error")
                    else:
                        self.notify(f"restored {entry['src']}")
                self.load()

        self.app.push_screen(
            ConfirmScreen(
                "Undo the newest change?",
                f"Moves {e['dst']} back to {e['src']} and restores its frontmatter.",
            ),
            done,
        )


# ---- the app -----------------------------------------------------------------------


class Shortcuts(ModalScreen[None]):
    DEFAULT_CSS = """
    Shortcuts { align: center middle; }
    Shortcuts VerticalScroll { width: 70; max-width: 95%; height: auto; max-height: 90%;
        background: $surface; border: round $primary; padding: 1 2; }
    """
    BINDINGS = [("escape,question_mark,enter", "close", "Close")]

    def compose(self) -> ComposeResult:
        with VerticalScroll():
            yield Static(Text("Keyboard shortcuts", style="bold cyan"))
            yield Static(
                Text("""
0 / h   Home       1  Inbox     2  History     3  Index    4  Audit
q       Quit       Esc  Back    ?  Shortcuts

Home     i  Waiting notes    b  Batches    p  Parked    r  Refresh
Inbox    ↑ ↓  Select    ← →  Previous / next 100 notes
         a  Approve   e  Edit    r  Reject    s  Skip
         p  Park      k  Keep in place       Ctrl+R  Retry
         Ctrl+S  Submit marked decisions
History  u  Undo latest    Enter  Undo selection
Audit    Enter  Fix    e  Edit    k  Keep as is
Both     Space  Mark    Ctrl+S  Review marked changes
Index    u  Update    R  Rebuild

Esc or Enter to close""")
            )

    def action_close(self) -> None:
        self.dismiss()


class LibrarianApp(App[Result | None]):
    TITLE = "vault-librarian"
    HORIZONTAL_BREAKPOINTS = [(0, "-small"), (110, "-medium"), (170, "-large")]
    VERTICAL_BREAKPOINTS = [(0, "-short"), (50, "-tall")]
    BINDINGS = [
        Binding("question_mark", "shortcuts", "Help", show=False),
        Binding("1", "page('inbox')", "Inbox"),
        Binding("2", "page('history')", "History"),
        Binding("3", "page('index')", "Index"),
        Binding("4", "page('audit')", "Audit"),
        Binding("0,h,escape", "page('home')", "Home", show=False),
        Binding("q", "quit_app", "Quit"),
    ]

    def __init__(
        self,
        ctx: Context,
        start: str = "home",
        batch: str | None = None,
        targets: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.ctx = ctx
        self.first = start
        self.first_batch, self.first_targets = batch, targets
        self.inbox: InboxScreen | None = None
        self.retired: list[Runner] = []  # runners of replaced Inbox sessions, stopped at exit
        self.quit_armed = False
        self.closing = False

    def on_mount(self) -> None:
        self.add_mode("home", lambda: HomeScreen(self.ctx))
        self.add_mode(
            "history", lambda: HistoryPage(self.ctx.vault, self.ctx.now, busy=self.applying)
        )
        self.add_mode("index", lambda: IndexPage(self.ctx.vault, self.ctx.open_index, self.ctx.now))
        self.add_mode("audit", lambda: AuditPage(self.ctx.vault, busy=self.applying))
        if self.first == "inbox":
            self.open_inbox(self.first_batch, self.first_targets)
        else:
            self.switch_mode("home")

    def applying(self) -> bool:
        """True while the Inbox page has a note being applied: undo waits for it."""
        return self.inbox is not None and any(i.state == "working" for i in self.inbox.items)

    # ---- inbox sessions ------------------------------------------------

    def _default_batch(self) -> str:
        paused = stats.paused_batches(self.ctx.vault)
        return paused[0].id if paused else new_batch_id()

    def _targets(self, batch: str) -> tuple[list[str], set[str]]:
        """The batch's notes: the Inbox (parked ones left out), notes paused in this batch, and
        notes made in place. Returns them and which were made in place."""
        vault = self.ctx.vault
        parked = intake.parked(vault, self.ctx.now())
        inbox = [n.path for n in vault.inbox()]
        paused = next((b.paused for b in stats.paused_batches(vault) if b.id == batch), [])
        made_here = intake.in_place(vault, self.ctx.intake)
        self.ctx.log.track_inbox(vault, inbox + made_here)
        paused_here = [p for p in paused if (vault.root / p).is_file()]
        out = list(dict.fromkeys(p for p in inbox + paused_here + made_here if p not in parked))
        return out, {p for p in out if not p.startswith(f"{INBOX}/")}

    def _session(
        self, batch: str | None, targets: list[str] | None, *, discovered: bool = False
    ) -> InboxScreen:
        """The Inbox page for `batch` (default: the newest paused batch, else a new one)."""
        batch = batch or (self.inbox.batch_id if self.inbox else self._default_batch())
        if self.inbox is not None and self.inbox.batch_id == batch and targets is None:
            return self.inbox
        self.forget_inbox()
        explicit = targets is not None and not discovered
        if targets is None:
            targets, here = self._targets(batch)
        else:
            if explicit:
                self.ctx.log.track_inbox(self.ctx.vault, [n.path for n in self.ctx.vault.inbox()])
                targets = list(
                    dict.fromkeys(
                        p
                        for p in targets
                        if not self.ctx.vault.is_excluded(self.ctx.vault.root / p)
                    )
                )
            here = {p for p in targets if not p.startswith(f"{INBOX}/")} if discovered else set()
        page = InboxScreen(
            self.ctx.vault, targets, batch, self.ctx.setup(), log=self.ctx.log, in_place=here
        )
        page.explicit = explicit
        self.inbox = page
        self.add_mode("inbox", lambda: page)
        return page

    def forget_inbox(self, batch: str | None = None) -> None:
        """Drop the current Inbox session (if `batch` is given, only if it is that batch)."""
        if self.inbox is None or (batch is not None and self.inbox.batch_id != batch):
            return
        old, self.inbox = self.inbox, None
        old.closing = True
        if self.current_mode == "inbox":
            self.switch_mode("home")
        self.remove_mode("inbox")
        self.retired.append(old.runner)
        threading.Thread(target=old.runner.stop, daemon=True).start()

    def sync_queue(self, paths: list[str], batches: list[stats.Batch], parked: dict) -> None:
        """Use Home's background scan for warm-up and subsequent discoveries."""
        if self.closing:
            return
        if self.inbox is not None:
            self.inbox.arrivals(paths)
            return
        if batches:
            paths = list(
                dict.fromkeys(
                    paths
                    + [
                        p
                        for p in batches[0].paused
                        if (self.ctx.vault.root / p).is_file() and p not in parked
                    ]
                )
            )
        if paths:
            self._session(
                batches[0].id if batches else new_batch_id(), paths, discovered=True
            ).start(self)

    def open_inbox(
        self, batch: str | None = None, targets: list[str] | None = None, focus: str | None = None
    ) -> None:
        if self.closing:
            return
        if self.inbox and ((batch and batch != self.inbox.batch_id) or targets is not None):
            if self.applying() or self.inbox.marked():
                self.notify(
                    "Finish or unmark pending decisions in Inbox before switching batches.",
                    severity="warning",
                )
                return
        page = self._session(batch, targets)
        if not page.items:
            self.notify("The Inbox is empty.")
            self.switch_mode("home")
            return
        if focus:
            page.focus_note(focus)
        self.switch_mode("inbox")

    # ---- messages from runner threads ----------------------------------

    def on_stepped(self, message: Stepped) -> None:
        if message.page is self.inbox:
            message.page.stepped(message)

    def on_runner_ready(self, message: RunnerReady) -> None:
        if message.page is self.inbox:
            message.page.runner_ready(message.error)

    # ---- navigation and quitting ----------------------------------------

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if isinstance(self.screen, AuditPage) and self.screen.fixing:
            return False
        if isinstance(self.screen, ModalScreen):
            return False  # typing in a form: digits and q are text
        return True

    def action_shortcuts(self) -> None:
        self.push_screen(Shortcuts())

    def action_page(self, name: str) -> None:
        if name == "inbox":
            self.open_inbox()
        else:
            self.switch_mode(name)

    async def action_quit(self) -> None:  # ctrl+q: same as q, never cut a step short
        self.action_quit_app()

    def action_quit_app(self) -> None:
        if self.closing or (isinstance(self.screen, AuditPage) and self.screen.fixing):
            return
        marked = self.inbox.marked() if self.inbox else 0
        if marked and not self.quit_armed:
            self.quit_armed = True
            self.notify(
                f"{marked} marked note(s) not submitted: ctrl+s in the Inbox to submit, "
                "or q again to quit without them (they stay paused).",
                severity="warning",
            )
            return
        self.closing = True
        runners = self.retired + ([self.inbox.runner] if self.inbox else [])
        if self.inbox:
            self.inbox.closing = True
        if any(r._thread.is_alive() for r in runners):
            self.notify("Pausing: finishing the step in progress…")

        def shutdown() -> None:
            for r in runners:
                r.stop()  # waits for a running model call; nothing is left half-done
            self.post_message(Stopped())

        threading.Thread(target=shutdown, name="librarian-stop", daemon=True).start()

    def on_stopped(self, message: Stopped) -> None:
        touched = self.inbox is not None and any(i.state != "new" for i in self.inbox.items)
        self.exit(self.inbox.result() if touched else None)

    def stop_all(self) -> None:
        """For the CLI once the app has returned, however it ended."""
        for r in self.retired + ([self.inbox.runner] if self.inbox else []):
            r.stop()


class FirstRunApp(App[None]):
    """Shown when no vault is configured: what to set up, and what `doctor` sees now."""

    TITLE = "vault-librarian: setup"
    CSS = "#steps { padding: 1 2; } #checks { padding: 0 2; }"
    BINDINGS = [Binding("q,escape", "quit", "Quit")]

    def __init__(self, checks: Callable[[], list[Any]]) -> None:
        super().__init__()
        self.checks = checks

    def compose(self) -> ComposeResult:
        yield Static(
            Text.assemble(
                ("Welcome to vault-librarian\n\n", "bold"),
                "No vault is configured yet. To start:\n\n",
                ("1. ", "bold yellow"),
                "Point it at your vault, ideally a copy to begin with. Put\n",
                "     LIBRARIAN_VAULT_ROOT=/path/to/your/vault\n",
                "   in ~/.config/vault-librarian/.env (or a .env where you run it).\n",
                "   Folders to keep private go in LIBRARIAN_PRIVATE_FOLDERS (comma-separated).\n",
                ("2. ", "bold yellow"),
                "Run `vlib doctor` to check the vault, Ollama and your GPU.\n",
                ("3. ", "bold yellow"),
                "No conventions doc yet? `vlib survey > draft.md` drafts one from your vault.\n",
                ("4. ", "bold yellow"),
                "Run `vlib` again.\n",
            ),
            id="steps",
        )
        yield Static(Text("doctor: checking…", style="dim"), id="checks")
        yield Footer()

    def on_mount(self) -> None:
        self.run_checks()

    @work(thread=True)
    def run_checks(self) -> None:
        try:
            checks = self.checks()
        except Exception as exc:
            self.call_from_thread(self.query_one("#checks", Static).update, f"doctor failed: {exc}")
            return
        out = Text("doctor now:\n", style="dim")
        for c in checks:
            mark, style = (
                ("ok  ", "green")
                if c.ok
                else (("FAIL", "red") if c.required else ("warn", "yellow"))
            )
            out.append(f"[{mark}] ", style).append(f"{c.name}: {c.detail}\n")
        self.call_from_thread(self.query_one("#checks", Static).update, out)
