"""The home screen and navigation, headless, on a copied fixture vault and a scripted model."""

import asyncio
from contextlib import ExitStack
from datetime import datetime

import pytest
from langchain_core.messages import AIMessage
from typer.testing import CliRunner

from fakes import FakeModel
from test_approval import GOOD
from test_tui import (
    NOTE,
    OTHER,
    context,
    copy_vault,
    until,
)
from test_writer import snapshot
from vault_librarian import stats
from vault_librarian.cli import app as cli
from vault_librarian.graph import build_graph
from vault_librarian.home import ConfirmScreen, HomeScreen, LibrarianApp, Timeline
from vault_librarian.triage import advance, open_checkpointer
from vault_librarian.tui import InboxScreen


@pytest.fixture
def vault(tmp_path):
    return copy_vault(tmp_path / "vault")


def fake(*drafts):
    return FakeModel(investigate=[AIMessage(content="ready")] * 5, decide=list(drafts))


def home_app(vault, model):
    def setup(stack):
        saver = stack.enter_context(open_checkpointer(vault))
        return build_graph(model, vault, approval=True, checkpointer=saver)

    return LibrarianApp(context(vault, setup))


def drive(app, script, size=(130, 44)):
    async def main():
        async with app.run_test(size=size) as pilot:
            await script(pilot)
            if app.is_running:
                await pilot.press("q")
                await until(pilot, lambda: not app.is_running)
        return app.return_value

    return asyncio.run(main())


def text(app, selector):
    return str(app.screen.query_one(selector).render())


async def loaded(pilot, app):
    await until(
        pilot, lambda: isinstance(app.screen, HomeScreen) and "waiting" in text(app, "#inbox-line")
    )


def test_home_opens_without_asking_the_model(vault):
    model = fake()
    app = home_app(vault, model)

    async def look(pilot):
        await loaded(pilot, app)
        assert "3 waiting" in text(app, "#inbox-line")
        assert "none paused" in text(app, "#batches-line")
        assert "no index yet" in text(app, "#index-line")
        await until(pilot, lambda: app.inbox is not None and app.inbox.ready)  # warmed
        await pilot.pause(0.1)
        assert model.decider.calls == 0  # warming opens the graph thread, proposes nothing
        assert all(it.state == "new" for it in app.inbox.items)

    assert drive(app, look) is None  # the Inbox was never opened: nothing to report


def test_number_keys_move_between_pages_and_home_refreshes(vault):
    before = snapshot(vault)
    app = home_app(vault, fake(GOOD, GOOD, GOOD))

    async def visit(pilot):
        await loaded(pilot, app)
        await pilot.press("2")
        assert app.current_mode == "history"
        await pilot.press("0", "1")
        await until(pilot, lambda: isinstance(app.screen, InboxScreen))
        await until(pilot, lambda: app.inbox.items[0].state == "ready")
        await pilot.press("r", "ctrl+s")
        await until(pilot, lambda: app.inbox.items[0].state == "rejected")
        await pilot.press("escape")
        await until(pilot, lambda: isinstance(app.screen, HomeScreen))
        await until(pilot, lambda: "resumes batch" in text(app, "#inbox-line"))

    result = drive(app, visit)
    assert result.counts["rejected"] == 1 and result.unfinished >= 1
    assert snapshot(vault) == before


def test_one_resumes_the_newest_paused_batch_without_the_model(vault):
    with ExitStack() as stack:
        saver = stack.enter_context(open_checkpointer(vault))
        graph = build_graph(fake(GOOD), vault, approval=True, checkpointer=saver)
        advance(graph, "20261127-090000", NOTE)
    model = fake(GOOD, GOOD)  # for the other Inbox notes only
    app = home_app(vault, model)

    async def resume(pilot):
        await loaded(pilot, app)
        assert "20261127-090000" in text(app, "#inbox-line")
        await pilot.press("1")
        await until(pilot, lambda: isinstance(app.screen, InboxScreen))
        assert app.inbox.batch_id == "20261127-090000"
        item = next(it for it in app.inbox.items if it.path == NOTE)
        await until(pilot, lambda: item.state == "ready")

        assert item.pending["draft"]["dest_folder"] == GOOD.dest_folder

    drive(app, resume)
    # NOTE came back from its checkpoint; the calls are the one note proposed ahead (the broken
    # YAML note fails validation and is retried once).
    assert model.decider.calls <= 2


def test_discard_a_paused_batch_after_confirming(vault):
    with ExitStack() as stack:
        saver = stack.enter_context(open_checkpointer(vault))
        graph = build_graph(fake(GOOD), vault, approval=True, checkpointer=saver)
        advance(graph, "20261127-090000", NOTE)
    before = snapshot(vault)
    app = home_app(vault, fake())

    async def discard(pilot):
        await loaded(pilot, app)
        await until(pilot, lambda: app.inbox is not None and app.inbox.ready)
        await pilot.press("b", "x")
        await until(pilot, lambda: isinstance(app.screen, ConfirmScreen))
        await pilot.press("y")
        await until(pilot, lambda: "none paused" in text(app, "#batches-line"))

    drive(app, discard)
    assert stats.paused_batches(vault) == [] and snapshot(vault) == before


def test_undo_the_newest_change_from_home(vault):
    before = snapshot(vault)
    app = home_app(vault, fake(GOOD, GOOD, GOOD))

    async def apply_then_undo(pilot):
        await loaded(pilot, app)
        await pilot.press("1")
        await until(pilot, lambda: app.inbox.items[0].state == "ready")
        await pilot.press("a", "ctrl+s")
        await until(pilot, lambda: app.inbox.items[0].state == "applied")
        await pilot.press("h")
        await until(pilot, lambda: "1 applied this week" in text(app, "#history-line"))
        await pilot.press("u")
        await until(pilot, lambda: isinstance(app.screen, ConfirmScreen))
        await pilot.press("n")  # changed my mind: nothing happens
        await pilot.pause(0.1)
        assert snapshot(vault) != before
        await pilot.press("u", "y")
        await until(pilot, lambda: "1 undone" in text(app, "#history-line"))

    drive(app, apply_then_undo)
    assert snapshot(vault) == before


def test_large_screen_draws_the_charts(vault):
    app = home_app(vault, fake())

    async def look(pilot):
        await loaded(pilot, app)
        assert app.screen.query_one("#col2").display  # the second chart column shows
        assert "no decisions logged yet" in text(app, "#trust")
        assert "no eval runs found" in text(app, "#eval-cols")
        for spark in ("#arrived", "#filed"):  # `.chart`'s height once hid them
            assert app.screen.query_one(spark).size.height == 2

    drive(app, look, size=(200, 50))


def test_bare_command_opens_home_and_no_vault_opens_setup(monkeypatch, tmp_path):
    from vault_librarian import home

    opened = []
    monkeypatch.setattr(home.FirstRunApp, "run", lambda self: opened.append("setup"))
    monkeypatch.chdir(tmp_path)
    r = CliRunner().invoke(cli, [])
    assert r.exit_code == 0, r.output
    assert opened == ["setup"]


def test_quit_with_unsubmitted_marks_asks_again(vault):
    app = home_app(vault, fake(GOOD, GOOD))

    async def quit_twice(pilot):
        await loaded(pilot, app)
        await pilot.press("1")
        await until(pilot, lambda: app.inbox.items[0].state == "ready")
        await pilot.press("a", "q")
        await pilot.pause(0.1)
        assert app.is_running and app.quit_armed
        await pilot.press("q")
        await until(pilot, lambda: not app.is_running)

    result = drive(app, quit_twice)
    assert result.unfinished == 3 and OTHER in [it.path for it in app.inbox.items]


def test_health_line_shows_model_conventions_private_and_gpu():
    from vault_librarian.doctor import Check
    from vault_librarian.home import health_line

    good = [
        Check("vault root", True, "/v"),
        Check("conventions: Resources/Vault/Vault conventions.md", True, "found"),
        Check("conventions: Resources/Vault/note structure.md", True, "found", required=False),
        Check("private folders", True, "Private, Other"),
        Check("hardware", True, "RTX 4070 Ti 12 GB (10.4 GB free); RAM 60 GB", required=False),
        Check("suggested model", True, "qwen3:8b", required=False),
        Check("ollama reachable", True, "3 model(s)"),
        Check("ollama chat model", True, "qwen3:8b"),
        Check("ollama embed model", True, "nomic-embed-text"),
    ]
    line = health_line(good).plain
    assert line == ("health  ✓ ollama qwen3:8b   ✓ conventions   ✓ private: 2   ✓ GPU 10.4 GB free")
    bad = [
        *good[:2],
        Check("conventions: Resources/Vault/note structure.md", False, "missing", required=False),
        *good[3:6],
        Check("ollama reachable", False, "ConnectError"),
        Check("ollama embed model", False, "nomic-embed-text (not pulled)"),
    ]
    line = health_line(bad).plain
    assert "✗ ollama not reachable" in line and "⚠ conventions (note structure missing)" in line
    assert "✗ ollama embed model: nomic-embed-text (not pulled)" in line
    assert "index" not in line


def test_enter_on_a_waiting_note_opens_it_in_the_inbox(vault):
    app = home_app(vault, fake(GOOD, GOOD, GOOD))

    async def open_note(pilot):
        await loaded(pilot, app)
        await pilot.press("i", "down", "down")
        options = app.screen.query_one("#inbox-list")
        chosen = options.get_option_at_index(options.highlighted).id
        await pilot.press("enter")
        await until(pilot, lambda: isinstance(app.screen, InboxScreen))
        assert app.inbox.items[app.inbox.current].path == chosen
        await until(pilot, lambda: app.inbox.items[app.inbox.current].state != "new")

    drive(app, open_note, size=(150, 66))


@pytest.mark.parametrize("size", [(150, 66), (150, 48), (150, 40)])
def test_height_never_hides_a_panel(vault, size):
    # Crossing the height breakpoint used to hide the timeline and three charts.
    app = home_app(vault, fake())

    async def look(pilot):
        await loaded(pilot, app)
        screen = app.screen
        assert screen.has_class("-medium")
        await pilot.pause(0.2)
        for selector in ("#col2", "#calibration", "#corrections", "#models"):
            assert screen.query_one(selector).styles.display == "block", selector
        panels = screen.query("#activity, .activity-away")
        shown = [a for a in panels if a.styles.display == "block"]
        assert len(shown) == 1 and shown[0].size.height >= 5  # one activity panel, with room
        assert "arrived" in str(shown[0].query_one("Timeline").render())

    drive(app, look, size=size)


def test_model_panel_and_corrections_on_a_large_tall_screen(vault):
    from vault_librarian.models import Installed, Loaded, ModelStatus

    status = ModelStatus(
        [Loaded("qwen3:8b", 7.4, None)], [Installed("qwen3:8b", 5.2, "8B", "fits", 78, True)]
    )
    app = home_app(vault, fake())
    app.ctx.models = lambda: status

    async def look(pilot):
        await loaded(pilot, app)
        await until(pilot, lambda: "loaded" in text(app, "#models"))
        assert "✓ fits" in text(app, "#models")
        assert "no corrections yet" in text(app, "#corrections")
        panel = app.screen.query_one("#corrections-panel")
        assert panel.size.height > 10  # fills the spare height of the middle column

    drive(app, look, size=(200, 66))


def test_park_from_the_inbox_and_unpark_from_home(vault):
    from vault_librarian import intake

    before = snapshot(vault)
    app = home_app(vault, fake(GOOD, GOOD, GOOD))

    async def park_then_unpark(pilot):
        await loaded(pilot, app)
        await pilot.press("1")
        await until(pilot, lambda: app.inbox.items[0].state == "ready")
        first = app.inbox.items[0].path
        await pilot.press("p")
        assert app.inbox.items[0].staged == "park"
        await pilot.press("ctrl+s")
        await until(pilot, lambda: app.inbox.items[0].state == "parked")  # not "skipped"
        assert first in intake.parked(vault, datetime.now())
        decided = [r for r in app.ctx.log.records("decisions.jsonl") if r["event"] == "decided"]
        assert decided and decided[-1]["decision"] == "park" and decided[-1]["outcome"] == "parked"
        await pilot.press("0")
        await until(pilot, lambda: "1 parked" in text(app, "#parked-line"))
        assert "2 waiting" in text(app, "#inbox-line")  # parked notes are not waiting
        await pilot.press("p", "enter")
        await until(pilot, lambda: "none parked" in text(app, "#parked-line"))
        assert first not in intake.parked(vault, datetime.now())

    drive(app, park_then_unpark, size=(150, 66))
    assert snapshot(vault) == before  # parking never touches the vault


def test_a_note_made_in_place_shows_on_home_and_joins_the_inbox(vault):
    from vault_librarian.ledger import Ledger

    Ledger.for_vault(vault).scan()  # the ledger already existed
    made = "Projects/alpha/Design/Alpha retro.md"
    (vault.root / made).write_text("# Alpha retro\nWhat went well.\n")
    app = home_app(vault, fake(GOOD, GOOD, GOOD, GOOD))

    async def look(pilot):
        await loaded(pilot, app)
        assert "1 made in place" in text(app, "#inbox-line")
        await pilot.press("1")
        await until(pilot, lambda: isinstance(app.screen, InboxScreen))
        item = next(it for it in app.inbox.items if it.path == made)
        assert item.in_place and "in Projects/alpha/Design" in app.inbox._row(item).plain

    drive(app, look, size=(150, 66))


def test_keep_a_note_made_in_place_as_it_is(vault):
    from vault_librarian import intake
    from vault_librarian.ledger import Ledger

    Ledger.for_vault(vault).scan()
    made = "Projects/alpha/Design/Alpha retro.md"
    (vault.root / made).write_text("# Alpha retro\nWhat went well.\n")
    before = snapshot(vault)
    app = home_app(vault, fake(GOOD, GOOD, GOOD, GOOD))

    async def keep(pilot):
        await loaded(pilot, app)
        await pilot.press("1")
        await until(pilot, lambda: isinstance(app.screen, InboxScreen))
        page = app.inbox
        inbox_note = next(i for i, it in enumerate(page.items) if not it.in_place)
        n = next(i for i, it in enumerate(page.items) if it.path == made)
        page.query_one("#queue").index = inbox_note
        await until(pilot, lambda: page.items[inbox_note].state in ("ready", "needs-human"))
        await pilot.press("k")  # an Inbox note can't be kept where it is
        assert page.items[inbox_note].staged is None
        page.query_one("#queue").index = n
        await until(pilot, lambda: page.items[n].state in ("ready", "needs-human"))
        await pilot.press("k")
        assert page.items[n].staged == "keep"
        await pilot.press("ctrl+s")
        await until(pilot, lambda: page.items[n].state == "kept")

    drive(app, keep, size=(150, 66))
    assert snapshot(vault) == before  # nothing written to the note
    assert Ledger.for_vault(vault).how(made) == "in-place"
    assert made not in intake.in_place(vault, "strict")  # reviewed: it leaves the queue
    decided = [r for r in app.ctx.log.records("decisions.jsonl") if r.get("path") == made]
    assert decided[-1]["decision"] == "keep" and decided[-1]["outcome"] == "kept"


def test_charts_refit_their_height_after_a_resize(vault):
    app = home_app(vault, fake())

    async def resize(pilot):
        await loaded(pilot, app)
        await pilot.resize_terminal(200, 50)
        await pilot.pause(0.3)
        trust = app.screen.query_one("#trust")
        lines = len(trust.render().plain.splitlines())
        assert trust.size.height == lines  # no blank rows left from the narrow first measure

    drive(app, resize, size=(112, 50))


def test_place_activity_picks_the_roomiest_column_without_flicker():
    from vault_librarian.home import place_activity

    assert place_activity({"left": 12, "col1": 30}, "left") == "left"  # room under the cards
    assert place_activity({"left": 2, "col1": 20, "col2": 9}, "left") == "col1"
    assert place_activity({"left": 2, "col1": 4, "col2": 5}, "left") == "left"  # nowhere better
    # once moved, it needs a clear gain to move back (no flicker while resizing)
    assert place_activity({"left": 9, "col1": 20}, "col1") == "col1"
    assert place_activity({"left": 11, "col1": 20}, "col1") == "left"


def test_short_large_screen_moves_activity_to_a_chart_column(vault):
    app = home_app(vault, fake())

    async def look(pilot):
        await loaded(pilot, app)
        await pilot.pause(0.3)
        assert not app.screen.has_class("act-col1") and not app.screen.has_class("act-col2")
        await pilot.resize_terminal(170, 34)  # the cards now fill the left column
        await pilot.pause(0.5)
        screen = app.screen
        assert screen.has_class("act-col1") or screen.has_class("act-col2")
        moved = next(a for a in screen.query(".activity-away") if a.styles.display == "block")
        assert moved.outer_size.height >= 12  # fills the spare height of the column
        # and the timeline inside fills the card (`.card Static` once held it to one line)
        assert moved.query_one(Timeline).size.height >= 10

    drive(app, look, size=(170, 66))


@pytest.mark.parametrize("size,least", [((115, 44), 58), ((150, 44), 75), ((220, 44), 83)])
def test_card_column_grows_with_the_terminal(vault, size, least):
    # A fixed 58/62 cut History and Activity rows short on wide terminals.
    app = home_app(vault, fake())

    async def look(pilot):
        await loaded(pilot, app)
        width = app.screen.query_one("#left").size.width
        assert least <= width <= 88
        assert app.screen.size.width - width >= 52  # the charts keep their room

    drive(app, look, size=size)


def test_undo_uses_the_entry_in_the_dialog_even_if_history_changes(vault):
    from test_writer import apply

    first = apply(vault, NOTE, "Resources/Vault", {})
    app = home_app(vault, fake())

    async def confirm(pilot):
        await loaded(pilot, app)
        await pilot.press("u")
        await until(pilot, lambda: isinstance(app.screen, ConfirmScreen))
        later = apply(vault, OTHER, "Resources/Vault", {})
        await pilot.press("y")
        await until(pilot, lambda: (vault.root / first["src"]).exists())
        assert (vault.root / later["dst"]).exists()

    drive(app, confirm)


def test_refresh_appends_arrivals_and_unparked_in_place_notes(vault):
    from vault_librarian import intake
    from vault_librarian.ledger import Ledger

    Ledger.for_vault(vault).scan()
    made = "Projects/alpha/Design/new.md"
    (vault.root / made).write_text("new")
    intake.park(vault, made, datetime.now())
    app = home_app(vault, fake(GOOD, GOOD, GOOD, GOOD))

    async def refresh(pilot):
        await loaded(pilot, app)
        page = app.inbox
        assert page is not None
        assert made not in app._targets("batch")[0]
        assert made not in [it.path for it in page.items]
        await pilot.press("1")
        await until(pilot, lambda: page.items[0].state == "ready")
        await pilot.press("r", "h")
        await loaded(pilot, app)
        app.open_inbox(batch="different")
        assert page.items[0].staged == "reject" and page.batch_id != "different"
        (vault.root / "Inbox/arrival.md").write_text("new")
        await pilot.press("p", "enter")
        await until(pilot, lambda: {made, "Inbox/arrival.md"} <= {i.path for i in page.items})
        await pilot.press("1", "ctrl+s")
        await until(pilot, lambda: page.items[0].state == "rejected")

    drive(app, refresh)
