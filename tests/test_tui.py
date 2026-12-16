"""`librarian tui` driven headless with Textual's Pilot, on a copy of the fixture vault.

The same guarantees as `triage`: nothing is written without an approval, an approve writes exactly
what the CLI writes, and a paused batch resumes without a new model call.
"""

import asyncio
import shutil
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from typer.testing import CliRunner

import vault_librarian.config as config
from fakes import FIXTURE_EXCLUDES, FakeEmbedder, FakeModel
from test_approval import GOOD
from test_writer import snapshot
from vault_librarian.activity import ActivityLog
from vault_librarian.cli import app as cli
from vault_librarian.graph import build_graph
from vault_librarian.home import Context, LibrarianApp
from vault_librarian.triage import open_checkpointer
from vault_librarian.tui import EditScreen, folder_level
from vault_librarian.vault import Vault
from vault_librarian.writer import UndoLog

FIXTURE = Path(__file__).parent / "fixtures" / "vault"
NOTE = "Inbox/already tagged.md"
OTHER = "Inbox/loose idea.md"


def copy_vault(root: Path) -> Vault:
    shutil.copytree(FIXTURE, root)
    return Vault(root, FIXTURE_EXCLUDES)


@pytest.fixture
def vault(tmp_path):
    return copy_vault(tmp_path / "vault")


def fake(*drafts, notes=2):
    return FakeModel(investigate=[AIMessage(content="ready")] * notes, decide=list(drafts))


def context(vault, setup):
    return Context(vault=vault, setup=lambda: setup, log=ActivityLog.for_vault(vault))


def make_app(vault, model, targets=(NOTE,), batch="b1"):
    def setup(stack):
        saver = stack.enter_context(open_checkpointer(vault))
        return build_graph(model, vault, approval=True, checkpointer=saver)

    return LibrarianApp(context(vault, setup), start="inbox", batch=batch, targets=list(targets))


async def until(pilot, cond, timeout=5.0):
    for _ in range(int(timeout / 0.02)):
        if cond():
            return
        await pilot.pause(0.02)
    where = f"{cond.__code__.co_filename.rsplit('/', 1)[-1]}:{cond.__code__.co_firstlineno}"
    raise AssertionError(f"timed out waiting for the TUI: the condition at {where}")


def drive(app, script):
    """Run the app headless, `script(pilot)` drives it; returns what the app exited with."""

    async def main():
        async with app.run_test(size=(140, 45)) as pilot:
            await script(pilot)
            if app.is_running:
                await pilot.press("q")
                await until(pilot, lambda: not app.is_running)
        return app.return_value

    return asyncio.run(main())


def state(app, path):
    return next(it.state for it in app.inbox.items if it.path == path)


def test_quit_and_reject_leave_the_vault_byte_identical(vault):
    before = snapshot(vault)
    app = make_app(vault, fake(GOOD))

    async def script(pilot):
        await until(pilot, lambda: state(app, NOTE) == "ready")

    result = drive(app, script)
    assert result.unfinished == 1 and snapshot(vault) == before

    app = make_app(vault, fake())  # resumes the paused note: no model call possible

    async def reject(pilot):
        await until(pilot, lambda: state(app, NOTE) == "ready")
        await pilot.press("r", "ctrl+s")
        await until(pilot, lambda: state(app, NOTE) == "rejected")

    result = drive(app, reject)
    assert result.counts["rejected"] == 1 and snapshot(vault) == before


def test_approve_writes_exactly_what_the_cli_writes(tmp_path, monkeypatch):
    tui_vault = copy_vault(tmp_path / "a")
    app = make_app(tui_vault, fake(GOOD))

    async def approve(pilot):
        await until(pilot, lambda: state(app, NOTE) == "ready")
        await pilot.press("a", "ctrl+s")
        await until(pilot, lambda: state(app, NOTE) == "applied")

    assert drive(app, approve).counts["applied"] == 1

    cli_vault = copy_vault(tmp_path / "b")
    monkeypatch.setenv("LIBRARIAN_VAULT_ROOT", str(cli_vault.root))
    monkeypatch.chdir(tmp_path)
    model = fake(GOOD)
    monkeypatch.setattr(config, "make_model", lambda settings, provider=None: model)
    monkeypatch.setattr(config, "make_embedder", lambda settings: FakeEmbedder())
    monkeypatch.setattr("vault_librarian.cli._open_index", lambda *a, **k: None)
    r = CliRunner().invoke(cli, ["triage", NOTE, "--batch", "b1"], input="a\n")
    assert r.exit_code == 0, r.output

    assert snapshot(tui_vault) == snapshot(cli_vault)
    for v in (tui_vault, cli_vault):
        for entry in UndoLog.for_vault(v).applied():
            assert (v.root / entry["recovery"]).read_bytes() == entry["original_text"].encode(
                "utf-8"
            )
    volatile = ("id", "time", "recovery")
    entries = [
        [{k: v for k, v in e.items() if k not in volatile} for e in UndoLog.for_vault(v).applied()]
        for v in (tui_vault, cli_vault)
    ]
    assert entries[0] == entries[1] and len(entries[0]) == 1


def test_edit_form_refuses_a_hard_limit_but_allows_a_new_folder_after_a_confirm(vault):
    from vault_librarian.tui import ConfirmScreen

    app = make_app(vault, fake(GOOD))

    async def edit(pilot):
        await until(pilot, lambda: state(app, NOTE) == "ready")
        await pilot.press("e")
        await until(pilot, lambda: isinstance(app.screen, EditScreen))
        form = app.screen
        form.query_one("#folder").value = "Private"  # a hard limit: refused, nothing sent
        await pilot.press("ctrl+s")
        assert isinstance(app.screen, EditScreen)
        assert "excluded" in str(form.query_one("#error").render())
        form.query_one("#folder").value = "Resources/Invented"  # new: a warning, not a refusal
        await until(
            pilot,
            lambda: "new folder: Resources/Invented/" in str(form.query_one("#error").render()),
        )
        form.query_one("#type").value = "idea"
        form.query_one("#project").value = ""
        await pilot.press("ctrl+s")
        await until(pilot, lambda: not isinstance(app.screen, EditScreen))
        await until(pilot, lambda: state(app, NOTE) == "ready")  # re-shown after validation
        shown = str(app.screen.query_one("#proposal").render())
        assert "new folder  Resources/Invented/" in shown and "new folder in Resources/" in shown
        await pilot.press("a", "ctrl+s")
        await until(pilot, lambda: isinstance(app.screen, ConfirmScreen))
        await pilot.press("n")  # no: nothing sent, the mark stays
        await until(pilot, lambda: not isinstance(app.screen, ConfirmScreen))
        assert app.inbox.items[0].staged == "approve" and state(app, NOTE) == "ready"
        await pilot.press("ctrl+s")
        await until(pilot, lambda: isinstance(app.screen, ConfirmScreen))
        await pilot.press("y")
        await until(pilot, lambda: state(app, NOTE) == "applied")

    drive(app, edit)
    assert (vault.root / "Resources/Invented/already tagged.md").exists()


def test_the_next_note_is_proposed_ahead_but_never_applied(vault):
    before = snapshot(vault)
    model = fake(GOOD, GOOD)
    app = make_app(vault, model, targets=(NOTE, OTHER))

    async def look(pilot):
        await until(pilot, lambda: state(app, OTHER) == "ready")  # no key pressed
        assert state(app, NOTE) == "ready" and model.decider.calls == 2

    result = drive(app, look)
    assert result.unfinished == 2 and snapshot(vault) == before

    model = fake()  # both resume from their checkpoints
    app = make_app(vault, model, targets=(NOTE, OTHER))

    async def resume(pilot):
        await until(pilot, lambda: state(app, NOTE) == "ready")
        await pilot.press("s")  # marks it and moves on; nothing sent yet
        await until(pilot, lambda: app.inbox.current == 1 and state(app, OTHER) == "ready")
        assert state(app, NOTE) == "ready"
        await pilot.press("r", "ctrl+s")
        await until(pilot, lambda: state(app, OTHER) == "rejected")
        assert state(app, NOTE) == "skipped"

    result = drive(app, resume)
    assert model.decider.calls == 0
    assert result.counts["skipped"] == 1 and result.counts["rejected"] == 1
    assert snapshot(vault) == before


def test_approve_is_unavailable_when_the_proposal_is_invalid(vault):
    bad = GOOD.model_copy(update={"dest_folder": "Inbox"})
    before = snapshot(vault)
    app = make_app(vault, fake(bad, bad))

    async def press(pilot):
        await until(pilot, lambda: state(app, NOTE) == "needs-human")
        await pilot.press("a", "ctrl+s")
        await pilot.pause(0.1)
        assert state(app, NOTE) == "needs-human" and app.inbox.items[0].staged is None

    drive(app, press)
    assert snapshot(vault) == before


def test_the_index_is_opened_and_used_on_the_graph_thread(vault):
    # SQLite connections are bound to their thread; the runner opens the index where it is used.
    from vault_librarian.index import Index

    model = fake(GOOD)

    def setup(stack):
        saver = stack.enter_context(open_checkpointer(vault))
        index = stack.enter_context(Index(vault, FakeEmbedder(), "fake"))
        index.update()
        return build_graph(model, vault, approval=True, checkpointer=saver, index=index)

    app = LibrarianApp(context(vault, setup), start="inbox", batch="b1", targets=[NOTE])

    async def approve(pilot):
        await until(pilot, lambda: state(app, NOTE) == "ready")
        await pilot.press("a", "ctrl+s")
        await until(pilot, lambda: state(app, NOTE) in ("applied", "failed"))

    result = drive(app, approve)
    assert result.counts["applied"] == 1, app.inbox.items[0].message


def test_a_marked_answer_can_be_changed_until_submitted(vault):
    before = snapshot(vault)
    app = make_app(vault, fake(GOOD))

    async def change_mind(pilot):
        await until(pilot, lambda: state(app, NOTE) == "ready")
        await pilot.press("a")
        assert app.inbox.items[0].staged == "approve"
        await pilot.pause(0.1)
        assert state(app, NOTE) == "ready" and snapshot(vault) == before  # not sent
        await pilot.press("a")  # same key again: unmarked
        assert app.inbox.items[0].staged is None
        await pilot.press("a", "e")  # marked approve, then decide to edit instead
        await until(pilot, lambda: isinstance(app.screen, EditScreen))
        app.screen.query_one("#folder").value = "Areas/Homelab"
        app.screen.query_one("#project").value = ""
        await pilot.press("ctrl+s")
        await until(pilot, lambda: state(app, NOTE) == "ready" and app.inbox.items[0].answered)
        assert app.inbox.items[0].staged is None  # the edited proposal needs a fresh decision
        await pilot.press("a", "ctrl+s")
        await until(pilot, lambda: state(app, NOTE) == "applied")

    drive(app, change_mind)
    assert (vault.root / "Areas/Homelab/already tagged.md").exists()


def test_quit_with_marked_notes_warns_once(vault):
    before = snapshot(vault)
    app = make_app(vault, fake(GOOD))

    async def quit_twice(pilot):
        await until(pilot, lambda: state(app, NOTE) == "ready")
        await pilot.press("a", "q")
        await pilot.pause(0.1)
        assert app.is_running and app.quit_armed
        await pilot.press("q")
        await until(pilot, lambda: not app.is_running)

    result = drive(app, quit_twice)
    assert result.unfinished == 1 and snapshot(vault) == before


FOLDERS = (
    "Areas",
    "Areas/Homelab",
    "Areas/Health",
    "Projects",
    "Projects/alpha",
    "Projects/alpha/Design",
    "Resources",
    "Resources/Vault",
)


def test_folder_level_lists_one_level_filtered_by_what_is_typed():
    assert folder_level(FOLDERS, "") == ("top level", ["Areas", "Projects", "Resources"])
    assert folder_level(FOLDERS, "pro") == ("top level", ["Projects"])
    assert folder_level(FOLDERS, "Areas") == ("Areas/", ["Areas/Homelab", "Areas/Health"])
    assert folder_level(FOLDERS, "Areas/") == ("Areas/", ["Areas/Homelab", "Areas/Health"])
    assert folder_level(FOLDERS, "areas/ho") == ("areas/", ["Areas/Homelab"])
    assert folder_level(FOLDERS, "Projects/alpha") == ("Projects/alpha/", ["Projects/alpha/Design"])
    # a folder with no subfolders: show its level, so its siblings stay visible
    assert folder_level(FOLDERS, "Areas/Homelab") == ("Areas/", ["Areas/Homelab"])


def test_picking_from_the_folder_list_fills_the_field(vault):
    app = make_app(vault, fake(GOOD))

    async def pick(pilot):
        await until(pilot, lambda: state(app, NOTE) == "ready")
        await pilot.press("e")
        await until(pilot, lambda: isinstance(app.screen, EditScreen))
        form = app.screen
        form.query_one("#folder").value = "Areas/"
        await pilot.pause(0.05)
        await pilot.press("down")  # from the field into the list
        assert form.focused is form.query_one("#folders")
        await pilot.press("enter")
        assert form.query_one("#folder").value == "Areas/Homelab"
        assert form.focused is form.query_one("#folder")
        await pilot.press("escape")

    drive(app, pick)


def test_the_icon_shows_the_marked_choice_and_the_tally_counts_it(vault):
    app = make_app(vault, fake(GOOD, GOOD), targets=(NOTE, OTHER))

    async def mark(pilot):
        await until(pilot, lambda: state(app, NOTE) == "ready")
        await pilot.press("a")
        row = app.inbox._row(app.inbox.items[0])
        assert row.plain.startswith("✓ ") and "approve" not in row.plain
        tally = str(app.screen.query_one("#tally").render())
        assert "1 approve" in tally and "ctrl+s" in tally
        await pilot.press("ctrl+s")
        await until(pilot, lambda: state(app, NOTE) == "applied")
        tally = str(app.screen.query_one("#tally").render())
        assert "nothing marked" in tally and "1 applied" in tally and "1 of 2 open" in tally

    drive(app, mark)


def test_rerun_asks_the_model_again_and_writes_nothing(vault):
    before = snapshot(vault)
    second = GOOD.model_copy(update={"dest_folder": "Areas/Homelab", "project": None})
    model = fake(GOOD, second)
    app = make_app(vault, model)

    async def rerun(pilot):
        await until(pilot, lambda: state(app, NOTE) == "ready")
        await pilot.press("r", "ctrl+s")
        await until(pilot, lambda: state(app, NOTE) == "rejected")
        await pilot.press("ctrl+r")
        await until(pilot, lambda: state(app, NOTE) == "ready")
        assert app.inbox.items[0].pending["draft"]["dest_folder"] == "Areas/Homelab"

    drive(app, rerun)
    assert model.decider.calls == 2 and snapshot(vault) == before


def test_an_applied_note_cannot_be_rerun(vault):
    model = fake(GOOD)
    app = make_app(vault, model)

    async def approve_then_rerun(pilot):
        await until(pilot, lambda: state(app, NOTE) == "ready")
        await pilot.press("a", "ctrl+s")
        await until(pilot, lambda: state(app, NOTE) == "applied")
        await pilot.press("ctrl+r")
        await pilot.pause(0.1)
        assert state(app, NOTE) == "applied"

    drive(app, approve_then_rerun)
    assert model.decider.calls == 1


def test_the_inbox_page_can_recompose(vault):
    # Its batch id was once stored as `self.batch`, hiding Textual's Widget.batch(), which
    # recompose() calls: "'str' object is not callable". Found by the type checker.
    app = make_app(vault, fake(GOOD))

    async def recompose(pilot):
        await until(pilot, lambda: state(app, NOTE) == "ready")
        await app.screen.recompose()
        await pilot.pause(0.1)
        assert app.inbox.batch_id == "b1"

    drive(app, recompose)


def test_pages_preserve_marks_and_help_returns_to_same_note(vault):
    from vault_librarian.home import Shortcuts

    paths = [f"Inbox/{n}.md" for n in range(103)]
    for path in paths:
        (vault.root / path).write_text("sample")
    app = make_app(vault, fake(*[GOOD] * 6, notes=6), paths)

    async def browse(pilot):
        await until(pilot, lambda: state(app, paths[0]) == "ready")
        page = app.inbox
        assert page is not None
        await pilot.press("r", "right")
        await until(pilot, lambda: page.current == 100)
        assert len(page.query_one("#queue").children) == 100
        await pilot.press("question_mark")
        assert isinstance(app.screen, Shortcuts)
        await pilot.press("escape", "left")
        await until(pilot, lambda: page.current == 0)
        assert page.items[0].staged == "reject"
        await pilot.press("ctrl+s")
        await until(pilot, lambda: state(app, paths[0]) == "rejected")

    drive(app, browse)


def test_retry_failed_setup_without_restarting_app(vault):
    attempts = []

    def setup(stack):
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("offline")
        return make_app(vault, fake(GOOD)).ctx.setup()(stack)

    app = LibrarianApp(context(vault, setup), start="inbox", targets=[NOTE])

    async def retry(pilot):
        page = app.inbox
        assert page is not None
        await until(pilot, lambda: page.start_error)
        await pilot.press("ctrl+r")
        await until(pilot, lambda: state(app, NOTE) == "ready")

    drive(app, retry)
    assert len(attempts) == 2


def test_quit_drains_a_submitted_batch_behind_a_blocked_runner(vault):
    import threading

    from vault_librarian.runner import NOW

    app = make_app(vault, fake(GOOD, GOOD), [NOTE, OTHER])
    started, gate = threading.Event(), threading.Event()

    async def submit(pilot):
        page = app.inbox
        assert page is not None
        await until(pilot, lambda: state(app, OTHER) == "ready")
        await pilot.press("a", "r")
        page.runner.submit(NOW, lambda g: started.set() or gate.wait(5))
        await until(pilot, started.is_set)
        page.send_marked()
        assert "2 queued" in page._tally().plain
        app.action_quit_app()
        gate.set()
        await until(pilot, lambda: not app.is_running)

    result = drive(app, submit)
    assert result is not None
    assert result.counts["applied"] == 1
    assert result.counts["rejected"] == 1
    assert len(UndoLog.for_vault(vault).applied()) == 1


def test_prepares_only_one_note_ahead(vault):
    last = "Inbox/third.md"
    (vault.root / last).write_text("# Third")
    model = fake(GOOD, GOOD, GOOD, notes=3)
    app = make_app(vault, model, [NOTE, OTHER, last])

    async def review(pilot):
        await until(pilot, lambda: state(app, OTHER) == "ready")
        await pilot.pause(0.1)
        assert state(app, last) == "new" and model.decider.calls == 2

    drive(app, review)
