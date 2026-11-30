"""What each page draws, compared with an approved snapshot (pytest-textual-snapshot).

The other UI tests check widget values; these check the drawing. The per-day sparklines once had
height 0, and the moved Activity panel one line, while every value was right.

On the demo vault (`demo.py`): the example vault with two weeks of scripted history and a fixed
clock, at a fixed path because the vault's path is drawn in the header. A change that alters a page
fails here with a before/after report (snapshot_report.html); when it is intended, approve it:

    uv run pytest tests/test_snapshots.py --snapshot-update
"""

import shutil
import tempfile
from pathlib import Path

import pytest

import demo
from vault_librarian.vault import Vault

PARENT = Path(tempfile.gettempdir()) / "vault-librarian-snapshots"
SOURCE = Path(tempfile.gettempdir()) / "vault-librarian-snapshots-source"


@pytest.fixture(scope="module")
def built():
    """The demo vault, built once; each test gets its own copy at the same path."""
    source = demo.fresh(SOURCE)
    yield source.root
    demo.remove(SOURCE)


# The page bar shows the vault path. Show the Linux one everywhere, so the snapshots do not depend
# on the temporary folder (macOS's is long, under /private/var/folders, and drops off the bar).
SHOWN = "/tmp/vault-librarian-snapshots/Vault"


@pytest.fixture
def vault(built, monkeypatch):
    from vault_librarian import home, tui

    root = str((PARENT / "Vault").resolve())
    monkeypatch.setattr(
        home,
        "page_bar",
        lambda current, detail="": tui.page_bar(current, detail.replace(root, SHOWN)),
    )
    demo.remove(PARENT)
    PARENT.mkdir(parents=True)
    (PARENT / demo.MARK).touch()
    shutil.copytree(built, PARENT / "Vault")
    with demo.clock():
        yield Vault(PARENT / "Vault", demo.EXCLUDES)
    demo.remove(PARENT)


async def until(pilot, cond, timeout=10.0):
    for _ in range(int(timeout / 0.05)):
        if cond():
            return
        await pilot.pause(0.05)
    raise AssertionError("timed out waiting for the TUI")


def text(app, selector):
    return str(app.screen.query_one(selector).render())


def app_on(vault, start="home"):
    from vault_librarian.home import LibrarianApp

    return LibrarianApp(
        demo.context(vault), start=start, batch=demo.BATCH if start == "inbox" else None
    )


async def home_loaded(pilot):
    from vault_librarian.home import HomeScreen

    app = pilot.app
    await until(
        pilot,
        lambda: (
            isinstance(app.screen, HomeScreen)
            and "waiting" in text(app, "#inbox-line")
            and "loaded" in text(app, "#models")
            and "checking" not in text(app, "#health")
        ),
    )
    await pilot.pause(0.5)


SIZES = {"wide": (200, 58), "medium": (150, 44), "narrow": (110, 40)}


@pytest.mark.parametrize("size", SIZES.values(), ids=SIZES.keys())
def test_home(vault, snap_compare, size):
    assert snap_compare(app_on(vault), terminal_size=size, run_before=home_loaded)


async def proposal_ready(pilot):
    app = pilot.app
    note = "Inbox/Proxmox 9.1 upgrade.md"
    await until(pilot, lambda: any(it.path == note for it in app.inbox.items))
    index = next(n for n, it in enumerate(app.inbox.items) if it.path == note)
    app.screen.query_one("#queue").index = index
    await until(pilot, lambda: app.inbox.items[index].state == "ready")
    await pilot.pause(0.5)


def test_inbox(vault, snap_compare):
    assert snap_compare(app_on(vault, "inbox"), terminal_size=(150, 44), run_before=proposal_ready)


async def edit_form(pilot):
    from textual.widgets import Input

    from vault_librarian.tui import EditScreen

    app = pilot.app
    note = "Inbox/Weekly review.md"
    await until(pilot, lambda: any(it.path == note for it in app.inbox.items))
    index = next(n for n, it in enumerate(app.inbox.items) if it.path == note)
    app.screen.query_one("#queue").index = index
    await until(pilot, lambda: app.inbox.items[index].state in ("ready", "needs-human"))
    await pilot.press("e")
    await until(pilot, lambda: isinstance(app.screen, EditScreen))
    for field in app.screen.query(Input):  # a blinking cursor is drawn or not by timing
        field.cursor_blink = False
    await pilot.pause(0.5)


def test_edit_form_warns_about_a_new_folder(vault, snap_compare):
    assert snap_compare(app_on(vault, "inbox"), terminal_size=(150, 30), run_before=edit_form)


def page(key, screen_class):
    async def run_before(pilot):
        await home_loaded(pilot)
        await pilot.press(key)
        await until(pilot, lambda: isinstance(pilot.app.screen, screen_class))
        await pilot.pause(1.0)

    return run_before


def test_history(vault, snap_compare):
    from vault_librarian.history import HistoryPage

    assert snap_compare(app_on(vault), terminal_size=(150, 44), run_before=page("2", HistoryPage))


def test_index(vault, snap_compare):
    from vault_librarian.index_page import IndexPage

    assert snap_compare(app_on(vault), terminal_size=(140, 26), run_before=page("3", IndexPage))


def test_audit(vault, snap_compare):
    from vault_librarian.audit_page import AuditPage

    assert snap_compare(app_on(vault), terminal_size=(140, 26), run_before=page("4", AuditPage))
