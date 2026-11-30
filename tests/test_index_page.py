"""The Index page: what is behind in the related-notes index, folders, and update from the UI."""

import sqlite3
import threading

import pytest

from fakes import FakeEmbedder
from test_home import drive, fake, home_app
from test_tui import copy_vault, until
from test_writer import snapshot
from vault_librarian import stats
from vault_librarian.home import Context
from vault_librarian.index import INDEX_NAME, Cancelled, Index
from vault_librarian.index_page import IndexPage, folder_tree
from vault_librarian.tui import ConfirmScreen, InboxScreen
from vault_librarian.writer import STATE_DIR


@pytest.fixture
def vault(tmp_path):
    return copy_vault(tmp_path / "vault")


def index_of(vault, embedder=None):
    return Index(vault, embedder or FakeEmbedder(), "fake")


def tables(vault) -> tuple[list, list]:
    """The index's notes and chunks, in order: what `librarian index` builds."""
    conn = sqlite3.connect(vault.root / STATE_DIR / INDEX_NAME)
    try:
        return (
            conn.execute("SELECT * FROM notes ORDER BY path").fetchall(),
            conn.execute("SELECT * FROM chunks ORDER BY path, n").fetchall(),
        )
    finally:
        conn.close()


def app_with_index(vault, embedder=None):
    app = home_app(vault, fake())
    app.ctx = Context(
        vault=app.ctx.vault,
        setup=app.ctx.setup,
        log=app.ctx.log,
        open_index=lambda: index_of(vault, embedder),
    )
    return app


async def index_page(pilot, app) -> IndexPage:
    await pilot.press("3")
    await until(pilot, lambda: isinstance(app.screen, IndexPage) and app.screen.stats is not None)
    return app.screen


# ---- what is behind -------------------------------------------------------------


def test_stats_list_new_changed_and_removed_notes_and_folders(vault):
    with index_of(vault) as idx:
        idx.update()
    s = stats.index_stats(vault)
    assert s.fresh and s.updated is not None and s.model == "fake"
    garden = vault.root / "Areas/Garden"
    garden.mkdir()
    (garden / "Tomatoes.md").write_text("# Tomatoes\n")
    (vault.root / "Areas/Homelab/Proxmox backup.md").write_text("changed\n")
    (vault.root / "Projects/beta/Beta — Index.md").unlink()
    s = stats.index_stats(vault)
    assert s.new_notes == ["Areas/Garden/Tomatoes.md"]
    assert s.changed_notes == ["Areas/Homelab/Proxmox backup.md"]
    assert s.removed_notes == ["Projects/beta/Beta — Index.md"]
    assert s.new_folders == ["Areas/Garden"] and not s.fresh


def test_an_empty_new_folder_counts_until_the_next_update(vault):
    with index_of(vault) as idx:
        idx.update()
    (vault.root / "Resources/Empty").mkdir()
    assert stats.index_stats(vault).new_folders == ["Resources/Empty"]
    with index_of(vault) as idx:
        idx.update()
    assert stats.index_stats(vault).fresh


def test_a_cancelled_update_keeps_what_it_embedded_and_records_no_folders(vault):
    (vault.root / "Resources/Empty").mkdir()
    done = []

    def stop_after_two(rel):
        done.append(rel)
        if len(done) == 2:
            raise Cancelled

    with index_of(vault) as idx, pytest.raises(Cancelled):
        idx.update(progress=stop_after_two)
    s = stats.index_stats(vault)
    assert s.indexed == 2 and s.updated is None  # kept, but not a finished update
    with index_of(vault) as idx:
        idx.update()
    assert stats.index_stats(vault).fresh


def test_folder_tree_counts_notes_below_and_the_type_hint(vault):
    folders = folder_tree(vault)
    assert folders["Projects"].notes >= folders["Projects/alpha"].notes > 0
    assert not folders["Projects"].types and folders["Projects"].below  # hint is per folder
    assert sum(folders["Projects/alpha"].below.values()) >= sum(
        folders["Projects/alpha"].types.values()
    )


# ---- the page ---------------------------------------------------------------------


def test_update_from_the_page_matches_librarian_index(vault, tmp_path):
    twin = copy_vault(tmp_path / "twin")
    with index_of(twin) as idx:
        idx.update()  # what `librarian index` does
    before = snapshot(vault)
    app = app_with_index(vault)

    async def go(pilot):
        page = await index_page(pilot, app)
        assert not page.stats.exists
        await pilot.press("u")
        await until(pilot, lambda: page.stats is not None and page.stats.fresh, timeout=10)
        assert "up to date" in str(page.query_one("#summary").render())

    drive(app, go)
    assert tables(vault) == tables(twin)
    assert snapshot(vault) == before  # notes untouched


def test_rebuild_asks_first_and_a_no_changes_nothing(vault):
    with index_of(vault) as idx:
        idx.update()
    index_before = tables(vault)
    embedder = FakeEmbedder()
    app = app_with_index(vault, embedder)

    async def go(pilot):
        page = await index_page(pilot, app)
        await pilot.press("R")
        await until(pilot, lambda: isinstance(app.screen, ConfirmScreen))
        await pilot.press("n")
        await until(pilot, lambda: app.screen is page)
        assert embedder.documents == 0
        await pilot.press("R")
        await until(pilot, lambda: isinstance(app.screen, ConfirmScreen))
        await pilot.press("y")
        await until(pilot, lambda: embedder.documents > 0 and not page.running, timeout=10)

    drive(app, go)
    assert tables(vault) == index_before  # rebuilt from scratch: the same index


class SlowEmbedder(FakeEmbedder):
    """Waits for the test to let each note through, so an update can be cancelled mid-way."""

    def __init__(self):
        super().__init__()
        self.go = threading.Semaphore(0)

    def embed_documents(self, texts):
        self.go.acquire(timeout=5)
        return super().embed_documents(texts)


def test_cancel_stops_the_update_and_keeps_the_vault(vault):
    before = snapshot(vault)
    slow = SlowEmbedder()
    app = app_with_index(vault, slow)

    async def go(pilot):
        page = await index_page(pilot, app)
        await pilot.press("u")
        await until(pilot, lambda: page.running)
        slow.go.release()  # one note embedded
        await pilot.press("c")
        slow.go.release(10)
        await until(pilot, lambda: not page.running, timeout=10)
        assert 0 < page.stats.indexed < page.stats.total

    drive(app, go)
    assert snapshot(vault) == before


def test_find_shows_matching_folders_and_their_parents(vault):
    app = app_with_index(vault)

    async def go(pilot):
        page = await index_page(pilot, app)
        await pilot.press("slash")
        await until(pilot, lambda: app.focused is page.query_one("#find"))
        await pilot.press(*"homel")
        tree = page.query_one("#folders")
        await until(pilot, lambda: [n.data for n in tree.root.children] == ["Areas"])
        assert [n.data for n in tree.root.children[0].children] == ["Areas/Homelab"]
        assert page.stats is not None and not page.running  # typing did not trigger keys
        await pilot.press("enter")  # back to the tree (q in the find box is just a letter)
        await until(pilot, lambda: app.focused is tree)

    drive(app, go)


def test_the_inbox_bar_warns_when_the_index_is_behind(vault):
    with index_of(vault) as idx:
        idx.update()
    (vault.root / "Areas/Homelab/Proxmox backup.md").write_text("changed\n")
    app = home_app(vault, fake())

    async def go(pilot):
        await until(pilot, lambda: app.screen.__class__.__name__ == "HomeScreen")
        await pilot.press("1")
        await until(
            pilot,
            lambda: (
                isinstance(app.screen, InboxScreen)
                and "index behind" in str(app.screen.query_one("#bar").render())
            ),
        )

    drive(app, go)
