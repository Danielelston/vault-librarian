"""The History page and choosing what to undo, on a copied fixture vault."""

import pytest

from test_home import drive, fake, home_app
from test_tui import copy_vault, until
from test_writer import apply, snapshot
from vault_librarian.history import HistoryPage, batches, frontmatter_diff
from vault_librarian.tui import ConfirmScreen
from vault_librarian.writer import UndoLog, undo, undo_entries

TAGGED, LOOSE, PROXMOX = (
    "Inbox/already tagged.md",
    "Inbox/loose idea.md",
    "Areas/Homelab/Proxmox backup.md",
)


@pytest.fixture
def vault(tmp_path):
    return copy_vault(tmp_path / "vault")


def three_changes(vault):
    """Two changes in batch b1, then one in b2; returns their undo entries, oldest first."""
    return [
        apply(vault, TAGGED, "Projects/alpha/Design", {"type": "design"}),
        apply(vault, LOOSE, "Projects/alpha/Ops", {"type": "ops", "project": "alpha"}),
        apply(vault, PROXMOX, "Areas/Homelab", {"status": "done"}, batch="b2"),
    ]


# ---- reading the log ---------------------------------------------------------------


def test_batches_newest_first_with_undone_marked(vault):
    a, b, c = three_changes(vault)
    undo(vault, last=1)  # c
    got = batches(UndoLog.for_vault(vault).records())
    assert [x.id for x in got] == ["b2", "b1"]
    assert [ch.id for ch in got[1].changes] == [b["id"], a["id"]]  # newest first
    assert got[0].changes[0].undone and got[0].applied == []
    assert len(got[1].applied) == 2


def test_frontmatter_diff_lists_only_what_changed(vault):
    a = apply(vault, TAGGED, "Projects/alpha/Design", {"type": "design", "tags": ["x", "y"]})
    diff = dict((k, (old, new)) for k, old, new in frontmatter_diff(a))
    assert diff["type"] == ("note", "design")
    assert "x, y" in diff["tags"][1]


# ---- undoing chosen entries -------------------------------------------------------


def test_undo_entries_takes_only_the_chosen_ones_newest_first(vault):
    a, b, c = three_changes(vault)
    results = undo_entries(vault, [c["id"], a["id"]])
    assert [e["id"] for e, err in results if err is None] == [c["id"], a["id"]]
    assert (vault.root / TAGGED).exists() and (vault.root / PROXMOX).read_text()
    assert [e["id"] for e in UndoLog.for_vault(vault).applied()] == [b["id"]]
    assert undo_entries(vault, [a["id"], "nope"]) == []  # undone and unknown ids: nothing tried


def test_page_undo_matches_the_cli_byte_for_byte(vault, tmp_path):
    twin = copy_vault(tmp_path / "twin")
    for v in (vault, twin):
        three_changes(v)
    undo(twin, batch="b1")  # what `librarian undo --batch b1` does
    app = home_app(vault, fake())

    async def go(pilot):
        await pilot.press("2")
        page = await page_of(pilot, app)
        pick(page, "b:b1")
        await pilot.press("enter")
        await until(pilot, lambda: isinstance(app.screen, ConfirmScreen))
        await pilot.press("y")
        await until(pilot, lambda: all(c.undone for c in page.batches[1].changes))

    drive(app, go)
    assert snapshot(vault) == snapshot(twin)


# ---- the page ---------------------------------------------------------------------


async def page_of(pilot, app) -> HistoryPage:
    await until(pilot, lambda: isinstance(app.screen, HistoryPage) and app.screen.batches)
    return app.screen


def pick(page: HistoryPage, option_id: str) -> None:
    options = page.query_one("#changes")
    options.highlighted = next(
        i for i in range(options.option_count) if options.get_option_at_index(i).id == option_id
    )


def test_cancelled_confirm_leaves_the_vault_byte_identical(vault):
    three_changes(vault)
    before, log_before = snapshot(vault), UndoLog.for_vault(vault).path.read_bytes()
    app = home_app(vault, fake())

    async def go(pilot):
        await pilot.press("2")
        page = await page_of(pilot, app)
        for key in ("u", "enter"):  # newest, then the highlighted change
            pick(page, page.query_one("#changes").get_option_at_index(1).id)
            await pilot.press(key)
            await until(pilot, lambda: isinstance(app.screen, ConfirmScreen))
            await pilot.press("n")
            await until(pilot, lambda: isinstance(app.screen, HistoryPage))
        await pilot.press("space", "ctrl+s")
        await until(pilot, lambda: isinstance(app.screen, ConfirmScreen))
        await pilot.press("escape")
        await until(pilot, lambda: isinstance(app.screen, HistoryPage))

    drive(app, go)
    assert snapshot(vault) == before
    assert UndoLog.for_vault(vault).path.read_bytes() == log_before


def test_undo_marked_changes_across_batches(vault):
    before = snapshot(vault)
    a, b, c = three_changes(vault)
    app = home_app(vault, fake())

    async def go(pilot):
        await pilot.press("2")
        page = await page_of(pilot, app)
        for entry in (c, a):
            pick(page, f"c:{entry['id']}")
            await pilot.press("space")
        assert page.marked == {a["id"], c["id"]}
        await pilot.press("ctrl+s")
        await until(pilot, lambda: isinstance(app.screen, ConfirmScreen))
        await pilot.press("y")
        await until(pilot, lambda: not page.marked and page.changes[a["id"]].undone)
        pick(page, f"c:{b['id']}")
        await pilot.press("enter", "y")
        await until(pilot, lambda: page.changes[b["id"]].undone)
        assert "undone" in str(page.query_one("#info").render())  # the detail follows the undo

    drive(app, go)
    assert snapshot(vault) == before
    assert UndoLog.for_vault(vault).applied() == []


def test_nothing_is_undone_while_the_inbox_is_applying(vault):
    three_changes(vault)
    before = snapshot(vault)
    app = home_app(vault, fake())
    app.applying = lambda: True

    async def go(pilot):
        await pilot.press("2")
        await page_of(pilot, app)
        await pilot.press("u")
        await pilot.pause(0.1)
        assert isinstance(app.screen, HistoryPage)  # no confirm opened

    drive(app, go)
    assert snapshot(vault) == before


def test_an_empty_log_says_so(vault):
    app = home_app(vault, fake())

    async def go(pilot):
        await pilot.press("2")
        await until(pilot, lambda: isinstance(app.screen, HistoryPage))
        await until(
            pilot, lambda: "No changes applied yet" in str(app.screen.query_one("#info").render())
        )
        await pilot.press("u")

    drive(app, go)
