"""Audit: findings on notes the librarian never filed or checked, and their fixes."""

import pytest

from test_home import drive, fake, home_app
from test_tui import copy_vault, until
from test_writer import snapshot
from vault_librarian import audit
from vault_librarian.audit_page import AuditPage, EditScreen
from vault_librarian.ledger import Ledger
from vault_librarian.tui import ConfirmScreen
from vault_librarian.writer import UndoLog, apply_change, sha256, split_header, undo

# Notes with known problems, added to the fixture vault before the ledger starts (so they are the
# `baseline` backlog), and the answer key: what Audit must find in each.
PROBLEMS = {
    "Projects/alpha/Design/Wrong case.md": "---\ntype: Design\nproject: alpha\n---\nBody A.\n",
    "Projects/alpha/Design/No type.md": "Just text, no frontmatter.\n",
    "Projects/beta/Ops/Bad tags.md": (
        "---\ntype: ops\nproject: beta\ntags: [Home Lab, ok-tag]\n---\nBody B.\n"
    ),
    "Areas/Homelab/Both owners.md": (
        "---\ntype: how-to\narea: homelab\nproject: alpha\n---\nBody C.\n"
    ),
    "Projects/alpha/Mislabelled.md": "---\ntype: design\nproject: beta\n---\nBody D.\n",
    "Resources/Vault/Unknown project.md": "---\ntype: reference\nproject: gamma\n---\nBody E.\n",
    "Resources/Vault/Odd type.md": "---\ntype: whatsit\n---\nBody F.\n",
    "Areas/Homelab/Dup one.md": "---\ntype: how-to\narea: homelab\ntags: [homelab]\n---\nG.\n",
    "Areas/Homelab/Dup two.md": "---\ntype: how-to\narea: homelab\ntags: [homelab]\n---\nH.\n",
    "Areas/Homelab/Dup three.md": (
        "---\ntype: how-to\narea: homelab\ntags: [home-lab, x]\n---\nI.\n"
    ),
}
ANSWER_KEY = {
    "Projects/alpha/Design/Wrong case.md": {"type"},
    "Projects/alpha/Design/No type.md": {"no-type"},  # project too? no frontmatter: see below
    "Projects/beta/Ops/Bad tags.md": {"tag"},
    "Areas/Homelab/Both owners.md": {"area"},  # an area note must not set project
    "Projects/alpha/Mislabelled.md": {"project"},
    "Resources/Vault/Unknown project.md": {"project"},
    "Resources/Vault/Odd type.md": {"type"},
    "Resources/Vault/note structure.md": {"no-type"},  # in the fixture already, no frontmatter
}
FILED = "Resources/Vault/loose idea.md"  # filed by the librarian, with a tag Audit would flag


@pytest.fixture
def vault(tmp_path):
    v = copy_vault(tmp_path / "vault")
    for rel, text in PROBLEMS.items():
        (v.root / rel).write_text(text)
    src = "Inbox/loose idea.md"
    apply_change(
        v,
        src,
        "Resources/Vault",
        {"type": "idea", "tags": ["Bad Tag"]},
        expected_sha=sha256((v.root / src).read_text()),
        batch="filed",
    )
    Ledger.for_vault(v).forget(FILED)  # as if filed before the ledger existed
    Ledger.for_vault(v).path.unlink()  # start the ledger now: problems are the baseline
    return v


def kinds(report):
    return {n.path: {f.kind for f in n.findings} for n in report.notes}


def bodies(vault):
    return {rel: split_header((vault.root / rel).read_text())[1] for rel in PROBLEMS}


# ---- findings ---------------------------------------------------------------------


def test_findings_match_the_answer_key(vault):
    found = audit.report(vault)
    got = kinds(found)
    got["Projects/alpha/Design/No type.md"] -= {"project"}  # also missing: checked below
    assert got == ANSWER_KEY
    no_type = next(n for n in found.notes if n.path == "Projects/alpha/Design/No type.md")
    assert {f.kind for f in no_type.findings} == {"no-type", "project"}
    [dup] = found.tags
    assert dup.changes == {"Areas/Homelab/Dup three.md": {"tags": ["homelab", "x"]}}


def test_fixes_follow_the_facts(vault):
    found = {n.path: {f.kind: f for f in n.findings} for n in audit.report(vault).notes}
    assert found["Projects/alpha/Design/Wrong case.md"]["type"].changes == {
        "Projects/alpha/Design/Wrong case.md": {"type": "design"}
    }
    assert found["Projects/beta/Ops/Bad tags.md"]["tag"].changes == {
        "Projects/beta/Ops/Bad tags.md": {"tags": ["homelab", "ok-tag"]}
    }  # vault spelling
    assert found["Areas/Homelab/Both owners.md"]["area"].changes == {
        "Areas/Homelab/Both owners.md": {"project": None}
    }
    assert found["Projects/alpha/Mislabelled.md"]["project"].changes == {
        "Projects/alpha/Mislabelled.md": {"project": "alpha"}
    }
    assert not found["Resources/Vault/Odd type.md"]["type"].fixable  # no close known type
    assert not found["Projects/alpha/Design/No type.md"]["no-type"].fixable


def test_notes_filed_by_the_librarian_are_not_flagged(vault):
    assert Ledger.for_vault(vault).how(FILED) is None
    Ledger.for_vault(vault).record(FILED, "applied")
    assert FILED not in kinds(audit.report(vault))


# ---- fixing -----------------------------------------------------------------------


def test_a_fix_writes_frontmatter_only_and_undo_restores_it_exactly(vault):
    before, texts = snapshot(vault), bodies(vault)
    found = audit.report(vault)
    fixes = audit.merge(
        [f.changes for n in found.notes for f in n.findings if f.fixable]
        + [f.changes for f in found.tags]
    )
    results = audit.apply(vault, fixes, found, batch="audit-test")
    assert all(err is None for _, err in results) and len(results) == len(fixes)
    assert bodies(vault) == texts  # every body byte-identical, every note where it was
    assert set(snapshot(vault)) == set(before)
    assert audit.report(vault).count == 3  # left: two notes with no type, one unknown type
    ledger = Ledger.for_vault(vault)
    assert ledger.how("Projects/alpha/Mislabelled.md") == audit.AUDITED
    assert ledger.how("Projects/alpha/Design/No type.md") == audit.BACKLOG  # a type to choose
    undo(vault, batch="audit-test")
    assert snapshot(vault) == before
    assert ledger.how("Projects/alpha/Mislabelled.md") == audit.BACKLOG  # back in the backlog


def test_a_tag_rename_keeps_a_filed_notes_ledger_state(vault):
    Ledger.for_vault(vault).record(FILED, "applied")
    (vault.root / FILED).write_text(
        (vault.root / FILED).read_text().replace("Bad Tag", "home-lab")
    )  # FILED now holds the spelling the vault uses least
    dup3 = vault.root / "Areas/Homelab/Dup three.md"
    dup3.write_text(dup3.read_text().replace("home-lab", "homelab"))
    found = audit.report(vault)
    [dup] = found.tags
    assert FILED in dup.changes
    assert list(dup.changes) == [FILED]
    audit.apply(vault, dup.changes, found, batch="rename")
    assert "tags: [homelab]" in (vault.root / FILED).read_text()
    assert Ledger.for_vault(vault).how(FILED) == "applied"
    undo(vault, batch="rename")
    assert Ledger.for_vault(vault).how(FILED) == "applied"


def test_a_note_changed_since_it_was_checked_is_refused(vault):
    found = audit.report(vault)
    rel = "Projects/alpha/Mislabelled.md"
    (vault.root / rel).write_text((vault.root / rel).read_text() + "edited\n")
    [(path, err)] = audit.apply(vault, {rel: {"project": "alpha"}}, found)
    assert path == rel and "changed" in err
    assert UndoLog.for_vault(vault).applied()[-1]["batch"] == "filed"  # nothing logged


def test_keep_as_is_marks_audited_and_writes_nothing(vault):
    before = snapshot(vault)
    audit.keep_as_is(vault, ["Resources/Vault/Odd type.md"])
    assert "Resources/Vault/Odd type.md" not in kinds(audit.report(vault))
    assert snapshot(vault) == before


# ---- the page ---------------------------------------------------------------------


async def audit_page(pilot, app) -> AuditPage:
    await pilot.press("4")
    await until(pilot, lambda: isinstance(app.screen, AuditPage) and app.screen.report)
    return app.screen


def pick(page: AuditPage, option_id: str) -> None:
    options = page.query_one("#findings")
    options.highlighted = next(
        i for i in range(options.option_count) if options.get_option_at_index(i).id == option_id
    )


def test_fixing_a_note_from_the_page_after_confirming(vault):
    rel = "Projects/alpha/Mislabelled.md"
    texts = bodies(vault)
    app = home_app(vault, fake())

    async def go(pilot):
        page = await audit_page(pilot, app)
        pick(page, f"n:{rel}")
        await pilot.press("enter")
        await until(pilot, lambda: isinstance(app.screen, ConfirmScreen))
        await pilot.press("y")
        await until(pilot, lambda: f"n:{rel}" not in page.rows)

    drive(app, go)
    assert "project: alpha" in (vault.root / rel).read_text() and bodies(vault) == texts
    assert UndoLog.for_vault(vault).applied()[-1]["src"] == rel


def test_cancelled_confirms_leave_the_vault_byte_identical(vault):
    before = snapshot(vault)
    log = UndoLog.for_vault(vault).path.read_bytes()
    app = home_app(vault, fake())

    async def go(pilot):
        page = await audit_page(pilot, app)
        pick(page, "n:Projects/alpha/Mislabelled.md")
        await pilot.press("space", "enter")
        await until(pilot, lambda: isinstance(app.screen, ConfirmScreen))
        await pilot.press("n")
        await until(pilot, lambda: app.screen is page)
        await pilot.press("ctrl+s")
        await until(pilot, lambda: isinstance(app.screen, ConfirmScreen))
        await pilot.press("escape")
        await until(pilot, lambda: app.screen is page)
        await pilot.press("k")
        await until(pilot, lambda: isinstance(app.screen, ConfirmScreen))
        await pilot.press("n")
        await until(pilot, lambda: app.screen is page)

    drive(app, go)
    assert snapshot(vault) == before and UndoLog.for_vault(vault).path.read_bytes() == log
    assert Ledger.for_vault(vault).how("Projects/alpha/Mislabelled.md") == audit.BACKLOG


def test_edit_sets_a_type_the_facts_could_not_decide(vault):
    rel = "Resources/Vault/Odd type.md"
    app = home_app(vault, fake())

    async def go(pilot):
        page = await audit_page(pilot, app)
        pick(page, f"n:{rel}")
        await pilot.press("e")
        await until(pilot, lambda: isinstance(app.screen, EditScreen))
        app.screen.query_one("#type").value = "reference"
        await pilot.press("ctrl+s")
        await until(pilot, lambda: isinstance(app.screen, ConfirmScreen))
        await pilot.press("y")
        await until(pilot, lambda: f"n:{rel}" not in page.rows)

    drive(app, go)
    assert (vault.root / rel).read_text() == "---\ntype: reference\n---\nBody F.\n"
    assert Ledger.for_vault(vault).how(rel) == audit.AUDITED


def test_nothing_is_fixed_while_the_inbox_is_applying(vault):
    before = snapshot(vault)
    app = home_app(vault, fake())
    app.applying = lambda: True

    async def go(pilot):
        page = await audit_page(pilot, app)
        pick(page, "n:Projects/alpha/Mislabelled.md")
        await pilot.press("enter")
        await pilot.pause(0.1)
        assert app.screen is page  # no confirm opened

    drive(app, go)
    assert snapshot(vault) == before
