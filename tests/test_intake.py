"""The ledger, notes made in place, the point-of-truth setting and parking, on vault copies."""

import os
import shutil
from contextlib import ExitStack
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from fakes import FIXTURE_EXCLUDES, FakeModel
from test_approval import GOOD
from test_writer import snapshot
from vault_librarian import intake
from vault_librarian.graph import build_graph
from vault_librarian.ledger import Ledger
from vault_librarian.triage import advance, open_checkpointer
from vault_librarian.vault import Vault
from vault_librarian.writer import split_header, undo

FIXTURE = Path(__file__).parent / "fixtures" / "vault"
NOW = datetime(2026, 11, 29, 12, 0)
NEW = "Projects/alpha/Design/Alpha retro.md"
HYDRATED = """---
type: design
status: draft
project: alpha
tags: [retro]
---
# Alpha retro
What went well.
"""


@pytest.fixture
def vault(tmp_path):
    root = tmp_path / "vault"
    shutil.copytree(FIXTURE, root)
    return Vault(root, FIXTURE_EXCLUDES)


def write(vault, rel, text="# A note\nSome text.\n"):
    p = vault.root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def test_first_scan_baselines_the_vault_then_finds_only_new_notes(vault):
    first = Ledger.for_vault(vault).scan()
    assert first.started and first.new == [] and first.known > 3
    write(vault, NEW)
    assert Ledger.for_vault(vault).scan().new == [NEW]
    assert Ledger.for_vault(vault).how("Areas/Homelab/Proxmox backup.md") == "baseline"


def test_moved_by_hand_edited_and_deleted_notes_are_not_new(vault):
    ledger = Ledger.for_vault(vault)
    ledger.scan()
    src = vault.root / "Areas/Homelab/Proxmox backup.md"
    (vault.root / "Resources/Proxmox backup.md").write_bytes(src.read_bytes())
    src.unlink()  # moved in Obsidian
    with (vault.root / "Projects/beta/Ops/Beta deploy.md").open("a") as fh:
        fh.write("\nan edit\n")
    (vault.root / "Projects/alpha/Design/Alpha feature.md").unlink()  # deleted
    scan = ledger.scan()
    assert scan.new == [] and scan.moved == 1
    assert ledger.how("Resources/Proxmox backup.md") == "baseline"
    assert ledger.how("Projects/alpha/Design/Alpha feature.md") is None


def test_the_first_scan_marks_what_the_undo_log_says_we_filed(vault):
    graph, stack = _graph(vault, GOOD)
    with stack:
        advance(graph, "b", "Inbox/already tagged.md")
        advance(graph, "b", "Inbox/already tagged.md", {"action": "approve"})
    ledger = Ledger.for_vault(vault)
    assert ledger.how("Projects/alpha/Design/already tagged.md") == "applied"  # written by apply
    ledger.path.unlink()  # a vault from before the ledger existed
    ledger.scan()
    assert ledger.how("Projects/alpha/Design/already tagged.md") == "applied"  # from the undo log


def _graph(vault, *drafts):
    stack = ExitStack()
    saver = stack.enter_context(open_checkpointer(vault))
    model = FakeModel(investigate=[AIMessage(content="ready")] * 5, decide=list(drafts))
    return build_graph(model, vault, approval=True, checkpointer=saver), stack


def test_made_in_place_is_kept_where_it_is_and_vetted_in_place(vault):
    Ledger.for_vault(vault).scan()
    note = write(vault, NEW, "# Alpha retro\nWhat went well.\n")
    before = note.read_text()
    assert intake.in_place(vault, "strict") == [NEW]
    elsewhere = GOOD.model_copy(update={"dest_folder": "Areas/Homelab", "project": None})
    graph, stack = _graph(vault, elsewhere)
    with stack:
        step = advance(graph, "b", NEW, keep_folder="Projects/alpha/Design")
        assert step.pending["draft"]["dest_folder"] == "Projects/alpha/Design"
        assert any("suggested move to Areas/Homelab" in r for r in step.pending["reasons"])
        step = advance(graph, "b", NEW, {"action": "approve"})
    assert step.values["applied"]["dst"] == NEW  # frontmatter written, no move
    header, body = split_header(note.read_text())
    assert body == before and "type: design" in header
    assert Ledger.for_vault(vault).how(NEW) == "in-place"
    assert intake.in_place(vault, "strict") == []
    undo(vault, last=1)
    assert note.read_text() == before and intake.in_place(vault, "strict") == [NEW]


def test_hydrated_lets_complete_notes_through_and_queues_the_rest(vault):
    Ledger.for_vault(vault).scan()
    write(vault, NEW, HYDRATED)
    write(vault, "Projects/alpha/Design/Bare.md")  # no frontmatter
    write(vault, "Projects/beta/Wrong project.md", HYDRATED)  # says alpha, sits in beta
    waiting = intake.in_place(vault, "hydrated")
    assert waiting == ["Projects/alpha/Design/Bare.md", "Projects/beta/Wrong project.md"]
    assert Ledger.for_vault(vault).how(NEW) == "hydrated"
    assert intake.in_place(vault, "strict") == waiting  # hydrated ones stay vetted


def test_parking_until_edited_or_the_snooze_ends(vault):
    rel = "Inbox/loose idea.md"
    before = snapshot(vault)
    intake.park(vault, rel, NOW)
    assert snapshot(vault) == before  # nothing in the vault changes
    assert rel in intake.parked(vault, NOW + timedelta(days=13))
    assert rel not in intake.parked(vault, NOW + timedelta(days=15))
    with (vault.root / rel).open("a") as fh:
        fh.write("more thoughts\n")
    assert rel not in intake.parked(vault, NOW)  # edited: back in the Inbox
    intake.park(vault, rel, NOW)
    intake.unpark(vault, rel)
    assert intake.parked(vault, NOW) == {}


def test_scan_is_fast_enough(vault):
    import time

    for i in range(300):
        write(vault, f"Resources/Bulk/note {i}.md", f"# Note {i}\n" + "text " * 200)
    ledger = Ledger.for_vault(vault)
    ledger.scan()
    start = time.perf_counter()
    for _ in range(3):
        ledger.scan()
    assert (time.perf_counter() - start) / 3 < 0.25  # ~300 notes; generous for slow CI
    os.utime(vault.root / "Resources/Bulk/note 1.md")
    assert ledger.scan().new == []
