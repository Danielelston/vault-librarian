"""Related links in the graph: neighbour hints, candidates, and links through approve and undo."""

import shutil
from contextlib import ExitStack
from pathlib import Path

import pytest

from fakes import FIXTURE_EXCLUDES, FakeEmbedder, FakeModel
from test_approval import GOOD
from test_writer import snapshot
from vault_librarian.graph import MAX_LINKS, build_graph, run_note
from vault_librarian.index import Index
from vault_librarian.schemas import RelatedLink
from vault_librarian.triage import advance, open_checkpointer
from vault_librarian.vault import Vault
from vault_librarian.writer import undo

FIXTURE = Path(__file__).parent / "fixtures" / "vault"
NOTE = "Inbox/already tagged.md"


@pytest.fixture
def vault(tmp_path):
    root = tmp_path / "vault"
    shutil.copytree(FIXTURE, root)
    return Vault(root, FIXTURE_EXCLUDES)


@pytest.fixture
def stack():
    with ExitStack() as s:
        yield s


@pytest.fixture
def index(vault, stack):
    idx = stack.enter_context(Index(vault, FakeEmbedder(), "fake"))
    idx.update()
    return idx


def prompt_of(model) -> str:
    return model.investigator.seen[0][1].content  # the human message


def test_prompt_lists_neighbours_and_candidates(vault, index):
    m = FakeModel(decide=[GOOD])
    r = run_note(build_graph(m, vault, index=index), NOTE)
    text = prompt_of(m)
    assert "Most similar filed notes:" in text and "Candidate related notes" in text
    assert r["candidates"] and all(not c["path"].startswith("Inbox/") for c in r["candidates"])
    assert len(r["candidates"]) <= MAX_LINKS


def test_every_candidate_is_linked_unless_vetoed(vault, index):
    """Search proposes, the model vetoes (hand review 2026-11-24). A model that says nothing
    about links keeps them all, in search order, with a rank as the reason."""
    r = run_note(build_graph(FakeModel(decide=[GOOD]), vault, index=index), NOTE)
    paths = [c["path"] for c in r["candidates"]]
    assert [x.path for x in r["draft"].related] == paths
    assert r["draft"].related[0].reason == "similar (search rank 1)"


def test_veto_matches_title_and_ignores_unknown_paths(vault, index):
    probe = run_note(build_graph(FakeModel(decide=[GOOD]), vault, index=index), NOTE)
    first, *rest = probe["candidates"]
    draft = GOOD.model_copy(update={"unrelated": [first["title"], "Projects/made/Up.md"]})
    r = run_note(build_graph(FakeModel(decide=[draft]), vault, index=index), NOTE)
    assert [x.path for x in r["draft"].related] == [c["path"] for c in rest]
    assert r["errors"] == []


def test_no_hints_without_index_or_when_switched_off(vault, index):
    m = FakeModel(decide=[GOOD])
    run_note(build_graph(m, vault), NOTE)
    assert "Most similar" not in prompt_of(m)
    m = FakeModel(decide=[GOOD])
    r = run_note(build_graph(m, vault, index=index, neighbours=False, links=False), NOTE)
    assert "Most similar" not in prompt_of(m) and "Candidate" not in prompt_of(m)
    assert r["candidates"] == []


def test_neighbours_without_links_offers_no_candidates(vault, index):
    m = FakeModel(decide=[GOOD])
    r = run_note(build_graph(m, vault, index=index, links=False), NOTE)
    assert "Most similar" in prompt_of(m) and "Candidate" not in prompt_of(m)
    assert r["candidates"] == []


def test_held_out_note_is_not_hinted(vault, index):
    target = "Areas/Homelab/Proxmox backup.md"
    m = FakeModel(decide=[GOOD])
    graph = build_graph(m, vault, index=index)
    with vault.held_out(target):
        run_note(graph, NOTE)
    assert target not in prompt_of(m)


def test_model_reasons_are_kept_and_invented_links_are_dropped(vault, index):
    m = FakeModel(decide=[GOOD])
    r = run_note(build_graph(m, vault, index=index), NOTE)
    real = r["candidates"][0]
    draft = GOOD.model_copy(
        update={
            "related": [
                RelatedLink(path="Projects/made/Up.md", reason="invented"),
                RelatedLink(path=real["title"], reason="by title"),
                RelatedLink(path=real["path"], reason="duplicate"),
            ]
        }
    )
    r = run_note(build_graph(FakeModel(decide=[draft]), vault, index=index), NOTE)
    links = r["draft"].related
    assert [x.path for x in links] == [c["path"] for c in r["candidates"]]
    assert links[0].reason == "by title"  # first reason given wins
    assert r["errors"] == []  # bad links are dropped, not a reason to retry


def test_no_candidates_means_no_links(vault):
    draft = GOOD.model_copy(update={"related": [RelatedLink(path="Resources/Vault/x.md")]})
    r = run_note(build_graph(FakeModel(decide=[draft]), vault), NOTE)
    assert r["draft"].related == []


def test_approved_links_are_appended_and_undone(vault, index, stack):
    before = snapshot(vault)
    m = FakeModel(decide=[GOOD])
    probe = run_note(build_graph(m, vault, index=index), NOTE)
    target, *others = [c["path"] for c in probe["candidates"]]
    draft = GOOD.model_copy(
        update={
            "related": [RelatedLink(path=target, reason="same topic")],
            "unrelated": others,
        }
    )
    saver = stack.enter_context(open_checkpointer(vault))
    g = build_graph(
        FakeModel(decide=[draft]), vault, index=index, approval=True, checkpointer=saver
    )
    step = advance(g, "b", NOTE)
    assert step.pending["links"] == [
        {"path": target, "reason": "same topic", "link": Path(target).stem}
    ]
    advance(g, "b", NOTE, {"action": "approve"})
    moved = (vault.root / "Projects/alpha/Design/already tagged.md").read_text()
    assert moved.endswith(f"## Related\n\n- [[{Path(target).stem}]]\n")
    undo(vault, batch="b")
    assert snapshot(vault) == before  # snapshot ignores .librarian/ (index, log, checkpoints)


def test_links_trimmed_by_hand_are_not_proposed_again(vault, index, stack):
    """A human edit goes through validate, not decide, so the veto merge never re-adds links."""
    saver = stack.enter_context(open_checkpointer(vault))
    g = build_graph(FakeModel(decide=[GOOD]), vault, index=index, approval=True, checkpointer=saver)
    step = advance(g, "b", NOTE)
    assert len(step.pending["links"]) > 1
    first = step.pending["links"][0]
    edits = {"dest_folder": "Projects/alpha/Design", "type": "design", "related": [first]}
    step = advance(g, "b", NOTE, {"action": "edit", "edits": edits})
    assert [x["path"] for x in step.pending["links"]] == [first["path"]]
