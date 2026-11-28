"""Graph behaviour with a scripted fake model. No network, no Ollama."""

from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from vault_librarian.graph import build_graph, format_result, run_note
from vault_librarian.schemas import ProposalDraft
from vault_librarian.vault import Vault

FIXTURE = Path(__file__).parent / "fixtures" / "vault"
GOOD = ProposalDraft(
    dest_folder="Projects/alpha/Design",
    type="design",
    project="alpha",
    status="draft",
    tags=["idea"],
    rationale="Reads like an alpha feature spec.",
    confidence=0.8,
)


from fakes import FIXTURE_EXCLUDES, FakeModel  # noqa: E402


@pytest.fixture
def vault():
    return Vault(FIXTURE, FIXTURE_EXCLUDES)


def run(vault, model, path="Inbox/loose idea.md"):
    return run_note(build_graph(model, vault), path)


def test_happy_path(vault):
    m = FakeModel(decide=[GOOD])
    r = run(vault, m)
    assert r["draft"] == GOOD and r["errors"] == [] and not r["needs_human"]
    assert m.decider.calls == 1


def test_project_is_derived_from_folder_not_trusted_from_model(vault):
    forgot = GOOD.model_copy(update={"project": None})
    m = FakeModel(decide=[forgot])
    r = run(vault, m)
    assert r["draft"].project == "alpha" and m.decider.calls == 1 and not r["needs_human"]


def test_existing_status_is_preserved_in_the_proposal(vault):
    # "already tagged.md" already has status: draft, so the model's "active" must not win
    r = run(
        vault,
        FakeModel(decide=[GOOD.model_copy(update={"status": "active"})]),
        "Inbox/already tagged.md",
    )
    assert r["draft"].status == "draft"


def test_container_folder_destination_triggers_retry(vault):
    bad = GOOD.model_copy(update={"dest_folder": "Projects"})
    m = FakeModel(decide=[bad, GOOD])
    r = run(vault, m)
    assert r["draft"] == GOOD and r["attempts"] == 2


def test_tool_loop_then_decide(vault):
    call = AIMessage(
        content="",
        tool_calls=[{"name": "list_notes", "args": {"folder": "Projects/alpha"}, "id": "c1"}],
    )
    m = FakeModel(investigate=[call, AIMessage(content="done looking")], decide=[GOOD])
    r = run(vault, m)
    assert m.investigator.calls == 2
    assert any(getattr(x, "name", "") == "list_notes" for x in r["messages"])
    assert r["draft"] == GOOD


def test_tool_rounds_are_bounded(vault):
    loop = AIMessage(
        content="", tool_calls=[{"name": "list_notes", "args": {"folder": "Inbox"}, "id": "c"}]
    )
    m = FakeModel(investigate=[loop] * 10, decide=[GOOD])
    r = run(vault, m)
    assert m.investigator.calls <= 4  # max_tool_rounds (3) + the round that is cut off
    assert r["draft"] == GOOD


def test_unknown_tool_does_not_crash(vault):
    bad = AIMessage(content="", tool_calls=[{"name": "rm_rf", "args": {}, "id": "x"}])
    m = FakeModel(investigate=[bad, AIMessage(content="ok")], decide=[GOOD])
    assert run(vault, m)["draft"] == GOOD


def test_invalid_then_retry_succeeds(vault):
    bad = GOOD.model_copy(update={"type": "banana"})
    m = FakeModel(decide=[bad, GOOD])
    r = run(vault, m)
    assert r["draft"] == GOOD and r["attempts"] == 2 and not r["needs_human"]


def test_invalid_twice_needs_human(vault):
    bad = GOOD.model_copy(update={"type": "banana"})
    r = run(vault, FakeModel(decide=[bad, bad]))
    assert r["needs_human"] and "invalid proposal after retries" in r["reasons"]


def test_unparseable_output_is_retried_not_fatal(vault):
    m = FakeModel(decide=[ValueError("bad json"), GOOD])
    r = run(vault, m)
    assert r["draft"] == GOOD and r["attempts"] == 2


def test_unparseable_twice_needs_human(vault):
    r = run(vault, FakeModel(decide=[ValueError("x"), ValueError("y")]))
    assert r["needs_human"] and r["draft"] is None


def test_low_confidence_is_flagged_but_kept(vault):
    r = run(vault, FakeModel(decide=[GOOD.model_copy(update={"confidence": 0.2})]))
    assert r["needs_human"] and r["draft"] is not None
    assert any("low confidence" in x for x in r["reasons"])


def test_excluded_note_is_not_read(vault):
    m = FakeModel(decide=[GOOD])
    r = run(vault, m, "Private/Business Plan.md")
    assert r["error"] and m.investigator.calls == 0 and m.decider.calls == 0


def test_missing_note(vault):
    assert run(vault, FakeModel(decide=[GOOD]), "Inbox/ghost.md")["error"]


def test_format_result_shows_move_and_property_diff(vault):
    r = run(vault, FakeModel(decide=[GOOD]), "Inbox/already tagged.md")
    text = format_result(vault, r)
    assert "move  -> Projects/alpha/Design/already tagged.md" in text
    assert "type: note -> design" in text
    assert "project:" not in text  # unchanged (alpha -> alpha) so not shown


def test_run_never_writes(vault):
    before = {p: p.stat().st_mtime_ns for p in FIXTURE.rglob("*") if p.is_file()}
    run(vault, FakeModel(decide=[GOOD]))
    assert before == {p: p.stat().st_mtime_ns for p in FIXTURE.rglob("*") if p.is_file()}


def _system_prompt(model) -> str:
    return model.investigator.seen[0][0].content


def test_folder_list_shows_the_types_already_filed_there(vault):
    m = FakeModel(decide=[GOOD])
    run(vault, m)
    lines = _system_prompt(m).splitlines()
    assert "Projects/alpha/Design  [design 1]" in lines
    assert "Areas/Homelab  [how-to 1]" in lines
    assert not any(line.startswith("Inbox  [") for line in lines)  # unfiled notes don't count


def test_held_out_note_does_not_vote_in_its_folder_profile(vault):
    # The eval hides the note being scored; its own `type` must not leak into the prompt.
    m = FakeModel(decide=[GOOD])
    graph = build_graph(m, vault)
    with vault.held_out("Projects/alpha/Design/Alpha feature.md"):
        run_note(graph, "Inbox/loose idea.md")
    lines = _system_prompt(m).splitlines()
    assert "Projects/alpha/Design" in lines
    assert not any(line.startswith("Projects/alpha/Design  [") for line in lines)
