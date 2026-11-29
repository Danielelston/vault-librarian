"""v2 graph: classifier -> critic (bounded bounce) -> linker, with scripted models."""

import shutil
from pathlib import Path

import pytest

from fakes import FIXTURE_EXCLUDES, FakeEmbedder, FakeModelV2
from test_approval import GOOD
from test_writer import snapshot
from vault_librarian.graph import run_note
from vault_librarian.graph_v2 import CriticVerdict, LinkVerdict, build_graph_v2
from vault_librarian.index import Index
from vault_librarian.vault import Vault

FIXTURE = Path(__file__).parent / "fixtures" / "vault"
NOTE = "Inbox/already tagged.md"
OK = CriticVerdict(best_alternative="Projects/beta", problems=[], accept=True)
NO = CriticVerdict(best_alternative="Projects/beta", problems=["should be beta"], accept=False)
OTHER = GOOD.model_copy(update={"dest_folder": "Projects/beta", "project": "beta"})


@pytest.fixture
def vault(tmp_path):
    root = tmp_path / "vault"
    shutil.copytree(FIXTURE, root)
    return Vault(root, FIXTURE_EXCLUDES)


@pytest.fixture
def index(vault):
    with Index(vault, FakeEmbedder(), "fake") as idx:
        idx.update()
        yield idx


def test_accepted_proposal_passes_through_once(vault):
    m = FakeModelV2(decide=[GOOD], critic=[OK])
    r = run_note(build_graph_v2(m, vault), NOTE)
    assert r["draft"].dest_folder == GOOD.dest_folder and not r["needs_human"]
    assert r["bounces"] == 0 and m.critic.calls == 1 and m.decider.calls == 1
    assert r["critiques"][0]["alternative"] == "Projects/beta"


def test_objection_bounces_once_with_feedback(vault):
    m = FakeModelV2(decide=[GOOD, OTHER], critic=[NO, OK])
    r = run_note(build_graph_v2(m, vault), NOTE)
    assert (
        r["draft"].dest_folder == "Projects/beta"
        and r["first_draft"].dest_folder == GOOD.dest_folder
    )
    assert r["bounces"] == 1 and not r["needs_human"]
    second_prompt = m.decider.seen[1][1].content  # the classifier's human message on the bounce
    assert "should be beta" in second_prompt


def test_critic_still_objecting_after_the_bounce_means_needs_human(vault):
    m = FakeModelV2(decide=[GOOD, GOOD], critic=[NO, NO])
    r = run_note(build_graph_v2(m, vault, max_bounces=1), NOTE)
    assert r["needs_human"] and r["bounces"] == 1 and m.critic.calls == 2
    assert any("critic still objects" in x for x in r["reasons"])


def test_accept_false_without_problems_counts_as_accept(vault):
    vague = CriticVerdict(best_alternative="x", problems=[" "], accept=False)
    m = FakeModelV2(decide=[GOOD], critic=[vague])
    r = run_note(build_graph_v2(m, vault), NOTE)
    assert r["bounces"] == 0 and not r["needs_human"]


def test_broken_critic_does_not_block(vault):
    m = FakeModelV2(decide=[GOOD], critic=[ValueError("bad json")])
    r = run_note(build_graph_v2(m, vault), NOTE)
    assert r["draft"].dest_folder == GOOD.dest_folder and not r["needs_human"]
    assert "bad json" in r["critiques"][0]["error"]


def test_invalid_proposal_skips_the_critic(vault):
    bad = GOOD.model_copy(update={"dest_folder": "Inbox"})  # a hard limit, not a new folder
    m = FakeModelV2(decide=[bad, bad], critic=[])
    r = run_note(build_graph_v2(m, vault), NOTE)
    assert r["needs_human"] and m.critic.calls == 0


def test_linker_sees_excerpts_and_can_veto(vault, index):
    probe = run_note(
        build_graph_v2(
            FakeModelV2(decide=[GOOD], critic=[OK], linker=[LinkVerdict()]), vault, index=index
        ),
        NOTE,
    )
    first, *rest = probe["candidates"]
    assert [x.path for x in probe["draft"].related] == [c["path"] for c in probe["candidates"]]
    m = FakeModelV2(decide=[GOOD], critic=[OK], linker=[LinkVerdict(unrelated=[first["path"]])])
    r = run_note(build_graph_v2(m, vault, index=index), NOTE)
    assert [x.path for x in r["draft"].related] == [c["path"] for c in rest]
    prompt = m.linker.seen[0][1].content
    assert "start of the note" in prompt and first["path"] in prompt


def test_v2_never_writes(vault, index):
    before = snapshot(vault)
    m = FakeModelV2(decide=[GOOD, OTHER], critic=[NO, OK], linker=[LinkVerdict()])
    run_note(build_graph_v2(m, vault, index=index), NOTE)
    assert snapshot(vault) == before


# ---- rule-based critic -----------------------------------------------------------

from collections import Counter  # noqa: E402

from vault_librarian.checks import rule_problems  # noqa: E402

D = GOOD.model_copy(update={"dest_folder": "Projects/alpha/Design", "type": "design"})


def test_rule_type_not_used_in_folder():
    profiles = {
        "Projects/alpha/Design": Counter({"feature-design": 4, "idea": 1}),
        "Projects/beta/Design": Counter({"design": 3}),
    }
    problems, _ = rule_problems(D, profiles, [])
    assert len(problems) == 1 and "`feature-design` (4)" in problems[0]
    small = {"Projects/alpha/Design": Counter({"feature-design": 2})}  # too few to judge
    assert rule_problems(D, small, []) == ([], "")
    used = {"Projects/alpha/Design": Counter({"design": 1, "idea": 5})}
    assert rule_problems(D, used, []) == ([], "")


def test_rule_skips_singleton_types():
    profiles = {
        "Projects/alpha/Design": Counter({"design": 5}),
        "Projects/alpha": Counter({"index": 1, "note": 2}),
        "Projects/beta": Counter({"index": 1}),
        "Projects/gamma": Counter({"index": 1}),
    }
    index_note = D.model_copy(update={"type": "index"})
    assert rule_problems(index_note, profiles, []) == ([], "")  # one per folder: no evidence
    many = {**profiles, "Resources/How-tos": Counter({"how-to": 6})}
    howto = D.model_copy(update={"type": "how-to"})
    problems, _ = rule_problems(howto, many, [])  # how-tos cluster, so their absence is evidence
    assert "are filed in `Resources/How-tos` (6)" in problems[0]  # and it says where they live
    rare = {**profiles, "Resources/How-tos": Counter({"how-to": 1})}
    assert rule_problems(howto, rare, [])[0]  # one folder only: rare, not a singleton type


def test_rule_ignores_a_parent_folder_majority():
    root = ["Projects/alpha"] * 4
    assert rule_problems(D, {}, root) == ([], "")


def test_rule_neighbours_point_elsewhere():
    other = ["Projects/alpha/Delivery/Handoffs"] * 3 + ["Areas/x"] * 2
    problems, alt = rule_problems(D, {}, other)
    assert alt == "Projects/alpha/Delivery" and "3 of the 5" in problems[0]  # cut to depth 3
    one_inside = other[:3] + ["Projects/alpha/Design/Sub"]
    assert rule_problems(D, {}, one_inside) == ([], "")  # a neighbour already agrees
    split = ["A/b"] * 2 + ["C/d"] * 2
    assert rule_problems(D, {}, split) == ([], "")  # no majority


def test_rule_critic_in_the_graph_bounces_with_facts(vault, monkeypatch):
    monkeypatch.setattr("vault_librarian.checks.MIN_PROFILE", 1)  # fixture folders are small
    monkeypatch.setattr("vault_librarian.checks.SINGLETON_TYPE", 0)
    bad_type = GOOD.model_copy(update={"type": "how-to"})
    m = FakeModelV2(decide=[bad_type, GOOD])
    r = run_note(build_graph_v2(m, vault, critic="rules"), NOTE)
    assert r["bounces"] == 1 and "`how-to`" in r["critiques"][0]["problems"][0]
    assert "`how-to`" in m.decider.seen[1][1].content  # the facts reach the classifier
    assert r["draft"].type == GOOD.type and r["critiques"][-1]["accept"]
    assert m.critic.calls == 0  # no model judged anything


def test_unknown_critic_is_rejected(vault):
    with pytest.raises(ValueError):
        build_graph_v2(FakeModelV2(), vault, critic="vibes")
