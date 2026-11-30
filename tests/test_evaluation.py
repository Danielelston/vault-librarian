import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from fakes import FIXTURE_EXCLUDES, FakeModel
from vault_librarian.evaluation import (
    Case,
    Result,
    build_cases,
    format_summary,
    owner_of,
    present_as_inbox,
    run_eval,
    save,
    score,
    truncate_folder,
)
from vault_librarian.graph import build_graph, run_note
from vault_librarian.schemas import ProposalDraft
from vault_librarian.tools import make_tools
from vault_librarian.vault import Vault

FIXTURE = Path(__file__).parent / "fixtures" / "vault"


@pytest.fixture
def vault():
    return Vault(FIXTURE, FIXTURE_EXCLUDES)


def cases(vault, **kw):
    return build_cases(
        vault, sample=kw.pop("sample", 99), seed=kw.pop("seed", 1), min_chars=0, **kw
    )


def test_helpers():
    assert truncate_folder("Projects/a/Design/Deep/Er") == "Projects/a/Design"
    assert owner_of("Projects/Alpha/Design") == "project:alpha"
    assert owner_of("Areas/Homelab") == "area:homelab"
    assert owner_of("Resources/Ideas") is None
    assert owner_of("Projects") is None


def test_cases_exclude_inbox_and_excluded_folders(vault):
    picked, population = cases(vault)
    paths = {c.path for c in population}
    assert paths == {
        "Areas/Homelab/Proxmox backup.md",
        "Projects/alpha/Design/Alpha feature.md",
        "Projects/alpha/Alpha — Index.md",
        "Projects/beta/Beta — Index.md",
        "Projects/beta/Ops/Beta deploy.md",
        "Resources/Vault/Vault conventions.md",
        "Resources/Vault/note structure.md",
    }
    assert len(picked) == len(population)


def test_case_labels(vault):
    _, population = cases(vault)
    c = next(c for c in population if c.path == "Projects/alpha/Design/Alpha feature.md")
    assert (c.folder, c.top, c.owner, c.type) == (
        "Projects/alpha/Design",
        "Projects",
        "project:alpha",
        "design",
    )
    untyped = next(c for c in population if c.path.endswith("note structure.md"))
    assert untyped.type is None


def test_min_chars_filters_short_notes(vault):
    _, population = build_cases(vault, sample=99, seed=1, min_chars=10_000)
    assert population == []


def test_sampling_is_seeded_and_bounded(vault):
    a, _ = cases(vault, sample=3, seed=7)
    b, _ = cases(vault, sample=3, seed=7)
    c, _ = cases(vault, sample=3, seed=8)
    assert a == b and len(a) == 3
    assert len(c) == 3


def test_present_as_inbox_hides_location_and_frontmatter(vault):
    case = next(c for c in cases(vault)[1] if c.path == "Projects/alpha/Design/Alpha feature.md")
    path, note = present_as_inbox(vault, case)
    assert path == "Inbox/Alpha feature.md" and note.meta == {} and "Projects" not in note.path
    assert note.body == vault.read_note(case.path).body


def test_held_out_note_is_invisible_to_listings_reads_and_tools(vault):
    target = "Projects/alpha/Design/Alpha feature.md"
    tools = {t.name: t for t in make_tools(vault)}
    with vault.held_out(target):
        assert target not in [vault.rel(p) for p in vault.iter_notes()]
        with pytest.raises(FileNotFoundError):
            vault.read_note(target)
        assert tools["read_note"].invoke({"path": target}).startswith("error:")
        assert "Alpha feature" not in tools["list_notes"].invoke({"folder": "Projects/alpha"})
    assert vault.read_note(target).path == target  # visible again afterwards


def test_held_out_is_restored_even_if_the_run_raises(vault):
    target = "Projects/beta/Beta — Index.md"
    with pytest.raises(RuntimeError), vault.held_out(target):
        raise RuntimeError("boom")
    assert vault.read_note(target)


def draft_for(case: Case, **kw) -> ProposalDraft:
    base = dict(
        dest_folder=case.folder,
        type=case.type or "note",
        status="draft",
        rationale="r",
        confidence=0.9,
    )
    return ProposalDraft(**{**base, **kw})


def test_graph_cannot_see_the_held_out_note_through_its_tools(vault):
    case = next(c for c in cases(vault)[1] if c.path == "Projects/alpha/Design/Alpha feature.md")
    look = AIMessage(
        content="",
        tool_calls=[{"name": "read_note", "args": {"path": case.path}, "id": "t"}],
    )
    model = FakeModel(investigate=[look, AIMessage(content="ok")], decide=[draft_for(case)])
    fake_path, note = present_as_inbox(vault, case)
    with vault.held_out(case.path):
        state = run_note(build_graph(model, vault), fake_path, note)
    tool_msgs = [m for m in state["messages"] if getattr(m, "name", "") == "read_note"]
    assert tool_msgs and tool_msgs[0].content.startswith("error:")


def test_run_eval_scores_a_perfect_model(vault):
    picked, population = cases(vault, sample=3, seed=2)
    model = FakeModel(
        investigate=[AIMessage(content="ok")] * 3, decide=[draft_for(c) for c in picked]
    )
    seen = []
    results = run_eval(vault, model, picked, lambda i, r: seen.append(i))
    s = score(results, population)
    assert seen == [1, 2, 3] and all(r.answered for r in results)
    assert s["folder"]["accuracy"] == 1.0 and s["owner"]["accuracy"] == 1.0
    assert s["errors"] == 0


def test_run_eval_survives_a_dead_model(vault):
    picked, population = cases(vault, sample=2, seed=2)

    class Down:
        def invoke(self, messages):
            raise ConnectionError("ollama is down")

    class Dead:
        def bind_tools(self, tools):
            return Down()

        def with_structured_output(self, schema):
            return None

    results = run_eval(vault, Dead(), picked)
    assert all(r.error and "ollama is down" in r.error for r in results)
    s = score(results, population)
    assert s["errors"] == 2 and s["folder"]["accuracy"] == 0.0


def test_eval_never_writes(vault):
    before = {p: p.stat().st_mtime_ns for p in FIXTURE.rglob("*") if p.is_file()}
    picked, _ = cases(vault, sample=2)
    model = FakeModel(
        investigate=[AIMessage(content="ok")] * 2, decide=[draft_for(c) for c in picked]
    )
    run_eval(vault, model, picked)
    assert before == {p: p.stat().st_mtime_ns for p in FIXTURE.rglob("*") if p.is_file()}


def mk(folder, pred, *, answered=True, conf=0.9, typ="note", pred_typ="note", top="Projects"):
    case = Case(f"{folder}/x.md", folder, top, owner_of(folder), typ)
    return Result(
        case,
        pred_folder=pred if answered else None,
        pred_type=pred_typ if answered else None,
        pred_owner=owner_of(pred) if answered and pred else None,
        confidence=conf if answered else None,
        answered=answered,
    )


def test_score_counts_abstaining_as_wrong_but_reports_accuracy_when_answered():
    population = [mk("Projects/a", "x").case] * 3 + [mk("Areas/b", "x", top="Areas").case]
    results = [
        mk("Projects/a", "Projects/a"),  # right
        mk("Projects/a", "Projects/z", conf=0.8),  # wrong
        mk("Projects/a", None, answered=False),  # abstained
        mk("Areas/b", "Areas/b", top="Areas"),  # right
    ]
    s = score(results, population)
    assert s["folder"]["correct"] == 2 and s["folder"]["accuracy"] == 0.5
    assert s["folder"]["accuracy_when_answered"] == pytest.approx(2 / 3)
    assert s["answered"] == 3
    assert s["top_level"]["correct"] == 3  # Projects/z is still under Projects
    assert s["baseline_majority_folder"] == {"folder": "Projects/a", "accuracy": 0.75}
    assert s["confidence_when_wrong"] == 0.8


def test_type_metric_only_counts_labelled_notes():
    results = [mk("Projects/a", "Projects/a", typ=None), mk("Projects/a", "Projects/a", typ="note")]
    assert score(results, [r.case for r in results])["type"]["n"] == 1


def test_format_and_save(tmp_path):
    results = [mk("Projects/a", "Projects/a"), mk("Projects/a", None, answered=False)]
    summary = score(results, [r.case for r in results])
    text = format_summary(summary)
    assert "folder (exact)" in text and "baseline" in text and "50%" in text
    path = save(tmp_path, {"model": "qwen3:8b", "seed": 1}, summary, results)
    data = json.loads(path.read_text())
    assert data["meta"]["model"] == "qwen3:8b" and len(data["results"]) == 2
    assert "qwen3-8b" in path.name


# ---- frozen samples ----------------------------------------------------------


@pytest.fixture
def vault_copy(tmp_path):
    import shutil

    root = tmp_path / "vault"
    shutil.copytree(FIXTURE, root)
    return Vault(root, FIXTURE_EXCLUDES)


def frozen(vault, store, **kw):
    from vault_librarian.evaluation import frozen_cases

    return frozen_cases(vault, sample=3, seed=1, store=store, min_chars=0, **kw)


def test_frozen_sample_survives_new_notes(vault_copy, tmp_path):
    store = tmp_path / "eval"
    first, _, _ = frozen(vault_copy, store)
    for i in range(5):  # enough new candidates that a fresh draw would differ
        (vault_copy.root / "Projects" / "beta" / f"New {i}.md").write_text(f"# New {i}\n")
    again, _, missing = frozen(vault_copy, store)
    assert [c.path for c in again] == [c.path for c in first] and missing == []
    fresh, _ = build_cases(vault_copy, sample=3, seed=1, min_chars=0)
    assert [c.path for c in fresh] != [c.path for c in first]  # what freezing protects against


def test_frozen_sample_reads_labels_fresh(vault_copy, tmp_path):
    store = tmp_path / "eval"
    first, _, _ = frozen(vault_copy, store)
    target = vault_copy.root / first[0].path
    text = target.read_text()
    assert f"type: {first[0].type}\n" in text
    target.write_text(text.replace(f"type: {first[0].type}\n", "type: reference\n", 1))
    again, _, _ = frozen(vault_copy, store)
    assert again[0].path == first[0].path and again[0].type == "reference"


def test_frozen_sample_reports_moved_notes(vault_copy, tmp_path):
    store = tmp_path / "eval"
    first, _, _ = frozen(vault_copy, store)
    moved = first[0]
    (vault_copy.root / moved.path).rename(vault_copy.root / "Inbox" / "moved.md")
    again, _, missing = frozen(vault_copy, store)
    assert missing == [moved.path]
    assert [c.path for c in again] == [c.path for c in first[1:]]


def test_resample_replaces_the_saved_sample(vault_copy, tmp_path):
    store = tmp_path / "eval"
    frozen(vault_copy, store)
    for i in range(5):
        (vault_copy.root / "Projects" / "beta" / f"New {i}.md").write_text(f"# New {i}\n")
    redrawn, _, _ = frozen(vault_copy, store, resample=True)
    fresh, _ = build_cases(vault_copy, sample=3, seed=1, min_chars=0)
    assert [c.path for c in redrawn] == [c.path for c in fresh]
    assert [c.path for c in frozen(vault_copy, store)[0]] == [c.path for c in fresh]


# ---- v2 ------------------------------------------------------------------------


def test_run_eval_v2_records_the_critic_trace(vault):
    from fakes import FakeModelV2
    from vault_librarian.graph_v2 import CriticVerdict

    picked, population = cases(vault, sample=2, seed=2)
    wrong = draft_for(picked[0], dest_folder=picked[1].folder)
    ok = CriticVerdict(best_alternative="x", problems=[], accept=True)
    no = CriticVerdict(best_alternative="x", problems=["wrong folder"], accept=False)
    model = FakeModelV2(
        decide=[wrong, draft_for(picked[0]), draft_for(picked[1])], critic=[no, ok, ok]
    )
    results = run_eval(vault, model, picked, arch="v2")
    first = results[0]
    assert first.bounces == 1 and first.first_folder == picked[1].folder
    assert first.pred_folder == picked[0].folder and len(first.critiques) == 2
    s = score(results, population)
    assert s["folder"]["accuracy"] == 1.0
    assert s["critic"]["bounced"] == 1 and s["critic"]["folder"]["fixed"] == 1
    assert "critic: bounced 1/2" in format_summary(s)


def test_critic_stats_count_fixes_and_breaks():
    from vault_librarian.evaluation import critic_stats

    fixed = mk("Projects/a", "Projects/a")
    fixed.first_folder, fixed.first_type, fixed.bounces = "Projects/b", "note", 1
    broke = mk("Projects/a", "Projects/b")
    broke.first_folder, broke.first_type, broke.bounces = "Projects/a", "note", 1
    calm = mk("Projects/a", "Projects/a")
    for r in (fixed, broke, calm):
        r.critiques = [{"accept": True}]
    c = critic_stats([fixed, broke, calm])
    assert c["reviewed"] == 3 and c["bounced"] == 2
    assert c["folder"] == {"fixed": 1, "broke": 1, "changed": 2}
    assert critic_stats([mk("Projects/a", "Projects/a")]) is None  # v1: no critic


def test_usage_counts_calls_and_tokens():
    from langchain_core.outputs import ChatGeneration, LLMResult

    from vault_librarian.evaluation import Usage

    msg = AIMessage(
        content="x", usage_metadata={"input_tokens": 10, "output_tokens": 3, "total_tokens": 13}
    )
    u = Usage()
    u.on_llm_end(LLMResult(generations=[[ChatGeneration(message=msg)]]))
    u.on_llm_end(LLMResult(generations=[[ChatGeneration(message=msg)]]))
    assert (u.calls, u.tokens_in, u.tokens_out) == (2, 20, 6)


def test_eval_saves_under_the_vault_by_default(tmp_path, monkeypatch):
    # Results and frozen samples live with the vault, so they do not depend on the working
    # directory, and the home screen's eval chart finds them.
    import shutil

    from typer.testing import CliRunner

    import vault_librarian.config as config
    from vault_librarian.cli import app

    root = tmp_path / "vault"
    shutil.copytree(FIXTURE, root)
    monkeypatch.setenv("LIBRARIAN_VAULT_ROOT", str(root))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    draft = ProposalDraft(
        dest_folder="Projects/alpha/Design",
        type="design",
        project="alpha",
        status="draft",
        rationale="r",
        confidence=0.9,
    )
    model = FakeModel(investigate=[AIMessage(content="ready")] * 20, decide=[draft] * 20)
    monkeypatch.setattr(config, "make_model", lambda settings, provider=None: model)
    r = CliRunner().invoke(app, ["eval", "--sample", "2", "--no-neighbours"])
    assert r.exit_code == 0, r.output
    saved = list((root / ".librarian" / "eval").glob("2*.json"))
    assert len(saved) == 1 and (root / ".librarian" / "eval" / "samples").is_dir()
    assert not (elsewhere / ".librarian").exists()
