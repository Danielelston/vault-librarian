from pathlib import Path

import pytest

from fakes import FIXTURE_EXCLUDES
from vault_librarian.schemas import (
    ProposalDraft,
    VaultFacts,
    folder_check,
    normalize_draft,
    validate_draft,
)
from vault_librarian.vault import Vault

FIXTURE = Path(__file__).parent / "fixtures" / "vault"


@pytest.fixture
def vault():
    return Vault(FIXTURE, FIXTURE_EXCLUDES)


@pytest.fixture
def facts(vault):
    return VaultFacts.from_vault(vault)


def draft(**kw) -> ProposalDraft:
    base = dict(
        dest_folder="Projects/alpha/Design",
        type="design",
        project="alpha",
        status="draft",
        tags=["idea"],
        rationale="because",
        confidence=0.8,
    )
    return ProposalDraft(**{**base, **kw})


def test_facts_come_from_the_vault(facts):
    assert {"design", "how-to", "idea"} <= facts.types
    assert facts.statuses == {"draft", "active", "done", "archived"}
    assert facts.projects == {"alpha", "beta"}
    assert facts.areas == {"homelab"}
    assert "Projects/alpha/Design" in facts.folders
    assert not any(f.startswith(("Private", ".obsidian", "Attachments")) for f in facts.folders)


def test_facts_fall_back_when_conventions_missing(tmp_path):
    f = VaultFacts.from_vault(Vault(tmp_path, ()))
    assert "design" in f.types and "draft" in f.statuses


def test_valid_draft_passes(vault, facts):
    assert validate_draft(draft(), facts, vault) == []


def test_area_note_valid(vault, facts):
    d = draft(dest_folder="Areas/Homelab", type="how-to", project=None, area="homelab")
    assert validate_draft(d, facts, vault) == []


@pytest.mark.parametrize(
    "change, fragment",
    [
        ({"type": "banana"}, "type 'banana'"),
        ({"status": "wip"}, "status 'wip'"),
        ({"confidence": 1.7}, "confidence"),
        ({"tags": ["Bad Tag"]}, "kebab"),
        ({"dest_folder": "Inbox"}, "not the Inbox"),
        ({"dest_folder": "Private"}, "excluded"),
        ({"dest_folder": "../elsewhere"}, "escapes"),
        ({"dest_folder": ".hidden"}, "hidden"),
        ({"project": "beta"}, "need project='alpha'"),
        ({"area": "homelab"}, "must not set `area`"),
    ],
)
def test_invalid_drafts_are_rejected(vault, facts, change, fragment):
    errors = validate_draft(draft(**change), facts, vault)
    assert any(fragment in e for e in errors), errors


def test_existing_status_is_kept_and_not_validated_against_the_list():
    d = normalize_draft(draft(status="draft"), existing={"status": "in-progress"})
    assert d.status == "in-progress"


def test_existing_nonstandard_status_passes_validation(vault, facts):
    d = draft(status="in-progress")
    assert any("status" in e for e in validate_draft(d, facts, vault))
    assert validate_draft(d, facts, vault, existing={"status": "in-progress"}) == []


def test_normalize_without_existing_status_keeps_model_choice():
    assert normalize_draft(draft(status="active")).status == "active"


@pytest.mark.parametrize(
    "folder", ["Areas/Homelab/Proxmox backup.md", "Projects/alpha/Notes.md", "Projects/alpha/v1.2"]
)
def test_file_paths_are_not_folders(vault, facts, folder):
    errors = validate_draft(draft(dest_folder=folder, project="alpha"), facts, vault)
    assert any("not a folder" in e for e in errors)


def test_normalize_derives_project_from_folder():
    d = normalize_draft(draft(project=None, area="homelab", dest_folder="Projects/Alpha/Design/"))
    assert (d.dest_folder, d.project, d.area) == ("Projects/Alpha/Design", "alpha", None)


def test_normalize_derives_area_from_folder():
    d = normalize_draft(draft(project="alpha", dest_folder="Areas/Homelab"))
    assert (d.project, d.area) == (None, "homelab")


def test_normalize_leaves_other_folders_alone():
    d = normalize_draft(draft(dest_folder="Resources/Ideas", project=None, area=None))
    assert (d.project, d.area) == (None, None)


def test_one_new_level_under_existing_folder_allowed(vault, facts):
    assert validate_draft(draft(dest_folder="Projects/alpha/Ops"), facts, vault) == []


def test_unknown_project_outside_projects_folder(vault, facts):
    d = draft(dest_folder="Resources", project="ghost")
    assert any("unknown project" in e for e in validate_draft(d, facts, vault))


def test_folder_profiles_count_types_and_skip_hidden():
    from vault_librarian.schemas import folder_profiles

    index = {
        "A/x.md": ("A", "design"),
        "A/y.md": ("A", "design"),
        "A/z.md": ("A", "reference"),
        "B/w.md": ("B", "ops"),
    }
    profiles = folder_profiles(index, hidden={"A/x.md", "B/w.md"})
    assert profiles["A"] == {"design": 1, "reference": 1}
    assert "B" not in profiles


# ---- folders: hard limits are errors; a structure break is a warning the human may accept (D23)


def test_a_new_folder_is_no_longer_an_error(vault, facts):
    cases = {
        "Ideas": {},
        "Projects/ghost": {"project": "ghost"},
        "Projects/alpha/Follow-ups": {"project": "alpha"},
        "Nope/Deeper/Still": {},
        "Areas/Homelab/Ops": {"area": "homelab"},
        "Resources/Brand New": {},
        "Projects": {},
    }
    for folder, owner in cases.items():
        d = draft(dest_folder=folder, **{"project": None, "area": None, **owner})
        assert validate_draft(d, facts, vault) == [], folder


@pytest.mark.parametrize(
    "folder, warning",
    [
        ("Ideas", "new top-level folder 'Ideas'"),
        ("Nope/Deeper/Still", "creates 3 new folders"),
        ("Projects/ghost", "new project 'ghost'"),
        ("Areas/Gardening", "new area 'Gardening'"),
        ("Projects/alpha/Follow-ups", "no other project has a 'Follow-ups' folder here"),
        (
            "Areas/Homelab/Ops",
            "no other area has a 'Ops' folder here",
        ),  # a project's Ops says nothing
        ("Resources/Brand New", "new folder in Resources/"),
        ("Projects", "holds only projects folders"),
    ],
)
def test_structure_breaks_are_warnings(vault, folder, warning):
    found = folder_check(folder, vault)
    assert not found.errors and any(warning in w for w in found.warnings), found


def test_a_new_folder_that_copies_the_structure_has_no_warning(vault):
    found = folder_check("Projects/alpha/Ops", vault)  # other projects have Ops/
    assert found.new == ["Projects/alpha/Ops"] and not found.warnings and not found.errors


def test_new_lists_every_folder_to_create_outermost_first(vault):
    assert folder_check("Nope/Deeper/Still", vault).new == [
        "Nope",
        "Nope/Deeper",
        "Nope/Deeper/Still",
    ]
    assert folder_check("Projects/alpha", vault).new == []


@pytest.mark.parametrize(
    "folder, error",
    [
        ("Inbox", "not the Inbox"),
        ("Inbox/sub", "not the Inbox"),
        ("Private", "excluded"),
        ("Private/new", "excluded"),
        ("../elsewhere", "escapes"),
        ("Projects/.hidden", "hidden"),
        ("Projects/alpha/Notes.md", "not a folder"),
    ],
)
def test_hard_limits_stay_errors(vault, folder, error):
    found = folder_check(folder, vault)
    assert any(error in e for e in found.errors), found
