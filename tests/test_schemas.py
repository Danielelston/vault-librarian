from pathlib import Path

import pytest

from fakes import FIXTURE_EXCLUDES
from vault_librarian.schemas import ProposalDraft, VaultFacts, normalize_draft, validate_draft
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
        ({"dest_folder": "Nope/Deeper/Still"}, "does not exist"),
        ({"project": "beta"}, "need project='alpha'"),
        ({"area": "homelab"}, "must not set `area`"),
    ],
)
def test_invalid_drafts_are_rejected(vault, facts, change, fragment):
    errors = validate_draft(draft(**change), facts, vault)
    assert any(fragment in e for e in errors), errors


def test_new_top_level_folder_rejected(vault, facts):
    errors = validate_draft(draft(dest_folder="Ideas", project=None), facts, vault)
    assert any("top-level folder" in e for e in errors)


@pytest.mark.parametrize("folder", ["Projects", "Areas", "Projects/"])
def test_container_folders_are_not_destinations(vault, facts, folder):
    errors = validate_draft(draft(dest_folder=folder, project=None), facts, vault)
    assert any("only holds subfolders" in e for e in errors)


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


@pytest.mark.parametrize("folder", ["Projects/Design", "Projects/ghost", "Areas/Gardening"])
def test_new_project_or_area_folder_is_rejected(vault, facts, folder):
    errors = validate_draft(draft(dest_folder=folder, project=None), facts, vault)
    assert any("there is no" in e for e in errors)


def test_new_subfolder_no_other_project_has_is_rejected(vault, facts):
    errors = validate_draft(draft(dest_folder="Projects/alpha/Follow-ups"), facts, vault)
    assert any("does not exist" in e and "Design" in e for e in errors)


def test_new_folder_outside_projects_and_areas_is_rejected(vault, facts):
    d = draft(dest_folder="Resources/Brand New", project=None)
    assert any("does not exist" in e for e in validate_draft(d, facts, vault))


def test_new_area_subfolder_copied_from_a_project_is_rejected(vault, facts):
    # Projects/beta/Ops exists, but that says nothing about the shape of an area.
    d = draft(dest_folder="Areas/Homelab/Ops", project=None, area="homelab")
    assert any("does not exist" in e for e in validate_draft(d, facts, vault))
