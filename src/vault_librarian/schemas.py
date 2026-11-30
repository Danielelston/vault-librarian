"""Proposal schema and validation against facts read from the vault itself.

The LLM fills a loose `ProposalDraft`; `validate_draft` checks it against `VaultFacts` and returns
human-readable errors that are fed back to the model for one retry.
"""

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from vault_librarian.vault import INBOX, Vault, VaultPathError

# Used only if the conventions docs cannot be parsed (e.g. the file moved).
FALLBACK_TYPES = frozenset(
    "index design feature-design reference ops delivery handoff incident node how-to idea "
    "resume cover-letter interview-prep review follow-up todo note".split()
)
FALLBACK_STATUSES = frozenset({"draft", "active", "done", "archived"})
KEBAB = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*(/[a-z0-9]+(-[a-z0-9]+)*)*$")
LOW_CONFIDENCE = 0.4
FOLDER_DEPTH = 3
# Top-level folders that hold one subfolder per project/area; notes never live in them directly.
CONTAINER_FOLDERS = frozenset({"Projects", "Areas"})


class RelatedLink(BaseModel):
    path: str = Field(description="Path of one candidate note, copied exactly from the list.")
    reason: str = Field(default="", description="A few words on why it is related.")


class ProposalDraft(BaseModel):
    """How to file one note. Location and properties only; the note body is never rewritten."""

    dest_folder: str = Field(
        description="Vault-relative folder to move the note into, e.g. 'Projects/garden/Design'. "
        "Prefer an existing folder. Never 'Inbox'."
    )
    type: str = Field(description="Value for the `type` property, from the allowed list.")
    project: str | None = Field(
        default=None, description="Project slug if the note belongs to a project, else null."
    )
    area: str | None = Field(
        default=None, description="Area slug (lowercase) if the note belongs to an area, else null."
    )
    status: str = Field(default="draft", description="Value for `status`, from the allowed list.")
    tags: list[str] = Field(
        default_factory=list, description="Lowercase kebab-case tags. Few, no one-offs."
    )
    related: list[RelatedLink] = Field(
        default_factory=list,
        description="Optional: a short reason for candidate related notes you agree with.",
    )
    unrelated: list[str] = Field(
        default_factory=list,
        description="Paths of candidate related notes that are NOT related and must not be "
        "linked. Leave empty to keep every candidate.",
    )
    rationale: str = Field(description="One or two sentences explaining the choice.")
    confidence: float = Field(description="0.0 to 1.0: how sure you are about the destination.")


def _backticked(text: str, row_marker: str, after: str) -> frozenset[str]:
    """Backticked words in the table row starting with `row_marker`, after the word `after`."""
    for line in text.splitlines():
        if line.lstrip().startswith(row_marker):
            _, _, tail = line.partition(after)
            if tail:
                return frozenset(re.findall(r"`([a-z0-9-]+)`", tail))
    return frozenset()


@dataclass(frozen=True)
class VaultFacts:
    types: frozenset[str]
    statuses: frozenset[str]
    projects: frozenset[str]
    areas: frozenset[str]
    folders: tuple[str, ...]

    @classmethod
    def from_vault(cls, vault: Vault) -> "VaultFacts":
        rules = vault.conventions()
        types = _backticked(rules, "| `type`", "In use:") or FALLBACK_TYPES
        statuses = _backticked(rules, "| `status`", "prefer") or FALLBACK_STATUSES
        return cls(
            types=types,
            statuses=statuses,
            projects=frozenset(_subdirs(vault, "Projects")),
            areas=frozenset(_subdirs(vault, "Areas")),
            folders=tuple(_folders(vault)),
        )


def _subdirs(vault: Vault, top: str) -> list[str]:
    if vault.is_excluded(vault.root / top):
        return []
    base = vault.root / top
    if not base.is_dir():
        return []
    return sorted(p.name.lower() for p in base.iterdir() if p.is_dir() and not vault.is_excluded(p))


def vault_folders(vault: Vault) -> list[str]:
    """The folders the agent is shown: FOLDER_DEPTH levels, excluded and hidden ones left out."""
    return _folders(vault)


def _folders(vault: Vault, depth: int = FOLDER_DEPTH) -> list[str]:
    out: list[str] = []
    for p in sorted(vault.iter_dirs()):
        if not p.is_dir() or vault.is_excluded(p):
            continue
        rel = vault.rel(p)
        if rel.count("/") < depth and not any(part.startswith(".") for part in rel.split("/")):
            out.append(rel)
    return out


def note_types(vault: Vault) -> dict[str, tuple[str, str]]:
    """Map each filed note's path to (its folder at FOLDER_DEPTH, its `type`). Inbox is skipped."""
    out: dict[str, tuple[str, str]] = {}
    for p in vault.iter_notes():
        rel = vault.rel(p)
        parts = rel.split("/")
        if len(parts) < 2 or parts[0] == INBOX:
            continue
        note = vault.read_note(rel)
        kind = note.meta.get("type")
        if note.parse_error or not isinstance(kind, str) or not kind:
            continue
        out[rel] = ("/".join(parts[:-1][:FOLDER_DEPTH]), kind)
    return out


def folder_profiles(
    index: dict[str, tuple[str, str]], hidden: Iterable[str] = ()
) -> dict[str, Counter[str]]:
    """Count `type` values per folder, ignoring `hidden` paths (the eval's held-out note)."""
    skip = set(hidden)
    profiles: dict[str, Counter[str]] = {}
    for path, (folder, kind) in index.items():
        if path not in skip:
            profiles.setdefault(folder, Counter())[kind] += 1
    return profiles


def normalize_draft(draft: ProposalDraft, existing: dict | None = None) -> ProposalDraft:
    """Derive `project`/`area` from the destination folder, as the vault conventions define.

    These fields are a function of the folder, so the model is not trusted with them (a small
    model gets them wrong and repeats the mistake on retry).
    """
    dest = draft.dest_folder.strip().strip("/")
    parts = dest.split("/")
    update: dict[str, str | None] = {"dest_folder": dest}
    if existing and existing.get("status"):
        update["status"] = str(existing["status"])  # never overwrite a status the note already has
    if parts[0] == "Projects" and len(parts) > 1:
        update.update(project=parts[1].lower(), area=None)
    elif parts[0] == "Areas" and len(parts) > 1:
        update.update(area=parts[1].lower(), project=None)
    return draft.model_copy(update=update)


def validate_draft(
    draft: ProposalDraft, facts: VaultFacts, vault: Vault, existing: dict | None = None
) -> list[str]:
    errors: list[str] = []
    kept_status = str((existing or {}).get("status") or "")
    if draft.type not in facts.types:
        errors.append(f"type {draft.type!r} is not allowed; use one of: {sorted(facts.types)}")
    if draft.status not in facts.statuses and draft.status != kept_status:
        errors.append(
            f"status {draft.status!r} is not allowed; use one of: {sorted(facts.statuses)}"
        )
    if not 0.0 <= draft.confidence <= 1.0:
        errors.append(f"confidence {draft.confidence} must be between 0 and 1")
    bad_tags = [t for t in draft.tags if not KEBAB.match(t)]
    if bad_tags:
        errors.append(f"tags must be lowercase kebab-case: {bad_tags}")

    dest = draft.dest_folder.strip().strip("/")
    errors.extend(check_dest(dest, vault))

    parts = dest.split("/")
    if parts[0] == "Projects" and len(parts) > 1:
        expected = parts[1].lower()
        if draft.project != expected:
            errors.append(
                f"notes under Projects/{parts[1]} need project={expected!r}, got {draft.project!r}"
            )
        if draft.area:
            errors.append("a project note must not set `area`")
    elif parts[0] == "Areas" and len(parts) > 1:
        expected = parts[1].lower()
        if draft.area != expected:
            errors.append(
                f"notes under Areas/{parts[1]} need area={expected!r}, got {draft.area!r}"
            )
        if draft.project:
            errors.append("an area note must not set `project`")
    else:
        if draft.project and draft.project not in facts.projects:
            errors.append(f"unknown project {draft.project!r}; known: {sorted(facts.projects)}")
        if draft.area and draft.area not in facts.areas:
            errors.append(f"unknown area {draft.area!r}; known: {sorted(facts.areas)}")
    return errors


@dataclass
class FolderCheck:
    """Where a note would go. `errors` are hard limits; `warnings` say how a folder breaks the
    vault's structure, which the human may accept (D23); `new` lists the folders to create."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    new: list[str] = field(default_factory=list)


def folder_check(dest: str, vault: Vault) -> FolderCheck:
    dest = dest.strip().strip("/")
    out = FolderCheck()
    parts = dest.split("/") if dest else []
    if not dest or dest == "." or parts[0] == INBOX:
        out.errors.append("dest_folder must be a real destination, not the Inbox")
        return out
    try:
        target = vault.resolve(dest)
    except VaultPathError as exc:
        out.errors.append(str(exc))
        return out
    if any(p.startswith(".") or not p for p in parts):
        out.errors.append(f"{dest!r}: hidden or empty folder names are not allowed")
        return out
    if vault.is_excluded(target):
        out.errors.append(f"{dest!r} is an excluded or private folder")
        return out
    if target.exists() and not target.is_dir() or target.suffix:
        out.errors.append(f"{dest!r} is a file or file name, not a folder")
        return out
    if dest in CONTAINER_FOLDERS:
        out.warnings.append(
            f"{dest}/ holds only {dest.lower()} folders; a note directly in it breaks that"
        )
    if target.is_dir():
        return out
    # Folders to create, outermost first, and how they depart from the structure there is.
    existing = 0
    while existing < len(parts) and (vault.root / "/".join(parts[: existing + 1])).is_dir():
        existing += 1
    out.new = ["/".join(parts[:n]) for n in range(existing + 1, len(parts) + 1)]
    if existing == 0:
        out.warnings.append(f"new top-level folder {parts[0]!r}")
    if len(out.new) > 1:
        out.warnings.append(f"creates {len(out.new)} new folders, not one")
    if parts[0] in CONTAINER_FOLDERS and existing < 2:
        kind = "project" if parts[0] == "Projects" else "area"
        out.warnings.append(f"new {kind} {parts[1]!r}")
    elif len(out.new) == 1 and existing >= 1:
        parent = vault.root / "/".join(parts[:existing])
        fits = parts[0] in CONTAINER_FOLDERS and _used_elsewhere(vault, parts)
        if not fits:
            here = sorted(
                p.name for p in parent.iterdir() if p.is_dir() and not vault.is_excluded(p)
            )
            where = parts[0].lower()[:-1] if parts[0] in CONTAINER_FOLDERS else ""
            out.warnings.append(
                (
                    f"no other {where} has a {parts[-1]!r} folder here"
                    if where
                    else f"new folder in {parent.name}/"
                )
                + (f" (existing: {', '.join(here)})" if here else "")
            )
    return out


def check_dest(dest: str, vault: Vault) -> list[str]:
    """The hard limits on a destination (see `folder_check` for structure warnings)."""
    return folder_check(dest, vault).errors


def _used_elsewhere(vault: Vault, parts: list[str]) -> bool:
    """True if another project/area has a folder at the same relative path, e.g. Projects/*/Ops."""
    pattern = "*/" + "/".join(parts[2:])
    return (
        any(
            p.is_dir() and not vault.is_excluded(p) and p.parent.name != parts[1]
            for p in (vault.root / parts[0]).glob(pattern)
        )
        if len(parts) > 2
        else False
    )
