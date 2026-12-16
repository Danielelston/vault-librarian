"""Audit: fact checks on notes the librarian never filed or checked, and the fixes for them.

The backlog is the ledger's `baseline` notes: in the vault before the librarian was. Each is checked
against the vault's own conventions, the same rules a proposal must pass: a known `type`,
kebab-case tags, and `project`/`area` that match the folder. `status` is left alone: the conventions
name the values for new notes, and older notes may keep theirs. Tags are also compared
across the whole vault, so `home-lab` and `homelab` show up as one tag spelled two ways.

Nothing here calls a model or writes. A finding carries the frontmatter change that would fix it,
when the facts decide one; `apply` writes it through `writer.apply_change` (undo log first,
frontmatter only, never a move), and only after the human has approved it.
"""

from __future__ import annotations

import difflib
import re
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from vault_librarian.ledger import Ledger
from vault_librarian.schemas import KEBAB, VaultFacts
from vault_librarian.vault import Vault
from vault_librarian.writer import ApplyError, apply_change, as_tags, sha256

AUDITED = "audited"
BACKLOG = "baseline"


@dataclass
class Finding:
    kind: str  # unreadable, no-type, type, tag, project, area, duplicate-tag
    message: str
    # The frontmatter change per note that fixes it (None removes a key), or {} when only the
    # human can decide (a note with no type: which one?). A duplicate-tag finding spans notes.
    changes: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def fixable(self) -> bool:
        return bool(self.changes)


@dataclass
class NoteFindings:
    path: str
    sha: str  # the note's text when it was checked; a fix refuses if it changed since
    meta: dict[str, Any]
    findings: list[Finding] = field(default_factory=list)


@dataclass
class Report:
    notes: list[NoteFindings]  # backlog notes with findings, by path
    tags: list[Finding]  # tags spelled more than one way, across the vault
    backlog: int  # notes still to audit (baseline)
    audited: int
    shas: dict[str, str] = field(default_factory=dict)  # each fixable note's text when checked
    states: dict[str, str] = field(default_factory=dict)  # their ledger state then
    metas: dict[str, dict[str, Any]] = field(default_factory=dict)  # their frontmatter then
    facts: VaultFacts | None = None
    preferred: dict[str, str] = field(default_factory=dict)

    @property
    def count(self) -> int:
        return sum(len(n.findings) for n in self.notes) + len(self.tags)


# ---- checks ------------------------------------------------------------------------


def kebab(tag: str) -> str:
    """The kebab-case spelling of a tag: `Home Lab` -> `home-lab`, `#todo` -> `todo`."""
    parts = [re.sub(r"[^a-z0-9]+", "-", p.lower()).strip("-") for p in tag.lstrip("#").split("/")]
    return "/".join(p for p in parts if p)


def _closest(value: str, allowed: frozenset[str]) -> str | None:
    """A known value the human surely meant: same word in another case, or a near spelling."""
    low = value.strip().lower()
    if low in allowed:
        return low
    match = difflib.get_close_matches(low, sorted(allowed), n=1, cutoff=0.85)
    return match[0] if match else None


def check_note(
    rel: str, meta: dict[str, Any], facts: VaultFacts, preferred: dict[str, str] | None = None
) -> list[Finding]:
    """What a note's frontmatter breaks of the conventions, and the fix when the facts decide it.
    `preferred` maps a tag's spelling key to the vault's chosen spelling (see `tag_key`)."""
    preferred = preferred or {}
    out: list[Finding] = []
    kind = meta.get("type")
    if not kind:
        out.append(Finding("no-type", "no `type`: choose one (e to edit)"))
    elif str(kind) not in facts.types:
        fix = _closest(str(kind), facts.types)
        out.append(
            Finding(
                "type",
                f"type {kind!r} is not in the conventions"
                + (f"; did you mean {fix!r}?" if fix else ": choose one (e to edit)"),
                {rel: {"type": fix}} if fix else {},
            )
        )
    tags = as_tags(meta.get("tags"))
    bad = [t for t in tags if not KEBAB.match(t)]
    if bad:
        good = {t: preferred.get(tag_key(t), kebab(t)) for t in bad}
        fixed = list(dict.fromkeys(good[t] if t in bad else t for t in tags if kebab(t)))
        out.append(
            Finding(
                "tag",
                "tags not in kebab-case: " + ", ".join(f"{t} → {good[t]}" for t in bad),
                {rel: {"tags": fixed}},
            )
        )
    out.extend(_owner(rel, meta, facts))
    return out


def _owner(rel: str, meta: dict[str, Any], facts: VaultFacts) -> list[Finding]:
    """`project` / `area` against the folder, as `validate_draft` checks a proposal."""
    parts = rel.split("/")
    project, area = meta.get("project"), meta.get("area")
    if parts[0] in ("Projects", "Areas") and len(parts) > 2:
        key, other = ("project", "area") if parts[0] == "Projects" else ("area", "project")
        expected = parts[1].lower()
        have, extra = meta.get(key), meta.get(other)
        if have == expected and not extra:
            return []
        changes: dict[str, Any] = {}
        said = []
        if have != expected:
            changes[key] = expected
            said.append(
                f"{key} {have!r} should be {expected!r} (the folder)"
                if have
                else f"no {key}; the folder says {expected!r}"
            )
        if extra:
            changes[other] = None
            said.append(f"a {parts[0][:-1].lower()} note must not set {other}")
        return [Finding(key, "; ".join(said), {rel: changes})]
    out = []
    if project and str(project) not in facts.projects:
        out.append(
            Finding("project", f"unknown project {project!r}: remove it?", {rel: {"project": None}})
        )
    if area and str(area) not in facts.areas:
        out.append(Finding("area", f"unknown area {area!r}: remove it?", {rel: {"area": None}}))
    return out


def tag_key(tag: str) -> str:
    """What spellings of one tag share: `home-lab`, `homelab` and `Home Lab` are one tag."""
    return re.sub(r"[^a-z0-9/]", "", tag.lower())


def preferred_tags(tags_by_note: dict[str, list[str]]) -> dict[str, str]:
    """The spelling to keep for each tag: the most used kebab-case one (the longer on a tie,
    so `how-to` over `howto`), or the kebab form of a tag only ever spelled wrong."""
    uses: Counter[str] = Counter(t for tags in tags_by_note.values() for t in set(tags))
    groups: dict[str, set[str]] = defaultdict(set)
    for tag in uses:
        groups[tag_key(tag)].add(tag)
    return {
        key: max(group, key=lambda t: (bool(KEBAB.match(t)), uses[t], len(t), t))
        if any(KEBAB.match(t) for t in group)
        else kebab(sorted(group)[0])
        for key, group in groups.items()
    }


def duplicate_tags(tags_by_note: dict[str, list[str]]) -> list[Finding]:
    """Tags spelled more than one way across the vault (`home-lab`, `homelab`). The fix renames
    every other kebab-case spelling to the preferred one, in every note that has it. Spellings
    that are not kebab-case (`Home Lab`) are each note's own tag finding, fixed to the same one."""
    uses: Counter[str] = Counter(t for tags in tags_by_note.values() for t in set(tags))
    keep_for = preferred_tags(tags_by_note)
    out = []
    for key, keep in sorted(keep_for.items()):
        others = sorted(t for t in uses if tag_key(t) == key and t != keep and KEBAB.match(t))
        if not others:
            continue
        changes = {}
        for rel, tags in sorted(tags_by_note.items()):
            if any(t in others for t in tags):
                changes[rel] = {
                    "tags": list(dict.fromkeys(keep if t in others else t for t in tags))
                }
        out.append(
            Finding(
                "duplicate-tag",
                f"{', '.join(others)} → {keep}  "
                f"({len(changes)} note(s); {keep} is used {uses.get(keep, 0)}×)",
                changes,
            )
        )
    return out


# ---- the report ----------------------------------------------------------------------


def report(vault: Vault) -> Report:
    """Check the backlog. Scans the ledger first (it starts the ledger on a first run)."""
    with vault.inventory():
        return _report(vault)


def _report(vault: Vault) -> Report:
    ledger = Ledger.for_vault(vault)
    ledger.scan()
    backlog = set(ledger.paths(BACKLOG))
    audited = len(ledger.paths(AUDITED))
    states = ledger.states()
    facts = VaultFacts.from_vault(vault)
    notes: list[NoteFindings] = []
    tags_by_note: dict[str, list[str]] = {}
    read: dict[str, tuple[str, Any]] = {}
    for p in vault.iter_notes():
        rel = vault.rel(p)
        if "/" not in rel or rel.startswith("Inbox/"):
            continue
        read[rel] = vault.read_source(rel)
        if rel in states and not read[rel][1].parse_error:  # not in the ledger: Inbox's first
            tags_by_note[rel] = as_tags(read[rel][1].meta.get("tags"))
    preferred = preferred_tags(tags_by_note)
    for rel in sorted(backlog & set(read)):
        text, note = read[rel]
        if note.parse_error:
            notes.append(
                NoteFindings(
                    rel,
                    sha256(text),
                    {},
                    [
                        Finding(
                            "unreadable",
                            f"frontmatter can't be read ({note.parse_error}); fix it by hand "
                            "in Obsidian",
                        )
                    ],
                )
            )
            continue
        found = check_note(rel, note.meta, facts, preferred)
        if found:
            notes.append(NoteFindings(rel, sha256(text), note.meta, found))
    shas = {n.path: n.sha for n in notes}
    tags = duplicate_tags({r: t for r, t in tags_by_note.items() if t})
    for f in tags:  # a rename may touch notes with no other finding: remember their text too
        for rel in f.changes:
            shas.setdefault(rel, sha256(read[rel][0]))
    return Report(
        notes=notes,
        tags=tags,
        backlog=len(backlog),
        audited=audited,
        shas=shas,
        states={r: states[r] for r in shas},
        facts=facts,
        preferred=preferred,
        metas={r: read[r][1].meta for r in shas},
    )


# ---- fixing ------------------------------------------------------------------------


def merge(fixes: list[dict[str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """Several findings' changes as one change per note (later ones win on the same key)."""
    out: dict[str, dict[str, Any]] = {}
    for changes in fixes:
        for rel, change in changes.items():
            out.setdefault(rel, {}).update(change)
    return out


def apply(
    vault: Vault,
    changes: dict[str, dict[str, Any]],
    checked: Report,
    batch: str | None = None,
    *,
    progress: Callable[[int], None] | None = None,
) -> list[tuple[str, str | None]]:
    """Write approved fixes, one undo batch, frontmatter only and in place. A note changed since
    it was checked is refused (its text no longer matches the report). A backlog note becomes
    `audited`; a note the librarian already filed or vetted keeps its state (a tag rename can
    touch those too). Undo puts either back. Returns (path, error)."""
    batch = batch or "audit-" + time.strftime("%Y%m%d-%H%M%S")
    out: list[tuple[str, str | None]] = []
    for rel, change in changes.items():
        folder = rel.rsplit("/", 1)[0]
        state = checked.states.get(rel)
        how = AUDITED if state in (BACKLOG, AUDITED) else state
        if state == BACKLOG and not _settled(rel, change, checked):
            how = BACKLOG  # findings remain (a type still to choose): it stays in the backlog
        try:
            apply_change(
                vault,
                rel,
                folder,
                change,
                expected_sha=checked.shas[rel],
                batch=batch,
                ledger_how=how,
            )
            out.append((rel, None))
        except (ApplyError, KeyError, OSError) as exc:
            out.append(
                (
                    rel,
                    str(exc)
                    if not isinstance(exc, KeyError)
                    else "not checked by this audit; refresh",
                )
            )
        if progress:
            progress(len(out))
    return out


def _settled(rel: str, change: dict[str, Any], checked: Report) -> bool:
    """True if the note would have no findings left once `change` is written."""
    if checked.facts is None:
        return True
    meta = {k: v for k, v in {**checked.metas.get(rel, {}), **change}.items() if v is not None}
    return not check_note(rel, meta, checked.facts, checked.preferred)


def keep_as_is(vault: Vault, paths: list[str]) -> None:
    """Mark notes reviewed without a change: bookkeeping in `.librarian/`, notes are untouched."""
    ledger = Ledger.for_vault(vault)
    ledger.scan()  # a first scan would otherwise baseline the note again
    for rel in paths:
        ledger.record(rel, AUDITED)
