"""Fact-based checks on a proposal (the rule critic). No model judges anything here.

Measured: 2 flags in 119 notes, both fixed by the reconsider, none broken.
Used by v1 (a `check` node after `validate`) and by the v2 harness (`--critic rules`).
"""

from collections import Counter

from vault_librarian.schemas import FOLDER_DEPTH, ProposalDraft

MIN_PROFILE = 3  # rule 1 needs this many typed notes in the folder before it judges
NEIGHBOUR_MAJORITY = 3  # rule 2: this many of the nearest notes in one other folder
SINGLETON_TYPE = 1.5  # rule 1 skips types averaging this few notes per folder (index, follow-up)
SINGLETON_SPREAD = 3  # ...and spread over at least this many folders (a rare type is not one)


def _depth(folder: str) -> str:
    return "/".join(folder.strip("/").split("/")[:FOLDER_DEPTH])


def rule_problems(
    draft: ProposalDraft, profiles: dict[str, Counter[str]], neighbour_folders: list[str]
) -> tuple[list[str], str]:
    """The rule-based critic: objections backed by vault facts only, and the folder they point to.

    1. The proposed `type` is never used in the proposed folder (which has enough typed notes).
       Skipped for "singleton" types spread about one per folder over many folders (a
       project's index, a note's follow-up): their absence from a folder says nothing.
    2. Most of the nearest filed notes share one other folder, none is in the proposed one, and
       that folder is not a parent of it (a project root next to its Design folder is no evidence).
    """
    dest = _depth(draft.dest_folder)
    problems: list[str] = []
    counts = profiles.get(dest)
    if (
        counts
        and sum(counts.values()) >= MIN_PROFILE
        and draft.type not in counts
        and not _singleton(draft.type, profiles)
    ):
        used = ", ".join(f"`{k}` ({n})" for k, n in counts.most_common(3))
        homes = sorted(
            ((c[draft.type], f) for f, c in profiles.items() if c[draft.type]), reverse=True
        )[:3]
        where = ", ".join(f"`{f}` ({n})" for n, f in homes)
        problems.append(
            f"No note in `{dest}` has type `{draft.type}`; the notes there use {used}. "
            + (f"Notes of type `{draft.type}` are filed in {where}. " if where else "")
            + "Either the type or the folder is probably wrong."
        )
    near = Counter(_depth(f) for f in neighbour_folders)
    alternative = ""
    if near:
        top, n = near.most_common(1)[0]
        inside = sum(c for f, c in near.items() if f == dest or f.startswith(dest + "/"))
        parent = dest.startswith(top + "/")
        if n >= NEIGHBOUR_MAJORITY and top != dest and not inside and not parent:
            alternative = top
            problems.append(
                f"{n} of the {len(neighbour_folders)} most similar filed notes are in `{top}` "
                f"and none is in "
                f"`{dest}`. Check whether `{top}` fits better."
            )
    return problems, alternative


def _singleton(kind: str, profiles: dict[str, Counter[str]]) -> bool:
    per_folder = [c[kind] for c in profiles.values() if c[kind]]
    spread = len(per_folder) >= SINGLETON_SPREAD
    return spread and sum(per_folder) / len(per_folder) <= SINGLETON_TYPE
