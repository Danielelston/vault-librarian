"""`librarian survey`: draft a conventions doc from what a vault already contains. Read-only.

The librarian follows the vault's own conventions doc. A vault that has none gets a starting point
here: the folder tree, and the `type`, `status` and tag values already in use, in the table format
`schemas.VaultFacts` reads. The output is printed, never written: the user reviews it, adds the
rules only they know, and saves it to the conventions path themselves.
"""

import re
from collections import Counter
from datetime import date

from vault_librarian.schemas import FALLBACK_STATUSES
from vault_librarian.vault import CONVENTION_FILES, INBOX, Vault
from vault_librarian.writer import as_tags

TREE_DEPTH = 2
MAX_TAGS = 25
# Values the conventions parser can read back; anything else is listed for the user to rename.
PARSEABLE = re.compile(r"^[a-z0-9-]+$")


def _ticks(values) -> str:
    return ", ".join(f"`{v}`" for v in values)


def survey(vault: Vault, today: date | None = None) -> str:
    folders: Counter[str] = Counter()
    types: Counter[str] = Counter()
    statuses: Counter[str] = Counter()
    tags: Counter[str] = Counter()
    unparsed = untyped = total = 0
    for p in vault.iter_notes():
        rel = vault.rel(p)
        parts = rel.split("/")[:-1]
        total += 1
        for depth in range(1, min(len(parts), TREE_DEPTH) + 1):  # a note counts at every level
            folders["/".join(parts[:depth])] += 1
        if parts and parts[0] == INBOX:
            continue
        note = vault.read_note(rel)
        if note.parse_error:
            unparsed += 1
            continue
        kind, status = note.meta.get("type"), note.meta.get("status")
        if isinstance(kind, str) and kind:
            types[kind] += 1
        else:
            untyped += 1
        if isinstance(status, str) and status:
            statuses[status] += 1
        tags.update(as_tags(note.meta.get("tags")))

    top = sorted({f.split("/")[0] for f in folders})
    good_types = [t for t, _ in types.most_common() if PARSEABLE.match(t)]
    odd_types = [t for t in types if not PARSEABLE.match(t)]
    good_statuses = [s for s, _ in statuses.most_common() if PARSEABLE.match(s)]
    stamp = (today or date.today()).isoformat()
    type_values = _ticks(good_types) or "`note`"
    status_values = _ticks([*good_statuses, *sorted(FALLBACK_STATUSES - set(good_statuses))])
    tag_values = _ticks(t for t, _ in tags.most_common(MAX_TAGS)) or "(none yet)"

    lines = [
        "---",
        "type: reference",
        "---",
        "# Vault conventions",
        "",
        f"Drafted by `librarian survey` on {stamp} from {total} notes. **Review it before use**:",
        "the librarian follows this file. Delete values you no longer want, add the rules only you",
        f"know, and save it as `{CONVENTION_FILES[0]}` in the vault.",
        "",
        "## Layout",
        "",
        "Notes per folder, counting subfolders (two levels). Say what each top-level folder holds:",
        "",
    ]
    for folder in sorted(folders):
        depth = folder.count("/")
        name = folder.split("/")[-1]
        lines.append(
            f"{'  ' * depth}- `{name}/` ({folders[folder]})"
            + ("  : TODO what goes here" if depth == 0 else "")
        )
    # Archive is often empty or missing in a young vault, so three of the four will do.
    para = len({"Projects", "Areas", "Resources", "Archive"} & set(top)) >= 3
    lines += [
        "",
        "This looks like a PARA vault (Projects, Areas, Resources, Archive)."
        if para
        else "This is not a PARA vault. Filing still works (the librarian learns folders from the "
        "vault), but `project`/`area` checks only apply under `Projects/` and `Areas/`.",
        "",
        "## Properties",
        "",
        "| Property | Meaning | Values |",
        "|---|---|---|",
        f"| `type` | what kind of note it is | short, lowercase. In use: {type_values} |",
        f"| `status` | where it stands | for new notes prefer {status_values} |",
    ]
    if "Projects" in top:
        lines.append("| `project` | which project | the folder name under `Projects/`, lowercase |")
    if "Areas" in top:
        lines.append(
            "| `area` | which area of responsibility | the folder name under `Areas/`, lowercase |"
        )
    lines.append(f"| `tags` | topics | lowercase kebab-case, few. Most used: {tag_values} |")
    lines += ["", "## Filing rules", "", "- TODO: anything the folder names don't make obvious."]
    notes = []
    if odd_types:
        notes.append(
            f"`type` values the librarian cannot read (use lowercase-kebab): {_ticks(odd_types)}"
        )
    if untyped:
        notes.append(f"{untyped} filed notes have no `type`.")
    if unparsed:
        notes.append(f"{unparsed} notes have frontmatter that does not parse.")
    if INBOX not in top:
        notes.append(f"There is no `{INBOX}/` folder: the librarian files notes from `{INBOX}/`.")
    if notes:
        lines += ["", "## Found while surveying", "", *(f"- {n}" for n in notes)]
    return "\n".join(lines) + "\n"
