---
type: reference
tags: [vault]
created: 2025-01-04
---
# Vault conventions

How this vault is organised. The librarian reads this note before it files anything.

## Folders

| Folder | What goes there |
|---|---|
| `Inbox/` | anything new and unfiled; quick captures land here |
| `Projects/<name>/` | one folder per project with an end date; see [[note structure]] |
| `Areas/<name>/` | ongoing responsibilities with no end date: Homelab, Garden, Health, Finances, Career |
| `Resources/<topic>/` | reference material worth keeping: Recipes, Reading, Photography, Vault |
| `Archive/` | finished projects and retired notes, keeping their own folders |
| `Private/` | never read by tools |

## Properties

| Property | Meaning | Values |
|---|---|---|
| `type` | what kind of note it is | short, lowercase. In use: `index`, `design`, `how-to`, `reference`, `ops`, `log`, `idea`, `meeting`, `todo`, `recipe` |
| `project` | which project | the project's folder name, lowercase |
| `area` | which area | the area's folder name, lowercase |
| `status` | where it stands | for new notes prefer `draft`, `active`, `done`, `archived` |
| `tags` | cross-cutting topics | lowercase, kebab-case, few; no one-off tags |
| `created` | when it was written | `YYYY-MM-DD` |

## Rules
- A note belongs to one project **or** one area, never both.
- Recipes go in `Resources/Recipes/` with `type: recipe`, whatever they were written for.
- Meeting notes go in the project they were about, under `Meetings/`.
- Prefer an existing folder. A new folder needs a reason: three or more notes that belong together.
