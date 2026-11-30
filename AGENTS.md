# vault-librarian

LangGraph agent that files and links notes in an Obsidian vault, with human approval and undo.
User-facing docs: `README.md`.

## Hard rules
- Never write to a real vault from tests or experiments. Use `tests/fixtures/vault/` or a temporary copy.
- Only the `apply` node (`writer.py`) may write, only after approval, always with an undo-log entry first.
- Never rewrite note bodies: frontmatter, location and an appended `## Related` list only.
- Private folders (`LIBRARIAN_PRIVATE_FOLDERS`) and the default excludes are never read, indexed or sent.
- The agent reads its rules from the vault's conventions doc at runtime; do not duplicate them in code.
- Nothing personal in the repo: vault paths and private folder names belong in the user's
  `.env` or `~/.config/vault-librarian/.env`.

## Releases
- The version lives only in `src/vault_librarian/__init__.py`. Note user-facing changes under
  **Unreleased** in `CHANGELOG.md`. Release steps, version rules and dependency ranges: `RELEASING.md`.
- Upgrades run over existing `.librarian/` state: never rename or drop a field old records have, and never
  make an earlier change impossible to undo.
- Runtime dependencies keep a tested floor and a ceiling below the next major (installed copies ignore
  `uv.lock`).

## Commands
`uv sync` · `uv run pytest` · `uv run ruff check` · `uv run ruff format` · `uv run basedpyright` ·
`uv run librarian --help`

## Types
`basedpyright` (standard mode) runs in CI. Errors that existed when it was added are recorded in
`.basedpyright/baseline.json`; new code must add none. After fixing baselined errors, shrink the baseline
with `uv run basedpyright --writebaseline`. Never grow it to get a change through.

## Python
3.13 via uv. Check langgraph/langchain wheels before moving to a newer Python.
