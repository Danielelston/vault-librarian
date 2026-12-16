# Upgrade fixtures

Generated with the application at commit `81d7d4c` on a temporary copy of
`tests/fixtures/vault`, using `FakeModel` and the `GOOD` draft in `test_approval.py`.

- `paused.sqlite.gz` contains the closed SQLite checkpoint database for batch `resume`,
  paused before approval of `Inbox/already tagged.md`.
- `filed.md` and `undo.jsonl` are the filed note and undo log from approving that draft.

Keep these original files when changing the checkpoint or undo formats.
