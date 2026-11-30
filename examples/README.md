# Example vault

An invented [PARA](https://fortelabs.com/blog/para/) vault for trying vault-librarian without your own
notes, and the source of the screenshots in the main README. Everything in it is made up.

- `vault/` — the vault: `Projects/` (garden-planner, home-budget, kitchen-renovation), `Areas/` (Homelab,
  Garden, Health, Finances, Career), `Resources/` (Recipes, Reading, Photography, and `Vault/` with the
  conventions doc the agent reads), `Archive/`, a `Private/` folder, and a few notes waiting in `Inbox/`.
  Some older notes have missing properties on purpose, for the Audit page.
- `arrivals/` — notes that `scripts/media.py` drops into the Inbox and files over two weeks of made-up
  history, so the home screen's charts and the History page have something to show.

Try it on a copy, never in place:

```bash
cp -r examples/vault /tmp/example-vault
LIBRARIAN_VAULT_ROOT=/tmp/example-vault LIBRARIAN_PRIVATE_FOLDERS=Private uv run librarian
```

Or build the copy with its two weeks of history (no model needed for that part):

```bash
uv run python scripts/media.py demo /tmp/example-vault
```
