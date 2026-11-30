# Releasing

How vault-librarian is versioned, released to [PyPI](https://pypi.org/project/vault-librarian/) and kept
installable. Releases are published by GitHub Actions (`.github/workflows/release.yml`) when a version tag
is pushed. PyPI's [trusted publishing](https://docs.pypi.org/trusted-publishers/) lets that workflow
publish without an API token: no PyPI secret exists anywhere.

## One-time setup

Done once, by the repo owner, before the first release.

1. **PyPI account.** Create one on [pypi.org](https://pypi.org) and turn on two-factor authentication.
2. **Pending publisher on PyPI.** Under *Your account > Publishing > Add a new pending publisher*:
   PyPI project `vault-librarian`, owner `Danielelston`, repository `vault-librarian`, workflow
   `release.yml`, environment `pypi`. The project is created on PyPI by the first publish.
3. **The same on TestPyPI** ([test.pypi.org](https://test.pypi.org), a separate account), with environment
   `testpypi`. Used for a dry run before the first real release.
4. **GitHub environments.** In the repo's *Settings > Environments*, create `pypi` and `testpypi`. On
   `pypi`, add yourself as a required reviewer and limit deployments to tags matching `v*`. Then a
   pushed tag waits for your click before anything is published.
5. **Required checks (optional).** Add the two *Dependency range* jobs to the `main` ruleset's required
   checks, next to *Tests and lint* and *TruffleHog*.

## Versions

Versions are `MAJOR.MINOR.PATCH` ([Semantic Versioning](https://semver.org/)). The version lives in one
place, `src/vault_librarian/__init__.py`; `pyproject.toml` reads it from there.

While the version is `0.x`:

- **Patch** (`0.1.1`): bug fixes only. Nothing a user relies on changes.
- **Minor** (`0.2.0`): new features, and any breaking change, called out under **Changed** or
  **Removed** in the changelog with what the user must do.

`1.0.0` means the commands, settings and state files below are stable, and later breaking changes need a
major version.

### What counts as breaking

Anything a user's setup or vault depends on:

- a command, flag or alias removed or renamed, or a default changed (`librarian`, `vlib`, `triage`, ...)
- a setting (`LIBRARIAN_*`) removed or renamed, or its meaning changed
- the conventions doc read differently (the parsed `type` and `status` rows)
- the vault's state folder, `.librarian/`: the undo log, ledger, activity logs, parking log, checkpoints
  and index. See below.
- what the writer writes into notes (frontmatter keys, the `## Related` block)

### State files

People upgrade over a vault that already has a `.librarian/` folder, and its undo log is what makes
earlier changes reversible. So:

- A new release reads every state file an older release wrote. Add fields; never rename or remove one
  that old records have. Readers skip records they do not understand rather than failing.
- If a format must change, the new release migrates the old file in place, after writing a backup next
  to it, and the changelog says so.
- Never let an upgrade make an earlier change impossible to undo.

## Dependencies

An installed copy (`uv tool install`, `pipx`, `pip`) does **not** use `uv.lock`: it resolves the newest
versions that `pyproject.toml` allows. `uv.lock` only pins the development environment and CI's main job.
So the ranges in `pyproject.toml` are what users actually get.

- Every runtime dependency has a **floor** that is tested and a **ceiling** below its next major version.
- CI's *Dependency range* jobs build the wheel and run the tests at both ends of every range:
  `lowest-direct` (each floor) and `highest` (the newest allowed). They run on every pull request and
  every Monday, so a dependency release that breaks an installed copy shows up within a week.
- **When the Monday run fails** on `highest`: fix the code or lower the ceiling to exclude the bad
  version, and release a patch so new installs stop resolving to it.
- **Raising a ceiling** (a new major of LangGraph, LangChain or Textual, say): raise it in a pull
  request, let both jobs pass, and say so in the changelog.
- **Raising a floor**: when the code starts using something newer. The `lowest-direct` job fails when
  a floor is too low; that is how it is found.
- **Python**: `requires-python` is `>=3.13,<3.14`. Widen it only once every dependency ships wheels for
  the new version and the tests pass on it.

## Making a release

1. **Changelog.** In `CHANGELOG.md`, rename **Unreleased** to the new version and today's date
   (`## [0.2.0] - 2027-01-15`), add an empty **Unreleased** above it, and update the compare links at
   the bottom. Read it as a user would: does it say what they must do?
2. **Version.** Set `__version__` in `src/vault_librarian/__init__.py`.
3. **Pull request.** Commit both as `release: 0.2.0`, open a pull request, merge it when CI is green.
4. **Tag** the merge commit on `main` and push the tag:

   ```bash
   git switch main && git pull
   git tag -a v0.2.0 -m "vault-librarian 0.2.0"
   git push origin v0.2.0
   ```

5. **Approve** the `pypi` deployment when the Release workflow asks. Before publishing, the workflow
   runs ruff and the tests, checks that the tag, `__version__` and the changelog agree, builds, and
   installs the wheel in a clean environment to run `vlib version`. Then it publishes to PyPI and
   creates a GitHub release whose notes are the changelog section.
6. **Check** the result from a clean machine or container:

   ```bash
   uv tool install vault-librarian==0.2.0 && vlib version
   ```

### The first release

Before tagging `v0.1.0`, do a dry run on TestPyPI: *Actions > Release > Run workflow* on `main`. It runs
the same checks and publishes to TestPyPI only. A version can be uploaded to TestPyPI once, so for a
second dry run set a pre-release version first (`0.1.0rc1`). Install it to check:

```bash
uv tool install --index https://test.pypi.org/simple/ --index-strategy unsafe-best-match vault-librarian
```

After `0.1.0` is on PyPI, change the README's Quick start step 1 to `uv tool install vault-librarian`
(cloning stays the way to work on the code), and give `chatgpt`, the parked backend's optional extra, a
note that it is unsupported in releases.

## When something goes wrong

- **The workflow fails before publishing** (tests, a version mismatch, the build): nothing was published.
  Fix it on `main`, then move the tag: `git tag -d v0.2.0 && git push origin :v0.2.0`, and tag again.
- **A broken release is on PyPI**: a version can never be replaced or re-uploaded, even after deleting
  it. Release a fixed patch version. Then *yank* the broken one on PyPI (*Manage > Releases > Options >
  Yank*), with a reason: installs stop choosing it unless they ask for that exact version. Say so in the
  changelog.
- **A release leaked something it should not have**: yank it, delete it on PyPI, rotate anything secret,
  and release a clean version. PyPI mirrors may keep a copy, so treat it as public.
