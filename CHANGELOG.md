# Changelog

What changed in each release of vault-librarian, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/) as described in [RELEASING.md](RELEASING.md).

Write entries for the people who use it: what they can now do, what behaves differently, and anything
they must do when they upgrade. Add to **Unreleased** as changes merge; a release renames it.

## [Unreleased]

### Added
- A [repository safety and quality audit](docs/audits/2026-11-30.md), with confirmed gaps, strengths,
  verification limits, and an offline reproduction script using temporary vaults.
- Offline security regression tests, private security reporting guidance, and recovery instructions.

### Changed
- Exclusions always add to mandatory defaults. Use folder names or vault-relative subtree paths
  without leading/trailing slashes, empty components, `.` or `..`.
- New changes retain original note versions and full text in private state for recovery. Storage
  grows until you reconcile and manually prune retained versions; see the README recovery guide.

### Fixed
- Enforce nested private subtrees, mandatory exclusions for every provider, guarded conventions,
  safe directory discovery, and current policy on stale search results. Purge excluded index rows
  before embedding work can fail.
- Harden apply and undo against symlinked paths and temporary files, serialize writers, retain
  recoverable source versions, preserve restrictive permission modes, and sync data and directories.
  New recovery metadata is additive; older undo records remain supported.
- Refuse CRLF/mixed-ending notes before changes, recover earlier undo history after a torn final
  record, and report complete/middle corruption with a repair route.
- Restore ledger state after resumed undo and refuse ACLs inherited at a destination.
- Match exclusions case- and Unicode-normalization-insensitively, so `private/x.md` cannot reach
  `Private/x.md` on a case-insensitive filesystem.
- Keep the parked log, eval results and cloud send logs private and refuse symlinks in their place.
- Apply no longer refuses every note on SELinux systems, or crashes on macOS, when checking ACLs.
- Make type-checker environment discovery explicit without expanding the error baseline.

## [0.1.0] - unreleased

The first release.

### Added
- Files new notes: notes in `Inbox/` and notes written straight into a folder get a proposed folder and
  frontmatter (`type`, `status`, `tags`, `project`/`area`), checked against facts from the vault.
- Related links: a local embedding index (Ollama, `nomic-embed-text`) offers similar notes as a
  `## Related` list; you keep the ones you want.
- Rules from the vault: the agent reads the vault's own conventions doc at runtime; `survey` drafts one.
- Approval and undo: nothing is written until approved; every change goes to an undo log first, and
  `undo` or the History page reverses a change, a batch or any set of changes.
- A terminal UI: home screen with charts, and Inbox, History, Index and Audit pages.
- Audit: checks notes that were in the vault before the librarian, and fixes their frontmatter with
  approval and undo.
- Private folders (`LIBRARIAN_PRIVATE_FOLDERS`) are never read, indexed or sent, even to the local model.
- `eval` scores the agent on notes already filed, to compare models and settings.
- An invented example vault in `examples/` to try it on.

[Unreleased]: https://github.com/Danielelston/vault-librarian/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/Danielelston/vault-librarian/releases/tag/v0.1.0
