# Changelog

What changed in each release of vault-librarian, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/) as described in [RELEASING.md](RELEASING.md).

Write entries for the people who use it: what they can now do, what behaves differently, and anything
they must do when they upgrade. Add to **Unreleased** as changes merge; a release renames it.

## [Unreleased]

### Fixed
- Current privacy exclusions now apply to saved proposals, parked notes and displayed history.
- Quitting finishes submitted Inbox decisions. Undo targets exactly the changes you confirmed.
- Interrupted model calls are reported as failures. Retry setup or a proposal with Ctrl+R,
  or restart interrupted proposals with `triage --batch ID --retry`.
- Parked notes made in place stay out of the queue. Inboxes larger than 200 notes are fully listed.

### Added
- Use ? for shortcuts and the left and right arrows to page through large queues. Home refreshes
  arrivals while preserving marks. Inbox and Audit show progress and Index identifies failed notes.
- `compact` previews old completed threads. Use `--apply` to remove intermediate checkpoints while
  preserving final outcomes and undo history.

### Changed
- Home, Audit, related links and search reuse directory listings or note data during a refresh.

## [0.1.0] - 2026-11-30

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
- Safety: exclusions (bare folder names anywhere, or vault-relative subtrees) always add to the
  mandatory defaults and match regardless of case; the conventions doc, search results and folder
  discovery all honour them. Apply and undo refuse symlinked paths, serialize writers, keep exact note
  bytes and permission modes, and retain the original version of every changed note in
  `.librarian/recovery/` so a save made during apply is never lost. Writer state is kept private.
- A torn final undo-log record no longer blocks undo of earlier changes; corruption elsewhere is
  reported with its line number and a repair route.
- [SECURITY.md](SECURITY.md) for private vulnerability reports, and a
  [safety audit](docs/audits/2026-11-30.md) with its findings and fixes.

### Known limitations
- Notes with CRLF or mixed line endings, ACLs, extended attributes, special mode bits or another
  owner are refused for manual handling. On macOS, ACLs are not checked.
- Retained versions and the undo log's full-text copies grow until pruned by hand (see the README).
  Adding an exclusion does not erase text already in `.librarian/` state or backups.
- Durability assumes a local POSIX filesystem; network filesystems and sync services may differ.

[Unreleased]: https://github.com/Danielelston/vault-librarian/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/Danielelston/vault-librarian/releases/tag/v0.1.0
