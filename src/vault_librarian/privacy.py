"""Pre-send privacy gate for cloud providers.

Before a cloud run: refuse any target in an excluded folder, list what will leave the machine, and
ask. During the run: log every note whose body the model's tools read, since those cannot be listed
in advance. Local runs pass straight through.
"""

import time
from collections.abc import Callable, Iterable
from pathlib import Path

from vault_librarian.config import Settings
from vault_librarian.vault import CONVENTION_FILES, Vault, VaultPathError
from vault_librarian.writer import append_state, prepare_state_file

SEND_LOG_DIR = Path(".librarian/sent")  # in the working directory, never in the vault


class SendRefused(RuntimeError):
    """A cloud run was asked to send a note it must not send."""


class SendLog:
    """Append-only record of what one cloud run sent. Written as it goes, so a crash keeps it."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.reads: set[str] = set()
        prepare_state_file(path)  # private (0600 in a 0700 folder); links are refused

    def write(self, line: str) -> None:
        append_state(self.path, line)

    def read(self, note_path: str) -> None:
        """`on_read` hook for the tools: a note body the model asked for."""
        if note_path not in self.reads:
            self.reads.add(note_path)
            self.write(f"tool read_note: {note_path}")


def check_targets(vault: Vault, targets: Iterable[str]) -> list[str]:
    """The targets, or SendRefused naming every one that is excluded or outside the vault."""
    targets = list(targets)
    bad = []
    for t in targets:
        try:
            vault.resolve(t)
        except VaultPathError as exc:
            bad.append(f"{t} ({exc})")
    if bad:
        raise SendRefused("refusing to send to a cloud model:\n  " + "\n  ".join(bad))
    return targets


def describe(settings: Settings, targets: list[str], *, neighbours: bool) -> str:
    near = (
        "the 5 most similar filed notes as path and type"
        if neighbours
        else "no similar-note hint (index off)"
    )
    lines = [
        f"Cloud run: provider {settings.provider}, model {settings.chat_model}.",
        "This sends note content off this machine.",
        f"Excluded, never read or sent: {', '.join(settings.excludes)}",
        f"Notes to file, full body sent ({len(targets)}):",
        *(f"  - {t}" for t in targets),
        "Also sent with every note:",
        *(f"  - {c} (full text)" for c in CONVENTION_FILES),
        "  - folder names with their type counts; project, area, type and status names",
        f"  - {near}",
        "The model can also list folders (paths and frontmatter) and read other non-excluded",
        "notes with its tools. Those reads cannot be known in advance; each one is logged.",
    ]
    return "\n".join(lines)


def gate(
    settings: Settings,
    vault: Vault,
    targets: Iterable[str],
    *,
    neighbours: bool,
    yes: bool,
    echo: Callable[[str], None],
    confirm: Callable[[str], bool],
    log_dir: Path = SEND_LOG_DIR,
) -> SendLog | None:
    """None for a local run. For a cloud run: a SendLog once the user agrees, else SendRefused."""
    if not settings.cloud:
        return None
    targets = check_targets(vault, targets)
    check_targets(vault, CONVENTION_FILES)
    text = describe(settings, targets, neighbours=neighbours)
    echo(text)
    if not yes and not confirm(f"Send these {len(targets)} note(s) to {settings.provider}?"):
        raise SendRefused("not sent: declined")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    log = SendLog(log_dir / f"{stamp}-{settings.provider}.txt")
    log.write(text)
    log.write(f"approved: {'--yes' if yes else 'interactive'} at {stamp}\n")
    echo(f"send log: {log.path}")
    return log
