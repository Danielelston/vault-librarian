"""The docs say what the code does. The README, `.env.example` and the code drifted apart twice
before these existed: settings missing from the table, commands missing from the list.

The README is also the PyPI project page, where links relative to the repo do not resolve."""

import re
from pathlib import Path

import typer.main

from vault_librarian.cli import app
from vault_librarian.config import Settings

ROOT = Path(__file__).parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
ENV_EXAMPLE = (ROOT / ".env.example").read_text(encoding="utf-8")


def setting_defaults() -> dict[str, object]:
    """Every setting as its environment variable, with its default."""
    return {
        f"LIBRARIAN_{name.upper()}": field.default for name, field in Settings.model_fields.items()
    }


def shown(default: object) -> str:
    """A default as it is written in an env file: comma lists, whole numbers without `.0`."""
    if isinstance(default, tuple):
        return ",".join(default)
    if isinstance(default, float) and default.is_integer():
        return str(int(default))
    return str(default)


def table(heading: str) -> list[list[str]]:
    """The rows of the first table after `heading`, as lists of cells (header row skipped)."""
    after = README.split(heading, 1)[1]
    lines = re.search(r"\n(\|.*\|\n)+", after).group(0).strip().splitlines()
    return [[c.strip() for c in line.strip("|").split("|")] for line in lines[2:]]


def test_readme_links_are_absolute_or_anchors():
    targets = re.findall(r"\]\(([^)\s]+)\)", README)
    relative = [t for t in targets if not t.startswith(("https://", "http://", "#"))]
    assert not relative, f"use a full GitHub URL (PyPI shows this README): {relative}"


def test_env_example_lists_every_setting_with_its_default():
    listed = dict(re.findall(r"^#? ?(LIBRARIAN_[A-Z_]+)=(.*)$", ENV_EXAMPLE, flags=re.M))
    defaults = setting_defaults()
    assert set(listed) == set(defaults), "settings in config.py vs .env.example differ"
    wrong = {
        k: (listed[k], shown(v))
        for k, v in defaults.items()
        if v not in (None, ()) and listed[k] != shown(v)
    }  # no default: an example value
    assert not wrong, f".env.example shows another default (listed, actual): {wrong}"


def test_readme_configuration_table_matches_the_settings():
    rows = {re.sub(r"`", "", r[0]): r[1] for r in table("## Configuration")}
    defaults = setting_defaults()
    assert set(rows) == set(defaults), "settings in config.py vs the README table differ"
    wrong = {}
    for name, cell in rows.items():
        written = re.fullmatch(r"`([^`]*)`", cell)
        if written and written.group(1) != shown(defaults[name]):
            wrong[name] = (written.group(1), shown(defaults[name]))
    assert not wrong, f"README shows another default (README, actual): {wrong}"


def test_readme_commands_table_matches_the_cli():
    command = typer.main.get_command(app)
    visible = {name: cmd for name, cmd in command.commands.items() if not cmd.hidden}
    rows = [r for r in table("All commands:") if r[0].startswith("`")]
    documented = {r[0].strip("`").split()[0]: r for r in rows}
    assert set(documented) == set(visible), "commands in the CLI vs the README table differ"
    for name, row in documented.items():  # every flag the table names exists on that command
        flags = {opt for p in visible[name].params for opt in p.opts}
        named = set(re.findall(r"`(--[a-z-]+)", " ".join(row)))
        assert named <= flags, f"{name}: README names {named - flags}, which it does not have"
