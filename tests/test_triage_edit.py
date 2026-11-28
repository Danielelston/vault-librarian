"""The one-line edit at the triage prompt: `folder | type | tags | links`."""

from vault_librarian.triage import edit_defaults, format_edit, parse_edit

LINKS = [
    {
        "path": "Resources/Vault/Vault conventions.md",
        "reason": "rules",
        "link": "Vault conventions",
    },
    {"path": "Resources/Vault/note structure.md", "reason": "layout", "link": "note structure"},
]
DEFAULTS = ("Projects/alpha/Design", "design", ["vault", "idea"], [1, 2])


def test_defaults_show_the_tags_that_will_be_written_and_every_link():
    pending = {
        "draft": {"dest_folder": "X/Y", "type": "todo", "tags": ["todo", "new"]},
        "existing_tags": ["vault", "todo"],
        "links": LINKS,
    }
    assert edit_defaults(pending) == ("X/Y", "todo", ["vault", "todo", "new"], [1, 2])
    assert edit_defaults({"draft": None, "existing_tags": ["a"]}) == ("", "", ["a"], [])


def test_round_trip_of_the_default_line():
    line = format_edit(*DEFAULTS)
    assert line == "Projects/alpha/Design | design | vault, idea | 1,2"
    assert parse_edit(line, DEFAULTS, LINKS) == {
        "dest_folder": "Projects/alpha/Design",
        "type": "design",
        "tags": ["vault", "idea"],
        "related": [
            {"path": LINKS[0]["path"], "reason": "rules"},
            {"path": LINKS[1]["path"], "reason": "layout"},
        ],
    }
    assert format_edit("A/B", "idea", [], []) == "A/B | idea | "


def test_empty_parts_keep_the_default():
    edits = parse_edit("Resources/Vault", DEFAULTS, LINKS)
    assert edits["dest_folder"] == "Resources/Vault" and edits["type"] == "design"
    assert edits["tags"] == ["vault", "idea"] and len(edits["related"]) == 2
    assert parse_edit(" | todo | ", DEFAULTS, LINKS)["type"] == "todo"
    assert parse_edit("||a, b", DEFAULTS, LINKS)["tags"] == ["a", "b"]


def test_links_can_be_trimmed_or_removed():
    assert [r["path"] for r in parse_edit("|||2", DEFAULTS, LINKS)["related"]] == [LINKS[1]["path"]]
    assert parse_edit("||| -", DEFAULTS, LINKS)["related"] == []
    assert len(parse_edit("|||2, 1, 2", DEFAULTS, LINKS)["related"]) == 2  # duplicates collapse


def test_mistakes_are_explained_not_applied():
    assert "comma" in parse_edit("Resources/Vault, todo, vault,todo", DEFAULTS, LINKS)
    assert "space" in parse_edit("Resources/Vault | todo vault | x", DEFAULTS, LINKS)
    assert "too many" in parse_edit("a | b | c | d | e", DEFAULTS, LINKS)
    assert "link numbers" in parse_edit("|||first", DEFAULTS, LINKS)
    assert "numbered 3" in parse_edit("|||3", DEFAULTS, LINKS)
    assert "numbered 1" in parse_edit("|||1", DEFAULTS, [])
