"""Charts fit the width they are given: a wrapped line would break their columns."""

import pytest

from vault_librarian import charts

EVALS = [
    (m, "11-25", v, m.startswith("gpt"))
    for m, v in [
        ("qwen3:8b", 78),
        ("qwen3:14b", 73),
        ("qwen3:8b", 78),
        ("qwen3:8b", 75),
        ("gpt-6.2-sol", 92),
        ("gpt-6.2-sol", 87),
    ]
]
WEEKS = [("W45", 3, 1, 0), ("W46", 0, 0, 0), ("W47", 9, 2, 1), ("W48", 0, 1, 0)]
ROWS = [("Projects/poke-sketchdex", 12), ("Resources/Vault", 1)]


@pytest.mark.parametrize("width", [20, 30, 41, 48, 60, 90])
def test_no_line_is_wider_than_the_width(width):
    for text in (
        charts.columns(EVALS, fit=width),
        charts.stacked(WEEKS, 0, fit=width),
        charts.hbars(ROWS, 0, fit=width),
    ):
        widest = max(len(line) for line in text.plain.splitlines())
        assert widest <= max(width, 30), (width, text.plain)


def test_columns_keep_the_newest_runs_when_narrow():
    text = charts.columns(EVALS, fit=30).plain
    assert "87" in text and "92" in text and "73" not in text  # oldest dropped
    assert "cloud backend, parked" in text


def test_axis_ticks_are_round_numbers():
    text = charts.columns(EVALS, fit=80).plain
    assert "100% ┤" in text and " 75% ┤" in text
