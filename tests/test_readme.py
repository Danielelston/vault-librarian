"""The README is also the PyPI project page, where links relative to the repo do not resolve."""

import re
from pathlib import Path

README = Path(__file__).parent.parent / "README.md"


def test_readme_links_are_absolute_or_anchors():
    targets = re.findall(r"\]\(([^)\s]+)\)", README.read_text(encoding="utf-8"))
    relative = [t for t in targets if not t.startswith(("https://", "http://", "#"))]
    assert not relative, f"use a full GitHub URL (PyPI shows this README): {relative}"
