"""Home's model panel: what Ollama has loaded, which installed models fit, their best eval."""

from datetime import datetime

from vault_librarian.hardware import GB, Gpu
from vault_librarian.home import model_lines
from vault_librarian.models import fit, model_status

CARD = [Gpu("RTX 4070 Ti", 12.0, 10.4)]
PS = {
    "models": [
        {
            "name": "qwen3:8b",
            "size_vram": int(7.4 * GB),
            "expires_at": "2026-11-29T10:05:00.000000+00:00",
        }
    ]
}
TAGS = {
    "models": [
        {"name": "qwen3:14b", "size": int(8.6 * GB), "details": {"parameter_size": "14.8B"}},
        {
            "name": "nomic-embed-text:latest",
            "size": int(0.3 * GB),
            "details": {"family": "nomic-bert"},
        },
        {"name": "qwen3:8b", "size": int(4.9 * GB), "details": {"parameter_size": "8.2B"}},
        {"name": "qwen3:4b", "size": int(2.6 * GB), "details": {"parameter_size": "4.0B"}},
    ]
}


def fake_get(url):
    return PS if url.endswith("/api/ps") else TAGS


def test_fit_matches_what_was_measured_on_a_12gb_card():
    # Sizes in GiB as Ollama reports them.
    assert fit(4.9, CARD, 16384) == "fits"  # qwen3:8b ran fully on the GPU
    assert fit(8.6, CARD, 16384) == "no"  # qwen3:14b spilled to the CPU
    assert fit(4.9, [], 16384) == "?"


def test_status_lists_chat_models_current_first():
    s = model_status(
        "http://x", "qwen3:8b", 16384, CARD, {"qwen3:8b": 78, "qwen3:14b": 73}, get=fake_get
    )
    assert [m.name for m in s.loaded] == ["qwen3:8b"] and s.loaded[0].vram_gb == 7.4
    assert [(m.name, m.fit, m.best_eval) for m in s.installed] == [
        ("qwen3:8b", "fits", 78),
        ("qwen3:4b", "fits", None),
        ("qwen3:14b", "no", 73),
    ]
    assert s.installed[0].current and not s.installed[1].current


def test_ollama_down_is_reported_not_raised():
    def down(url):
        raise ConnectionError("refused")

    s = model_status("http://x", "qwen3:8b", 16384, CARD, {}, get=down)
    assert s.error == "ConnectionError"
    assert "not reachable" in model_lines(s, datetime(2026, 11, 29, 10)).plain


def test_panel_text():
    s = model_status("http://x", "qwen3:8b", 16384, CARD, {"qwen3:8b": 78}, get=fake_get)
    text = model_lines(s, datetime(2026, 11, 29, 10, 0)).plain
    assert "loaded  qwen3:8b  7.4 GB VRAM · unloads in 5m" in text
    assert "▸ qwen3:8b" in text and "✓ fits" in text and "✗ too big" in text and "78%" in text
    assert "nomic" not in text
