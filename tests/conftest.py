import os

# Fail tests (instead of logging a warning) if a checkpoint holds a type LangGraph would not load.
# Must be set before langgraph is imported; pytest loads conftest first.
os.environ["LANGGRAPH_STRICT_MSGPACK"] = "true"
# Fix the headless renderer's palette before Rich or Textual is imported.
os.environ.pop("NO_COLOR", None)
os.environ["TERM"] = "xterm-256color"

import socket

import pytest

_real_connect = socket.socket.connect


@pytest.fixture(autouse=True)
def _isolated_settings(monkeypatch):
    """Tests never see the user's real config (and so never their real vault)."""
    from vault_librarian.config import Settings

    for name in list(os.environ):
        if name.startswith("LIBRARIAN_"):
            monkeypatch.delenv(name)
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    monkeypatch.setenv("LIBRARIAN_PRIVATE_FOLDERS", "Private")
    # Nor the machine's GPU: doctor's hardware probe runs nvidia-smi.
    monkeypatch.setattr("vault_librarian.doctor.detect_gpus", lambda: [])


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Tests never talk to Ollama or anything else: a connection attempt fails the test."""

    def refuse(self, address):
        raise AssertionError(f"test tried to open a network connection to {address}")

    monkeypatch.setattr(socket.socket, "connect", refuse)
