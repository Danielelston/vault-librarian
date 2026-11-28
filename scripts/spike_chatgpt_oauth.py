"""Spike: can the ChatGPT-OAuth backend do what the agent needs?

Run with the dependency added for this run only (pyproject stays local-only until the gate passes):

    uv run --with langchain-openai python scripts/spike_chatgpt_oauth.py login [--device]
    uv run --with langchain-openai python scripts/spike_chatgpt_oauth.py check [--model NAME]

Sends only the synthetic text below, never vault content. Tokens go to the separate store
`~/.langchain/chatgpt-auth.json`, not the Codex CLI's `~/.codex/auth.json`.
"""

import argparse
import sys
import time

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

from vault_librarian.schemas import ProposalDraft

NOTE = """Title: Tune ZFS ARC on node2
Body: node2 swaps under load. Capped zfs_arc_max at 8 GiB in /etc/modprobe.d/zfs.conf,
ran update-initramfs -u and rebooted. Swap use is now near zero."""

FOLDERS = ["Areas/Homelab/Proxmox", "Areas/Career", "Resources/Vault", "Projects/garden/Design"]


@tool
def list_notes(folder: str) -> str:
    """List the notes in a vault folder."""
    return "Cluster overview.md\nStorage layout.md" if "Proxmox" in folder else "(empty)"


def step(name, fn):
    t = time.monotonic()
    try:
        out = fn()
    except Exception as e:  # report every failure, keep going
        print(f"FAIL {name} ({time.monotonic() - t:.1f}s): {type(e).__name__}: {e}")
        return False
    print(f"ok   {name} ({time.monotonic() - t:.1f}s): {out}")
    return True


def check(model_name: str) -> int:
    from langchain_openai.chat_models.codex import _ChatOpenAICodex

    model = _ChatOpenAICodex(model=model_name)
    system = SystemMessage("You file notes in an Obsidian vault. Folders: " + ", ".join(FOLDERS))
    ask = HumanMessage("Where does this note belong?\n\n" + NOTE)

    def plain():
        return model.invoke("Reply with the single word: pong").content

    def tool_call():
        ai = model.bind_tools([list_notes]).invoke(
            [system, HumanMessage("Call list_notes for Areas/Homelab/Proxmox before answering.")]
        )
        assert ai.tool_calls, f"no tool call; text was {ai.content!r}"
        return ai.tool_calls

    def structured():
        draft = model.with_structured_output(ProposalDraft).invoke([system, ask])
        assert isinstance(draft, ProposalDraft), type(draft)
        return draft.model_dump()

    results = [
        step("plain call", plain),
        step("tool call", tool_call),
        step("structured", structured),
    ]
    print("GATE PASS" if all(results) else "GATE FAIL")
    return 0 if all(results) else 1


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    login = sub.add_parser("login")
    login.add_argument("--device", action="store_true", help="device-code login (no local browser)")
    c = sub.add_parser("check")
    c.add_argument("--model", default="gpt-6.2-sol", help="the module docstring's example model")
    a = p.parse_args()
    if a.cmd == "login":
        from langchain_openai.chatgpt_oauth import login_chatgpt, login_chatgpt_device

        (login_chatgpt_device if a.device else login_chatgpt)()
        print("logged in; token saved to ~/.langchain/chatgpt-auth.json")
        return 0
    return check(a.model)


if __name__ == "__main__":
    sys.exit(main())
