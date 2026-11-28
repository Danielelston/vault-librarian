"""Environment checks behind `librarian doctor`. Pure functions so they can be tested offline."""

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx

from vault_librarian.config import DEFAULT_EXCLUDES, Settings
from vault_librarian.hardware import Gpu, detect_gpus, ram_gb, suggest
from vault_librarian.vault import CONVENTION_FILES


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str
    required: bool = True


def _ollama_tags(url: str) -> list[str]:
    r = httpx.get(f"{url}/api/tags", timeout=3)
    r.raise_for_status()
    return [m["name"] for m in r.json().get("models", [])]


def _has(models: list[str], wanted: str) -> bool:
    """Exact match, or an untagged name (`nomic-embed-text`) matching any tag of that model."""
    return any(m == wanted or (":" not in wanted and m.split(":")[0] == wanted) for m in models)


def run_checks(
    settings: Settings,
    list_models: Callable[[str], list[str]] = _ollama_tags,
    env: dict[str, str] | None = None,
    gpus: Callable[[], list[Gpu]] | None = None,
) -> list[Check]:
    env = dict(os.environ) if env is None else env
    checks: list[Check] = []

    if settings.vault_root is None:
        checks.append(Check("vault root", False, "not set (LIBRARIAN_VAULT_ROOT)"))
    else:
        root = settings.vault_root.expanduser()
        checks.append(Check("vault root", root.is_dir(), str(root)))
        # The first doc holds the rules the agent parses; the layout doc is optional extra context.
        for i, rel in enumerate(CONVENTION_FILES):
            found = (root / rel).is_file()
            hint = "found" if found else "missing (run: librarian survey, then review and save it)"
            checks.append(Check(f"conventions: {rel}", found, hint, required=i == 0))
    private = settings.private_folders
    checks.append(
        Check(
            "private folders",
            all(p in settings.excludes for p in private),
            ", ".join(private) if private else "none set (optional: LIBRARIAN_PRIVATE_FOLDERS)",
            required=bool(private),
        )
    )

    ollama_needed = settings.provider == "ollama"
    if ollama_needed:
        checks.extend(hardware_checks(settings, (gpus or detect_gpus)()))
    try:
        models = list_models(settings.ollama_url)
        checks.append(Check("ollama reachable", True, f"{len(models)} model(s)", ollama_needed))
        wanted = (("chat", settings.ollama_model), ("embed", settings.ollama_embed_model))
        for label, name in wanted:
            present = _has(models, name)
            hint = "" if present else f" (run: ollama pull {name})"
            checks.append(
                Check(
                    f"ollama {label} model",
                    present,
                    f"{name}{hint}",
                    required=ollama_needed and label == "chat",
                )
            )
    except (httpx.HTTPError, OSError) as exc:
        checks.append(Check("ollama reachable", False, f"{type(exc).__name__}", ollama_needed))

    if settings.provider == "chatgpt":
        checks.extend(chatgpt_checks(settings))

    # The anthropic provider is set aside (pay-per-token): check its key only if selected.
    if settings.provider == "anthropic":
        has_key = bool(env.get("ANTHROPIC_API_KEY"))
        detail = "set" if has_key else "ANTHROPIC_API_KEY not set"
        checks.append(Check("anthropic key", has_key, detail))
    return checks


def hardware_checks(settings: Settings, gpus: list[Gpu], ram: float | None = None) -> list[Check]:
    """What the machine has and which model suits it. Advice only: never fails doctor."""
    ram = ram_gb() if ram is None else ram
    if gpus:
        found = "; ".join(
            f"{g.name} {g.total_gb:g} GB"
            + (f" ({g.free_gb:g} GB free)" if g.free_gb is not None and not g.unified else "")
            for g in gpus
        )
    else:
        found = "no NVIDIA, AMD or Apple GPU found"
    if ram:
        found += f"; RAM {ram:g} GB"
    tip = suggest(gpus)
    matches = settings.ollama_model == tip.model and settings.ollama_num_ctx <= tip.num_ctx
    detail = f"{tip.model}, num_ctx {tip.num_ctx}: {tip.why}"
    detail += "" if tip.tested else " (untested)"
    if not matches:
        detail += (
            f". Now: {settings.ollama_model}, num_ctx {settings.ollama_num_ctx}. To switch: "
            f"ollama pull {tip.model}, then LIBRARIAN_OLLAMA_MODEL={tip.model} "
            f"LIBRARIAN_OLLAMA_NUM_CTX={tip.num_ctx}"
        )
    return [
        Check("hardware", True, found, required=False),
        Check("suggested model", matches, detail, required=False),
    ]


def chatgpt_checks(
    settings: Settings, version: str | None = None, store: Path | None = None
) -> list[Check]:
    """Parked cloud backend: the extra is installed and a token is stored. No network call."""
    from vault_librarian import chatgpt

    version = chatgpt.version() if version is None else version
    store = chatgpt.TOKEN_STORE if store is None else store
    return [
        Check(
            "chatgpt backend",
            bool(version),
            f"langchain-openai {version} (PARKED: against OpenAI's Sign in with ChatGPT terms)"
            if version
            else chatgpt.INSTALL_HINT,
        ),
        Check(
            "chatgpt login",
            store.is_file(),
            str(store) if store.is_file() else f"{store} missing (run: librarian login-chatgpt)",
        ),
        Check("chatgpt model", True, settings.chatgpt_model, required=False),
        Check(
            "cloud excludes",
            all(e in settings.excludes for e in (*DEFAULT_EXCLUDES, *settings.private_folders)),
            ", ".join(settings.excludes),
        ),
    ]


def all_required_ok(checks: list[Check]) -> bool:
    return all(c.ok for c in checks if c.required)
