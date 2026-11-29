"""What Ollama has loaded now and which installed chat models would fit, for the home screen.

Two cheap local calls (`/api/ps`, `/api/tags`) with a short timeout. The fit is an estimate from
what was measured on the reference machine (see `hardware.py`), in GiB as Ollama and nvidia-smi
report them: a model needs about its file size plus 2.5 GiB at a 16k context (qwen3:8b: 4.9 on disk,
7.4 in VRAM), and about 1 GiB of the card goes to the desktop. By that rule qwen3:14b (8.6 on disk)
does not fit a 12 GiB card, which matches the measurement (it spilled to the CPU).
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

import httpx

from vault_librarian.hardware import GB, Gpu

CONTEXT_GB_AT_16K = 2.5  # KV cache and buffers on top of the weights, measured at num_ctx 16384
DESKTOP_GB = 1.0  # what the compositor and other apps keep on the card
EMBED_FAMILIES = {"bert", "nomic-bert"}

Fit = Literal["fits", "tight", "no", "?"]


@dataclass
class Loaded:
    name: str
    vram_gb: float
    expires: datetime | None


@dataclass
class Installed:
    name: str
    size_gb: float
    params: str
    fit: Fit
    best_eval: int | None  # best exact-folder % in saved eval runs, if any
    current: bool  # the configured chat model


@dataclass
class ModelStatus:
    loaded: list[Loaded] = field(default_factory=list)
    installed: list[Installed] = field(default_factory=list)
    error: str | None = None


def fit(size_gb: float, gpus: list[Gpu], num_ctx: int) -> Fit:
    if not gpus:
        return "?"
    usable = max(g.total_gb for g in gpus) - DESKTOP_GB
    need = size_gb + CONTEXT_GB_AT_16K * num_ctx / 16384
    if need <= usable - 1:
        return "fits"
    return "tight" if need <= usable else "no"


def _get(url: str) -> dict[str, Any]:
    r = httpx.get(url, timeout=2)
    r.raise_for_status()
    return r.json()


def model_status(
    url: str,
    chat_model: str,
    num_ctx: int,
    gpus: list[Gpu],
    best_eval: dict[str, int],
    get: Callable[[str], dict[str, Any]] = _get,
) -> ModelStatus:
    try:
        ps, tags = get(f"{url}/api/ps"), get(f"{url}/api/tags")
    except Exception as exc:  # Ollama down or slow: say so, never fail home
        return ModelStatus(error=f"{type(exc).__name__}")
    loaded = []
    for m in ps.get("models") or []:
        try:
            expires = datetime.fromisoformat(m["expires_at"]).replace(tzinfo=None)
        except (KeyError, TypeError, ValueError):
            expires = None
        loaded.append(Loaded(m.get("name", "?"), round(m.get("size_vram", 0) / GB, 1), expires))
    installed = []
    for m in tags.get("models") or []:
        name, details = m.get("name", "?"), m.get("details") or {}
        if details.get("family") in EMBED_FAMILIES or "embed" in name:
            continue  # chat models only
        size = round(m.get("size", 0) / GB, 1)
        installed.append(
            Installed(
                name=name,
                size_gb=size,
                params=str(details.get("parameter_size") or ""),
                fit=fit(size, gpus, num_ctx),
                best_eval=best_eval.get(name),
                current=name == chat_model or name.split(":")[0] == chat_model,
            )
        )
    installed.sort(key=lambda i: (not i.current, i.fit != "fits", -(i.best_eval or 0), i.size_gb))
    return ModelStatus(loaded, installed)
