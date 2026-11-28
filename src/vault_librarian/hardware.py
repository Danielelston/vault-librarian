"""Detect GPU memory and RAM, and suggest a local model for `librarian doctor`.

The suggestions come from what was measured on the reference machine (RTX 4070 Ti 12 GB, Ryzen 7
9800X3D, 60 GB RAM): `qwen3:8b` at a 16k context fills ~7.4 GB of VRAM and runs fully on the GPU;
`qwen3:14b` (~9.3 GB of weights) spills to the CPU there and is ~4x slower. Tiers below 8 GB and
above 14 GB are extrapolated, not measured, and say so.
"""

import os
import platform
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

GB = 1024**3


@dataclass(frozen=True)
class Gpu:
    name: str
    total_gb: float
    free_gb: float | None = None  # None when the driver does not report use
    unified: bool = False  # Apple silicon: GPU memory is system RAM


@dataclass(frozen=True)
class Suggestion:
    model: str
    num_ctx: int
    why: str
    tested: bool


def _run(cmd: list[str]) -> str | None:
    if not shutil.which(cmd[0]):
        return None
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=True)
    except (subprocess.SubprocessError, OSError):
        return None
    return out.stdout


def nvidia_gpus(run: Callable[[list[str]], str | None] = _run) -> list[Gpu]:
    out = run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used",
            "--format=csv,noheader,nounits",
        ]
    )
    gpus = []
    for line in (out or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            continue
        try:
            total, used = float(parts[1]) / 1024, float(parts[2]) / 1024
        except ValueError:
            continue
        gpus.append(Gpu(parts[0], round(total, 1), round(total - used, 1)))
    return gpus


def amd_gpus(drm: Path = Path("/sys/class/drm")) -> list[Gpu]:
    """AMD on Linux reports VRAM through sysfs; no tool needed."""
    gpus = []
    for total_file in sorted(drm.glob("card[0-9]*/device/mem_info_vram_total")):
        try:
            total = int(total_file.read_text()) / GB
            used_file = total_file.with_name("mem_info_vram_used")
            used = int(used_file.read_text()) / GB if used_file.is_file() else None
        except (OSError, ValueError):
            continue
        if total < 1:  # integrated GPUs report a small carve-out
            continue
        free = None if used is None else round(total - used, 1)
        gpus.append(Gpu(f"AMD GPU ({total_file.parent.parent.name})", round(total, 1), free))
    return gpus


def ram_gb() -> float | None:
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / GB, 1)
    except (ValueError, OSError, AttributeError):
        return None


def detect_gpus() -> list[Gpu]:
    gpus = nvidia_gpus() or amd_gpus()
    if not gpus and platform.system() == "Darwin" and platform.machine() == "arm64":
        ram = ram_gb()
        if ram:
            # macOS lets the GPU use roughly two thirds of unified memory by default.
            gpus = [Gpu("Apple silicon (unified memory)", ram, round(ram * 0.66, 1), True)]
    return gpus


def suggest(gpus: list[Gpu]) -> Suggestion:
    """A model and context for the largest GPU, by free memory (else total less 2 GB)."""
    if not gpus:
        return Suggestion(
            "qwen3:4b",
            8192,
            "no supported GPU found; a small model on the CPU works but is slow (minutes per note)",
            tested=False,
        )
    best = max(gpus, key=lambda g: g.total_gb)
    free = best.free_gb if best.free_gb is not None else best.total_gb - 2
    if free >= 14:
        return Suggestion(
            "qwen3:14b",
            16384,
            f"{free:.0f} GB free fits the 14B on the GPU; it matched the 8B on folder and beat "
            "it on `type` in the eval, but that run was CPU-offloaded",
            tested=False,
        )
    if free >= 8:
        return Suggestion(
            "qwen3:8b",
            16384,
            f"{free:.0f} GB free: the measured setup (7.4 GB loaded, fully on the GPU)",
            tested=True,
        )
    if free >= 6:
        return Suggestion(
            "qwen3:8b",
            8192,
            f"{free:.0f} GB free: the 8B fits with a smaller context; long notes may be cut",
            tested=False,
        )
    return Suggestion(
        "qwen3:4b",
        8192,
        f"{free:.0f} GB free is too little for the 8B; a 4B fits but will file less accurately",
        tested=False,
    )
