from __future__ import annotations

import os
import platform
import subprocess
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any


@dataclass(frozen=True)
class HardwareLimits:
    """Dynamically computed OS and hardware safety limits for local F5-TTS synthesis and training."""

    os_name: str
    os_version: str
    arch: str
    chip: str
    cpu_cores: int
    accelerator: str  # "mps" | "cuda" | "cpu"
    memory_gb: float
    memory_kind: str  # "unified" | "vram" | "ram"
    tier: str  # "compact" | "standard" | "pro" | "ultra" | "cpu"

    ideal_min_ref_sec: float
    ideal_max_ref_sec: float
    max_safe_ref_sec: float
    max_safe_edit_sec: float
    max_snippet_sec: float
    max_lora_steps: int
    recommended_lora_rank: int
    recommended_lora_steps: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_hardware_limits(
    *,
    os_name: str,
    os_version: str,
    arch: str,
    chip: str,
    cpu_cores: int,
    accelerator: str,
    memory_gb: float,
    memory_kind: str,
    max_ref_override: float | None = None,
) -> HardwareLimits:
    """Pure function mapping detected OS/hardware capabilities to safe F5-TTS operating bounds.

    F5-TTS DiT self-attention memory scales quadratically with (ref_duration + gen_duration).
    Unified memory systems (Apple Silicon MPS) share memory with macOS and desktop apps, so
    their safe limits scale conservatively with total installed RAM.
    """
    ideal_min = 6.0
    ideal_max = 12.0

    if accelerator == "mps":
        if memory_gb <= 10.0:
            tier = "compact"
            max_ref = 12.0
            max_edit = 22.0
            max_snip = 10.5
            max_steps = 80
            rec_rank = 4
            rec_steps = 40
        elif memory_gb <= 20.0:
            tier = "standard"
            max_ref = 18.0
            max_edit = 38.0
            max_snip = 12.5
            max_steps = 150
            rec_rank = 8
            rec_steps = 60
        elif memory_gb <= 36.0:
            tier = "pro"
            max_ref = 24.0
            max_edit = 55.0
            max_snip = 15.0
            max_steps = 250
            rec_rank = 8
            rec_steps = 80
        else:
            tier = "ultra"
            max_ref = 30.0
            max_edit = 75.0
            max_snip = 15.0
            max_steps = 400
            rec_rank = 16
            rec_steps = 100
    elif accelerator == "cuda":
        if memory_gb < 8.0:
            tier = "compact"
            max_ref = 14.0
            max_edit = 25.0
            max_snip = 11.0
            max_steps = 100
            rec_rank = 4
            rec_steps = 50
        elif memory_gb <= 16.0:
            tier = "standard"
            max_ref = 20.0
            max_edit = 45.0
            max_snip = 13.5
            max_steps = 220
            rec_rank = 8
            rec_steps = 80
        else:
            tier = "ultra"
            max_ref = 30.0
            max_edit = 75.0
            max_snip = 15.0
            max_steps = 400
            rec_rank = 16
            rec_steps = 100
    else:
        tier = "cpu"
        if memory_gb <= 8.0:
            max_ref = 12.0
            max_edit = 20.0
            max_snip = 10.0
            max_steps = 60
            rec_rank = 4
            rec_steps = 30
        elif memory_gb <= 20.0:
            max_ref = 15.0
            max_edit = 30.0
            max_snip = 12.0
            max_steps = 100
            rec_rank = 4
            rec_steps = 40
        else:
            max_ref = 20.0
            max_edit = 40.0
            max_snip = 12.5
            max_steps = 150
            rec_rank = 8
            rec_steps = 60

    if max_ref_override is not None and max_ref_override >= 6.0:
        max_ref = round(min(45.0, max_ref_override), 1)

    return HardwareLimits(
        os_name=os_name,
        os_version=os_version,
        arch=arch,
        chip=chip,
        cpu_cores=max(1, cpu_cores),
        accelerator=accelerator,
        memory_gb=round(memory_gb, 1),
        memory_kind=memory_kind,
        tier=tier,
        ideal_min_ref_sec=ideal_min,
        ideal_max_ref_sec=ideal_max,
        max_safe_ref_sec=max_ref,
        max_safe_edit_sec=max_edit,
        max_snippet_sec=max_snip,
        max_lora_steps=max_steps,
        recommended_lora_rank=rec_rank,
        recommended_lora_steps=rec_steps,
    )


def _sysctl_str(key: str) -> str:
    try:
        out = subprocess.check_output(["sysctl", "-n", key], text=True, timeout=2, stderr=subprocess.DEVNULL)
        return out.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _detect_system_ram_gb() -> float:
    system = platform.system()
    if system == "Darwin":
        raw = _sysctl_str("hw.memsize")
        if raw.isdigit():
            return int(raw) / (1024**3)
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return (pages * page_size) / (1024**3)
    except (AttributeError, ValueError, OSError):
        pass
    return 16.0


def _detect_os_version() -> str:
    system = platform.system()
    if system == "Darwin":
        ver = platform.mac_ver()[0]
        if ver:
            return ver
        try:
            return subprocess.check_output(["sw_vers", "-productVersion"], text=True, timeout=2).strip()
        except (OSError, subprocess.SubprocessError):
            return platform.release()
    return platform.release()


def _detect_chip_name() -> str:
    system = platform.system()
    if system == "Darwin":
        brand = _sysctl_str("machdep.cpu.brand_string")
        if brand:
            return brand
    proc = platform.processor() or platform.machine()
    return proc or "Unknown CPU"


def _detect_accelerator(system_ram_gb: float) -> tuple[str, float, str, str | None]:
    """Return (accelerator, memory_gb, memory_kind, gpu_name)."""
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = float(props.total_memory) / (1024**3)
            return "cuda", vram_gb, "vram", str(props.name)
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps", system_ram_gb, "unified", None
    except (ImportError, RuntimeError, AttributeError):
        return (
            ("mps", system_ram_gb, "unified", None)
            if platform.system() == "Darwin" and platform.machine().lower() in ("arm64", "aarch64")
            else ("cpu", system_ram_gb, "ram", None)
        )

    if platform.system() == "Darwin" and platform.machine().lower() in ("arm64", "aarch64"):
        return "mps", system_ram_gb, "unified", None
    return "cpu", system_ram_gb, "ram", None


@lru_cache(maxsize=1)
def get_hardware_limits() -> HardwareLimits:
    """Detect current OS/hardware capabilities once per process and compute safe limits."""
    os_name = platform.system()
    os_version = _detect_os_version()
    arch = platform.machine()
    cpu_cores = os.cpu_count() or 4
    system_ram_gb = _detect_system_ram_gb()
    accelerator, mem_gb, mem_kind, gpu_name = _detect_accelerator(system_ram_gb)
    chip = gpu_name or _detect_chip_name()

    override_raw = (
        os.environ.get("VOICE_STUDIO_MAX_REF_SECONDS") or os.environ.get("VOICE_STUDIO_MAX_REF_SEC") or ""
    ).strip()
    override_val: float | None = None
    if override_raw:
        try:
            override_val = float(override_raw)
        except ValueError:
            override_val = None

    return compute_hardware_limits(
        os_name=os_name,
        os_version=os_version,
        arch=arch,
        chip=chip,
        cpu_cores=cpu_cores,
        accelerator=accelerator,
        memory_gb=mem_gb,
        memory_kind=mem_kind,
        max_ref_override=override_val,
    )
