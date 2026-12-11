"""Strict GPU 0 binding guard and workspace isolation utilities.

Enforces CUDA_VISIBLE_DEVICES=0 (NVIDIA RTX PRO 6000 Blackwell) so GPU 1
(RTX 4060 Ti, reserved for desktop and Creo) is never touched.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

SYNTHLAB_ROOT = Path(r"E:\PhotoCAD-SynthLab").resolve()


def enforce_gpu0() -> None:
    """Force CUDA_VISIBLE_DEVICES=0 before importing Mitsuba/DrJit/PyTorch."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"


def assert_inside_synthlab(path: str | Path) -> Path:
    """Verify every output path stays strictly inside E:\\PhotoCAD-SynthLab."""
    resolved = Path(path).resolve()
    try:
        resolved.relative_to(SYNTHLAB_ROOT)
    except ValueError as exc:
        raise RuntimeError(
            f"Workspace isolation violation: {resolved} is outside {SYNTHLAB_ROOT}"
        ) from exc
    return resolved


def query_gpu0_memory_mib() -> tuple[int, int]:
    """Return (used_mib, total_mib) for physical GPU 0 via nvidia-smi."""
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--id=0",
            "--query-gpu=memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    used_s, total_s = [s.strip() for s in out.split(",")]
    return int(used_s), int(total_s)
