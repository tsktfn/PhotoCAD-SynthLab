"""Run a SynthLab command on GPU 0 inside the machine-wide heavy lock ``gpu0_train``.

    .venv\\Scripts\\python.exe tools\\gpu0_locked.py [--label L] [--wait S] -- <script.py> [args...]

* forces CUDA_VISIBLE_DEVICES=0 / CUDA_DEVICE_ORDER=PCI_BUS_ID (GPU 1 is never visible to the child)
* the lock is the read-only PhotoCAD-Core script run by the zipper-cad interpreter with ``-B`` and
  PYTHONDONTWRITEBYTECODE=1 (nothing is written into PhotoCAD-Core or that environment); lock files live
  in E:\\DWG-2D-3D-cache\\heavy_locks as required by the machine-wide protocol
* the child is SynthLab's own venv interpreter with ``-E -u`` so the Core PYTHONPATH does not leak in
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(r"E:\PhotoCAD-SynthLab")
VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"
ZC_PY = r"E:\DWG-2D-3D-photo-lab\实验\2026-11-28-V15相机修正与同模型闭环\envs\zipper-cad\Scripts\python.exe"
CORE = r"E:\PhotoCAD-Core"
LOCK_DIR = r"E:\DWG-2D-3D-cache\heavy_locks"
RESOURCE = "gpu0_train"


def main() -> int:
    argv = sys.argv[1:]
    if "--" not in argv:
        print(__doc__)
        return 2
    cut = argv.index("--")
    opts, cmd = argv[:cut], argv[cut + 1:]
    label = opts[opts.index("--label") + 1] if "--label" in opts else "synthlab_aoi_v1"
    wait = opts[opts.index("--wait") + 1] if "--wait" in opts else "7200"
    child = [str(VENV_PY), "-E", "-u", *cmd]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", CUDA_DEVICE_ORDER="PCI_BUS_ID", PYTHONPATH=CORE,
               PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", HF_HOME=str(ROOT / ".hf_cache"))
    full = [ZC_PY, "-B", "-m", "runtime.ops.heavy_lock", "--lock-dir", LOCK_DIR, "--resource", RESOURCE,
            "--label", label, "--wait", wait, "--", *child]
    print(f"[gpu0_locked] resource={RESOURCE} label={label} wait={wait}s CUDA_VISIBLE_DEVICES=0 :: {' '.join(cmd)}", flush=True)
    return subprocess.call(full, env=env, cwd=str(ROOT))


if __name__ == "__main__":
    raise SystemExit(main())
