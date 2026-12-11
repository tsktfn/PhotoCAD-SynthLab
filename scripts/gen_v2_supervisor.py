"""Supervisor for scripts/generate_dataset_v2.py --full (resumable).

The first full run died natively (no Python traceback, bash exit 127) after 1,205 train renders and left its 10
ProcessPool workers orphaned. This wrapper:
  - runs the generator with CUDA_VISIBLE_DEVICES=0 (GPU 0 only), appending to outputs/v2/logs/generate_v2.log
  - logs the generator's working set / private bytes every 60 s (leak diagnosis)
  - on a non-zero exit kills ONLY that run's orphaned workers (command line contains spawn_main(parent_pid=<pid>)
    and restarts; the generator skips every finished sample via metadata.jsonl. At most 6 attempts.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(r"E:\PhotoCAD-SynthLab")
PY = ROOT / ".venv" / "Scripts" / "python.exe"
LOG = ROOT / "outputs" / "v2" / "logs" / "generate_v2.log"
SUP_LOG = ROOT / "outputs" / "v2" / "logs" / "gen_v2_supervisor.log"


def ps(cmd: str) -> str:
    r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True, timeout=60)
    return (r.stdout or "").strip()


def note(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with SUP_LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def sample_mem(pid: int, stop: threading.Event) -> None:
    while not stop.wait(60):
        out = ps(f"$p = Get-Process -Id {pid} -ErrorAction SilentlyContinue; if ($p) {{ '{{0}} {{1}}' -f [int]($p.WorkingSet64/1MB), [int]($p.PrivateMemorySize64/1MB) }}")
        if out:
            ws, pv = out.split()
            note(f"generator pid {pid}: working_set={ws} MiB private={pv} MiB")


def kill_orphans(pid: int) -> None:
    ids = ps(f"(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object {{ $_.CommandLine -like '*spawn_main(parent_pid={pid},*' }}).ProcessId -join ','")
    if ids:
        note(f"killing orphaned workers of {pid}: {ids}")
        ps(f"Stop-Process -Id {ids} -Force -Confirm:$false")


def main() -> int:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", CUDA_DEVICE_ORDER="PCI_BUS_ID", PYTHONUNBUFFERED="1")
    for attempt in range(1, 7):
        with LOG.open("a", encoding="utf-8") as fh:
            fh.write(f"\n##### supervisor attempt {attempt} {time.strftime('%Y-%m-%d %H:%M:%S')} #####\n")
            fh.flush()
            p = subprocess.Popen([str(PY), str(ROOT / "scripts" / "generate_dataset_v2.py"), "--full", "--workers", "10"],
                                 cwd=str(ROOT), env=env, stdout=fh, stderr=subprocess.STDOUT)
        # the venv python.exe is a launcher; the real interpreter (parent of the pool workers) is its child
        gen_pid = p.pid
        for _ in range(30):
            child = ps(f"(Get-CimInstance Win32_Process -Filter \"ParentProcessId={p.pid} AND Name='python.exe'\" | Select-Object -First 1).ProcessId")
            if child:
                gen_pid = int(child)
                break
            time.sleep(1)
        note(f"attempt {attempt}: launcher pid {p.pid}, interpreter pid {gen_pid}")
        stop = threading.Event()
        th = threading.Thread(target=sample_mem, args=(gen_pid, stop), daemon=True)
        th.start()
        rc = p.wait()
        stop.set()
        note(f"attempt {attempt}: generator exit code {rc} (0x{rc & 0xFFFFFFFF:08X})")
        if rc == 0:
            return 0
        time.sleep(2)
        kill_orphans(gen_pid)
        if gen_pid != p.pid:
            kill_orphans(p.pid)
        time.sleep(3)
    return 1


if __name__ == "__main__":
    sys.exit(main())
