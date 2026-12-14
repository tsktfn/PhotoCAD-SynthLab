"""Blind exam: run the PhotoCAD-Core hardware photo route on every blind capture, one process per sample.

The solver sees one blind folder (six PNGs + capture_manifest.json) and an output folder, nothing else: no truth path
is passed, the process runs in the Core checkout with only that checkout on its path.

    <zipper-cad>/python.exe -B benchmarks/hardware_5families/run_exam.py [--core <checkout>] [--only B01 B02 ...]
        [--workers N]

Writes datasets/hardware_5families/exam/<Bxx>/ (the route's own result.json, overlay, spec, plan, part.step) and
exam/run_log.json (exit code, wall time, stderr tail per sample).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r"E:\PhotoCAD-SynthLab")
DATA = ROOT / "datasets" / "hardware_5families"
BLIND = DATA / "blind"
EXAM = DATA / "exam"
DEFAULT_CORE = Path(r"E:\PhotoCAD-Core-ykk-3families")
TIMEOUT_S = 1800

DRIVER = (
    "import sys\n"
    "from recipes.pulltab_photo_to_creo import coldstart as CS\n"
    "r = CS.run_hardware_photo_route(sys.argv[1], sys.argv[2])\n"
    "print('ROUTE_STATUS', r['status'], r.get('family'))\n"
)


def _inside(p: Path) -> Path:
    p = Path(os.path.abspath(p))                       # not resolve(): on Windows a missing path comes back as \\?\
    if os.path.normcase(os.path.commonpath([str(p), str(ROOT)])) != os.path.normcase(str(ROOT)):
        raise SystemExit(f"refusing to write outside {ROOT}: {p}")
    return p


def run_one(core: Path, blind_dir: Path, out_dir: Path) -> dict:
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} holds an earlier run: move the exam folder aside, results are never mixed")
    out_dir.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PHOTOCAD_ROOT")}
    env["PYTHONPATH"] = str(core)
    t0 = time.time()
    p = subprocess.run([sys.executable, "-B", "-c", DRIVER, str(blind_dir), str(out_dir)], cwd=str(core), env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=TIMEOUT_S)
    status = [ln for ln in p.stdout.splitlines() if ln.startswith("ROUTE_STATUS")]
    return {"blind_id": blind_dir.name, "exit_code": p.returncode, "seconds": round(time.time() - t0, 1),
            "status_line": status[-1] if status else None,
            "stderr_tail": [ln for ln in p.stderr.splitlines() if ln.strip()][-12:] if p.returncode else []}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--core", type=Path, default=DEFAULT_CORE)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=1, help="samples solved at once, one process each")
    args = ap.parse_args()
    ids = sorted(d.name for d in BLIND.iterdir() if (d / "capture_manifest.json").is_file())
    if args.only:
        ids = [i for i in ids if i in set(args.only)]
    log_path = _inside(EXAM / "run_log.json")
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.is_file() else {"runs": {}}
    from concurrent.futures import ThreadPoolExecutor, as_completed

    outs = {bid: _inside(EXAM / bid) for bid in ids}  # every path checked before any job starts
    used = [str(o) for o in outs.values() if o.exists() and any(o.iterdir())]
    if used:
        raise SystemExit(f"earlier runs in {used}: move the exam folder aside, results are never mixed")
    pool = ThreadPoolExecutor(max_workers=max(args.workers, 1))
    futs = {pool.submit(run_one, args.core, BLIND / bid, outs[bid]): bid for bid in ids}
    for fut in as_completed(futs):                     # the log is written here only, one sample at a time
        bid = futs[fut]
        row = fut.result()
        log["runs"][bid] = row
        print(f"[exam] {bid}: exit {row['exit_code']} {row['seconds']} s {row['status_line']}", flush=True)
        log.update(core=str(args.core), solver_inputs="blind capture folder only (no truth path given)")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    pool.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
