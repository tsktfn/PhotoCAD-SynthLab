"""Chunked supervisor for the metal_aoi_defect v1 dataset (1,050 train + 150 val).

    .venv\\Scripts\\python.exe recipes_geom\\step_aoi_defect\\render_all.py [--summary-only]

Each chunk (<= 400 images) is its own subprocess launched through tools/gpu0_locked.py, so every chunk
runs with CUDA_VISIBLE_DEVICES=0 inside the machine-wide ``gpu0_train`` heavy lock, and GPU / Dr.Jit
memory is returned to the OS between chunks. Chunks are resumable (metadata.jsonl); a failed chunk is
retried twice. Afterwards datasets/aoi_v1/manifest.json and dataset_summary.json are written.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(r"E:\PhotoCAD-SynthLab")
PY = ROOT / ".venv" / "Scripts" / "python.exe"
DATA = ROOT / "datasets" / "aoi_v1"
CHUNKS = [("train", 0, 400), ("train", 400, 800), ("train", 800, 1050), ("val", 0, 150), ("val_good", 0, 100)]
CLASS_NAMES = ["background", "good_metal", "scratch", "dent_pit", "burr_chip", "stain_blister"]


def run_chunk(split: str, a: int, b: int, log) -> int:
    cmd = [str(PY), "-E", "-u", str(ROOT / "tools" / "gpu0_locked.py"), "--label", "synthlab_aoi_v1", "--",
           "recipes_geom/step_aoi_defect/generate.py", "--split", split, "--start", str(a), "--end", str(b), "--workers", "14"]
    for attempt in range(3):
        t0 = time.time()
        log.write(f"\n##### {split} [{a},{b}) attempt {attempt + 1} {time.strftime('%H:%M:%S')}\n")
        log.flush()
        rc = subprocess.call(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
        log.write(f"##### {split} [{a},{b}) exit={rc} in {(time.time() - t0) / 60:.1f} min\n")
        log.flush()
        if rc == 0:
            return 0
    return rc


def summarize() -> dict:
    import numpy as np
    from PIL import Image

    out = {"dataset": "aoi_v1", "classes": CLASS_NAMES, "resolution": [1024, 1024], "splits": {}}
    manifest = {"dataset": "aoi_v1", "classes": CLASS_NAMES, "splits": {}}
    for split in ("train", "val", "val_good"):
        mp = DATA / split / "metadata.jsonl"
        if not mp.exists():
            continue
        recs = {}
        for line in mp.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            recs[int(r["index"])] = r  # last write wins (resume-safe)
        recs = [recs[k] for k in sorted(recs)]
        pix = np.zeros(6, np.int64)
        inst_vis = Counter()
        inst_all = Counter()
        small = Counter()
        for r in recs:
            m = np.array(Image.open(DATA / split / "masks" / r["mask_file"]))
            pix += np.bincount(m.ravel(), minlength=6)[:6]
            for d in r["defects"]:
                inst_all[d["type"]] += 1
                if d.get("visible_px", 0) > 0:
                    inst_vis[CLASS_NAMES[d["cls"]]] += 1
                    if d["visible_px"] < 64:
                        small[CLASS_NAMES[d["cls"]]] += 1
        n = len(recs)
        out["splits"][split] = {
            "n_images": n,
            "good_images(no visible defect)": int(sum(r["is_good"] for r in recs)),
            "images_with_class": {CLASS_NAMES[c]: int(sum(c in r["visible_classes"] for r in recs)) for c in range(2, 6)},
            "visible_instances_by_class": dict(inst_vis),
            "tiny_instances(<64px)_by_class": dict(small),
            "placed_instances_by_subtype": dict(inst_all),
            "pixel_fraction": {CLASS_NAMES[c]: float(pix[c] / max(pix.sum(), 1)) for c in range(6)},
            "camera_modes": dict(Counter(r["camera"]["mode"] for r in recs)),
            "base_kinds": dict(Counter(r["base_kind"] for r in recs)),
            "bases": dict(Counter(r["base"] for r in recs)),
            "finishes": dict(Counter(r["finish"] for r in recs)),
            "backgrounds": dict(Counter(r.get("background_kind", r.get("bg_kind", "?")) for r in recs)),
            "mean_render_s": float(np.mean([r.get("render_s", 0.0) for r in recs])) if recs else 0.0,
            "mean_cpu_prep_s": float(np.mean([r.get("cpu_prep_s", 0.0) for r in recs])) if recs else 0.0,
        }
        manifest["splits"][split] = [{"index": r["index"], "seed": r["seed"], "image": f"{split}/images/{r['rgb_file']}",
                                      "mask": f"{split}/masks/{r['mask_file']}", "inst": f"{split}/inst/{r['inst_file']}",
                                      "is_good": r["is_good"], "visible_classes": r["visible_classes"], "camera_mode": r["camera"]["mode"],
                                      "base": r["base"]} for r in recs]
    (DATA / "dataset_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    if not a.summary_only:
        logp = ROOT / "logs" / "aoi_v1" / "render_all.log"
        logp.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with logp.open("a", encoding="utf-8") as log:
            for split, s, e in CHUNKS:
                rc = run_chunk(split, s, e, log)
                if rc != 0:
                    log.write(f"FATAL chunk {split} [{s},{e}) failed rc={rc}\n")
                    return rc
            log.write(f"\nALL CHUNKS DONE in {(time.time() - t0) / 60:.1f} min\n")
    s = summarize()
    print(json.dumps(s, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
