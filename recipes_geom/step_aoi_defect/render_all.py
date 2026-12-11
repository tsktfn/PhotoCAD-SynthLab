"""Chunked supervisor for the metal_aoi_defect v1 dataset (1,050 train + 150 val).

    .venv\\Scripts\\python.exe recipes_geom\\step_aoi_defect\\render_all.py [--summary-only]

Each chunk (<= 400 images) is its own subprocess launched through tools/gpu0_locked.py, so every chunk
runs with CUDA_VISIBLE_DEVICES=0 inside the machine-wide ``gpu0_train`` heavy lock, and GPU / Dr.Jit
memory is returned to the OS between chunks. Chunks are resumable (metadata.jsonl); a failed chunk is
retried twice. Afterwards datasets/aoi_v1/manifest.json and dataset_summary.json are written.

    --recipe v1_1   v1.1 hard-negative set (700 train + 150 val + 100 val_good) -> datasets/aoi_v1_1, logs/aoi_v1_1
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
RECIPE_CFG = {
    "v1": {"data": ROOT / "datasets" / "aoi_v1", "chunks": CHUNKS, "label": "synthlab_aoi_v1", "log": "aoi_v1"},
    "v1_1": {"data": ROOT / "datasets" / "aoi_v1_1", "chunks": [("train", 0, 400), ("train", 400, 700), ("val", 0, 150), ("val_good", 0, 100)],
             "label": "synthlab_aoi_v1_1", "log": "aoi_v1_1"},
}
RECIPE = "v1"
AUX_NAMES = {1: "fabric_sheet", 2: "zipper_tape", 3: "zipper_teeth_metal", 4: "zipper_teeth_plastic", 5: "skin", 6: "glove",
             7: "adhesive_tape", 8: "plastic_block", 11: "engraving", 12: "lasermark", 13: "frosted", 14: "ejector", 15: "toolmarks"}
CLASS_NAMES = ["background", "good_metal", "scratch", "dent_pit", "burr_chip", "stain_blister"]


def run_chunk(split: str, a: int, b: int, log) -> int:
    cmd = [str(PY), "-E", "-u", str(ROOT / "tools" / "gpu0_locked.py"), "--label", RECIPE_CFG[RECIPE]["label"], "--",
           "recipes_geom/step_aoi_defect/generate.py", "--recipe", RECIPE, "--split", split, "--start", str(a), "--end", str(b), "--workers", "14"]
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

    out = {"dataset": DATA.name, "classes": CLASS_NAMES, "resolution": [1024, 1024], "splits": {}}
    manifest = {"dataset": DATA.name, "classes": CLASS_NAMES, "splits": {}}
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
        if any("aux_px" in r for r in recs):  # v1.1 hard negatives actually visible in the frames
            vis_img, vis_px = Counter(), Counter()
            for r in recs:
                for c, v in r.get("aux_px", {}).items():
                    if v >= 200:
                        vis_img[AUX_NAMES[int(c)]] += 1
                    vis_px[AUX_NAMES[int(c)]] += v
            out["splits"][split]["hard_negative_images_visible(>=200px)"] = dict(vis_img)
            out["splits"][split]["hard_negative_pixel_fraction"] = {k: float(v / (n * 1024 * 1024)) for k, v in vis_px.items()}
            out["splits"][split]["images_with_any_distractor_visible"] = int(sum(any(int(c) < 10 and v >= 200 for c, v in r.get("aux_px", {}).items()) for r in recs))
            out["splits"][split]["images_with_any_good_feature_visible"] = int(sum(any(int(c) >= 11 and v >= 50 for c, v in r.get("aux_px", {}).items()) for r in recs))
            out["splits"][split]["wide_views"] = int(sum(bool(r.get("wide_view")) for r in recs))
        manifest["splits"][split] = [{"index": r["index"], "seed": r["seed"], "image": f"{split}/images/{r['rgb_file']}",
                                      "mask": f"{split}/masks/{r['mask_file']}", "inst": f"{split}/inst/{r['inst_file']}",
                                      "is_good": r["is_good"], "visible_classes": r["visible_classes"], "camera_mode": r["camera"]["mode"],
                                      "base": r["base"], **({"aux": f"{split}/aux/{r['aux_file']}"} if r.get("aux_file") else {})} for r in recs]
    (DATA / "dataset_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--recipe", choices=list(RECIPE_CFG), default="v1")
    a = ap.parse_args()
    global RECIPE, DATA
    RECIPE, DATA = a.recipe, RECIPE_CFG[a.recipe]["data"]
    if not a.summary_only:
        logp = ROOT / "logs" / RECIPE_CFG[RECIPE]["log"] / "render_all.log"
        logp.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with logp.open("a", encoding="utf-8") as log:
            for split, s, e in RECIPE_CFG[RECIPE]["chunks"]:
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
