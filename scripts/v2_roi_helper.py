"""ROI authoring helper for the v1-vs-v2 blind comparison (run ONLY after best_model_v2.pt is frozen).

Model-independent: it only shows the real photo (EXIF-corrected, read-only) with a coordinate grid so part-ROI polygons
can be hand-drawn in original-pixel coordinates, and redraws configs/v2_blind_rois.json polygons for checking.
No model is loaded here, so ROI drawing cannot be biased by v1/v2 predictions.

  python scripts/v2_roi_helper.py grid  [key ...] [--box x0 y0 x1 y1] [--step N]
  python scripts/v2_roi_helper.py check [key ...]
Outputs (inside SynthLab only): outputs/v2/_roi_work/*.jpg
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(r"E:\PhotoCAD-SynthLab")
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from scripts.run_v2_blind_compare import PHOTOS, ROI_CFG
from scripts.run_gate3_blind_test import _load_real_rgb
from src.gpu_guard import assert_inside_synthlab

WORK = ROOT / "outputs" / "v2" / "_roi_work"


def _grid(rgb: np.ndarray, box, step: int, long_side: int = 1500) -> np.ndarray:
    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = box if box else (0, 0, W, H)
    crop = rgb[y0:y1, x0:x1].copy()
    s = long_side / max(crop.shape[:2])
    im = cv2.resize(crop, (int(crop.shape[1] * s), int(crop.shape[0] * s)), interpolation=cv2.INTER_AREA)
    im = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
    for gx in range((x0 // step + 1) * step, x1, step):
        u = int((gx - x0) * s)
        cv2.line(im, (u, 0), (u, im.shape[0]), (0, 255, 255) if gx % (5 * step) == 0 else (0, 160, 255), 1)
        cv2.putText(im, str(gx), (u + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
    for gy in range((y0 // step + 1) * step, y1, step):
        v = int((gy - y0) * s)
        cv2.line(im, (0, v), (im.shape[1], v), (0, 255, 255) if gy % (5 * step) == 0 else (0, 160, 255), 1)
        cv2.putText(im, str(gy), (2, v - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
    return im


def _check(rgb: np.ndarray, cfg: dict, long_side: int = 1500) -> np.ndarray:
    H, W = rgb.shape[:2]
    s = long_side / max(H, W)
    im = cv2.cvtColor(cv2.resize(rgb, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)

    def poly(p, col, th=2):
        q = np.round(np.asarray(p, np.float32) * s).astype(np.int32)
        cv2.polylines(im, [q], True, col, th, cv2.LINE_AA)

    poly(cfg["part_polygon"], (255, 255, 255), 2)
    for p in cfg.get("exclude_from_fp", []):
        poly(p, (128, 128, 128), 1)
    for name, p in cfg.get("region_polygons", {}).items():
        poly(p, (0, 220, 255), 1)
        q = np.asarray(p, np.float32).mean(0) * s
        cv2.putText(im, name, (int(q[0]), int(q[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1, cv2.LINE_AA)
    if cfg.get("tail_hole_polygon"):
        poly(cfg["tail_hole_polygon"], (0, 0, 255), 1)
    for zk, b in cfg.get("zooms", {}).items():
        x0, y0, x1, y1 = [int(v * s) for v in b]
        cv2.rectangle(im, (x0, y0), (x1, y1), (255, 120, 0), 1)
        cv2.putText(im, zk, (x0 + 2, y0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 120, 0), 1, cv2.LINE_AA)
    if cfg.get("view_box"):
        x0, y0, x1, y1 = [int(v * s) for v in cfg["view_box"]]
        cv2.rectangle(im, (x0, y0), (x1, y1), (0, 255, 0), 1)
    return im


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["grid", "check"])
    ap.add_argument("keys", nargs="*")
    ap.add_argument("--box", type=int, nargs=4)
    ap.add_argument("--step", type=int, default=100)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    keys = a.keys or list(PHOTOS)
    cfgs = json.loads(ROI_CFG.read_text(encoding="utf-8"))["images"] if a.mode == "check" else {}
    for k in keys:
        rgb = _load_real_rgb(PHOTOS[k][1])
        if a.mode == "grid":
            im = _grid(rgb, a.box, a.step)
            out = WORK / f"grid_{k}{a.tag}.jpg"
        else:
            im = _check(rgb, cfgs[k])
            out = WORK / f"check_{k}.jpg"
        cv2.imwrite(str(assert_inside_synthlab(out)), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(k, f"{rgb.shape[1]}x{rgb.shape[0]}", "->", out.name, flush=True)


if __name__ == "__main__":
    main()
