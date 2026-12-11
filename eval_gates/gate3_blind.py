"""Gate 3 -- blind run of a frozen metal_aoi_defect checkpoint on REAL photos (no GT, zero fine-tuning, raw argmax).

    .venv\\Scripts\\python.exe tools\\gpu0_locked.py -- eval_gates/gate3_blind.py [--ckpt checkpoints/aoi_v1/metal_aoi_defect_v1.pt]

Photos are opened read-only. Default set = the 5 real pull-tab photos already used for pulltab Gate 3 (U50 front /
oblique, V24 x3): real die-cast zinc parts with their own genuine wear. Each photo is resized so its long side is 1024 px
(the training pixel scale is NOT matched: these are whole-part views at ~0.02-0.05 mm/px), predicted in one pass,
and reported as: share of pixels per class, defect components >= 25 px, a sheet real | prediction | defect-only.
This is a qualitative sim-to-real sanity check (false-alarm behaviour on real metal), not an accuracy metric.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(r"E:\PhotoCAD-SynthLab")
sys.path.insert(0, str(ROOT))
os.environ["HF_HOME"] = str(ROOT / ".hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from src.gpu_guard import assert_inside_synthlab, enforce_gpu0

enforce_gpu0()

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps

from eval_gates.vis import AOI_COL, AOI_NAMES, font, overlay
from trainers.aoi_data import to_tensor
from trainers.aoi_model import build_aoi_model

U50 = Path(r"E:\DWG-2D-3D-runs\stage2-demo-v1-selftest\UNVERIFIED_run14_v2_hd\u50_v2_photos")
V24 = Path(r"E:\DWG-2D-3D-photo-lab\实验\2026-11-30-V24换件YKK裤链拉片\photos")
DEFAULT = [("U50 front", U50 / "金属_正面_底板V2.jpg"), ("U50 oblique", U50 / "金属_斜视_底板V2_手机对焦准.jpg"),
           ("V24 p10", V24 / "p10.jpg"), ("V24 p12", V24 / "p12.jpg"), ("V24 p9", V24 / "p9.jpg")]


def load_rgb(p: Path, long_side: int = 1024) -> np.ndarray:
    with Image.open(p) as im:  # read-only
        im = ImageOps.exif_transpose(im).convert("RGB")
        a = np.array(im)
    s = long_side / max(a.shape[:2])
    return cv2.resize(a, (int(round(a.shape[1] * s)), int(round(a.shape[0] * s))), interpolation=cv2.INTER_AREA)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/aoi_v1/metal_aoi_defect_v1.pt")
    ap.add_argument("--out", default="outputs/aoi_v1/aoi_gate3_real_blind.jpg")
    a = ap.parse_args()
    device = torch.device("cuda:0")
    ck = torch.load(ROOT / a.ckpt, map_location="cpu", weights_only=False)
    model, _ = build_aoi_model(device, state_dict=ck["model_state_dict"])
    model.eval()
    rows, stats = [], []
    for label, p in DEFAULT:
        if not p.exists():
            print(f"skip (missing): {p}")
            continue
        rgb = load_rgb(p)
        t = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = model(to_tensor(rgb)[None].to(device)).argmax(1)[0].to(torch.uint8).cpu().numpy()
        ms = (time.perf_counter() - t) * 1000
        cnt = np.bincount(pred.ravel(), minlength=6)
        dmask = (pred >= 2).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(dmask, connectivity=8)
        comps = [(int(st[j, cv2.CC_STAT_AREA]), int(pred[lab == j][0])) for j in range(1, n) if st[j, cv2.CC_STAT_AREA] >= 25]
        metal = int(cnt[1:].sum())
        stats.append({"label": label, "file": p.name, "size": list(rgb.shape[:2]), "ms": round(ms, 1),
                      "class_pct": {AOI_NAMES[c]: round(float(cnt[c] / pred.size * 100), 3) for c in range(6)},
                      "defect_px_pct_of_metal": round(float(cnt[2:].sum() / max(metal, 1) * 100), 3),
                      "defect_components_ge25px": len(comps),
                      "components_by_class": {AOI_NAMES[c]: sum(1 for _, k in comps if k == c) for c in (2, 3, 4, 5)}})
        only = np.full_like(rgb, 24)
        only[pred == 1] = (70, 80, 100)
        for c in (2, 3, 4, 5):
            only[pred == c] = AOI_COL[c]
        rows.append((label, rgb, overlay(rgb, pred), only, stats[-1]))
        print(json.dumps(stats[-1], ensure_ascii=False), flush=True)
    T = 420
    sheet = Image.new("RGB", (3 * T + 8, 70 + len(rows) * (T + 28)), (16, 18, 22))
    dr = ImageDraw.Draw(sheet)
    dr.text((10, 8), "metal_aoi_defect v1.0 | Gate 3 blind on real photos (frozen weights, zero fine-tuning, raw argmax)", fill=(240, 240, 240), font=font(20, True))
    dr.text((10, 38), "real photo | prediction overlay | prediction only (blue good_metal, red scratch, yellow dent_pit, magenta burr_chip, cyan stain_blister)",
            fill=(190, 196, 205), font=font(14))
    for k, (label, rgb, ov, only, s) in enumerate(rows):
        Y = 70 + k * (T + 28)
        for j, im in enumerate((rgb, ov, only)):
            h, w = im.shape[:2]
            sc = T / max(h, w)
            t_ = cv2.resize(im, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
            sheet.paste(Image.fromarray(t_), (j * (T + 4) + (T - t_.shape[1]) // 2, Y + (T - t_.shape[0]) // 2))
        dr.text((6, Y + T + 4), f"{label} ({s['file']}) | defect px = {s['defect_px_pct_of_metal']:.2f}% of predicted metal | "
                f"components>=25px: {s['defect_components_ge25px']} {s['components_by_class']}", fill=(222, 226, 232), font=font(13))
    out = assert_inside_synthlab(ROOT / a.out)
    sheet.save(out, quality=92)
    out.with_suffix(".json").write_text(json.dumps({"checkpoint": a.ckpt, "epoch": ck.get("epoch"), "protocol": __doc__.strip().splitlines()[0],
                                                    "images": stats}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Gate 3 blind sheet -> {out}")


if __name__ == "__main__":
    main()
