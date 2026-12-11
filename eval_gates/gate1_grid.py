"""Gate 1 -- dataset sample grid: synthetic photo | exact GT overlay | zoom on the largest defect (GT contour).

    .venv\\Scripts\\python.exe eval_gates\\gate1_grid.py --split-dir datasets/aoi_v1/val --n 20 --out outputs/aoi_v1/gate1_val_grid.jpg

Works on any split written by a SynthLab AOI recipe (images/ masks/ inst/ + metadata.jsonl). Picks are deterministic:
evenly spaced over the split so they are not cherry-picked. CPU only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(r"E:\PhotoCAD-SynthLab")
sys.path.insert(0, str(ROOT))

from eval_gates.vis import AOI_COL, AOI_NAMES, contours_on, crop_box, focus_box, font, overlay  # noqa: E402
from trainers.aoi_data import load_records  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tile", type=int, default=300)
    a = ap.parse_args()
    sd = ROOT / a.split_dir
    recs = load_records(sd)
    pick = [recs[int(round(i))] for i in np.linspace(0, len(recs) - 1, min(a.n, len(recs)))]
    T = a.tile
    cols = 2
    rows = (len(pick) + cols - 1) // cols
    head = 70
    sheet = Image.new("RGB", (cols * (3 * T + 12), head + rows * (T + 24)), (16, 18, 22))
    d = ImageDraw.Draw(sheet)
    d.text((10, 8), f"Gate 1 | {a.split_dir} | {len(pick)} evenly spaced samples of {len(recs)}: synthetic | exact GT | zoom (GT contour)",
           fill=(240, 240, 240), font=font(20, True))
    d.text((10, 38), "  ".join(f"{c}={AOI_NAMES[c]}" for c in range(6)) + "   colours: blue good_metal, red scratch, yellow dent_pit, magenta burr_chip, cyan stain_blister",
           fill=(190, 196, 205), font=font(14))
    for k, r in enumerate(pick):
        rgb = np.array(Image.open(sd / "images" / r["rgb_file"]).convert("RGB"))
        msk = np.array(Image.open(sd / "masks" / r["mask_file"]))
        ins = np.array(Image.open(sd / "inst" / r["inst_file"]))
        cx, cy, win = focus_box(ins, msk)
        x0, y0, win = crop_box(cx, cy, win, *msk.shape)
        z = cv2.resize(rgb[y0:y0 + win, x0:x0 + win], (T, T), interpolation=cv2.INTER_NEAREST if win <= T // 2 else cv2.INTER_AREA)
        zm = cv2.resize(msk[y0:y0 + win, x0:x0 + win], (T, T), interpolation=cv2.INTER_NEAREST)
        for c in (2, 3, 4, 5):
            z = contours_on(z, zm == c, AOI_COL[c], 1)
        ov = overlay(rgb, msk)
        tiles = [cv2.resize(rgb, (T, T), interpolation=cv2.INTER_AREA), cv2.resize(ov, (T, T), interpolation=cv2.INTER_AREA), z]
        if win < 1024:
            cv2.rectangle(tiles[0], (x0 * T // 1024, y0 * T // 1024), ((x0 + win) * T // 1024, (y0 + win) * T // 1024), (255, 255, 255), 1)
        X = (k % cols) * (3 * T + 12)
        Y = head + (k // cols) * (T + 24)
        for j, t in enumerate(tiles):
            sheet.paste(Image.fromarray(t), (X + j * T, Y))
        kinds = ", ".join(dd["type"] + ("" if dd.get("visible_px", 1) else "(hidden)") for dd in r["defects"]) or "GOOD (no defect)"
        d.text((X + 4, Y + T + 3), f"#{r['index']:04d} {r['base']} | {r['finish']} | {r['camera']['mode']} {r['camera']['mm_per_px_1024'] * 1000:.0f}um/px | {kinds}"[:118],
               fill=(220, 224, 230), font=font(13))
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=92)
    print(f"Gate 1 grid -> {out}")


if __name__ == "__main__":
    main()
