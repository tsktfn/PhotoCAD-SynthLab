"""metal_aoi_defect showcase sheet: synthetic | exact GT | prediction | 4x zoom (GT green, prediction in class colour).

    .venv\\Scripts\\python.exe eval_gates\\aoi_showcase.py [--preds checkpoints/aoi_v1/val_preds_best.npz]

Uses the best-epoch predictions saved by trainers/train_aoi.py on the held-out val split (CPU only).
The 8 rows are chosen by fixed rules, not by eye:
  2 x good part        first and middle defect-free val image
  4 x one per class    the val instance of that class whose pixel area is closest to the class median (>= 30 px)
  1 x multi-defect     val image with the most distinct visible defect classes
  1 x hardest          defect image with the lowest mean instance coverage (shows the failure mode honestly)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(r"E:\PhotoCAD-SynthLab")
sys.path.insert(0, str(ROOT))

from eval_gates.vis import AOI_COL, AOI_NAMES, contours_on, crop_box, font, overlay  # noqa: E402
from trainers.aoi_data import load_records  # noqa: E402

GT_COL = (40, 255, 90)


def instances(r: dict, msk: np.ndarray, ins: np.ndarray, pred: np.ndarray) -> list[dict]:
    out = []
    for k in np.unique(ins):
        if k == 0:
            continue
        pix = ins == k
        g = msk[pix]
        g = g[g >= 2]
        if len(g) == 0:
            continue
        c = int(np.bincount(g, minlength=6).argmax())
        out.append({"id": int(k), "cls": c, "px": int(pix.sum()), "cov": float((cv2.dilate((pred == c).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)[pix].mean())})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", default="datasets/aoi_v1/val")
    ap.add_argument("--preds", default="checkpoints/aoi_v1/val_preds_best.npz")
    ap.add_argument("--out", default="outputs/aoi_v1/aoi_defect_showcase.jpg")
    ap.add_argument("--tile", type=int, default=380)
    a = ap.parse_args()
    sd = ROOT / a.split_dir
    recs = load_records(sd)
    P = np.load(ROOT / a.preds)
    data = []
    for i, r in enumerate(recs):
        msk = np.array(Image.open(sd / "masks" / r["mask_file"]))
        ins = np.array(Image.open(sd / "inst" / r["inst_file"]))
        pred = P[str(i)]
        data.append({"i": i, "r": r, "msk": msk, "ins": ins, "pred": pred, "inst": instances(r, msk, ins, pred)})

    picks: list[tuple[int, int | None, str]] = []  # (data idx, focus inst id, reason)
    used: set[int] = set()
    goods = [d for d in data if not d["inst"]]
    for d in ([goods[0], goods[len(goods) // 2]] if len(goods) >= 2 else goods):
        picks.append((d["i"], None, "good part (rule: first / middle defect-free val image)"))
        used.add(d["i"])
    for c in (2, 3, 4, 5):
        cand = [(d["i"], it) for d in data for it in d["inst"] if it["cls"] == c and it["px"] >= 30 and d["i"] not in used]
        if not cand:
            continue
        med = float(np.median([it["px"] for _, it in cand]))
        i, it = min(cand, key=lambda t: (abs(np.log(t[1]["px"] / med)), t[0]))
        picks.append((i, it["id"], f"{AOI_NAMES[c]} (rule: instance area closest to class median {med:.0f} px)"))
        used.add(i)
    multi = sorted([d for d in data if d["i"] not in used and d["inst"]], key=lambda d: (-len({it["cls"] for it in d["inst"]}), d["i"]))
    if multi:
        d = multi[0]
        picks.append((d["i"], max(d["inst"], key=lambda it: it["px"])["id"], f"multi-defect (rule: most distinct classes = {len({it['cls'] for it in d['inst']})})"))
        used.add(d["i"])
    hard = sorted([d for d in data if d["i"] not in used and d["inst"]], key=lambda d: (np.mean([it["cov"] for it in d["inst"]]), d["i"]))
    if hard:
        d = hard[0]
        picks.append((d["i"], min(d["inst"], key=lambda it: it["cov"])["id"], "hardest (rule: lowest mean instance coverage in val) - failure mode"))

    T = a.tile
    head = 96
    W = 4 * T + 10
    sheet = Image.new("RGB", (W, head + len(picks) * (T + 30)), (16, 18, 22))
    dr = ImageDraw.Draw(sheet)
    dr.text((10, 8), "metal_aoi_defect v1.0 | held-out val showcase: synthetic photo | exact GT | model prediction | 4x zoom",
            fill=(240, 240, 240), font=font(22, True))
    dr.text((10, 42), "colours: blue good_metal, red scratch, yellow dent_pit, magenta burr_chip, cyan stain_blister.  "
            "Zoom: native pixels x4 (nearest), GT outline green, prediction outline in class colour.", fill=(190, 196, 205), font=font(15))
    dr.text((10, 66), "Rows chosen by fixed rules (see eval_gates/aoi_showcase.py), not by eye; the last row is the worst val image.",
            fill=(190, 196, 205), font=font(15))
    meta = []
    for k, (i, fid, why) in enumerate(picks):
        d = data[i]
        r, msk, ins, pred = d["r"], d["msk"], d["ins"], d["pred"]
        rgb = np.array(Image.open(sd / "images" / r["rgb_file"]).convert("RGB"))
        H, Wd = msk.shape
        if fid is not None:
            ys, xs = np.nonzero(ins == fid)
            ext = max(xs.max() - xs.min(), ys.max() - ys.min())
            win = int(np.clip(ext * 1.4 + 16, T // 4, 512))
            win = T // 4 if win <= T // 4 + 8 else win
            cx, cy = int((xs.min() + xs.max()) // 2), int((ys.min() + ys.max()) // 2)
        else:  # good part: zoom where the prediction is most "defect-like", else the part centre
            pd = (pred >= 2)
            if pd.any():
                ys, xs = np.nonzero(pd)
            else:
                ys, xs = np.nonzero(msk == 1)
            cx, cy, win = (int(np.median(xs)), int(np.median(ys)), T // 4) if len(xs) else (512, 512, T // 4)
        x0, y0, win = crop_box(cx, cy, win, H, Wd)
        zoom_f = T / win
        zr = cv2.resize(rgb[y0:y0 + win, x0:x0 + win], (T, T), interpolation=cv2.INTER_NEAREST)
        zg = cv2.resize(msk[y0:y0 + win, x0:x0 + win], (T, T), interpolation=cv2.INTER_NEAREST)
        zp = cv2.resize(pred[y0:y0 + win, x0:x0 + win], (T, T), interpolation=cv2.INTER_NEAREST)
        z = contours_on(zr, zg >= 2, GT_COL, 1)
        for c in (2, 3, 4, 5):
            z = contours_on(z, zp == c, AOI_COL[c], 2)
        full = [rgb, overlay(rgb, msk), overlay(rgb, pred)]
        tiles = [cv2.resize(t, (T, T), interpolation=cv2.INTER_AREA) for t in full] + [z]
        for t in tiles[:3]:
            cv2.rectangle(t, (int(x0 * T / Wd), int(y0 * T / H)), (int((x0 + win) * T / Wd), int((y0 + win) * T / H)), (255, 255, 255), 1)
        Y = head + k * (T + 30)
        for j, t in enumerate(tiles):
            sheet.paste(Image.fromarray(t), (j * (T + 3), Y))
        insts = d["inst"]
        cov_txt = ", ".join(f"{AOI_NAMES[it['cls']]} {it['px']}px cov {it['cov'] * 100:.0f}%" for it in sorted(insts, key=lambda t: -t["px"])[:3]) or "no GT defect"
        pd_px = int((pred >= 2).sum())
        cap = f"val #{r['index']:03d} {r['base']} | {r['finish']} | {r['camera']['mode']} {r['camera']['mm_per_px_1024'] * 1000:.0f}um/px | {why} | zoom x{zoom_f:.1f} | {cov_txt} | pred defect px {pd_px}"
        dr.text((4, Y + T + 4), cap[:190], fill=(222, 226, 232), font=font(13))
        meta.append({"row": k, "val_index": r["index"], "reason": why, "zoom": round(zoom_f, 2), "instances": insts, "pred_defect_px": pd_px})
    out = ROOT / a.out
    sheet.save(out, quality=93)
    (out.with_suffix(".json")).write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"showcase -> {out}")


if __name__ == "__main__":
    main()
