"""v1.0 vs v1.1 hard-negative analysis on the v1.1 validation sets (CPU only; uses argmax maps saved by
trainers/finetune_aoi_v11.py, no model is run here).

For every hard-negative kind in the aux map (distractors 1-8: class 0; good-surface features 11-15: class 1):
  * pixel false-alarm rate   = share of its pixels predicted as any defect class (2-5)
  * image false-alarm rate   = share of images showing it (>= 200 px distractor / >= 50 px feature) that contain a false
                               defect component >= 25 px lying mostly (>= 50 %) on it
Writes outputs/aoi_v1_1/aoi_v1_1_hardneg_metrics.json and aoi_v1_1_hardneg_compare.jpg (rule-picked rows: the 5 frames
with the most v1.0 false-defect pixels on hard negatives + the 3 frames where v1.1 still has the most).
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(r"E:\PhotoCAD-SynthLab")
sys.path.insert(0, str(ROOT))

from eval_gates.vis import font, overlay  # noqa: E402
from trainers.aoi_data import load_records  # noqa: E402

D11 = ROOT / "datasets" / "aoi_v1_1"
CK = ROOT / "checkpoints" / "aoi_v1_1"
OUT = ROOT / "outputs" / "aoi_v1_1"
AUX_NAMES = {1: "fabric_sheet", 2: "zipper_tape", 3: "zipper_teeth_metal", 4: "zipper_teeth_plastic", 5: "skin", 6: "glove",
             7: "adhesive_tape", 8: "plastic_block", 11: "engraving", 12: "lasermark", 13: "frosted", 14: "ejector_mark", 15: "toolmarks"}
GROUPS = {"fingers (skin+glove)": (5, 6), "zipper chain (tape+teeth)": (2, 3, 4), "fabric sheet": (1,), "adhesive tape": (7,),
          "plastic block": (8,), "all distractors": (1, 2, 3, 4, 5, 6, 7, 8), "all good-surface features": (11, 12, 13, 14, 15),
          "engraving + laser mark": (11, 12)}


def analyse(split: str, model: str):
    """split = 'v11_val' / 'v11_val_good' (prediction-file key); images live in datasets/aoi_v1_1/<val|val_good>."""
    sd = split.replace("v11_", "")
    recs = load_records(D11 / sd)
    pr = np.load(CK / f"preds_{model}_{split}.npz")
    per = defaultdict(lambda: {"img": 0, "img_alarm": 0, "px": 0, "fp_px": 0})
    plain = {"bg_px": 0, "bg_fp": 0, "good_px": 0, "good_fp": 0}
    frame = []
    for i, r in enumerate(recs):
        p = pr[str(i)]
        m = np.array(Image.open(D11 / sd / "masks" / r["mask_file"]))
        aux = np.array(Image.open(D11 / sd / "aux" / r["aux_file"])) if r.get("aux_file") else np.zeros_like(m)  # no hard negative rendered
        fd = (p >= 2) & (m < 2)
        n, lab, st, _ = cv2.connectedComponentsWithStats(fd.astype(np.uint8), connectivity=8)
        big = [j for j in range(1, n) if st[j, cv2.CC_STAT_AREA] >= 25]
        for gname, codes in GROUPS.items():
            R = np.isin(aux, codes)
            thr = 50 if min(codes) >= 11 else 200
            if R.sum() < thr:
                continue
            g = per[gname]
            g["img"] += 1
            g["px"] += int(R.sum())
            g["fp_px"] += int((fd & R).sum())
            if any((R[lab == j]).mean() >= 0.5 for j in big):
                g["img_alarm"] += 1
        for c, name in AUX_NAMES.items():
            R = aux == c
            if R.sum() < (50 if c >= 11 else 200):
                continue
            g = per[name]
            g["img"] += 1
            g["px"] += int(R.sum())
            g["fp_px"] += int((fd & R).sum())
            if any((R[lab == j]).mean() >= 0.5 for j in big):
                g["img_alarm"] += 1
        hn_fp = int((fd & (aux > 0)).sum())
        plain["bg_px"] += int(((aux == 0) & (m == 0)).sum())
        plain["bg_fp"] += int((fd & (aux == 0) & (m == 0)).sum())
        plain["good_px"] += int(((aux == 0) & (m == 1)).sum())
        plain["good_fp"] += int((fd & (aux == 0) & (m == 1)).sum())
        frame.append({"i": i, "hn_fp": hn_fp, "fd": int(fd.sum())})
    out = {k: {"images": v["img"], "pixel_false_alarm_rate": round(v["fp_px"] / max(v["px"], 1), 6),
               "image_false_alarm_rate(>=25px comp)": round(v["img_alarm"] / max(v["img"], 1), 4), "images_with_alarm": v["img_alarm"]}
           for k, v in per.items()}
    out["plain background (no hard negative)"] = {"pixel_false_alarm_rate": round(plain["bg_fp"] / max(plain["bg_px"], 1), 7)}
    out["plain good metal (no feature)"] = {"pixel_false_alarm_rate": round(plain["good_fp"] / max(plain["good_px"], 1), 7)}
    return out, frame, recs


def _tag(r) -> str:
    dis = "+".join(AUX_NAMES[int(c)] for c, v in r.get("aux_px", {}).items() if int(c) < 10 and v >= 200) or "-"
    gf = "+".join(g["type"] for g in r.get("good_features", [])) or "-"
    ds = ",".join(d["type"] for d in r["defects"] if d.get("visible_px")) or "GOOD"
    return f"defects: {ds} | distractors: {dis} | good features: {gf}"


def main() -> None:
    res: dict = {}
    frames = {}
    for split in ("v11_val", "v11_val_good"):
        res[split] = {}
        for model in ("v10", "v11"):
            res[split][model], fr, recs = analyse(split, model)
            frames[(split, model)] = (fr, recs)
    (OUT / "aoi_v1_1_hardneg_metrics.json").write_text(json.dumps(
        {"protocol": __doc__.strip().splitlines()[0], "aux_codes": AUX_NAMES, "groups": {k: list(v) for k, v in GROUPS.items()}, "results": res},
        indent=2, ensure_ascii=False), encoding="utf-8")
    for split in res:
        print(f"== {split}")
        for k in res[split]["v10"]:
            a, b = res[split]["v10"][k], res[split]["v11"].get(k, {})
            print(f"  {k:32s} v1.0 {a} | v1.1 {b}")

    # rule-picked comparison rows
    cand = []
    for split in ("v11_val_good", "v11_val"):
        f10, recs = frames[(split, "v10")]
        f11, _ = frames[(split, "v11")]
        for a, b in zip(f10, f11):
            cand.append((split, a["i"], a["hn_fp"], b["hn_fp"], recs[a["i"]]))
    top10 = sorted(cand, key=lambda t: -t[2])[:5]
    used = {(t[0], t[1]) for t in top10}
    top11 = [t for t in sorted(cand, key=lambda t: -t[3]) if (t[0], t[1]) not in used][:3]
    rows = [("largest v1.0 false alarms", t) for t in top10] + [("largest remaining v1.1 false alarms", t) for t in top11]
    T = 380
    W = 4 * T + 5 * 6
    sheet = Image.new("RGB", (W, 96 + len(rows) * (T + 30)), (16, 18, 22))
    d = ImageDraw.Draw(sheet)
    d.text((8, 6), "metal_aoi_defect v1.0 vs v1.1 on v1.1 hard-negative validation frames (synthetic, exact GT)", fill=(244, 247, 252), font=font(22, True))
    d.text((8, 40), "synthetic photo | GT (distractors = background, engravings / marks = good_metal) | v1.0 prediction | v1.1 prediction.  "
           "Rows picked by rule: 5 frames with the most v1.0 false-defect pixels on hard negatives, then 3 where v1.1 still has the most.",
           fill=(190, 200, 214), font=font(14))
    d.text((8, 64), "blue = good_metal, red = scratch, yellow = dent_pit, magenta = burr_chip, cyan = stain_blister.", fill=(190, 200, 214), font=font(14))
    for k, (why, (split, i, h10, h11, r)) in enumerate(rows):
        sp = split.replace("v11_", "")
        rgb = np.array(Image.open(D11 / sp / "images" / r["rgb_file"]).convert("RGB"))
        m = np.array(Image.open(D11 / sp / "masks" / r["mask_file"]))
        p10 = np.load(CK / f"preds_v10_{split}.npz")[str(i)]
        p11 = np.load(CK / f"preds_v11_{split}.npz")[str(i)]
        Y = 96 + k * (T + 30)
        for j, im in enumerate((rgb, overlay(rgb, m), overlay(rgb, p10, thick=4), overlay(rgb, p11, thick=4))):
            sheet.paste(Image.fromarray(cv2.resize(im, (T, T), interpolation=cv2.INTER_AREA)), (6 + j * (T + 6), Y))
        d.text((8, Y + T + 4), f"[{why}] {split} #{r['index']:03d} {r['base']} | {_tag(r)} | false-defect px on hard negatives: "
               f"v1.0 {h10} -> v1.1 {h11}", fill=(226, 232, 240), font=font(13))
    sheet.save(OUT / "aoi_v1_1_hardneg_compare.jpg", quality=92)
    print("sheet -> outputs/aoi_v1_1/aoi_v1_1_hardneg_compare.jpg")


if __name__ == "__main__":
    main()
