"""Gate 3 -- v1.0 vs v1.1 blind on the same REAL photos (frozen weights, zero fine-tuning, raw argmax; GPU 0 via
tools/gpu0_locked.py). Same 5 read-only photos and protocol as eval_gates/gate3_blind.py.

    .venv\\Scripts\\python.exe tools\\gpu0_locked.py --label synthlab_aoi_v1_1 -- eval_gates/gate3_compare.py

Writes outputs/aoi_v1_1/aoi_v1_1_gate3_real_compare.jpg (+ .json): real | v1.0 | v1.1 prediction overlays with defect
pixel share of predicted metal and defect components >= 25 px per photo. No ground truth: false-alarm behaviour only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(r"E:\PhotoCAD-SynthLab")
sys.path.insert(0, str(ROOT))

from eval_gates.gate3_blind import DEFAULT, load_rgb  # noqa: E402 (enforces GPU 0)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from eval_gates.vis import AOI_NAMES, font, overlay  # noqa: E402
from src.gpu_guard import assert_inside_synthlab  # noqa: E402
from trainers.aoi_data import to_tensor  # noqa: E402
from trainers.aoi_model import build_aoi_model  # noqa: E402

MODELS = [("v1.0", "checkpoints/aoi_v1/metal_aoi_defect_v1.pt"), ("v1.1", "checkpoints/aoi_v1_1/metal_aoi_defect_v1_1.pt")]


def stats_of(pred: np.ndarray) -> dict:
    cnt = np.bincount(pred.ravel(), minlength=6)
    n, lab, st, _ = cv2.connectedComponentsWithStats((pred >= 2).astype(np.uint8), connectivity=8)
    comps = [int(pred[lab == j][0]) for j in range(1, n) if st[j, cv2.CC_STAT_AREA] >= 25]
    return {"class_pct": {AOI_NAMES[c]: round(float(cnt[c] / pred.size * 100), 3) for c in range(6)},
            "defect_px_pct_of_metal": round(float(cnt[2:].sum() / max(int(cnt[1:].sum()), 1) * 100), 3),
            "defect_px_pct_of_image": round(float(cnt[2:].sum() / pred.size * 100), 3),
            "defect_components_ge25px": len(comps), "components_by_class": {AOI_NAMES[c]: comps.count(c) for c in (2, 3, 4, 5)}}


def main() -> None:
    device = torch.device("cuda:0")
    photos = [(lb, p, load_rgb(p)) for lb, p in DEFAULT if p.exists()]
    preds: dict[str, list[np.ndarray]] = {}
    for name, ck in MODELS:
        sd = torch.load(ROOT / ck, map_location="cpu", weights_only=False)["model_state_dict"]
        model, _ = build_aoi_model(device, state_dict=sd)
        model.eval()
        out = []
        for _, _, rgb in photos:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out.append(model(to_tensor(rgb)[None].to(device)).argmax(1)[0].to(torch.uint8).cpu().numpy())
        preds[name] = out
        del model
        torch.cuda.empty_cache()
    T = 420
    sheet = Image.new("RGB", (3 * T + 16, 74 + len(photos) * (T + 46)), (16, 18, 22))
    d = ImageDraw.Draw(sheet)
    d.text((10, 8), "metal_aoi_defect Gate 3 on real photos: v1.0 vs v1.1 (frozen weights, zero fine-tuning, raw argmax, no GT)",
           fill=(240, 240, 240), font=font(20, True))
    d.text((10, 40), "real photo | v1.0 prediction | v1.1 prediction  (blue good_metal, red scratch, yellow dent_pit, magenta burr_chip, cyan stain_blister)",
           fill=(190, 196, 205), font=font(14))
    rep = []
    for k, (label, p, rgb) in enumerate(photos):
        s = {name: stats_of(preds[name][k]) for name, _ in MODELS}
        rep.append({"label": label, "file": p.name, "size": list(rgb.shape[:2]), **s})
        print(json.dumps(rep[-1], ensure_ascii=False), flush=True)
        Y = 74 + k * (T + 46)
        for j, im in enumerate((rgb, overlay(rgb, preds["v1.0"][k], thick=3), overlay(rgb, preds["v1.1"][k], thick=3))):
            h, w = im.shape[:2]
            sc = T / max(h, w)
            t_ = cv2.resize(im, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
            sheet.paste(Image.fromarray(t_), (4 + j * (T + 4) + (T - t_.shape[1]) // 2, Y + (T - t_.shape[0]) // 2))
        for j, (name, _) in enumerate(MODELS):
            st = s[name]
            d.text((6, Y + T + 4 + 18 * j), f"{label} {name}: defect px {st['defect_px_pct_of_metal']:.2f}% of predicted metal "
                   f"({st['defect_px_pct_of_image']:.2f}% of image) | components>=25px: {st['defect_components_ge25px']} {st['components_by_class']}",
                   fill=(222, 226, 232), font=font(13))
    out = assert_inside_synthlab(ROOT / "outputs" / "aoi_v1_1" / "aoi_v1_1_gate3_real_compare.jpg")
    sheet.save(out, quality=92)
    tot = {name: {"defect_components_ge25px_total": sum(r[name]["defect_components_ge25px"] for r in rep),
                  "mean_defect_px_pct_of_image": round(float(np.mean([r[name]["defect_px_pct_of_image"] for r in rep])), 3)} for name, _ in MODELS}
    out.with_suffix(".json").write_text(json.dumps({"models": dict(MODELS), "protocol": __doc__.strip().splitlines()[0], "totals": tot, "images": rep},
                                                   indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(tot), flush=True)
    print(f"sheet -> {out}", flush=True)


if __name__ == "__main__":
    main()
