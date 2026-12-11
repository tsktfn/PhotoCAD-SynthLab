"""v1 vs v2 zero-shot blind comparison on real U50 & V24 photos (frozen weights, zero fine-tuning, zero post-processing).

Both models run through the *identical* v1 Gate 3 inference routine (global pass + generic 2x2 overlapping tiles,
raw argmax). Real photos are opened read-only; nothing is written outside E:\\PhotoCAD-SynthLab.

Background false-positive scoring uses hand-drawn part-ROI polygons in configs/v2_blind_rois.json, drawn AFTER
best_model_v2.pt was frozen and used only for scoring (never for training / augmentation / model selection):
  - FP area  = predicted foreground (classes 1-4) outside the part ROI dilated by a tolerance band
  - coverage = predicted foreground inside the part ROI eroded by the same band (guards against "just predict less")
  - p10 tail slot recall = class-2 fraction inside the hand-drawn tail-slot polygon

Outputs: outputs/v2/v1_vs_v2_u50_compare.jpg, outputs/v2/v1_vs_v2_v24_compare.jpg, outputs/v2/v2_blind_compare_stats.json
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(r"E:\PhotoCAD-SynthLab")
sys.path.insert(0, str(ROOT))
os.environ["HF_HOME"] = str(ROOT / ".hf_cache")

from src.gpu_guard import assert_inside_synthlab, enforce_gpu0

enforce_gpu0()

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from scripts.run_gate3_blind_test import CLASS_STYLE, _load_real_rgb, make_overlay_with_red_hole_contour, predict_zero_shot
from src.seg_model import DINOv2DetailSegNet

OUT_DIR = ROOT / "outputs" / "v2"
ROI_CFG = ROOT / "configs" / "v2_blind_rois.json"
U50_DIR = Path(r"E:\DWG-2D-3D-runs\stage2-demo-v1-selftest\UNVERIFIED_run14_v2_hd\u50_v2_photos")
V24_DIR = Path(r"E:\DWG-2D-3D-photo-lab\实验\2026-11-30-V24换件YKK裤链拉片\photos")
PHOTOS = {
    "u50_front": ("U50 正拍", U50_DIR / "金属_正面_底板V2.jpg"),
    "u50_oblique": ("U50 斜拍", U50_DIR / "金属_斜视_底板V2_手机对焦准.jpg"),
    "v24_p9": ("V24 p9", V24_DIR / "p9.jpg"),
    "v24_p10": ("V24 p10", V24_DIR / "p10.jpg"),
    "v24_p12": ("V24 p12", V24_DIR / "p12.jpg"),
}


def _font(sz: int, bold: bool = False):
    for p in ([r"C:\Windows\Fonts\msyhbd.ttc"] if bold else []) + [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\arial.ttf"]:
        if Path(p).exists():
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def load_model(path: Path, device) -> tuple[torch.nn.Module, int]:
    ck = torch.load(assert_inside_synthlab(path), map_location=device, weights_only=False)
    m = DINOv2DetailSegNet(num_classes=5, backbone_name="facebook/dinov2-base", pretrained=False, fpn_dim=192).to(device)
    m.load_state_dict(ck["model_state_dict"])
    m.eval()
    return m, int(ck.get("epoch", -1))


def _poly_mask(shape, poly) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    if poly:
        cv2.fillPoly(m, [np.round(np.asarray(poly, np.float32)).astype(np.int32)], 1)
    return m.astype(bool)


def score(pred: np.ndarray, cfg: dict[str, Any]) -> dict[str, Any]:
    H, W = pred.shape
    tol = max(3, int(round(0.012 * float(np.hypot(H, W)))))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    roi = _poly_mask((H, W), cfg["part_polygon"]).astype(np.uint8)
    roi_out = cv2.dilate(roi, k) == 0
    roi_out_base = roi_out.copy()  # before ambiguous-region exclusions; used to clip named regions to true background
    # coverage uses the same band unless the part is too thin for it (e.g. p9: tab seen edge-on, ~50 px thick)
    ce = int(cfg.get("coverage_erode_px", tol))
    roi_in = cv2.erode(roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ce + 1, 2 * ce + 1))) > 0 if ce > 0 else roi > 0
    for extra in cfg.get("exclude_from_fp", []):  # regions whose true label is ambiguous are ignored
        roi_out &= ~_poly_mask((H, W), extra)
    fg = pred != 0
    res: dict[str, Any] = {
        "tolerance_px": tol, "coverage_erode_px": ce,
        "bg_fp_area_pct_of_background": round(100.0 * float((fg & roi_out).sum()) / max(int(roi_out.sum()), 1), 3),
        "bg_fp_px": int((fg & roi_out).sum()),
        "bg_fp_by_class_px": {c: int(((pred == c) & roi_out).sum()) for c in (1, 2, 3, 4)},
        "part_coverage_pct": round(100.0 * float((fg & roi_in).sum()) / max(int(roi_in.sum()), 1), 2),
        "class_pct_in_part": {c: round(100.0 * float(((pred == c) & roi_in).sum()) / max(int(roi_in.sum()), 1), 2) for c in range(5)},
    }
    # hole count: class-2 connected components inside the (undilated) part ROI, ignoring specks
    n2, _, st2, _ = cv2.connectedComponentsWithStats(((pred == 2) & (roi > 0)).astype(np.uint8), connectivity=8)
    areas = st2[1:, cv2.CC_STAT_AREA] if n2 > 1 else np.zeros(0, np.int64)
    keep = areas[areas >= max(50, int(0.0005 * int(roi.sum())))]
    res["hole_components_in_part"] = int(len(keep))
    res["hole_component_areas_px"] = sorted((int(a) for a in keep), reverse=True)[:8]
    if "expected_holes" in cfg:
        res["expected_holes"] = int(cfg["expected_holes"])
    for name, poly in cfg.get("region_polygons", {}).items():  # e.g. tape strips, cloth, slider, table glare
        rm = _poly_mask((H, W), poly) & roi_out_base  # never count the part itself (or its tolerance band)
        res[f"fp_pct_in_{name}"] = round(100.0 * float((fg & rm).sum()) / max(int(rm.sum()), 1), 2)
    if cfg.get("tail_hole_polygon"):
        hm = _poly_mask((H, W), cfg["tail_hole_polygon"])
        res["tail_slot_class2_recall_pct"] = round(100.0 * float(((pred == 2) & hm).sum()) / max(int(hm.sum()), 1), 2)
    # label-free stray proxy: foreground not connected to the largest foreground blob
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
    if n > 1:
        big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        res["stray_fg_px_outside_main_blob"] = int((fg & (lab != big)).sum())
    else:
        res["stray_fg_px_outside_main_blob"] = 0
    return res


def _crop_box(cfg: dict[str, Any], shape) -> tuple[int, int, int, int]:
    H, W = shape
    if cfg.get("view_box"):
        x0, y0, x1, y1 = cfg["view_box"]
    else:
        p = np.asarray(cfg["part_polygon"], np.float32)
        x0, y0 = p.min(0)
        x1, y1 = p.max(0)
        s = max(x1 - x0, y1 - y0) * 1.6
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        x0, x1, y0, y1 = cx - s / 2, cx + s / 2, cy - s / 2, cy + s / 2
    return int(max(0, x0)), int(max(0, y0)), int(min(W, x1)), int(min(H, y1))


def _overlay_with_roi(rgb, pred, cfg, thick) -> np.ndarray:
    ov = make_overlay_with_red_hole_contour(rgb, pred, line_thick=thick)
    p = np.round(np.asarray(cfg["part_polygon"], np.float32)).astype(np.int32)
    # dashed white ROI outline (scoring reference only)
    for i in range(len(p)):
        a, b = p[i], p[(i + 1) % len(p)]
        n = max(2, int(np.hypot(*(b - a)) / (6 * thick)))
        for t in range(0, n, 2):
            q0 = a + (b - a) * t / n
            q1 = a + (b - a) * min(t + 1, n) / n
            cv2.line(ov, tuple(int(v) for v in q0), tuple(int(v) for v in q1), (255, 255, 255), max(1, thick // 2), cv2.LINE_AA)
    return ov


def _fit(img: np.ndarray, w: int, h: int) -> Image.Image:
    im = Image.fromarray(img)
    im.thumbnail((w, h), Image.LANCZOS)
    bg = Image.new("RGB", (w, h), (28, 30, 35))
    bg.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
    return bg


def render_compare(keys: list[str], results: dict[str, Any], cfgs: dict[str, Any], title: str, subtitle: str, out_path: Path,
                   col_w: int, view_h: int, zoom_keys: list[str]) -> None:
    pad, head, cap_h, lab_w = 14, 118, 30, 46
    z = (col_w - pad) // 2
    zoom_h = (z + 24) if zoom_keys else 0
    n_zoom_rows = len(zoom_keys)
    W = lab_w + pad + len(keys) * (col_w + pad)
    H = head + 2 * (view_h + cap_h + pad) + n_zoom_rows * (zoom_h + pad) + pad
    cv_ = Image.new("RGB", (W, H), (18, 20, 24))
    d = ImageDraw.Draw(cv_)
    d.text((pad, 10), title, fill=(244, 247, 252), font=_font(26, True))
    d.text((pad, 46), subtitle, fill=(168, 180, 196), font=_font(15))
    ly = 76
    d.rectangle([pad, ly, W - pad, ly + 30], fill=(30, 34, 42))
    lx = pad + 10
    for cid in range(5):
        name, col, _ = CLASS_STYLE[cid]
        d.rectangle([lx, ly + 6, lx + 18, ly + 24], fill=col, outline=(255, 40, 40) if cid == 2 else (230, 230, 230), width=2 if cid == 2 else 1)
        d.text((lx + 24, ly + 6), name, fill=(238, 242, 248), font=_font(14, True))
        lx += 24 + int(d.textlength(name, font=_font(14, True))) + 22
    d.text((lx, ly + 6), "| 白色虚线 = 零件ROI（仅用于计分）", fill=(238, 242, 248), font=_font(14, True))
    fcap = _font(14)
    for r, tag in enumerate(("v1", "v2")):
        y = head + r * (view_h + cap_h + pad)
        d.rectangle([pad, y, pad + lab_w - 6, y + view_h], fill=(44, 50, 62) if tag == "v1" else (28, 70, 52))
        d.text((pad + 8, y + view_h // 2 - 12), tag, fill=(255, 255, 255), font=_font(20, True))
        for c, key in enumerate(keys):
            res = results[key]
            x = lab_w + pad + c * (col_w + pad)
            x0, y0, x1, y1 = _crop_box(cfgs[key], res["pred_v1"].shape)
            rgb = res["rgb"][y0:y1, x0:x1]
            pr = res[f"pred_{tag}"][y0:y1, x0:x1]
            thick = max(2, int(round(max(rgb.shape[:2]) / 420)))
            cfg_c = dict(cfgs[key])
            cfg_c["part_polygon"] = (np.asarray(cfgs[key]["part_polygon"], np.float32) - [x0, y0]).tolist()
            ov = _overlay_with_roi(rgb, pr, cfg_c, thick)
            cv_.paste(_fit(ov, col_w, view_h), (x, y))
            s = res[f"score_{tag}"]
            cap = (f"{res['label']} {tag}: 背景误检 {s['bg_fp_area_pct_of_background']:.2f}% | 零件覆盖 {s['part_coverage_pct']:.1f}%"
                   + (f" | 尾孔召回 {s['tail_slot_class2_recall_pct']:.1f}%" if "tail_slot_class2_recall_pct" in s else "")
                   + f" | {res[f'ms_{tag}']:.0f} ms")
            d.rectangle([x, y + view_h + 2, x + col_w, y + view_h + cap_h], fill=(32, 36, 44))
            d.text((x + 6, y + view_h + 7), cap, fill=(230, 236, 245), font=fcap)
    for zr, zk in enumerate(zoom_keys):
        y = head + 2 * (view_h + cap_h + pad) + zr * (zoom_h + pad)
        for c, key in enumerate(keys):
            x = lab_w + pad + c * (col_w + pad)
            box = cfgs[key].get("zooms", {}).get(zk)
            if not box:
                continue
            res = results[key]
            x0, y0, x1, y1 = [int(v) for v in box]
            for j, tag in enumerate(("v1", "v2")):
                rc = res["rgb"][y0:y1, x0:x1]
                ov = make_overlay_with_red_hole_contour(rc, res[f"pred_{tag}"][y0:y1, x0:x1], line_thick=2)
                im = Image.fromarray(ov).resize((z, z), Image.LANCZOS)
                cv_.paste(im, (x + j * (z + pad), y + 22))
                d.rectangle([x + j * (z + pad), y, x + j * (z + pad) + z, y + 20], fill=(34, 38, 46))
                d.text((x + j * (z + pad) + 6, y + 2), f"{tag} · {cfgs[key]['zoom_labels'][zk]}", fill=(255, 210, 120), font=_font(13, True))
    cv_.save(assert_inside_synthlab(out_path), quality=93, subsampling=0)


def main() -> None:
    device = torch.device("cuda:0")
    cfg_all = json.loads(ROI_CFG.read_text(encoding="utf-8"))
    cfgs = cfg_all["images"]
    m1, e1 = load_model(ROOT / "checkpoints" / "best_model.pt", device)
    m2, e2 = load_model(ROOT / "checkpoints" / "best_model_v2.pt", device)
    print(f"v1 epoch {e1} | v2 epoch {e2} (both frozen, eval mode)", flush=True)
    # warm-up so the first photo's timing is not a CUDA-init artefact
    dummy = np.zeros((1024, 1024, 3), np.uint8)
    for m in (m1, m2):
        predict_zero_shot(m, dummy, device)

    results: dict[str, Any] = {}
    for key, (label, path) in PHOTOS.items():
        if not path.exists():
            raise FileNotFoundError(path)
        rgb = _load_real_rgb(path)
        p1, ms1 = predict_zero_shot(m1, rgb, device, infer_long_side=1022, use_tiled_refinement=True)
        p2, ms2 = predict_zero_shot(m2, rgb, device, infer_long_side=1022, use_tiled_refinement=True)
        s1, s2 = score(p1, cfgs[key]), score(p2, cfgs[key])
        results[key] = {"label": label, "file": path.name, "rgb": rgb, "pred_v1": p1, "pred_v2": p2,
                        "ms_v1": ms1, "ms_v2": ms2, "score_v1": s1, "score_v2": s2, "shape": f"{rgb.shape[1]}x{rgb.shape[0]}"}
        print(f"{key}: FP% v1={s1['bg_fp_area_pct_of_background']} v2={s2['bg_fp_area_pct_of_background']} | cover v1={s1['part_coverage_pct']} "
              f"v2={s2['part_coverage_pct']} | {ms1:.0f}/{ms2:.0f} ms", flush=True)

    render_compare(["u50_front", "u50_oblique"], results, cfgs,
                   "PhotoCAD-SynthLab v1 vs v2 | U50 真图零样本盲测同屏对照（上排 v1 · 下排 v2）",
                   "冻结权重 · 零微调 · 零后处理 · 相同推理路径（全局 + 2×2 滑窗）· 重点：透明胶带误检、孔角红线、U50 浮雕抠字",
                   OUT_DIR / "v1_vs_v2_u50_compare.jpg", col_w=980, view_h=900, zoom_keys=["hole", "relief", "tape"])
    render_compare(["v24_p9", "v24_p10", "v24_p12"], results, cfgs,
                   "PhotoCAD-SynthLab v1 vs v2 | V24 YKK 拉片真图零样本盲测同屏对照（上排 v1 · 下排 v2）",
                   "冻结权重 · 零微调 · 零后处理 · 相同推理路径 · 重点：白布/木桌误检、p10 小尾孔召回 · 背景误检%不含拉头/链齿（单列统计）",
                   OUT_DIR / "v1_vs_v2_v24_compare.jpg", col_w=760, view_h=760, zoom_keys=["hole", "bg"])

    stats = {
        "protocol": "both models frozen; identical predict_zero_shot (global + 2x2 tiles, raw argmax); ROI polygons drawn after v2 freeze, "
                    "used only for scoring",
        "v1_checkpoint": "checkpoints/best_model.pt", "v1_epoch": e1,
        "v2_checkpoint": "checkpoints/best_model_v2.pt", "v2_epoch": e2,
        "images": {k: {kk: vv for kk, vv in v.items() if kk not in ("rgb", "pred_v1", "pred_v2")} for k, v in results.items()},
    }
    fp1 = [results[k]["score_v1"]["bg_fp_px"] for k in results]
    fp2 = [results[k]["score_v2"]["bg_fp_px"] for k in results]
    stats["total_bg_fp_px"] = {"v1": int(sum(fp1)), "v2": int(sum(fp2)),
                               "reduction_pct": round(100.0 * (1 - sum(fp2) / max(sum(fp1), 1)), 1)}
    for grp, ks in (("u50", ["u50_front", "u50_oblique"]), ("v24", ["v24_p9", "v24_p10", "v24_p12"])):
        a = sum(results[k]["score_v1"]["bg_fp_px"] for k in ks)
        b = sum(results[k]["score_v2"]["bg_fp_px"] for k in ks)
        stats[f"{grp}_bg_fp_px"] = {"v1": int(a), "v2": int(b), "reduction_pct": round(100.0 * (1 - b / max(a, 1)), 1)}
    assert_inside_synthlab(OUT_DIR / "v2_blind_compare_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k != "images"}, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
