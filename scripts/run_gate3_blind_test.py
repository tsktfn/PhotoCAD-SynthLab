"""Gate 3 zero-shot blind test on real U50 & V24 photos (ZERO fine-tuning, ZERO handcrafted post-process!).

Strictly locked to GPU 0 (CUDA_VISIBLE_DEVICES=0), read-only access to real photo directories,
all outputs written strictly inside E:\\PhotoCAD-SynthLab\\outputs\\gate3\\.

Produces:
  - E:\\PhotoCAD-SynthLab\\outputs\\gate3\\gate3_u50_blind_test.jpg
  - E:\\PhotoCAD-SynthLab\\outputs\\gate3\\gate3_v24_blind_test.jpg
  - E:\\PhotoCAD-SynthLab\\outputs\\gate3\\gate3_blind_stats.json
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
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont, ImageOps

from src.metrics import CLASS_NAMES
from src.seg_model import DINOv2DetailSegNet


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

U50_DIR = Path(r"E:\DWG-2D-3D-runs\stage2-demo-v1-selftest\UNVERIFIED_run14_v2_hd\u50_v2_photos")
V24_DIR = Path(r"E:\DWG-2D-3D-photo-lab\实验\2026-11-30-V24换件YKK裤链拉片")

CLASS_STYLE = {
    0: ("0: background", (120, 120, 120), 0.00),
    1: ("1: metal_body (incl. hole wall)", (45, 130, 255), 0.32),
    2: ("2: see_through_hole (RED contour)", (30, 245, 95), 0.48),
    3: ("3: rail_bevel_slope", (255, 155, 20), 0.52),
    4: ("4: frosted_recess (EDM)", (235, 50, 220), 0.48),
}


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    cands = (
        [r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"]
        if bold
        else [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]
    )
    for p in cands:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _load_real_rgb(path: Path) -> np.ndarray:
    """Read real photo read-only with EXIF orientation respected."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return np.array(im)


def _to_tensor(rgb: np.ndarray, device: torch.device) -> torch.Tensor:
    f = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(f.transpose(2, 0, 1)).unsqueeze(0).to(device)


@torch.no_grad()
def predict_zero_shot(
    model: torch.nn.Module,
    rgb: np.ndarray,
    device: torch.device,
    infer_long_side: int = 1022,
    use_tiled_refinement: bool = True,
) -> tuple[np.ndarray, float]:
    """Run pure frozen zero-shot inference (global + generic 2x2 sliding tiles for high-res photos).

    Zero U50/V24-specific heuristics or morphological post-processing: raw argmax of predicted probs!
    """
    H, W = rgb.shape[:2]
    t0 = time.perf_counter()

    # Work at clean working resolution (max side <= 2048 so outputs & 4x zooms stay razor sharp)
    scale_work = min(1.0, 2048.0 / max(H, W))
    Hw, Ww = int(round(H * scale_work)), int(round(W * scale_work))
    rgb_work = cv2.resize(rgb, (Ww, Hw), interpolation=cv2.INTER_AREA) if scale_work < 1.0 else rgb

    # 1. Global full-image pass (aspect-preserving, long side = infer_long_side)
    s_glob = infer_long_side / max(Hw, Ww)
    Hg = max(14, int(round(Hw * s_glob / 14.0)) * 14)
    Wg = max(14, int(round(Ww * s_glob / 14.0)) * 14)
    rgb_glob = cv2.resize(rgb_work, (Wg, Hg), interpolation=cv2.INTER_AREA)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits_g = model(_to_tensor(rgb_glob, device))
        probs_g = F.softmax(logits_g.float(), dim=1)
        probs_acc = F.interpolate(probs_g, size=(Hw, Ww), mode="bilinear", align_corners=False)[0].cpu().numpy()
    weight_acc = np.ones((Hw, Ww), dtype=np.float32)

    # 2. Generic overlapping 2x2 sliding-window pass for high-res macro photos (no part assumptions!)
    if use_tiled_refinement and max(Hw, Ww) > infer_long_side * 1.15:
        tile_h = int(round(Hw * 0.60))
        tile_w = int(round(Ww * 0.60))
        ys = [0, Hw - tile_h]
        xs = [0, Ww - tile_w]
        # Smooth cosine blend window to avoid tile seam artifacts
        wy = np.hanning(tile_h).astype(np.float32) + 0.15
        wx = np.hanning(tile_w).astype(np.float32) + 0.15
        win_w = np.outer(wy, wx)

        for y0 in ys:
            for x0 in xs:
                crop = rgb_work[y0 : y0 + tile_h, x0 : x0 + tile_w]
                st = infer_long_side / max(tile_h, tile_w)
                ht = max(14, int(round(tile_h * st / 14.0)) * 14)
                wt = max(14, int(round(tile_w * st / 14.0)) * 14)
                crop_r = cv2.resize(crop, (wt, ht), interpolation=cv2.INTER_AREA)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lt = model(_to_tensor(crop_r, device))
                    pt = F.softmax(lt.float(), dim=1)
                    pt_up = F.interpolate(pt, size=(tile_h, tile_w), mode="bilinear", align_corners=False)[0].cpu().numpy()
                probs_acc[:, y0 : y0 + tile_h, x0 : x0 + tile_w] += pt_up * win_w[None, :, :]
                weight_acc[y0 : y0 + tile_h, x0 : x0 + tile_w] += win_w

    probs_avg = probs_acc / np.maximum(weight_acc[None, :, :], 1e-6)
    pred_work = probs_avg.argmax(axis=0).astype(np.uint8)
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if scale_work < 1.0:
        pred_full = cv2.resize(pred_work, (W, H), interpolation=cv2.INTER_NEAREST)
    else:
        pred_full = pred_work
    return pred_full, elapsed_ms


def make_overlay_with_red_hole_contour(rgb: np.ndarray, mask: np.ndarray, line_thick: int = 2) -> np.ndarray:
    """5-class translucent overlay + bright RED contour around class 2 (see_through_hole)."""
    out = rgb.astype(np.float32).copy()
    for cid, (_, col, alpha) in CLASS_STYLE.items():
        if alpha <= 0.0:
            continue
        m = mask == cid
        if np.any(m):
            out[m] = out[m] * (1.0 - alpha) + np.array(col, dtype=np.float32) * alpha
    out_u8 = np.clip(np.round(out), 0, 255).astype(np.uint8)

    # Crisp red outline around class 2 (see_through_hole) for visual audit of hole-wall rejection!
    hole_bin = (mask == 2).astype(np.uint8)
    if hole_bin.any():
        contours, _ = cv2.findContours(hole_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out_u8, contours, -1, (255, 25, 25), thickness=line_thick, lineType=cv2.LINE_AA)
    return out_u8


def _crop_around_fg(rgb: np.ndarray, mask: np.ndarray, pad_ratio: float = 0.20) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """Frame cleanly around predicted foreground part so visual inspection is crisp (fallback: full image)."""
    H, W = mask.shape
    fg = mask >= 1
    if fg.sum() < 200:
        return rgb, mask, (0, 0, W, H)
    ys, xs = np.where(fg)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw, bh = max(x1 - x0, 64), max(y1 - y0, 64)
    side = int(round(max(bw, bh) * (1.0 + 2.0 * pad_ratio)))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    rx0 = max(0, cx - side // 2)
    ry0 = max(0, cy - side // 2)
    rx1 = min(W, rx0 + side)
    ry1 = min(H, ry0 + side)
    rx0 = max(0, rx1 - side)
    ry0 = max(0, ry1 - side)
    return rgb[ry0:ry1, rx0:rx1], mask[ry0:ry1, rx0:rx1], (rx0, ry0, rx1, ry1)


def _find_class_zoom_box(
    mask: np.ndarray,
    target_class: int,
    prefer_bottom_corner: bool = False,
) -> tuple[int, int, int, int]:
    """Locate a crisp 4x zoom crop around target_class (2=hole, 3=bevel, 4=frosted)."""
    H, W = mask.shape
    m = (mask == target_class).astype(np.uint8)
    base_cs = max(120, int(round(min(H, W) * 0.24)))
    if m.sum() < 25:
        # Fallback to foreground centroid
        ys, xs = np.where(mask >= 1)
        cx = int(np.median(xs)) if len(xs) else W // 2
        cy = int(np.median(ys)) if len(ys) else H // 2
        cs = base_cs
    else:
        num, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x0, y0 = int(stats[best, cv2.CC_STAT_LEFT]), int(stats[best, cv2.CC_STAT_TOP])
        bw, bh = int(stats[best, cv2.CC_STAT_WIDTH]), int(stats[best, cv2.CC_STAT_HEIGHT])
        if prefer_bottom_corner:
            # Focus specifically on the bottom corner of the hole (where hole-wall shadow is strongest!)
            cx = x0 + int(bw * 0.50)
            cy = y0 + int(bh * 0.68)
            cs = int(np.clip(round(max(bw, bh) * 1.85), max(100, min(H, W) // 7), min(H, W) // 2))
        else:
            cx = x0 + bw // 2
            cy = y0 + bh // 2
            cs = int(np.clip(round(max(bw, bh) * 1.55), max(120, min(H, W) // 6), min(H, W) // 2))
    rx0 = int(np.clip(cx - cs // 2, 0, max(0, W - cs)))
    ry0 = int(np.clip(cy - cs // 2, 0, max(0, H - cs)))
    return (rx0, ry0, min(W, rx0 + cs), min(H, ry0 + cs))


def render_three_column_board(
    items: list[dict[str, Any]],
    title: str,
    subtitle: str,
    out_path: Path,
) -> None:
    """Render 3-column Gate 3 inspection figure:
      Col 1: Real Photo (ROI-framed)
      Col 2: 5-Class Overlay + RED class-2 contour (with 3 zoom callout boxes)
      Col 3: Three stacked 4x close-up pairs (Hole Corner | Rail Bevel Slope | Frosted EDM Recess)
    """
    pad = 16
    header_h = 114
    row_h = 720
    col1_w = 720
    col2_w = 720
    # Col 3 holds 3 stacked zoom rows, each showing Pure RGB + Overlay side-by-side
    z_side = 216
    col3_w = z_side * 2 + 16
    row_cap_h = 34

    canvas_w = pad * 4 + col1_w + col2_w + col3_w
    canvas_h = header_h + len(items) * (row_h + row_cap_h + pad) + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font(26, bold=True)
    f_sub = _load_font(16, bold=False)
    f_leg = _load_font(15, bold=True)
    f_cap = _load_font(15, bold=False)
    f_badge = _load_font(14, bold=True)

    draw.text((pad, 12), title, fill=(244, 247, 252), font=f_title)
    draw.text((pad, 46), subtitle, fill=(168, 180, 196), font=f_sub)

    # Legend bar
    ly = 74
    draw.rectangle([pad, ly, canvas_w - pad, ly + 32], fill=(30, 34, 42))
    lx = pad + 12
    for cid in [0, 1, 2, 3, 4]:
        name, col, _ = CLASS_STYLE[cid]
        draw.rectangle([lx, ly + 6, lx + 20, ly + 26], fill=col, outline=(255, 40, 40) if cid == 2 else (235, 235, 235), width=2 if cid == 2 else 1)
        draw.text((lx + 28, ly + 7), name, fill=(238, 242, 248), font=f_leg)
        lx += 28 + int(draw.textlength(name, font=f_leg)) + 28

    for r_idx, item in enumerate(items):
        ry = header_h + r_idx * (row_h + row_cap_h + pad)
        rgb_roi, mask_roi, _ = _crop_around_fg(item["rgb"], item["mask"], pad_ratio=0.18)
        H_r, W_r = mask_roi.shape

        # Compute 3 zoom boxes inside ROI
        box_hole = _find_class_zoom_box(mask_roi, 2, prefer_bottom_corner=True)
        box_bevel = _find_class_zoom_box(mask_roi, 3, prefer_bottom_corner=False)
        box_frost = _find_class_zoom_box(mask_roi, 4, prefer_bottom_corner=False)

        # Col 1: Pure real RGB
        c1_x = pad
        im1 = ImageOps.pad(Image.fromarray(rgb_roi), (col1_w, row_h), color=(28, 30, 35))
        canvas.paste(im1, (c1_x, ry))

        # Col 2: 5-class overlay + RED contour on class 2 + callout boxes
        c2_x = pad * 2 + col1_w
        ov_roi = make_overlay_with_red_hole_contour(
            rgb_roi, mask_roi, line_thick=max(2, int(round(max(H_r, W_r) / 480.0)))
        )
        ov_boxed = ov_roi.copy()
        bt = max(2, int(round(max(H_r, W_r) / 360.0)))
        cv2.rectangle(ov_boxed, (box_hole[0], box_hole[1]), (box_hole[2], box_hole[3]), (255, 50, 50), bt)
        cv2.rectangle(ov_boxed, (box_bevel[0], box_bevel[1]), (box_bevel[2], box_bevel[3]), (255, 180, 30), bt)
        cv2.rectangle(ov_boxed, (box_frost[0], box_frost[1]), (box_frost[2], box_frost[3]), (245, 70, 235), bt)
        im2 = ImageOps.pad(Image.fromarray(ov_boxed), (col2_w, row_h), color=(28, 30, 35))
        canvas.paste(im2, (c2_x, ry))

        # Col 3: 3 stacked 4x close-up pairs (Pure RGB | Overlay + Red Contour)
        c3_x = pad * 3 + col1_w + col2_w
        zoom_specs = [
            ("4x 孔角透光边 (RED=Class2)", box_hole, (255, 65, 65)),
            ("4x 侧棱过渡斜坡 (Orange=Class3)", box_bevel, (255, 180, 30)),
            ("4x 磨砂/EDM凹区 (Magenta=Class4)", box_frost, (245, 80, 235)),
        ]
        for z_i, (z_lbl, (x0, y0, x1, y1), bcol) in enumerate(zoom_specs):
            zy = ry + z_i * (z_side + 26)
            rc = rgb_roi[y0:y1, x0:x1]
            mc = mask_roi[y0:y1, x0:x1]
            oc = make_overlay_with_red_hole_contour(rc, mc, line_thick=2)
            rz = Image.fromarray(rc).resize((z_side, z_side), Image.LANCZOS)
            oz = Image.fromarray(oc).resize((z_side, z_side), Image.LANCZOS)
            canvas.paste(rz, (c3_x, zy + 20))
            canvas.paste(oz, (c3_x + z_side + 8, zy + 20))
            draw.rectangle([c3_x, zy, c3_x + col3_w - 8, zy + 19], fill=(34, 38, 46))
            draw.text((c3_x + 6, zy + 1), z_lbl, fill=bcol, font=f_badge)
            draw.rectangle([c3_x, zy + 20, c3_x + z_side, zy + 20 + z_side], outline=bcol, width=2)
            draw.rectangle(
                [c3_x + z_side + 8, zy + 20, c3_x + z_side * 2 + 8, zy + 20 + z_side],
                outline=bcol,
                width=2,
            )

        # Row caption bar
        cp = item["class_pct"]
        cap = (
            f"{item['label']} ({item['filename']}, {item['orig_shape']})  |  "
            f"Zero-Shot Time: {item['infer_ms']:.1f} ms  |  "
            f"Pred % -> body:{cp[1]:.1f}%  hole:{cp[2]:.2f}%  bevel:{cp[3]:.2f}%  frosted:{cp[4]:.2f}%"
        )
        draw.rectangle([pad, ry + row_h + 2, canvas_w - pad, ry + row_h + row_cap_h], fill=(32, 36, 44))
        draw.text((pad + 10, ry + row_h + 7), cap, fill=(230, 236, 245), font=f_cap)

    assert_inside_synthlab(out_path)
    canvas.save(out_path, quality=94, subsampling=0)


def _discover_v24_photos(v24_dir: Path) -> list[Path]:
    """Read-only discovery of 3 genuine camera JPG photos in V24 directory (prefers photos/ subfolder)."""
    photos_sub = v24_dir / "photos"
    search_root = photos_sub if photos_sub.exists() else v24_dir
    cands = []
    for p in sorted(search_root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in {".jpg", ".jpeg"}:
            continue
        low = str(p).lower()
        if any(tok in low for tok in ["mask", "overlay", "debug", "render", "plot", "sam", "crop", "vis", "result", "out", "block", "occl"]):
            continue
        cands.append(p)
    # Pick 3 evenly spaced photos across available camera shots (e.g., front + oblique angles)
    if len(cands) <= 3:
        return cands
    idxs = [0, len(cands) // 2, len(cands) - 1]
    return [cands[i] for i in idxs]


def main() -> None:
    ckpt_path = assert_inside_synthlab(ROOT / "checkpoints" / "best_model.pt")
    out_dir = assert_inside_synthlab(ROOT / "outputs" / "gate3")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = DINOv2DetailSegNet(
        num_classes=int(ckpt.get("num_classes", 5)),
        backbone_name=str(ckpt.get("backbone_name", "facebook/dinov2-base")),
        pretrained=False,
        fpn_dim=int(ckpt.get("fpn_dim", 192)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded frozen Gate 2 checkpoint (epoch {ckpt.get('epoch')}) on GPU 0", flush=True)

    # 1. U50 Zero-Shot Blind Test (exact 2 files specified in prompt!)
    u50_specs = [
        ("U50 正拍 (Front)", U50_DIR / "金属_正面_底板V2.jpg"),
        ("U50 斜拍 (Oblique)", U50_DIR / "金属_斜视_底板V2_手机对焦准.jpg"),
    ]
    u50_items = []
    for label, path in u50_specs:
        if not path.exists():
            raise FileNotFoundError(f"Expected U50 photo not found: {path}")
        rgb = _load_real_rgb(path)
        pred, ms = predict_zero_shot(model, rgb, device, infer_long_side=1022, use_tiled_refinement=True)
        cp = {c: round(float((pred == c).mean() * 100.0), 3) for c in range(5)}
        print(f"[U50] {path.name} ({rgb.shape[1]}x{rgb.shape[0]}) -> {ms:.1f} ms | pred%={cp}", flush=True)
        u50_items.append(
            {
                "label": label,
                "filename": path.name,
                "orig_shape": f"{rgb.shape[1]}x{rgb.shape[0]}",
                "rgb": rgb,
                "mask": pred,
                "infer_ms": ms,
                "class_pct": cp,
            }
        )

    u50_out = assert_inside_synthlab(out_dir / "gate3_u50_blind_test.jpg")
    render_three_column_board(
        u50_items,
        title="PhotoCAD-SynthLab Gate 3 | U50 真实实拍零样本盲测（零人工标注 / 零微调 / 零手工后处理）",
        subtitle="冻结 Gate 2 DINOv2-ViT-B/14+DetailFPN 权重 | 左：实拍原图 | 中：5 类预测叠加 + 红线标出 Class 2 透光孔口 | 右：4x 孔角/侧棱/磨砂特写",
        out_path=u50_out,
    )

    # 2. V24 Cross-Part Zero-Shot Blind Test (2~3 real photos discovered read-only!)
    v24_paths = _discover_v24_photos(V24_DIR)
    print(f"Discovered {len(v24_paths)} V24 real photos: {[p.name for p in v24_paths]}", flush=True)
    v24_items = []
    for idx, path in enumerate(v24_paths):
        rgb = _load_real_rgb(path)
        pred, ms = predict_zero_shot(model, rgb, device, infer_long_side=1022, use_tiled_refinement=True)
        cp = {c: round(float((pred == c).mean() * 100.0), 3) for c in range(5)}
        print(f"[V24] {path.name} ({rgb.shape[1]}x{rgb.shape[0]}) -> {ms:.1f} ms | pred%={cp}", flush=True)
        v24_items.append(
            {
                "label": f"V24 跨件实拍 #{idx + 1}",
                "filename": path.name,
                "orig_shape": f"{rgb.shape[1]}x{rgb.shape[0]}",
                "rgb": rgb,
                "mask": pred,
                "infer_ms": ms,
                "class_pct": cp,
            }
        )

    v24_out = assert_inside_synthlab(out_dir / "gate3_v24_blind_test.jpg")
    if v24_items:
        render_three_column_board(
            v24_items,
            title="PhotoCAD-SynthLab Gate 3 | V24 跨零件（YKK 裤链拉片）真实实拍零样本盲测",
            subtitle="冻结 Gate 2 权重跨零件直接泛化推理（零微调）| 左：实拍原图 | 中：5 类预测 + 红线标出 Class 2 孔口 | 右：4x 孔角/侧棱/磨砂特写",
            out_path=v24_out,
        )

    stats = {
        "checkpoint": str(ckpt_path),
        "checkpoint_epoch": ckpt.get("epoch"),
        "u50": [
            {k: v for k, v in it.items() if k not in ("rgb", "mask")}
            for it in u50_items
        ],
        "v24": [
            {k: v for k, v in it.items() if k not in ("rgb", "mask")}
            for it in v24_items
        ],
        "outputs": {
            "u50_blind_test": str(u50_out),
            "v24_blind_test": str(v24_out),
        },
    }
    stats_path = assert_inside_synthlab(out_dir / "gate3_blind_stats.json")
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nGate 3 blind tests saved:\n  U50: {u50_out}\n  V24: {v24_out}", flush=True)


if __name__ == "__main__":
    main()
