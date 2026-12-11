"""Gate 1.5 runner: generate 20 domain-calibrated 1024x1024 metal samples + inspection grids.

Strictly bound to GPU 0 (CUDA_VISIBLE_DEVICES=0) and isolated inside E:\\PhotoCAD-SynthLab.
Overwrites:
  - E:\\PhotoCAD-SynthLab\\outputs\\gate1\\gate1_20_samples_rgb.jpg
  - E:\\PhotoCAD-SynthLab\\outputs\\gate1\\gate1_20_samples_mask_overlay.jpg
  - E:\\PhotoCAD-SynthLab\\outputs\\gate1\\samples\\sample_XX_{rgb.jpg,mask.png}
  - E:\\PhotoCAD-SynthLab\\outputs\\gate1\\gate1_metrics.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(r"E:\PhotoCAD-SynthLab")
sys.path.insert(0, str(ROOT))

from src.gpu_guard import assert_inside_synthlab, enforce_gpu0, query_gpu0_memory_mib

enforce_gpu0()

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.gen_mesh import (
    SEM_BACKGROUND,
    SEM_FROSTED_RECESS,
    SEM_METAL_BODY,
    SEM_RAIL_BEVEL_SLOPE,
    SEM_SEE_THROUGH_HOLE,
    generate_random_metal_part,
)
from src.render_scene import init_mitsuba_gpu0, render_part_sample


CLASS_STYLE = {
    SEM_BACKGROUND: ("0: background", (120, 120, 120), 0.00),
    SEM_METAL_BODY: ("1: metal_body (incl. outer wall & hole wall)", (45, 130, 255), 0.32),
    SEM_SEE_THROUGH_HOLE: ("2: see_through_hole (true aperture)", (30, 245, 95), 0.56),
    SEM_RAIL_BEVEL_SLOPE: ("3: rail_bevel_slope (local rail/basin bevel)", (255, 155, 20), 0.54),
    SEM_FROSTED_RECESS: ("4: frosted_recess (sparkling EDM)", (235, 50, 220), 0.46),
}


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in [
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\msyh.ttc",
    ]:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _load_bold_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in [
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\msyhbd.ttc",
    ]:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return _load_font(size)


def make_mask_overlay(rgb: np.ndarray, mask: np.ndarray, draw_edges: bool = True) -> np.ndarray:
    """Blend translucent 5-class semantic overlay + crisp class edges onto RGB."""
    out = rgb.astype(np.float32).copy()
    for cid, (_, col, alpha) in CLASS_STYLE.items():
        if alpha <= 0.0:
            continue
        m = mask == cid
        if np.any(m):
            c_arr = np.array(col, dtype=np.float32)
            out[m] = out[m] * (1.0 - alpha) + c_arr * alpha

    out_u8 = np.clip(np.round(out), 0, 255).astype(np.uint8)
    if draw_edges:
        for cid, edge_col in [
            (SEM_RAIL_BEVEL_SLOPE, (255, 205, 80)),
            (SEM_FROSTED_RECESS, (255, 130, 245)),
            (SEM_SEE_THROUGH_HOLE, (110, 255, 145)),
        ]:
            bin_m = (mask == cid).astype(np.uint8)
            if bin_m.any():
                eroded = cv2.erode(bin_m, np.ones((3, 3), np.uint8), iterations=1)
                out_u8[(bin_m - eroded) > 0] = edge_col
    return out_u8


def find_best_hole_corner_crop(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    H, W = mask.shape
    hole_m = (mask == SEM_SEE_THROUGH_HOLE).astype(np.uint8)
    if hole_m.sum() < 50:
        return None
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(hole_m, connectivity=8)
    if num_labels <= 1:
        return None
    best_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x0, y0 = int(stats[best_lbl, cv2.CC_STAT_LEFT]), int(stats[best_lbl, cv2.CC_STAT_TOP])
    bw, bh = int(stats[best_lbl, cv2.CC_STAT_WIDTH]), int(stats[best_lbl, cv2.CC_STAT_HEIGHT])
    cx, cy = x0 + bw // 2, y0 + bh // 2
    cs = int(np.clip(round(max(bw, bh) * 2.1), 130, 220))
    rx0 = int(np.clip(cx - cs // 2, 0, W - cs))
    ry0 = int(np.clip(cy - cs // 2, 0, H - cs))
    return (rx0, ry0, rx0 + cs, ry0 + cs)


def find_best_rail_bevel_crop(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Locate a crisp 4x crop centered on a localized rail-end fade-out slope + frosted EDM edge."""
    H, W = mask.shape
    bev_m = (mask == SEM_RAIL_BEVEL_SLOPE).astype(np.uint8)
    edm_m = (mask == SEM_FROSTED_RECESS).astype(np.uint8)
    if bev_m.sum() < 120:
        return None
    # Prefer the junction where rail bevel (3) meets frosted EDM (4) and metal body (1)
    if edm_m.sum() > 100:
        bev_dil = cv2.dilate(bev_m, np.ones((17, 17), np.uint8))
        junc = (bev_dil > 0) & (edm_m > 0)
        ys, xs = np.where(junc)
    else:
        ys, xs = np.where(bev_m > 0)
    if len(xs) == 0:
        ys, xs = np.where(bev_m > 0)
    # Pick a corner of the junction (typically right where rail fade-out meets head & basin!)
    cx = int(np.percentile(xs, 30))
    cy = int(np.percentile(ys, 35))
    cs = 200
    rx0 = int(np.clip(cx - cs // 2, 0, W - cs))
    ry0 = int(np.clip(cy - cs // 2, 0, H - cs))
    return (rx0, ry0, rx0 + cs, ry0 + cs)


def build_rgb_grid(samples: list[dict], out_path: Path, tile_size: int = 540) -> None:
    rows, cols = 4, 5
    pad = 14
    label_h = 30
    header_h = 74

    canvas_w = pad + cols * (tile_size + pad)
    canvas_h = header_h + rows * (tile_size + label_h + pad) + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 26, 30))
    draw = ImageDraw.Draw(canvas)

    f_title = _load_bold_font(28)
    f_sub = _load_font(17)
    f_cap = _load_font(14)

    draw.text(
        (pad, 14),
        "PhotoCAD-SynthLab  |  Gate 1.5 Calibrated: 20 Synthetic Dirty Metal Samples (1024x1024 Pure RGB)",
        fill=(242, 245, 250),
        font=f_title,
    )
    draw.text(
        (pad, 48),
        "Framed Rail+Basin Topology (>=75%) | Smooth Electroplated Chrome/Ni/Zn (>=65%) + Glare Bars | Sparkling EDM | Halftone Dot Board | 50% Tight Macro",
        fill=(165, 175, 190),
        font=f_sub,
    )

    topo_short = {
        "u_rail_fadeout_basin": "URail",
        "o_frame_shoulder_basin": "OFrame",
        "twin_rail_valley": "2Rail",
        "local_flank_bevel": "LocBev",
    }

    for idx, item in enumerate(samples):
        r, c = idx // cols, idx % cols
        x = pad + c * (tile_size + pad)
        y = header_h + r * (tile_size + label_h + pad)

        tile = Image.fromarray(item["rgb"]).resize((tile_size, tile_size), Image.LANCZOS)
        canvas.paste(tile, (x, y))

        m = item["meta"]
        fr_tag = "Macro" if m["framing_mode"] == "macro_aligned" else "Obliq"
        cap = (
            f"#{idx:02d} {fr_tag} {m['cam_tilt_deg']:.0f}deg | {topo_short.get(m['topology'], m['topology'])} | "
            f"{m['alloy']} | {m['board_type']}"
        )
        draw.rectangle([x, y + tile_size, x + tile_size, y + tile_size + label_h], fill=(35, 38, 44))
        draw.text((x + 8, y + tile_size + 7), cap, fill=(215, 222, 232), font=f_cap)

    assert_inside_synthlab(out_path)
    canvas.save(out_path, quality=94, subsampling=0)


def build_mask_overlay_grid(samples: list[dict], out_path: Path, tile_size: int = 540) -> None:
    """Build 4x5 semantic mask overlay grid + legend + 4x Hole-Corner & Rail-Bevel close-ups."""
    rows, cols = 4, 5
    pad = 14
    label_h = 30
    header_h = 122

    # Pick 2 best HOLE-CORNER zooms (including at least 1 over halftone_dot_paper!)
    # and 2 best RAIL-BEVEL + SPARKLING EDM zooms (from u_rail_fadeout_basin / o_frame_shoulder_basin!)
    hole_cands = []
    for idx, item in enumerate(samples):
        m = item["meta"]
        crop = find_best_hole_corner_crop(item["mask"])
        if crop is None:
            continue
        hole_pct = m["class_pixel_pct"].get(2, 0.0)
        score = (
            (2.2 if m["cam_tilt_deg"] >= 20.0 else 0.9)
            + min(hole_pct, 2.2)
            + (1.4 if m["board_type"] == "halftone_dot_paper" else 0.5)
        )
        hole_cands.append((score, idx, crop, "HOLE"))
    hole_cands.sort(key=lambda t: t[0], reverse=True)
    picked_holes = hole_cands[:2]
    used_indices = {t[1] for t in picked_holes}

    bevel_cands = []
    for idx, item in enumerate(samples):
        if idx in used_indices:
            continue
        m = item["meta"]
        if m["topology"] not in ("u_rail_fadeout_basin", "o_frame_shoulder_basin"):
            continue
        crop = find_best_rail_bevel_crop(item["mask"])
        if crop is None:
            continue
        score = (
            (1.6 if m["topology"] == "u_rail_fadeout_basin" else 1.2)
            + (1.0 if m["finish_type"] == "electroplated" else 0.3)
            + min(m["class_pixel_pct"].get(4, 0.0), 4.0) * 0.3
            + (0.8 if m["framing_mode"] == "macro_aligned" else 0.5)
        )
        bevel_cands.append((score, idx, crop, "RAIL/EDM"))
    bevel_cands.sort(key=lambda t: t[0], reverse=True)
    picked_bevels = bevel_cands[:2]

    zoom_picks = picked_holes + picked_bevels  # 4 panels: 2 HOLE + 2 RAIL/EDM
    zoom_map = {idx: (z_rank, crop, ztype) for z_rank, (_, idx, crop, ztype) in enumerate(zoom_picks)}

    zoom_header_h = 56
    zoom_panel_h = 330
    canvas_w = pad + cols * (tile_size + pad)
    grid_bottom = header_h + rows * (tile_size + label_h + pad)
    canvas_h = grid_bottom + zoom_header_h + zoom_panel_h + pad * 2

    canvas = Image.new("RGB", (canvas_w, canvas_h), (20, 22, 26))
    draw = ImageDraw.Draw(canvas)

    f_title = _load_bold_font(28)
    f_sub = _load_font(17)
    f_leg = _load_bold_font(15)
    f_cap = _load_font(14)
    f_ztitle = _load_bold_font(21)

    draw.text(
        (pad, 14),
        "PhotoCAD-SynthLab  |  Gate 1.5: Calibrated 5-Class Exact Ray-Traced GT + 4x Hole & Rail-Bevel Close-Ups",
        fill=(242, 245, 250),
        font=f_title,
    )
    draw.text(
        (pad, 48),
        "Class 3 (Orange) strictly labels ONLY local rail fade-out ramps / shoulder ramps / basin bevel walls (0% full 360-deg rings); outer walls & dark hole walls stay Class 1 (Blue)!",
        fill=(170, 182, 198),
        font=f_sub,
    )

    # Legend bar
    ly = 78
    draw.rectangle([pad, ly, canvas_w - pad, ly + 34], fill=(32, 36, 42))
    lx = pad + 14
    for cid in [0, 1, 2, 3, 4]:
        name, col, _ = CLASS_STYLE[cid]
        draw.rectangle([lx, ly + 7, lx + 20, ly + 27], fill=col, outline=(235, 235, 235), width=1)
        draw.text((lx + 28, ly + 8), name, fill=(238, 242, 248), font=f_leg)
        lx += 28 + int(draw.textlength(name, font=f_leg)) + 26

    for idx, item in enumerate(samples):
        r, c = idx // cols, idx % cols
        x = pad + c * (tile_size + pad)
        y = header_h + r * (tile_size + label_h + pad)

        overlay = make_mask_overlay(item["rgb"], item["mask"], draw_edges=True)
        if idx in zoom_map:
            z_rank, (cx0, cy0, cx1, cy1), ztype = zoom_map[idx]
            ov_box = overlay.copy()
            box_col = (255, 240, 40) if ztype == "HOLE" else (255, 165, 30)
            cv2.rectangle(ov_box, (cx0, cy0), (cx1, cy1), box_col, 5)
            tile = Image.fromarray(ov_box).resize((tile_size, tile_size), Image.LANCZOS)
            canvas.paste(tile, (x, y))
            badge = f"4x {chr(65 + z_rank)} ({ztype})"
            bw_b = int(draw.textlength(badge, font=f_leg)) + 16
            draw.rectangle([x + 6, y + 6, x + 6 + bw_b, y + 32], fill=box_col)
            draw.text((x + 14, y + 9), badge, fill=(15, 15, 20), font=f_leg)
        else:
            tile = Image.fromarray(overlay).resize((tile_size, tile_size), Image.LANCZOS)
            canvas.paste(tile, (x, y))

        m = item["meta"]
        cp = m["class_pixel_pct"]
        cap = (
            f"#{idx:02d} {m['cam_tilt_deg']:.0f}deg clip:{m['metal_clipped_pct']:.1f}% | "
            f"1:{cp[1]:.1f}% 2:{cp[2]:.2f}% 3:{cp[3]:.1f}% 4:{cp[4]:.1f}%"
        )
        draw.rectangle([x, y + tile_size, x + tile_size, y + tile_size + label_h], fill=(35, 38, 44))
        draw.text((x + 8, y + tile_size + 7), cap, fill=(215, 222, 232), font=f_cap)

    # Bottom 4x Close-up section
    zy = grid_bottom + 8
    draw.rectangle([pad, zy, canvas_w - pad, zy + 42], fill=(34, 42, 54))
    draw.text(
        (pad + 14, zy + 9),
        "4x CLOSE-UP PROOF: ZOOM A-B = Hole-Corner Aperture vs Dark Wall | ZOOM C-D = Localized Rail Fade-Out Bevel (Orange) & Sparkling EDM Recess (Magenta)",
        fill=(255, 238, 90),
        font=f_ztitle,
    )

    pair_y = zy + zoom_header_h
    n_zoom = len(zoom_picks)
    if n_zoom > 0:
        avail_w = canvas_w - pad * (n_zoom + 1)
        pair_w = avail_w // n_zoom
        half_w = (pair_w - 6) // 2
        img_h = zoom_panel_h - 36

        for z_rank, (_, idx, (cx0, cy0, cx1, cy1), ztype) in enumerate(zoom_picks):
            item = samples[idx]
            m = item["meta"]
            px = pad + z_rank * (pair_w + pad)

            rgb_crop = item["rgb"][cy0:cy1, cx0:cx1]
            mask_crop = item["mask"][cy0:cy1, cx0:cx1]
            ov_crop = make_mask_overlay(rgb_crop, mask_crop, draw_edges=True)

            side = min(half_w, img_h)
            rgb_z = Image.fromarray(rgb_crop).resize((side, side), Image.NEAREST)
            ov_z = Image.fromarray(ov_crop).resize((side, side), Image.NEAREST)

            x_off = px + (pair_w - (side * 2 + 6)) // 2
            canvas.paste(rgb_z, (x_off, pair_y))
            canvas.paste(ov_z, (x_off + side + 6, pair_y))

            b_col = (255, 230, 30) if ztype == "HOLE" else (255, 165, 30)
            draw.rectangle([x_off, pair_y, x_off + side, pair_y + side], outline=b_col, width=2)
            draw.rectangle(
                [x_off + side + 6, pair_y, x_off + side * 2 + 6, pair_y + side],
                outline=(30, 245, 95) if ztype == "HOLE" else (235, 80, 220),
                width=2,
            )
            if ztype == "HOLE":
                z_cap = (
                    f"ZOOM {chr(65 + z_rank)} [HOLE] (#{idx:02d}): Tilt={m['cam_tilt_deg']:.0f}deg, "
                    f"Draft={m['hole_draft_degs']}deg, {m['board_type']} | RGB vs GT"
                )
            else:
                z_cap = (
                    f"ZOOM {chr(65 + z_rank)} [RAIL/EDM] (#{idx:02d}): {m['topology']}, "
                    f"Ramp={m['bevel_angle_deg']:.0f}deg, {m['alloy']} | RGB vs GT"
                )
            draw.rectangle([px, pair_y + side + 4, px + pair_w, pair_y + side + 34], fill=(35, 38, 44))
            draw.text((px + 8, pair_y + side + 10), z_cap, fill=(235, 240, 248), font=f_cap)

    assert_inside_synthlab(out_path)
    canvas.save(out_path, quality=94, subsampling=0)


def main() -> None:
    out_dir = assert_inside_synthlab(ROOT / "outputs" / "gate1")
    samples_dir = assert_inside_synthlab(out_dir / "samples")
    samples_dir.mkdir(parents=True, exist_ok=True)

    init_mitsuba_gpu0()

    # Exact Gate 1.5 calibrated 20-sample schedule:
    # - Topology: 10 u_rail_fadeout_basin + 5 o_frame_shoulder_basin + 2 twin_rail_valley = 17/20 (85% framed rail-basin!)
    #             + 3/20 (15% <= 20%) local_flank_bevel; ZERO 360° perimeter_crown!
    # - Alloy:    13/20 (65% >= 55%) smooth isotropic electroplated (chrome/nickel/zinc)
    #             + 7/20 (35%) brushed_steel / dark_gunmetal / satin_zamak
    # - Board:    5/20 (25%) halftone_dot_paper + 6/20 charuco_paper + 5/20 mm_grid_paper
    #             + 2/20 frosted_acrylic_grid + 2/20 dark_cutting_mat
    # - Framing:  10/20 (50%) tight upright/horizontal macro + 10/20 (50%) oblique rotated
    topos = [
        "u_rail_fadeout_basin", "o_frame_shoulder_basin", "u_rail_fadeout_basin", "twin_rail_valley", "local_flank_bevel",
        "u_rail_fadeout_basin", "o_frame_shoulder_basin", "u_rail_fadeout_basin", "u_rail_fadeout_basin", "o_frame_shoulder_basin",
        "u_rail_fadeout_basin", "local_flank_bevel", "o_frame_shoulder_basin", "u_rail_fadeout_basin", "twin_rail_valley",
        "u_rail_fadeout_basin", "o_frame_shoulder_basin", "u_rail_fadeout_basin", "local_flank_bevel", "u_rail_fadeout_basin",
    ]
    alloys = [
        "electroplated_chrome", "electroplated_nickel", "electroplated_zinc", "brushed_steel", "electroplated_chrome",
        "electroplated_nickel", "dark_gunmetal", "electroplated_zinc", "electroplated_chrome", "satin_zamak",
        "electroplated_nickel", "electroplated_zinc", "brushed_steel", "electroplated_chrome", "dark_gunmetal",
        "electroplated_zinc", "electroplated_chrome", "electroplated_nickel", "satin_zamak", "dark_gunmetal",
    ]
    boards = [
        "halftone_dot_paper", "charuco_paper", "mm_grid_paper", "halftone_dot_paper", "frosted_acrylic_grid",
        "charuco_paper", "halftone_dot_paper", "mm_grid_paper", "charuco_paper", "dark_cutting_mat",
        "halftone_dot_paper", "mm_grid_paper", "charuco_paper", "frosted_acrylic_grid", "mm_grid_paper",
        "halftone_dot_paper", "charuco_paper", "dark_cutting_mat", "mm_grid_paper", "charuco_paper",
    ]
    framings = ["macro_aligned" if (i % 2 == 0) else "oblique_free" for i in range(20)]

    samples_data: list[dict] = []
    metrics_rows: list[dict] = []
    peak_vram_mib = 0
    total_vram_mib = 0

    t_batch0 = time.perf_counter()
    for idx in range(20):
        seed = 31500 + idx * 23
        force_frosted = idx not in (11, 18)  # 18/20 with EDM recess, 2/20 plain negative diversity
        harsh_glare = (alloys[idx].startswith("electroplated") and idx % 2 == 0) or (idx % 4 == 1)

        t_mesh0 = time.perf_counter()
        part = generate_random_metal_part(
            seed=seed,
            force_frosted=force_frosted,
            topology_override=topos[idx],
        )
        mesh_t = time.perf_counter() - t_mesh0

        res = render_part_sample(
            part=part,
            seed=seed,
            resolution=1024,
            spp=128,
            framing_mode=framings[idx],
            force_harsh_glare=harsh_glare,
            alloy_override=alloys[idx],
            board_override=boards[idx],
        )

        used_mib, tot_mib = query_gpu0_memory_mib()
        peak_vram_mib = max(peak_vram_mib, used_mib)
        total_vram_mib = tot_mib

        rgb_path = assert_inside_synthlab(samples_dir / f"sample_{idx:02d}_rgb.jpg")
        msk_path = assert_inside_synthlab(samples_dir / f"sample_{idx:02d}_mask.png")
        Image.fromarray(res.rgb_uint8).save(rgb_path, quality=94)
        Image.fromarray(res.mask_uint8).save(msk_path)

        m = res.metadata
        row = {
            "index": idx,
            "seed": seed,
            "mesh_time_s": round(mesh_t, 4),
            "render_time_s": round(res.render_time_s, 4),
            "mask_time_s": round(res.mask_time_s, 4),
            "post_time_s": round(res.post_time_s, 4),
            "total_sample_time_s": round(mesh_t + res.total_time_s, 4),
            "gpu0_vram_used_mib": used_mib,
            **m,
        }
        metrics_rows.append(row)
        samples_data.append({"rgb": res.rgb_uint8, "mask": res.mask_uint8, "meta": m})

        print(
            f"[{idx+1:02d}/20] {m['topology']:22s} | {m['alloy']:20s} | {m['board_type']:20s} | "
            f"{m['framing_mode']:13s} {m['cam_tilt_deg']:4.1f}deg | clip={m['metal_clipped_pct']:4.1f}% | "
            f"ren={res.render_time_s:.3f}s tot={row['total_sample_time_s']:.3f}s | "
            f"c2={m['class_pixel_pct'][2]:.2f}% c3={m['class_pixel_pct'][3]:.2f}% c4={m['class_pixel_pct'][4]:.2f}%"
        )

    batch_elapsed = time.perf_counter() - t_batch0

    rgb_grid_path = assert_inside_synthlab(out_dir / "gate1_20_samples_rgb.jpg")
    ov_grid_path = assert_inside_synthlab(out_dir / "gate1_20_samples_mask_overlay.jpg")
    build_rgb_grid(samples_data, rgb_grid_path)
    build_mask_overlay_grid(samples_data, ov_grid_path)

    steady = metrics_rows[1:]
    avg_render_s = float(np.mean([r["render_time_s"] for r in steady]))
    avg_total_s = float(np.mean([r["total_sample_time_s"] for r in steady]))
    est_2000_min = (avg_total_s * 2000.0) / 60.0

    summary = {
        "stage": "Gate 1.5 (Domain Calibrated)",
        "n_samples": 20,
        "resolution": "1024x1024",
        "spp": 128,
        "engine": "Mitsuba 3.9.1 (cuda_ad_rgb, NVIDIA OptiX, BSD-3-Clause)",
        "framed_rail_basin_pct": round(
            sum(1 for r in metrics_rows if r["topology"] != "local_flank_bevel") / 20.0 * 100.0, 1
        ),
        "electroplated_smooth_pct": round(
            sum(1 for r in metrics_rows if r["alloy"].startswith("electroplated")) / 20.0 * 100.0, 1
        ),
        "halftone_board_pct": round(
            sum(1 for r in metrics_rows if r["board_type"] == "halftone_dot_paper") / 20.0 * 100.0, 1
        ),
        "macro_aligned_pct": round(
            sum(1 for r in metrics_rows if r["framing_mode"] == "macro_aligned") / 20.0 * 100.0, 1
        ),
        "gpu0_peak_vram_mib": peak_vram_mib,
        "gpu0_total_vram_mib": total_vram_mib,
        "batch_20_elapsed_s": round(batch_elapsed, 2),
        "steady_avg_gpu_render_s": round(avg_render_s, 3),
        "steady_avg_end_to_end_s": round(avg_total_s, 3),
        "estimated_2000_samples_min": round(est_2000_min, 1),
        "outputs": {
            "rgb_grid": str(rgb_grid_path),
            "mask_overlay_grid": str(ov_grid_path),
            "samples_dir": str(samples_dir),
        },
        "samples": metrics_rows,
    }
    metrics_path = assert_inside_synthlab(out_dir / "gate1_metrics.json")
    metrics_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== GATE 1.5 SUMMARY ===")
    print(f"20 samples completed in {batch_elapsed:.2f}s | Peak GPU0 VRAM: {peak_vram_mib}/{total_vram_mib} MiB")
    print(f"Framed rail+basin: {summary['framed_rail_basin_pct']}% | Electroplated smooth: {summary['electroplated_smooth_pct']}% | Halftone board: {summary['halftone_board_pct']}% | Tight macro: {summary['macro_aligned_pct']}%")
    print(f"Steady-state GPU render: {avg_render_s:.3f}s | End-to-end: {avg_total_s:.3f}s | Projected 2,000 samples: ~{est_2000_min:.1f} min")


if __name__ == "__main__":
    main()
