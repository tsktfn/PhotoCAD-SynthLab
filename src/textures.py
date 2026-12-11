"""Procedural PBR textures, crisp EDM sparkle normal maps, halftone/ChArUco boards & HDR envmaps.

Gate 1.5 calibration:
  - Isotropic smooth electroplated zinc/nickel/chrome maps (no heavy brushing streaks, subtle orange peel)
  - High-contrast sparkling EDM spark-erosion micro-facet normal + bimodal roughness maps
  - New printed fine grey halftone / dot-matrix calibration board (~25% share)
  - High-contrast indoor HDR envmap with bright specular glare bars & dark camera reflections
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter


# ---------------------------------------------------------------------------
# 1a. Isotropic Smooth Electroplated Zinc / Nickel / Chrome Maps (>=55% share)
# ---------------------------------------------------------------------------


def make_electroplated_maps(
    rng: np.random.Generator,
    base_rough: float,
    size: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate isotropic (alpha_u, alpha_v, orange_peel_bump) for smooth electroplated metal.

    No heavy directional brushing streaks; features realistic subtle die-cast orange-peel
    micro-waviness, faint handling smudges, and delicate hairline micro-scratches.
    """
    # Subtle die-cast orange-peel undulation
    peel_lo = rng.standard_normal((size // 8, size // 8)).astype(np.float32)
    peel = cv2.resize(peel_lo, (size, size), interpolation=cv2.INTER_CUBIC)
    peel = gaussian_filter(peel, sigma=6.5, mode="wrap")
    peel = peel / (peel.std() + 1e-6)

    # Very fine isotropic plating micro-grain
    grain = gaussian_filter(rng.standard_normal((size, size)).astype(np.float32), sigma=1.4, mode="wrap")
    grain = grain / (grain.std() + 1e-6)

    # Faint oil / fingerprint smudge patches
    smudge_lo = rng.standard_normal((size // 12, size // 12)).astype(np.float32)
    smudge = cv2.resize(smudge_lo, (size, size), interpolation=cv2.INTER_CUBIC)
    smudge = gaussian_filter(smudge, sigma=20.0, mode="wrap")
    smudge = smudge / (smudge.std() + 1e-6)

    # Delicate sparse hairline handling scratches
    scratches = np.zeros((size, size), dtype=np.float32)
    n_scratches = int(rng.integers(10, 32))
    for _ in range(n_scratches):
        x0 = int(rng.integers(0, size))
        y0 = int(rng.integers(0, size))
        ang = float(rng.uniform(0, 2 * math.pi))
        length = float(rng.uniform(18, 120))
        x1 = int(x0 + length * math.cos(ang))
        y1 = int(y0 + length * math.sin(ang))
        cv2.line(scratches, (x0, y0), (x1, y1), float(rng.uniform(0.25, 0.75)), 1, lineType=cv2.LINE_AA)
    scratches = gaussian_filter(scratches, sigma=0.5, mode="wrap")

    # Isotropic low roughness (0.055 ~ 0.19)
    alpha = base_rough * (1.0 + 0.16 * smudge + 0.06 * grain) + 0.045 * scratches
    alpha = np.clip(alpha, 0.04, 0.30).astype(np.float32)[..., None]

    # Delicate orange-peel + tiny scratch heightmap
    bump = 0.5 + 0.14 * peel + 0.04 * grain - 0.12 * scratches
    bump = np.clip(bump, 0.0, 1.0).astype(np.float32)[..., None]
    return alpha, alpha.copy(), bump


# ---------------------------------------------------------------------------
# 1b. Brushed / Satin Metal Maps (~35% generalization share)
# ---------------------------------------------------------------------------


def make_metal_brushed_maps(
    rng: np.random.Generator,
    base_rough_u: float,
    base_rough_v: float,
    size: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate anisotropic brushed metal + fine scratches + smudge maps."""
    noise_raw = rng.standard_normal((size, size)).astype(np.float32)
    brush_angle_deg = float(rng.choice([0.0, 90.0]) + rng.uniform(-8.0, 8.0))
    streaks = gaussian_filter(noise_raw, sigma=(0.9, 13.0), mode="wrap")
    streaks = streaks / (streaks.std() + 1e-6)

    if abs(brush_angle_deg) > 1.0:
        M = cv2.getRotationMatrix2D((size / 2, size / 2), brush_angle_deg, 1.0)
        streaks = cv2.warpAffine(streaks, M, (size, size), borderMode=cv2.BORDER_WRAP)

    smudge_raw = rng.standard_normal((size // 8, size // 8)).astype(np.float32)
    smudge = cv2.resize(smudge_raw, (size, size), interpolation=cv2.INTER_CUBIC)
    smudge = gaussian_filter(smudge, sigma=18.0, mode="wrap")
    smudge = smudge / (smudge.std() + 1e-6)

    scratch_layer = np.zeros((size, size), dtype=np.float32)
    for _ in range(int(rng.integers(20, 65))):
        x0 = int(rng.integers(0, size))
        y0 = int(rng.integers(0, size))
        ang = float(rng.uniform(0, 2 * math.pi))
        length = float(rng.uniform(14, 130))
        x1 = int(x0 + length * math.cos(ang))
        y1 = int(y0 + length * math.sin(ang))
        cv2.line(scratch_layer, (x0, y0), (x1, y1), float(rng.uniform(0.3, 0.9)), 1, lineType=cv2.LINE_AA)
    scratch_layer = gaussian_filter(scratch_layer, sigma=0.55, mode="wrap")

    peel_raw = rng.standard_normal((size // 4, size // 4)).astype(np.float32)
    peel = cv2.resize(peel_raw, (size, size), interpolation=cv2.INTER_CUBIC)
    peel = gaussian_filter(peel, sigma=4.5, mode="wrap")
    peel = peel / (peel.std() + 1e-6)

    var_u = base_rough_u * (1.0 + 0.16 * streaks + 0.14 * smudge) + 0.07 * scratch_layer
    var_v = base_rough_v * (1.0 + 0.14 * streaks + 0.14 * smudge) + 0.07 * scratch_layer
    alpha_u = np.clip(var_u, 0.03, 0.55).astype(np.float32)[..., None]
    alpha_v = np.clip(var_v, 0.03, 0.55).astype(np.float32)[..., None]

    bump = 0.5 + 0.07 * streaks + 0.05 * peel - 0.16 * scratch_layer
    bump = np.clip(bump, 0.0, 1.0).astype(np.float32)[..., None]
    return alpha_u, alpha_v, bump


# ---------------------------------------------------------------------------
# 2. High-Contrast Sparkling EDM / Frosted Spark-Erosion Normal & Roughness Maps
# ---------------------------------------------------------------------------


def make_edm_frosted_maps(
    rng: np.random.Generator,
    base_rough: float = 0.28,
    size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate crisp, glittering EDM spark-erosion micro-facet normal + bimodal roughness maps.

    Produces high-contrast alternating bright metallic glints and dark micro-pits
    under oblique lighting (not flat grey paint!).
    """
    # Sharp crystalline micro-facets (very small blur sigma so facets glint cleanly!)
    micro_facets = rng.standard_normal((size, size)).astype(np.float32)
    micro_facets = gaussian_filter(micro_facets, sigma=0.45, mode="wrap")
    micro_facets = micro_facets / (micro_facets.std() + 1e-6)

    # Medium-scale EDM discharge craters (distinct rounded bead-blast / spark-erosion dimples)
    craters = np.zeros((size, size), dtype=np.float32)
    n_craters = int(rng.integers(2600, 4800))
    xs = rng.integers(0, size, size=n_craters)
    ys = rng.integers(0, size, size=n_craters)
    amps = rng.uniform(0.6, 1.5, size=n_craters).astype(np.float32)
    craters[ys, xs] = amps
    craters = gaussian_filter(craters, sigma=1.25, mode="wrap")
    craters = craters / (craters.std() + 1e-6)

    # Secondary coarser bead-blast undulation
    coarse_lo = rng.standard_normal((size // 3, size // 3)).astype(np.float32)
    coarse = cv2.resize(coarse_lo, (size, size), interpolation=cv2.INTER_LINEAR)
    coarse = gaussian_filter(coarse, sigma=1.6, mode="wrap")
    coarse = coarse / (coarse.std() + 1e-6)

    height = 0.56 * micro_facets - 0.52 * craters + 0.24 * coarse

    # Optional crisp micro-knurl / stipple grid on ~25% of EDM recesses
    if float(rng.random()) < 0.25:
        freq = float(rng.uniform(28.0, 48.0))
        grid = np.linspace(0, 2 * math.pi * freq, size, endpoint=False, dtype=np.float32)
        gx, gy = np.meshgrid(grid, grid)
        height += 0.42 * np.sin(gx) * np.sin(gy)

    # Crisp high-contrast tangent-space normal map (strong facet tilts -> glittering metallic sparkles!)
    strength = float(rng.uniform(3.2, 5.0))
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5 * strength
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5 * strength
    dz = np.ones_like(dx)
    inv_len = 1.0 / np.sqrt(dx * dx + dy * dy + dz * dz + 1e-8)
    nx = -dx * inv_len
    ny = -dy * inv_len
    nz = dz * inv_len
    normal_map = np.stack([0.5 * nx + 0.5, 0.5 * ny + 0.5, 0.5 * nz + 0.5], axis=-1).astype(np.float32)
    normal_map = np.clip(normal_map, 0.0, 1.0)

    # Bimodal micro-facet roughness:
    # Raised micro-facet peaks stay sharp & glossy (alpha ~ 0.09~0.16) to catch bright metallic glints,
    # while recessed spark-eroded micro-craters stay matte & rough (alpha ~ 0.36~0.54)!
    sparkle_mask = (micro_facets > 0.65).astype(np.float32)
    rmap = base_rough + 0.14 * np.clip(craters, -1.0, 2.0) - 0.16 * sparkle_mask
    rmap = np.clip(rmap, 0.085, 0.58).astype(np.float32)[..., None]
    return normal_map, rmap


# ---------------------------------------------------------------------------
# 3. Calibration Board / Baseplate Textures (incl. NEW Halftone Dot-Matrix Paper!)
# ---------------------------------------------------------------------------


def make_baseplate_texture(
    rng: np.random.Generator,
    board_size_mm: float = 260.0,
    res: int = 1536,
    board_override: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Generate photorealistic dirty calibration board / workbench texture (linear RGB float32).

    Includes ~25% printed fine grey halftone / dot-matrix calibration paper so
    through-holes reveal authentic macro-scale halftone dot patterns!
    """
    if board_override is not None:
        board_type = board_override
    else:
        board_type = str(
            rng.choice(
                [
                    "halftone_dot_paper",
                    "charuco_paper",
                    "mm_grid_paper",
                    "frosted_acrylic_grid",
                    "dark_cutting_mat",
                ],
                p=[0.26, 0.29, 0.25, 0.12, 0.08],
            )
        )
    px_per_mm = res / board_size_mm

    if board_type == "halftone_dot_paper":
        # Authentic laser/inkjet-printed calibration board with fine grey halftone dot screen!
        # Under macro lens (and seen through holes!), shows crisp rotated 45° / 0° grey dot-matrix!
        paper_tint = np.array(
            [rng.uniform(0.84, 0.94), rng.uniform(0.84, 0.94), rng.uniform(0.81, 0.92)],
            dtype=np.float32,
        )
        img = np.ones((res, res, 3), dtype=np.float32) * paper_tint

        # Build rotated halftone dot screen (pitch ~ 0.35 ~ 0.65 mm so clearly visible in macro & 4x zooms!)
        pitch_mm = float(rng.uniform(0.36, 0.68))
        pitch_px = max(2.2, pitch_mm * px_per_mm)
        screen_ang = math.radians(float(rng.choice([0.0, 30.0, 45.0]) + rng.uniform(-4.0, 4.0)))
        yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
        u_rot = (xx * math.cos(screen_ang) + yy * math.sin(screen_ang)) / pitch_px
        v_rot = (-xx * math.sin(screen_ang) + yy * math.cos(screen_ang)) / pitch_px
        du = np.abs((u_rot - np.floor(u_rot)) - 0.5)
        dv = np.abs((v_rot - np.floor(v_rot)) - 0.5)
        dist = np.sqrt(du * du + dv * dv)

        # Halftone dot radius varies subtly across printed calibration zones (light grey + mid grey bands)
        zone_mm = float(rng.uniform(8.0, 16.0))
        zone_px = max(32, int(round(zone_mm * px_per_mm)))
        zx = (xx // zone_px).astype(np.int32)
        zy = (yy // zone_px).astype(np.int32)
        # Subtle grey checkerboard / calibration tone patches
        patch_mode = str(rng.choice(["uniform_screen", "grey_checker_screen", "crosshair_screen"]))
        if patch_mode == "grey_checker_screen":
            is_darker = ((zx + zy) % 2) == 0
            dot_rad = np.where(is_darker, float(rng.uniform(0.28, 0.37)), float(rng.uniform(0.16, 0.24)))
        else:
            dot_rad = np.full((res, res), float(rng.uniform(0.20, 0.32)), dtype=np.float32)

        # Smooth anti-aliased halftone micro-dots
        dot_alpha = np.clip((dot_rad - dist) / 0.08 + 0.5, 0.0, 1.0).astype(np.float32)
        dot_ink = np.array([rng.uniform(0.22, 0.44)] * 3, dtype=np.float32)
        img = img * (1.0 - dot_alpha[..., None]) + dot_ink * dot_alpha[..., None]

        # Subtle printed calibration ruler / crosshair marks every 10mm
        step_10mm = 10.0 * px_per_mm
        line_c = np.array([rng.uniform(0.20, 0.38)] * 3, dtype=np.float32)
        ox = float(rng.uniform(0, step_10mm))
        oy = float(rng.uniform(0, step_10mm))
        for idx in range(-2, int(res / step_10mm) + 4):
            px_x = int(round(idx * step_10mm - ox))
            px_y = int(round(idx * step_10mm - oy))
            if patch_mode == "crosshair_screen":
                for idy in range(-2, int(res / step_10mm) + 4):
                    py_y = int(round(idy * step_10mm - oy))
                    if 4 <= px_x < res - 4 and 4 <= py_y < res - 4:
                        img[py_y - 1 : py_y + 1, px_x - 5 : px_x + 6] = line_c
                        img[py_y - 5 : py_y + 6, px_x - 1 : px_x + 1] = line_c
            else:
                if 0 <= px_x < res - 1:
                    img[:, px_x : px_x + 1] = img[:, px_x : px_x + 1] * 0.6 + line_c * 0.4
                if 0 <= px_y < res - 1:
                    img[px_y : px_y + 1, :] = img[px_y : px_y + 1, :] * 0.6 + line_c * 0.4
        roughness = float(rng.uniform(0.60, 0.85))

    elif board_type == "charuco_paper":
        paper_tint = np.array(
            [rng.uniform(0.84, 0.95), rng.uniform(0.83, 0.94), rng.uniform(0.79, 0.92)],
            dtype=np.float32,
        )
        ink_col = np.array([rng.uniform(0.06, 0.15)] * 3, dtype=np.float32)
        img = np.ones((res, res, 3), dtype=np.float32) * paper_tint

        sq_mm = float(rng.uniform(5.5, 9.5))
        sq_px = max(24, int(round(sq_mm * px_per_mm)))
        ox = int(rng.integers(0, sq_px))
        oy = int(rng.integers(0, sq_px))

        for cy in range(-1, res // sq_px + 2):
            for cx in range(-1, res // sq_px + 2):
                x0 = cx * sq_px - ox
                y0 = cy * sq_px - oy
                x1, y1 = x0 + sq_px, y0 + sq_px
                xa, xb = max(0, x0), min(res, x1)
                ya, yb = max(0, y0), min(res, y1)
                if xa >= xb or ya >= yb:
                    continue
                if (cx + cy) % 2 == 0:
                    img[ya:yb, xa:xb] = ink_col
                elif (cx * 31 + cy * 17) % 3 != 0:
                    pad = int(round(sq_px * 0.16))
                    mx0, my0, mx1, my1 = x0 + pad, y0 + pad, x1 - pad, y1 - pad
                    if mx0 >= 0 and my0 >= 0 and mx1 <= res and my1 <= res and (mx1 - mx0) >= 18:
                        img[my0:my1, mx0:mx1] = ink_col
                        b = max(2, int(round((mx1 - mx0) / 6.0)))
                        ix0, iy0 = mx0 + b, my0 + b
                        cell_w = max(2, (mx1 - mx0 - 2 * b) // 4)
                        bits = rng.integers(0, 2, size=(4, 4))
                        for by in range(4):
                            for bx in range(4):
                                if bits[by, bx] == 1:
                                    img[
                                        iy0 + by * cell_w : iy0 + (by + 1) * cell_w,
                                        ix0 + bx * cell_w : ix0 + (bx + 1) * cell_w,
                                    ] = paper_tint
        roughness = float(rng.uniform(0.62, 0.86))

    elif board_type == "mm_grid_paper":
        paper_tint = np.array(
            [rng.uniform(0.86, 0.96), rng.uniform(0.87, 0.96), rng.uniform(0.84, 0.95)],
            dtype=np.float32,
        )
        img = np.ones((res, res, 3), dtype=np.float32) * paper_tint
        palette_choice = str(rng.choice(["cyan_eng", "slate_grey", "green_graph", "blue_cad"]))
        if palette_choice == "cyan_eng":
            minor_c = np.array([0.62, 0.80, 0.84], dtype=np.float32)
            major_c = np.array([0.28, 0.56, 0.64], dtype=np.float32)
        elif palette_choice == "green_graph":
            minor_c = np.array([0.66, 0.82, 0.68], dtype=np.float32)
            major_c = np.array([0.32, 0.56, 0.36], dtype=np.float32)
        elif palette_choice == "blue_cad":
            minor_c = np.array([0.66, 0.74, 0.88], dtype=np.float32)
            major_c = np.array([0.30, 0.42, 0.68], dtype=np.float32)
        else:
            minor_c = np.array([0.70, 0.71, 0.72], dtype=np.float32)
            major_c = np.array([0.35, 0.36, 0.38], dtype=np.float32)

        step_1mm = px_per_mm * float(rng.choice([1.0, 2.0]))
        ox = float(rng.uniform(0, step_1mm * 5))
        oy = float(rng.uniform(0, step_1mm * 5))
        for idx in range(-5, int(res / step_1mm) + 10):
            px_x = int(round(idx * step_1mm - ox))
            px_y = int(round(idx * step_1mm - oy))
            is_major = (idx % 5) == 0
            col = major_c if is_major else minor_c
            w = 2 if is_major else 1
            if 0 <= px_x < res - w:
                img[:, px_x : px_x + w] = col
            if 0 <= px_y < res - w:
                img[px_y : px_y + w, :] = col
        roughness = float(rng.uniform(0.58, 0.84))

    elif board_type == "frosted_acrylic_grid":
        base_tone = float(rng.uniform(0.72, 0.88))
        base_col = np.clip(
            np.array(
                [
                    base_tone + rng.uniform(-0.04, 0.03),
                    base_tone + rng.uniform(-0.02, 0.04),
                    base_tone + rng.uniform(-0.01, 0.06),
                ],
                dtype=np.float32,
            ),
            0.45,
            0.95,
        )
        img = np.ones((res, res, 3), dtype=np.float32) * base_col
        step_5mm = 5.0 * px_per_mm
        line_col = np.clip(base_col - 0.16, 0.15, 0.85)
        ox = float(rng.uniform(0, step_5mm))
        oy = float(rng.uniform(0, step_5mm))
        for idx in range(-2, int(res / step_5mm) + 4):
            px_x = int(round(idx * step_5mm - ox))
            px_y = int(round(idx * step_5mm - oy))
            if 0 <= px_x < res - 2:
                img[:, px_x : px_x + 2] = line_col
            if 0 <= px_y < res - 2:
                img[px_y : px_y + 2, :] = line_col
        for _ in range(int(rng.integers(25, 70))):
            p0 = (int(rng.integers(0, res)), int(rng.integers(0, res)))
            ang = float(rng.uniform(0, 2 * math.pi))
            ln = float(rng.uniform(40, 240))
            p1 = (int(p0[0] + ln * math.cos(ang)), int(p0[1] + ln * math.sin(ang)))
            cv2.line(img, p0, p1, tuple((base_col + 0.06).tolist()), 1, cv2.LINE_AA)
        roughness = float(rng.uniform(0.22, 0.42))

    else:  # dark_cutting_mat
        if float(rng.random()) < 0.55:
            mat_col = np.array(
                [rng.uniform(0.11, 0.17), rng.uniform(0.22, 0.30), rng.uniform(0.18, 0.25)],
                dtype=np.float32,
            )
        else:
            v = float(rng.uniform(0.14, 0.24))
            mat_col = np.array([v, v + 0.01, v + 0.02], dtype=np.float32)
        img = np.ones((res, res, 3), dtype=np.float32) * mat_col
        line_col = np.clip(mat_col + 0.38, 0.0, 0.82)
        step_5mm = 5.0 * px_per_mm
        ox = float(rng.uniform(0, step_5mm))
        oy = float(rng.uniform(0, step_5mm))
        for idx in range(-2, int(res / step_5mm) + 4):
            px_x = int(round(idx * step_5mm - ox))
            px_y = int(round(idx * step_5mm - oy))
            w = 2 if (idx % 2 == 0) else 1
            if 0 <= px_x < res - w:
                img[:, px_x : px_x + w] = line_col
            if 0 <= px_y < res - w:
                img[px_y : px_y + w, :] = line_col
        roughness = float(rng.uniform(0.55, 0.78))

    # Realistic paper/mat grain, slight smudges/stains & dust specks
    grain = rng.standard_normal((res, res, 1)).astype(np.float32) * float(rng.uniform(0.012, 0.026))
    stain_low = rng.standard_normal((res // 32, res // 32, 3)).astype(np.float32)
    stain = cv2.resize(stain_low, (res, res), interpolation=cv2.INTER_CUBIC)
    stain = gaussian_filter(stain, sigma=(26.0, 26.0, 0.0))
    stain = stain / (stain.std() + 1e-6) * float(rng.uniform(0.012, 0.040))
    img = img + grain - np.abs(stain) * 0.50

    for _ in range(int(rng.integers(2, 6))):
        cx = int(rng.integers(0, res))
        cy = int(rng.integers(0, res))
        rad = int(rng.integers(35, 150))
        yy, xx = np.ogrid[:res, :res]
        dist2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / float(rad * rad)
        blob = np.exp(-dist2 * 2.2).astype(np.float32)[..., None]
        stain_tint = np.array([0.07, 0.08, 0.11], dtype=np.float32) * float(rng.uniform(0.3, 0.9))
        img = img * (1.0 - blob * stain_tint)

    for _ in range(int(rng.integers(15, 55))):
        dx = int(rng.integers(0, res))
        dy = int(rng.integers(0, res))
        dv = float(rng.uniform(0.08, 0.30))
        cv2.circle(img, (dx, dy), int(rng.integers(1, 3)), (dv, dv, dv), -1, lineType=cv2.LINE_AA)

    img = np.clip(img, 0.02, 0.98).astype(np.float32)
    img_linear = np.power(img, 2.2).astype(np.float32)
    return img_linear, {"board_type": board_type, "board_roughness": round(roughness, 2)}


# ---------------------------------------------------------------------------
# 4. High-Contrast Indoor Workshop HDR Environment Map (with Specular Glare Bars)
# ---------------------------------------------------------------------------


def make_workshop_hdr_envmap(
    rng: np.random.Generator,
    width: int = 512,
    height: int = 256,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Synthesize high-contrast indoor/macro HDR envmap for glossy electroplated metal.

    Combines dark room/camera reflections with sharp high-radiance LED light bars
    so glossy electroplated zinc/nickel/chrome exhibits realistic 1%~5% clipped white
    specular glare strips right alongside rich dark metallic gradients.
    """
    u = np.linspace(0.0, 1.0, width, endpoint=False, dtype=np.float32)
    v = np.linspace(0.0, 1.0, height, endpoint=False, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    theta = vv * math.pi
    phi = uu * 2.0 * math.pi

    ambient_level = float(rng.uniform(0.09, 0.24))
    temp_shift = float(rng.uniform(-0.11, 0.13))
    room_tint = np.array([1.0 + temp_shift, 1.0, 1.0 - temp_shift], dtype=np.float32)

    ceiling_grad = np.clip(np.cos(theta), 0.0, 1.0) ** 1.15
    wall_band = np.exp(-((theta - math.pi * 0.48) / 0.28) ** 2)
    floor_bounce = np.clip(-np.cos(theta), 0.0, 1.0) * 0.16

    env = np.zeros((height, width, 3), dtype=np.float32)
    base_luma = ambient_level * (0.26 + 0.72 * ceiling_grad + 0.34 * wall_band + floor_bounce)
    env += base_luma[..., None] * room_tint

    # Crisp high-intensity ceiling LED strips / desk lamp bars (drives localized clipped white glare bars!)
    n_panels = int(rng.integers(3, 6))
    for p_idx in range(n_panels):
        # First bar sits relatively high (theta 0.12~0.58) so flat electroplated tops & bevels catch bright white bars!
        p_theta = float(rng.uniform(0.12, 0.58)) if p_idx == 0 else float(rng.uniform(0.28, 1.25))
        p_phi = float(rng.uniform(0.0, 2.0 * math.pi))
        w_theta = float(rng.uniform(0.045, 0.15)) if p_idx < 2 else float(rng.uniform(0.08, 0.24))
        w_phi = float(rng.uniform(0.18, 0.65))
        d_phi = np.abs(np.arctan2(np.sin(phi - p_phi), np.cos(phi - p_phi)))
        d_theta = np.abs(theta - p_theta)
        panel = np.clip(1.0 - (d_theta / w_theta) ** 4, 0.0, 1.0) * np.clip(
            1.0 - (d_phi / w_phi) ** 4, 0.0, 1.0
        )
        panel_rad = float(rng.uniform(8.0, 24.0)) if p_idx == 0 else float(rng.uniform(2.5, 9.5))
        p_tint = np.array(
            [rng.uniform(0.92, 1.10), rng.uniform(0.96, 1.04), rng.uniform(0.90, 1.12)],
            dtype=np.float32,
        )
        env += (panel * panel_rad)[..., None] * p_tint

    # Dark overhead camera / lens silhouette (essential for glossy chrome realism!)
    cam_theta = float(rng.uniform(0.0, 0.36))
    cam_phi = float(rng.uniform(0.0, 2.0 * math.pi))
    cam_rad = float(rng.uniform(0.22, 0.48))
    cos_dist = (
        np.cos(theta) * math.cos(cam_theta)
        + np.sin(theta) * math.sin(cam_theta) * np.cos(phi - cam_phi)
    )
    ang_dist = np.arccos(np.clip(cos_dist, -1.0, 1.0))
    dark_mask = 1.0 - 0.88 * np.exp(-((ang_dist / cam_rad) ** 4))
    env *= dark_mask[..., None]

    # Dark room structural reflection bands
    for _ in range(2):
        b_theta = float(rng.uniform(0.22, 1.12))
        b_phi = float(rng.uniform(0.0, 2.0 * math.pi))
        d_phi = np.abs(np.arctan2(np.sin(phi - b_phi), np.cos(phi - b_phi)))
        d_theta = np.abs(theta - b_theta)
        band = np.exp(-((d_theta / 0.24) ** 2 + (d_phi / 0.52) ** 2))
        env *= (1.0 - 0.74 * band)[..., None]

    clutter = 0.75 + 0.35 * np.sin(3.0 * phi + rng.uniform(0, 6.28)) * np.sin(5.0 * theta)
    env *= np.clip(clutter, 0.28, 1.35)[..., None]

    env = np.clip(env, 0.008, 32.0).astype(np.float32)
    return env, {"env_panels": n_panels, "env_ambient": round(ambient_level, 2)}
