"""SynthLab v2 procedural background textures (pure CPU numpy/OpenCV, no Mitsuba import).

New natural-clutter backgrounds (all strictly labelled 0 = background downstream):
  - Reflective lacquered wood tables (rosewood / mahogany / walnut / teak / oak / cherry)
    with growth rings, fibre streaks, pores and plank seams.
  - Light woven fabrics (plain-weave canvas, 3/1 twill denim, linen) as a seamless tile.
  - Dark metal workbenches (bare scratched steel or worn dark powder-coat).
  - Clear / frosted / packing tape haze maps (dust, adhesive edge line, fingerprints).
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.power(np.clip(c, 0.0, 1.0), 2.2).astype(np.float32)


def _lowfreq_noise(rng: np.random.Generator, size: int, cells: int, sigma: float = 0.0) -> np.ndarray:
    lo = rng.standard_normal((max(2, cells), max(2, cells))).astype(np.float32)
    up = cv2.resize(lo, (size, size), interpolation=cv2.INTER_CUBIC)
    if sigma > 0:
        up = gaussian_filter(up, sigma=sigma)
    return up / (up.std() + 1e-6)


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ---------------------------------------------------------------------------
# 1. Reflective wood table
# ---------------------------------------------------------------------------

WOOD_SPECIES: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    # name: (dark latewood sRGB, light earlywood sRGB)
    "rosewood_red": ((0.30, 0.10, 0.06), (0.56, 0.22, 0.11)),
    "mahogany": ((0.28, 0.11, 0.06), (0.52, 0.25, 0.14)),
    "walnut": ((0.18, 0.11, 0.07), (0.42, 0.28, 0.18)),
    "teak": ((0.40, 0.24, 0.12), (0.66, 0.45, 0.26)),
    "oak_light": ((0.52, 0.38, 0.23), (0.80, 0.66, 0.47)),
    "cherry": ((0.42, 0.18, 0.09), (0.70, 0.38, 0.22)),
}
WOOD_PROBS = [0.30, 0.20, 0.15, 0.12, 0.13, 0.10]


def make_wood_texture(
    rng: np.random.Generator,
    board_size_mm: float = 260.0,
    res: int = 1536,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Return (albedo_linear HxWx3, bump HxWx1, meta) for a lacquered wood table top."""
    names = list(WOOD_SPECIES.keys())
    species = str(rng.choice(names, p=WOOD_PROBS))
    dark_c, light_c = (np.array(c, dtype=np.float32) for c in WOOD_SPECIES[species])
    jit = rng.uniform(0.88, 1.10, size=3).astype(np.float32)
    dark_c = np.clip(dark_c * jit, 0.0, 1.0)
    light_c = np.clip(light_c * jit, 0.0, 1.0)

    big = int(res * 1.45) // 2 * 2
    mm_per_px = board_size_mm / res
    yy, xx = np.mgrid[0:big, 0:big].astype(np.float32)
    ymm = (yy - big / 2) * mm_per_px
    xmm = (xx - big / 2) * mm_per_px

    # Growth rings across y (grain runs along x), warped by multi-scale noise
    ring_sp = float(rng.uniform(1.3, 4.8))
    warp = _lowfreq_noise(rng, big, 6) * float(rng.uniform(3.0, 14.0)) + _lowfreq_noise(rng, big, 22) * float(
        rng.uniform(0.4, 1.8)
    )
    slope = float(rng.uniform(-0.05, 0.05))
    phase = (ymm + warp + slope * xmm) / ring_sp

    # Planks with per-plank ring offset / tint and dark seams
    plank_w = float(rng.uniform(70.0, 190.0))
    plank_off = float(rng.uniform(0.0, plank_w))
    plank_idx = np.floor((ymm + plank_off) / plank_w).astype(np.int32)
    uniq = np.unique(plank_idx)
    pk_phase = {int(k): float(rng.uniform(0, 50)) for k in uniq}
    pk_tint = {int(k): float(rng.uniform(0.86, 1.10)) for k in uniq}
    lut_lo = int(uniq.min())
    phase_add = np.array([pk_phase[int(k)] for k in range(lut_lo, int(uniq.max()) + 1)], dtype=np.float32)
    tint_add = np.array([pk_tint[int(k)] for k in range(lut_lo, int(uniq.max()) + 1)], dtype=np.float32)
    phase = phase + phase_add[plank_idx - lut_lo]
    f = phase - np.floor(phase)
    late = _smoothstep(0.50, 0.82, f) * (1.0 - _smoothstep(0.90, 1.0, f))

    fiber = gaussian_filter(rng.standard_normal((big, big)).astype(np.float32), sigma=(0.7, 12.0))
    fiber /= fiber.std() + 1e-6
    pore_n = gaussian_filter(rng.standard_normal((big, big)).astype(np.float32), sigma=(0.55, 3.5))
    pore_n /= pore_n.std() + 1e-6
    pores = _smoothstep(1.7, 2.6, pore_n)
    figure = _lowfreq_noise(rng, big, 10)

    t = np.clip(0.58 * late + 0.10 * fiber + 0.07 * figure + 0.12, 0.0, 1.0)
    col = light_c[None, None, :] * (1.0 - t[..., None]) + dark_c[None, None, :] * t[..., None]
    col = col * (1.0 - 0.32 * pores[..., None])
    col = col * tint_add[plank_idx - lut_lo][..., None]

    seam_w = float(rng.uniform(0.25, 0.7))
    seam_d = np.abs(((ymm + plank_off) / plank_w - np.floor((ymm + plank_off) / plank_w) - 0.5)) * plank_w
    seam = 1.0 - _smoothstep(plank_w / 2 - seam_w, plank_w / 2 - seam_w * 0.3, seam_d)
    col = col * (1.0 - 0.55 * (1.0 - seam[..., None]))

    # Rotate the grain direction freely and crop the centre
    ang = float(rng.uniform(0.0, 180.0))
    M = cv2.getRotationMatrix2D((big / 2, big / 2), ang, 1.0)
    col_r = cv2.warpAffine(col.astype(np.float32), M, (big, big), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    bump_raw = (0.5 - 0.30 * pores + 0.05 * late + 0.03 * fiber - 0.25 * (1.0 - seam)).astype(np.float32)
    bump_r = cv2.warpAffine(bump_raw, M, (big, big), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    o = (big - res) // 2
    col_c = col_r[o : o + res, o : o + res]
    bump_c = np.clip(bump_r[o : o + res, o : o + res], 0.0, 1.0)

    # Dust / smudges on the lacquer
    smudge = _lowfreq_noise(rng, res, 14)
    col_c = col_c * (1.0 + 0.05 * smudge[..., None])
    albedo = _srgb_to_linear(np.clip(col_c, 0.02, 0.95))
    gloss_alpha = float(rng.choice([rng.uniform(0.025, 0.07), rng.uniform(0.07, 0.16)], p=[0.6, 0.4]))
    return albedo, bump_c[..., None].astype(np.float32), {
        "wood_species": species,
        "wood_ring_mm": round(ring_sp, 2),
        "wood_gloss_alpha": round(gloss_alpha, 3),
    }


# ---------------------------------------------------------------------------
# 2. Woven fabric (seamless tile)
# ---------------------------------------------------------------------------

FABRIC_KINDS = {
    # name: (weave, warp sRGB, weft sRGB)
    "canvas_white": ("plain", (0.92, 0.92, 0.90), (0.90, 0.90, 0.88)),
    "canvas_cream": ("plain", (0.90, 0.86, 0.76), (0.88, 0.84, 0.74)),
    "denim_white": ("twill", (0.94, 0.94, 0.93), (0.86, 0.86, 0.85)),
    "denim_light": ("twill", (0.52, 0.64, 0.80), (0.90, 0.90, 0.88)),
    "linen_grey": ("plain", (0.78, 0.77, 0.74), (0.74, 0.73, 0.70)),
    "khaki_twill": ("twill", (0.74, 0.66, 0.50), (0.80, 0.74, 0.60)),
}
FABRIC_PROBS = [0.26, 0.14, 0.22, 0.16, 0.12, 0.10]


def make_fabric_tile(
    rng: np.random.Generator,
    res: int = 1024,
    kind: str | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Return (albedo_linear, bump, meta) for a seamless woven-fabric tile; meta['tile_mm'] = tile size."""
    if kind is None:
        kind = str(rng.choice(list(FABRIC_KINDS.keys()), p=FABRIC_PROBS))
    weave, warp_c, weft_c = FABRIC_KINDS[kind]
    warp_c = np.clip(np.array(warp_c, dtype=np.float32) * rng.uniform(0.95, 1.04, size=3), 0, 1)
    weft_c = np.clip(np.array(weft_c, dtype=np.float32) * rng.uniform(0.95, 1.04, size=3), 0, 1)

    pitch_mm = float(rng.uniform(0.32, 0.70))
    n_thr = int(round(res / float(rng.uniform(7.0, 10.0))))
    n_thr = max(32, n_thr - n_thr % 4)
    ppt = res / n_thr
    tile_mm = n_thr * pitch_mm

    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    gi = np.floor(xx / ppt).astype(np.int32) % n_thr  # warp thread index (warp runs along y)
    gj = np.floor(yy / ppt).astype(np.int32) % n_thr  # weft thread index (weft runs along x)
    fx = xx / ppt - np.floor(xx / ppt)
    fy = yy / ppt - np.floor(yy / ppt)

    if weave == "plain":
        warp_top = ((gi + gj) % 2) == 0
    else:  # 3/1 twill: warp floats over 3 wefts
        warp_top = ((gi - gj) % 4) != 0

    prof_warp = np.power(np.sin(math.pi * fx), 0.55)
    prof_weft = np.power(np.sin(math.pi * fy), 0.55)
    h_warp = prof_warp * (0.70 + 0.30 * np.sin(math.pi * fy))
    h_weft = prof_weft * (0.70 + 0.30 * np.sin(math.pi * fx))
    height = np.where(warp_top, h_warp, h_weft)

    slub_w = rng.uniform(0.90, 1.08, size=n_thr).astype(np.float32)
    slub_f = rng.uniform(0.90, 1.08, size=n_thr).astype(np.float32)
    col_warp = warp_c[None, None, :] * slub_w[gi][..., None]
    col_weft = weft_c[None, None, :] * slub_f[gj][..., None]
    col = np.where(warp_top[..., None], col_warp, col_weft)
    col = col * (0.80 + 0.20 * height[..., None])

    fuzz = gaussian_filter(rng.standard_normal((res, res)).astype(np.float32), sigma=0.8, mode="wrap")
    col = col * (1.0 + 0.03 * fuzz[..., None])
    albedo = _srgb_to_linear(np.clip(col, 0.02, 0.97))
    bump = np.clip(0.35 + 0.5 * height + 0.03 * fuzz, 0.0, 1.0).astype(np.float32)[..., None]
    return albedo, bump, {"fabric_kind": kind, "fabric_pitch_mm": round(pitch_mm, 3), "tile_mm": round(tile_mm, 3)}


# ---------------------------------------------------------------------------
# 3. Dark metal workbench
# ---------------------------------------------------------------------------


def make_bench_texture(
    rng: np.random.Generator,
    board_size_mm: float = 260.0,
    res: int = 1536,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Dark scratched steel bench (roughconductor maps) or worn dark powder-coat (roughplastic maps)."""
    kind = "bare_steel" if float(rng.random()) < 0.60 else "painted_dark"
    px_per_mm = res / board_size_mm

    scratches = np.zeros((res, res), dtype=np.float32)
    dom_ang = float(rng.uniform(0, math.pi))
    for _ in range(int(rng.integers(140, 420))):
        x0, y0 = int(rng.integers(0, res)), int(rng.integers(0, res))
        ang = dom_ang + float(rng.normal(0, 0.25)) if rng.random() < 0.6 else float(rng.uniform(0, 2 * math.pi))
        ln = float(rng.uniform(15, 260))
        x1, y1 = int(x0 + ln * math.cos(ang)), int(y0 + ln * math.sin(ang))
        cv2.line(scratches, (x0, y0), (x1, y1), float(rng.uniform(0.25, 1.0)), 1, lineType=cv2.LINE_AA)
    scratches = gaussian_filter(scratches, sigma=0.5)
    stains = np.abs(_lowfreq_noise(rng, res, 18))
    grime = _lowfreq_noise(rng, res, 60)

    # Tapped-hole grid / T-slot lines on some benches
    holes = np.zeros((res, res), dtype=np.float32)
    if float(rng.random()) < 0.45:
        step = float(rng.uniform(25.0, 50.0)) * px_per_mm
        r_h = float(rng.uniform(2.5, 4.5)) * px_per_mm
        ox, oy = float(rng.uniform(0, step)), float(rng.uniform(0, step))
        for gx in np.arange(-step + ox, res + step, step):
            for gy in np.arange(-step + oy, res + step, step):
                cv2.circle(holes, (int(gx), int(gy)), int(r_h), 1.0, -1, lineType=cv2.LINE_AA)

    if kind == "bare_steel":
        base = float(rng.uniform(0.26, 0.52))
        tint = np.array([1.0, rng.uniform(0.97, 1.02), rng.uniform(0.95, 1.06)], dtype=np.float32)
        spec = base * (1.0 + 0.10 * grime - 0.35 * stains * float(rng.uniform(0.3, 1.0)) + 0.45 * scratches)
        spec = np.clip(spec[..., None] * tint * (1.0 - 0.85 * holes[..., None]), 0.03, 0.85).astype(np.float32)
        a0 = float(rng.uniform(0.14, 0.42))
        alpha = np.clip(a0 * (1.0 + 0.25 * grime) - 0.06 * scratches + 0.25 * holes, 0.06, 0.65).astype(np.float32)[..., None]
        bump = np.clip(0.5 - 0.18 * scratches + 0.04 * grime - 0.4 * holes, 0, 1).astype(np.float32)[..., None]
        maps = {"spec": spec, "alpha": alpha, "bump": bump}
        meta = {"bench_kind": kind, "bench_spec": round(base, 3), "bench_alpha": round(a0, 3)}
    else:
        paint = np.array(
            rng.choice(
                [[0.07, 0.07, 0.08], [0.06, 0.09, 0.07], [0.05, 0.07, 0.11], [0.10, 0.10, 0.10]],
            ),
            dtype=np.float32,
        ) * float(rng.uniform(0.75, 1.35))
        col = paint[None, None, :] * (1.0 + 0.12 * grime[..., None]) + 0.40 * scratches[..., None]
        col = col * (1.0 - 0.6 * stains[..., None] * 0.3) * (1.0 - 0.8 * holes[..., None])
        albedo = _srgb_to_linear(np.clip(col, 0.01, 0.9))
        bump = np.clip(0.5 - 0.2 * scratches + 0.03 * grime - 0.4 * holes, 0, 1).astype(np.float32)[..., None]
        maps = {"albedo": albedo, "bump": bump}
        meta = {"bench_kind": kind, "bench_alpha": round(float(rng.uniform(0.16, 0.42)), 3)}
    return maps, meta


# ---------------------------------------------------------------------------
# 4. Tape haze (milky / dust / adhesive edge) weight map
# ---------------------------------------------------------------------------

TAPE_KINDS = {
    # name: (haze_base_range, transmittance sRGB-ish tint, ior)
    "clear_glossy": ((0.00, 0.05), (0.985, 0.985, 0.98), 1.49),
    "frosted_matte": ((0.18, 0.40), (0.97, 0.97, 0.97), 1.47),
    "packing_amber": ((0.02, 0.08), (0.97, 0.92, 0.78), 1.50),
}
TAPE_PROBS = [0.55, 0.30, 0.15]


def make_tape_haze_map(
    rng: np.random.Generator,
    kind: str,
    length_mm: float,
    width_mm: float,
    px_per_mm: float = 10.0,
) -> np.ndarray:
    """(H=width, W=length) haze-weight map in [0,1] for blendbsdf(thindielectric, milky diffuse)."""
    lo, hi = TAPE_KINDS[kind][0]
    W = max(64, int(round(length_mm * px_per_mm)))
    H = max(24, int(round(width_mm * px_per_mm)))
    base = float(rng.uniform(lo, hi))
    haze = np.full((H, W), base, dtype=np.float32)

    # Low-frequency haze non-uniformity + fingerprints
    nz = cv2.resize(rng.standard_normal((max(2, H // 20), max(2, W // 20))).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    haze += 0.025 * nz
    for _ in range(int(rng.integers(0, 3))):
        cx, cy = float(rng.uniform(0, W)), float(rng.uniform(0, H))
        r = float(rng.uniform(3.0, 7.0)) * px_per_mm
        yy, xx = np.ogrid[:H, :W]
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        ridges = 0.5 + 0.5 * np.sin(d / (0.45 * px_per_mm) * 2 * math.pi)
        haze += (np.exp(-(d / r) ** 2) * ridges * float(rng.uniform(0.04, 0.12))).astype(np.float32)

    # Adhesive / dust line along long edges and cut ends
    e_px = max(1.0, float(rng.uniform(0.12, 0.35)) * px_per_mm)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d_edge = np.minimum(np.minimum(yy, H - 1 - yy), np.minimum(xx, W - 1 - xx))
    haze += float(rng.uniform(0.08, 0.30)) * np.exp(-(d_edge / e_px) ** 2)

    # Dust specks
    for _ in range(int(rng.integers(4, 30))):
        cv2.circle(haze, (int(rng.integers(0, W)), int(rng.integers(0, H))), 1,
                   float(rng.uniform(0.08, 0.30)), -1, lineType=cv2.LINE_AA)
    haze = cv2.GaussianBlur(haze, (0, 0), sigmaX=0.7)
    return np.clip(haze, 0.0, 0.85).astype(np.float32)[..., None]
