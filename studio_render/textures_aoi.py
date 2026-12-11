"""CPU textures for the AOI studio: industrial conveyor belts (new) + re-exported v1/v2 textures."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from src.textures import (  # noqa: F401  (re-exported for recipes)
    make_baseplate_texture,
    make_edm_frosted_maps,
    make_electroplated_maps,
    make_metal_brushed_maps,
    make_workshop_hdr_envmap,
)
from src.textures_v2 import make_bench_texture, make_wood_texture  # noqa: F401


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


CONVEYOR_KINDS = {  # sRGB base colour, roughness alpha range
    "pvc_green": ([0.12, 0.30, 0.16], (0.25, 0.55)),
    "pvc_black": ([0.06, 0.06, 0.065], (0.22, 0.5)),
    "pvc_grey": ([0.30, 0.31, 0.32], (0.28, 0.55)),
    "pvc_blue": ([0.10, 0.20, 0.42], (0.25, 0.5)),
    "pu_white": ([0.78, 0.78, 0.75], (0.3, 0.6)),
    "rubber_black": ([0.035, 0.035, 0.04], (0.45, 0.75)),
}
CONVEYOR_PROBS = [0.24, 0.2, 0.18, 0.12, 0.12, 0.14]


def make_conveyor_texture(rng: np.random.Generator, board_size_mm: float = 260.0, res: int = 1536) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """(albedo linear HxWx3, bump HxWx1, meta) of a worn industrial conveyor belt.

    Fine embossed belt pattern (diamond / linen / pin-dot), longitudinal wear streaks, dust,
    dark oil spots and bright scuffs (all background = class 0: hard negatives for stain / scratch).
    """
    names = list(CONVEYOR_KINDS)
    kind = str(rng.choice(names, p=CONVEYOR_PROBS))
    base_srgb, (a0, a1) = CONVEYOR_KINDS[kind]
    base = np.array(base_srgb, np.float32) * rng.uniform(0.85, 1.15, 3).astype(np.float32)
    ppm = res / board_size_mm
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32) / ppm  # mm
    ang = float(rng.choice([0.0, math.pi / 2]) + rng.uniform(-0.05, 0.05))
    u = xx * math.cos(ang) + yy * math.sin(ang)  # along belt travel
    v = -xx * math.sin(ang) + yy * math.cos(ang)
    pat = str(rng.choice(["diamond", "linen", "pindot", "smooth"], p=[0.3, 0.3, 0.2, 0.2]))
    pitch = float(rng.uniform(0.8, 2.4))
    if pat == "diamond":
        emb = np.abs(np.sin(math.pi * (u + v) / pitch)) * np.abs(np.sin(math.pi * (u - v) / pitch))
    elif pat == "linen":
        emb = 0.5 + 0.25 * np.sin(2 * math.pi * u / pitch) + 0.25 * np.sin(2 * math.pi * v / (pitch * 0.7))
    elif pat == "pindot":
        emb = (np.cos(2 * math.pi * u / pitch) * np.cos(2 * math.pi * v / pitch) > 0.6).astype(np.float32)
    else:
        emb = np.zeros_like(u)
    emb = gaussian_filter(emb.astype(np.float32), 0.6)
    grain = rng.standard_normal((res, res)).astype(np.float32)
    grain = gaussian_filter(grain, 0.8)
    wear = gaussian_filter(rng.standard_normal((res, res)).astype(np.float32), sigma=(1.5, 40.0) if abs(math.cos(ang)) > 0.5 else (40.0, 1.5))
    wear /= wear.std() + 1e-6
    lowf = cv2.resize(rng.standard_normal((10, 10)).astype(np.float32), (res, res), interpolation=cv2.INTER_CUBIC)
    col = base[None, None, :] * (1.0 + 0.05 * grain[..., None] + 0.07 * wear[..., None] + 0.06 * lowf[..., None] - 0.08 * emb[..., None])
    # dust specks (bright on dark belts, dark on light belts)
    dust = np.zeros((res, res), np.float32)
    for _ in range(int(rng.integers(150, 700))):
        cv2.circle(dust, (int(rng.integers(0, res)), int(rng.integers(0, res))), int(rng.integers(1, 3)), float(rng.uniform(0.3, 1.0)), -1)
    dust = gaussian_filter(dust, 0.7)
    lum = float(np.mean(base))
    col = col + (0.35 if lum < 0.35 else -0.25) * dust[..., None]
    # oil spots and scuffs (hard negatives)
    oil = np.zeros((res, res), np.float32)
    for _ in range(int(rng.integers(0, 7))):
        c = (int(rng.integers(0, res)), int(rng.integers(0, res)))
        ax = (int(rng.uniform(1.5, 12) * ppm), int(rng.uniform(1.5, 12) * ppm))
        cv2.ellipse(oil, c, ax, float(rng.uniform(0, 180)), 0, 360, float(rng.uniform(0.3, 0.8)), -1)
    oil = gaussian_filter(oil, 2.0 * ppm / 6)
    col = col * (1.0 - 0.55 * oil[..., None])
    scuff = np.zeros((res, res), np.float32)
    for _ in range(int(rng.integers(10, 80))):
        x0, y0 = int(rng.integers(0, res)), int(rng.integers(0, res))
        a = ang + float(rng.normal(0, 0.3))
        ln = float(rng.uniform(4, 60)) * ppm
        cv2.line(scuff, (x0, y0), (int(x0 + ln * math.cos(a)), int(y0 + ln * math.sin(a))), float(rng.uniform(0.2, 0.7)), 1, cv2.LINE_AA)
    col = col + (0.22 if lum < 0.35 else -0.15) * gaussian_filter(scuff, 0.5)[..., None]
    seam = rng.random() < 0.3
    if seam:  # belt splice line across travel direction
        s0 = float(rng.uniform(0.2, 0.8)) * board_size_mm
        sw = float(rng.uniform(0.5, 2.0))
        band = np.exp(-((u - s0) / sw) ** 2)
        col = col * (1.0 - 0.35 * band[..., None])
    albedo = _srgb_to_linear(np.clip(col, 0.005, 0.95))
    bump = np.clip(0.5 + 0.35 * emb + 0.05 * grain - 0.1 * scuff, 0, 1).astype(np.float32)[..., None]
    meta = {"conveyor_kind": kind, "conveyor_pattern": pat, "conveyor_pitch_mm": round(pitch, 2),
            "conveyor_alpha": round(float(rng.uniform(a0, a1)), 3), "conveyor_seam": bool(seam)}
    return albedo, bump, meta
