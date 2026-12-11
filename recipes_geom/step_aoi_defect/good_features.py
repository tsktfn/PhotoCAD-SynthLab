"""v1.1 good-surface features: legitimate surface markings that are NOT defects (class 1 good_metal).

Gate 3 of v1.0 flagged embossed "YKK" lettering as scratch. Real parts carry many intentional surface
markings, so v1.1 places them on the inspected part as hard negatives:

  engraving   stamped / embossed / CNC-engraved letters, digits and simple logos (debossed or raised,
              same / frosted / polished / paint-filled finish)
  lasermark   flat laser-annealed part numbers, lot codes and DataMatrix-style 2-D codes
  frosted     EDM / bead-blasted matte zones (logo plates, bands, rings)
  ejector     die-cast ejector-pin marks (shallow round step with turned face)
  toolmarks   feathered face-milling / turning arcs (periodic micro grooves)

Each generator returns the same raster dict as the defect generators in ``defects.py`` (rendered through
the identical texture-patch path) but with ``label`` all False (truth stays good_metal), plus ``foot`` =
the feature footprint used for placement checks and ``aux`` = the code written to the analysis map.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from recipes_geom.step_aoi_defect.defects import C_GOOD, _crop, _grid, _loguni, _smooth_noise

AUX_GOOD = {"engraving": 11, "lasermark": 12, "frosted": 13, "ejector": 14, "toolmarks": 15}
FONT_DIR = Path(r"C:\Windows\Fonts")
FONTS_BOLD = ["arialbd.ttf", "ariblk.ttf", "impact.ttf", "verdanab.ttf", "tahomabd.ttf", "trebucbd.ttf", "calibrib.ttf",
              "bahnschrift.ttf", "timesbd.ttf", "courbd.ttf", "consolab.ttf"]
FONTS_PLAIN = ["arial.ttf", "consola.ttf", "lucon.ttf", "cour.ttf", "tahoma.ttf", "verdana.ttf", "calibri.ttf", "segoeui.ttf"]
LETTERS = "ABCDEFGHJKLMNPRSTUVWXYZ"
DIGITS = "0123456789"
# per part family: which good features are plausible and how often
GF_TYPE_P = {
    "zipper": {"engraving": 0.55, "lasermark": 0.15, "frosted": 0.22, "ejector": 0.0, "toolmarks": 0.08},
    "cnc": {"engraving": 0.30, "lasermark": 0.24, "frosted": 0.12, "ejector": 0.0, "toolmarks": 0.34},
    "diecast": {"engraving": 0.30, "lasermark": 0.16, "frosted": 0.14, "ejector": 0.30, "toolmarks": 0.10},
}
_FONT_CACHE: dict[tuple[str, int], Any] = {}


def _font(name: str, size_px: int):
    key = (name, size_px)
    if key not in _FONT_CACHE:
        try:
            _FONT_CACHE[key] = ImageFont.truetype(str(FONT_DIR / name), size_px)
        except OSError:
            _FONT_CACHE[key] = ImageFont.load_default()
    return _FONT_CACHE[key]


def _rand_text(rng) -> str:
    style = rng.random()
    if style < 0.35:  # brand-like letters ("YKK", "RXV")
        return "".join(rng.choice(list(LETTERS), int(rng.integers(2, 5))))
    if style < 0.65:  # part / size code
        return "".join(rng.choice(list(LETTERS), int(rng.integers(1, 3)))) + "".join(rng.choice(list(DIGITS), int(rng.integers(1, 4))))
    if style < 0.85:
        return "".join(rng.choice(list(DIGITS), int(rng.integers(2, 5))))
    return str(rng.choice(["CE", "MADE IN", "No.", "R", "L", "TOP", "OK", "ISO"])) + ("" if rng.random() < 0.5 else str(int(rng.integers(1, 99))))


def _render_text(lines: list[str], font_name: str, size_px: int, spacing: float = 0.25) -> np.ndarray:
    """Tight float mask (rows x cols) of the text, antialiased, 1 = ink."""
    f = _font(font_name, size_px)
    widths, boxes = [], []
    for ln in lines:
        bb = f.getbbox(ln)
        boxes.append(bb)
        widths.append(bb[2] - bb[0])
    lh = int(size_px * (1 + spacing))
    W = max(widths) + 4
    H = lh * len(lines) + 4
    img = Image.new("L", (max(W, 8), max(H, 8)), 0)
    d = ImageDraw.Draw(img)
    for k, ln in enumerate(lines):
        d.text((2 - boxes[k][0], 2 + k * lh - boxes[k][1] + (size_px - (boxes[k][3] - boxes[k][1])) // 2), ln, fill=255, font=f)
    a = np.asarray(img, np.float32) / 255.0
    ys, xs = np.nonzero(a > 0.02)
    if len(xs) == 0:
        return np.zeros((8, 8), np.float32)
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _logo_mask(rng, size_px: int) -> np.ndarray:
    n = size_px
    img = np.zeros((n, n), np.uint8)
    c = n // 2
    kind = int(rng.integers(0, 5))
    th = max(2, int(n * float(rng.uniform(0.07, 0.14))))
    if kind == 0:
        cv2.circle(img, (c, c), int(n * 0.42), 255, th, cv2.LINE_AA)
    elif kind == 1:
        pts = np.array([[c, int(n * 0.08)], [int(n * 0.92), int(n * 0.88)], [int(n * 0.08), int(n * 0.88)]], np.int32)
        cv2.polylines(img, [pts], True, 255, th, cv2.LINE_AA)
    elif kind == 2:
        cv2.rectangle(img, (int(n * 0.12), int(n * 0.12)), (int(n * 0.88), int(n * 0.88)), 255, th, cv2.LINE_AA)
        cv2.circle(img, (c, c), int(n * 0.18), 255, -1, cv2.LINE_AA)
    elif kind == 3:  # arrow
        pts = np.array([[int(n * 0.1), int(n * 0.4)], [int(n * 0.55), int(n * 0.4)], [int(n * 0.55), int(n * 0.18)], [int(n * 0.92), c],
                        [int(n * 0.55), int(n * 0.82)], [int(n * 0.55), int(n * 0.6)], [int(n * 0.1), int(n * 0.6)]], np.int32)
        cv2.fillPoly(img, [pts], 255, cv2.LINE_AA)
    else:  # recycling-like ring of 3 chevrons
        for k in range(3):
            a = 2 * math.pi * k / 3
            p = np.array([c + n * 0.3 * math.cos(a), c + n * 0.3 * math.sin(a)])
            cv2.circle(img, (int(p[0]), int(p[1])), int(n * 0.14), 255, th, cv2.LINE_AA)
    return img.astype(np.float32) / 255.0


def _place_mask(mask: np.ndarray, n: int, scale: float, ang_deg: float) -> np.ndarray:
    """Scale (texels per mask pixel) + rotate a tight mask into the centre of an n x n raster."""
    h, w = mask.shape
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang_deg, scale)
    M[0, 2] += n / 2.0 - w / 2.0
    M[1, 2] += n / 2.0 - h / 2.0
    return cv2.warpAffine(mask, M, (n, n), flags=cv2.INTER_LINEAR, borderValue=0.0)


def _finish(rng, metal: dict[str, Any], allow_paint: bool = True) -> tuple[str, float, float, float, list[float]]:
    """(finish, alpha_inside, spec_mul, paint_opacity, paint_rgb)."""
    base_a = float(metal["alpha_mean"])
    opts = ["same", "frosted", "polished"] + (["paint"] if allow_paint else [])
    p = np.array([0.45, 0.28, 0.15] + ([0.12] if allow_paint else []))
    f = str(rng.choice(opts, p=p / p.sum()))
    if f == "same":
        return f, base_a, float(rng.uniform(0.95, 1.02)), 0.0, [0.05, 0.05, 0.05]
    if f == "frosted":
        return f, float(rng.uniform(max(0.25, base_a * 1.4), 0.6)), float(rng.uniform(0.8, 0.95)), 0.0, [0.05, 0.05, 0.05]
    if f == "polished":
        return f, float(rng.uniform(0.015, 0.05)), float(rng.uniform(0.98, 1.04)), 0.0, [0.05, 0.05, 0.05]
    col = [[0.02, 0.02, 0.02], [0.85, 0.85, 0.82], [0.55, 0.05, 0.04], [0.06, 0.12, 0.45]][int(rng.integers(0, 4))]
    return f, float(rng.uniform(0.25, 0.5)), 0.9, float(rng.uniform(0.75, 0.98)), col


def _pack(kind: str, S: float, n: int, tau: float, foot: np.ndarray, w: np.ndarray, H: np.ndarray, dark: np.ndarray,
          alpha: float, spec_mul: float, dark_rgb: list[float], radius: float, meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "cls": C_GOOD, "type": kind, "S": S, "n": n, "tau": tau, "label": np.zeros((n, n), bool), "foot": foot.astype(bool),
        "w": np.clip(w, 0, 1).astype(np.float32), "height": H.astype(np.float32), "dark": np.clip(dark, 0, 1).astype(np.float32),
        "alpha": np.full((n, n), float(alpha), np.float32), "spec_mul": float(spec_mul), "dark_rgb": [float(c) for c in dark_rgb],
        "radius_mm": float(radius), "aux": AUX_GOOD[kind], "meta": {"kind": kind, "S_mm": round(S, 2), "tau_mm": round(tau, 4), **meta},
    }


def _halo(m: np.ndarray, px: float) -> np.ndarray:
    """Blend weight: ink plus a few texels of halo so the normal-map edge ramps are inside the patch BSDF."""
    k = max(3, int(round(px)) * 2 + 1)
    return np.clip(cv2.dilate(m, np.ones((k, k), np.uint8)) * 1.0, 0, 1)


# ---------------------------------------------------------------------------
# Generators: (rng, metal, px, ext=(major_mm, minor_mm)) -> raster dict
# ---------------------------------------------------------------------------


def gf_engraving(rng, metal, px: float, ext: tuple[float, float]) -> dict[str, Any]:
    major, minor = ext
    logo = rng.random() < 0.2
    char_h = float(np.clip(_loguni(rng, 0.8, 4.0), max(10 * px, 0.6), max(0.6, 0.38 * minor)))
    bold = rng.random() < 0.7
    fname = str(rng.choice(FONTS_BOLD if bold else FONTS_PLAIN))
    if logo:
        size = char_h * float(rng.uniform(1.0, 1.8))
        mask0 = _logo_mask(rng, 256)
        text = "<logo>"
        long_mm = size
    else:
        text = _rand_text(rng)
        lines = [text] if rng.random() < 0.8 else [text, _rand_text(rng)]
        mask0 = _render_text(lines, fname, 160)
        long_mm = char_h * mask0.shape[1] / max(mask0.shape[0] / len(lines), 1.0)
        cap = 0.72 * major
        if long_mm > cap:  # shrink to fit the part
            char_h *= cap / long_mm
            long_mm = cap
        text = " / ".join(lines)
    stroke_mm = char_h * (0.16 if bold else 0.1)
    mode = str(rng.choice(["deboss", "emboss", "line_engrave"], p=[0.5, 0.36, 0.14]))
    if mode == "line_engrave":  # CNC / laser engraved single strokes: thin outline of the glyphs
        m8 = (mask0 > 0.5).astype(np.uint8)
        mask0 = (m8 - cv2.erode(m8, np.ones((7, 7), np.uint8))).astype(np.float32)
    tall_mm = long_mm * mask0.shape[0] / mask0.shape[1]
    S = math.hypot(long_mm, tall_mm) * 1.06 + 1.0
    n, tau = _crop(S, max(stroke_mm, 0.04))
    S = n * tau
    scale = long_mm / tau / mask0.shape[1]
    ang = float(rng.uniform(-180, 180)) if rng.random() < 0.5 else float(rng.choice([0.0, 90.0, 180.0, -90.0]) + rng.normal(0, 3))
    m = _place_mask(mask0, n, scale, ang)
    edge = float(rng.uniform(0.012, 0.05))
    soft = cv2.GaussianBlur(m, (0, 0), max(edge / tau, 0.5))
    depth = float(rng.uniform(0.03, 0.22)) * (0.35 if mode == "line_engrave" else 1.0)
    sign = 1.0 if mode == "emboss" else -1.0
    H = sign * depth * soft
    fin, a_in, spec_mul, paint, paint_rgb = _finish(rng, metal, allow_paint=mode != "emboss")
    dark = m * paint if paint > 0 else np.zeros_like(m)
    w = _halo(soft, edge / tau + 1)
    foot = w > 0.05
    return _pack("engraving", S, n, tau, foot, w, H, dark, a_in, spec_mul, paint_rgb, 0.5 * S,
                 {"text": text, "font": fname, "mode": mode, "finish": fin, "char_h_mm": round(char_h, 3), "depth_mm": round(depth, 3),
                  "angle_deg": round(ang, 1)})


def _datamatrix(rng, k: int) -> np.ndarray:
    g = (rng.random((k, k)) < 0.5).astype(np.float32)
    g[:, 0] = 1.0
    g[-1, :] = 1.0
    g[0, ::2] = 1.0
    g[0, 1::2] = 0.0
    g[1::2, -1] = 1.0
    g[::2, -1] = 0.0
    return g


def gf_lasermark(rng, metal, px: float, ext: tuple[float, float]) -> dict[str, Any]:
    major, minor = ext
    code = rng.random() < 0.4
    if code:
        k = int(rng.choice([10, 12, 14, 16, 18, 20, 24]))
        mod = float(np.clip(_loguni(rng, 0.08, 0.3), max(1.2 * px, 0.05), max(0.05, 0.5 * minor / k)))
        grid = _datamatrix(rng, k)
        mask0 = cv2.resize(grid, (k * 8, k * 8), interpolation=cv2.INTER_NEAREST)
        long_mm = k * mod
        feat = mod
        desc = f"datamatrix {k}x{k}"
    else:
        lines = [_rand_text(rng) + "-" + "".join(rng.choice(list(DIGITS), 3))]
        if rng.random() < 0.5:
            lines.append("LOT " + "".join(rng.choice(list(DIGITS + LETTERS[:6]), 5)))
        fname = str(rng.choice(FONTS_PLAIN))
        mask0 = _render_text(lines, fname, 120)
        char_h = float(np.clip(_loguni(rng, 0.5, 2.2), max(9 * px, 0.4), max(0.4, 0.3 * minor)))
        long_mm = min(char_h * mask0.shape[1] / (mask0.shape[0] / len(lines)), 0.8 * major)
        feat = 0.1 * char_h
        desc = " / ".join(lines)
    S = long_mm * 1.45 + 0.6
    n, tau = _crop(S, max(feat, 0.03))
    S = n * tau
    ang = float(rng.choice([0.0, 90.0, 180.0, -90.0]) + rng.normal(0, 2)) if rng.random() < 0.7 else float(rng.uniform(-180, 180))
    m = _place_mask(mask0, n, long_mm / tau / mask0.shape[1], ang)
    m = cv2.GaussianBlur(m, (0, 0), 0.6)
    bright_metal = float(np.mean(metal["spec"])) > 0.5
    if bright_metal or rng.random() < 0.3:
        rgb = [float(c) for c in np.clip(np.array([0.03, 0.028, 0.026]) * rng.uniform(0.6, 2.5), 0.01, 0.2)]
    else:  # light anneal mark on dark / gunmetal finishes
        rgb = [float(rng.uniform(0.35, 0.6))] * 3
    opa = float(rng.uniform(0.55, 0.95))
    H = -0.003 * m
    w = _halo(m, 1)
    return _pack("lasermark", S, n, tau, w > 0.05, w, H, m * opa, float(rng.uniform(0.2, 0.45)), 0.9, rgb, 0.5 * S,
                 {"content": desc, "opacity": round(opa, 2), "mark_rgb": [round(c, 3) for c in rgb]})


def gf_frosted(rng, metal, px: float, ext: tuple[float, float]) -> dict[str, Any]:
    major, minor = ext
    shape = str(rng.choice(["disc", "rounded_rect", "ring", "band", "logo"], p=[0.25, 0.3, 0.15, 0.15, 0.15]))
    L = float(np.clip(_loguni(rng, 2.0, 12.0), 1.2, max(1.2, 0.7 * minor if shape != "band" else 0.8 * major)))
    S = L * 1.5 + 0.8
    n, tau = _crop(S, 0.05)
    S = n * tau
    X, Y = _grid(n, tau)
    c = S / 2
    img = np.zeros((n, n), np.float32)
    if shape == "disc":
        img = (np.hypot(X - c, Y - c) < L / 2).astype(np.float32)
    elif shape == "ring":
        r = np.hypot(X - c, Y - c)
        img = ((r < L / 2) & (r > L / 2 * float(rng.uniform(0.45, 0.8)))).astype(np.float32)
    elif shape in ("rounded_rect", "band"):
        a, b = L / 2, L / 2 * (float(rng.uniform(0.35, 0.9)) if shape == "rounded_rect" else float(rng.uniform(0.12, 0.3)))
        rr = min(a, b) * float(rng.uniform(0.1, 0.9))
        th = float(rng.uniform(0, math.pi))
        u = (X - c) * math.cos(th) + (Y - c) * math.sin(th)
        v = -(X - c) * math.sin(th) + (Y - c) * math.cos(th)
        qx, qy = np.maximum(np.abs(u) - (a - rr), 0), np.maximum(np.abs(v) - (b - rr), 0)
        img = (np.hypot(qx, qy) < rr).astype(np.float32)
    else:
        img = _place_mask(_logo_mask(rng, 256), n, L / tau / 256, float(rng.uniform(0, 360)))
        img = (img > 0.5).astype(np.float32)
    m = cv2.GaussianBlur(img, (0, 0), max(0.02 / tau, 0.5))
    step = float(rng.choice([0.0, 1.0, -1.0], p=[0.4, 0.3, 0.3])) * float(rng.uniform(0.01, 0.05))
    grain = _smooth_noise(rng, n, max(8, int(S / 0.06))) * float(rng.uniform(0.001, 0.004))
    H = step * m + grain * m
    a_in = float(rng.uniform(max(0.28, float(metal["alpha_mean"]) * 1.5), 0.62))
    tone = float(rng.uniform(0.0, 0.25))
    w = _halo(m, 1)
    return _pack("frosted", S, n, tau, w > 0.05, w, H, m * tone, a_in, float(rng.uniform(0.75, 0.95)), [0.3, 0.3, 0.3], 0.5 * S,
                 {"shape": shape, "size_mm": round(L, 2), "step_mm": round(step, 3), "alpha_in": round(a_in, 3)})


def gf_ejector(rng, metal, px: float, ext: tuple[float, float]) -> dict[str, Any]:
    major, minor = ext
    D = float(np.clip(_loguni(rng, 1.5, 6.0), max(16 * px, 1.0), max(1.0, 0.6 * minor)))
    S = D + 0.8
    n, tau = _crop(S, 0.03)
    S = n * tau
    X, Y = _grid(n, tau)
    r = np.hypot(X - S / 2, Y - S / 2)
    edge = float(rng.uniform(0.01, 0.04))
    m = np.clip((D / 2 - r) / edge + 0.5, 0, 1).astype(np.float32)
    step = float(rng.choice([-1.0, 1.0], p=[0.6, 0.4])) * float(rng.uniform(0.02, 0.12))
    pitch = float(rng.uniform(0.03, 0.12))
    turn = np.sin(2 * math.pi * r / pitch) * float(rng.uniform(0.0008, 0.003))
    ringw = float(rng.uniform(0.03, 0.08))
    parting = -float(rng.uniform(0.0, 0.015)) * np.exp(-((r - D / 2) / ringw) ** 2)
    H = step * m + turn * m + parting
    a_in = float(rng.uniform(0.08, 0.3))
    w = _halo(np.maximum(m, (np.abs(r - D / 2) < 2 * ringw).astype(np.float32)), 1)
    return _pack("ejector", S, n, tau, w > 0.05, w, H, np.zeros_like(m), a_in, float(rng.uniform(0.9, 1.02)), [0.05, 0.05, 0.05], 0.5 * S,
                 {"diam_mm": round(D, 2), "step_mm": round(step, 3), "turn_pitch_mm": round(pitch, 3)})


def gf_toolmarks(rng, metal, px: float, ext: tuple[float, float]) -> dict[str, Any]:
    major, minor = ext
    L = float(np.clip(_loguni(rng, 3.0, 14.0), 2.0, max(2.0, 0.9 * minor)))
    S = L + 1.0
    n, tau = _crop(S, 0.03)
    S = n * tau
    X, Y = _grid(n, tau)
    c = S / 2
    R0 = float(rng.uniform(4.0, 50.0))
    phi = float(rng.uniform(0, 2 * math.pi))
    cx, cy = c + R0 * math.cos(phi), c + R0 * math.sin(phi)
    r = np.hypot(X - cx, Y - cy)
    pitch = float(_loguni(rng, 0.06, 0.4))
    amp = float(rng.uniform(0.0008, 0.004))
    prof = np.abs(np.sin(math.pi * r / pitch)) ** float(rng.uniform(0.5, 2.0))
    H = amp * (prof - 0.5)
    if rng.random() < 0.35:  # second pass from the other side of the cutter
        phi2 = phi + math.pi + float(rng.normal(0, 0.3))
        r2 = np.hypot(X - (c + R0 * math.cos(phi2)), Y - (c + R0 * math.sin(phi2)))
        H = H + 0.6 * amp * (np.abs(np.sin(math.pi * r2 / pitch)) - 0.5)
    rr = np.hypot(X - c, Y - c) / (L / 2)
    feather = float(rng.uniform(0.15, 0.45))
    m = np.clip((1.0 - rr) / feather, 0, 1).astype(np.float32)
    H = (H * m).astype(np.float32)
    a_in = float(metal["alpha_mean"]) * float(rng.uniform(0.7, 1.15))
    return _pack("toolmarks", S, n, tau, m > 0.05, m, H, np.zeros_like(m), a_in, float(rng.uniform(0.96, 1.03)), [0.05, 0.05, 0.05], 0.5 * S,
                 {"region_mm": round(L, 2), "pitch_mm": round(pitch, 3), "amp_um": round(amp * 1000, 2), "arc_radius_mm": round(R0, 1)})


GF_GENERATORS = {"engraving": gf_engraving, "lasermark": gf_lasermark, "frosted": gf_frosted, "ejector": gf_ejector, "toolmarks": gf_toolmarks}
