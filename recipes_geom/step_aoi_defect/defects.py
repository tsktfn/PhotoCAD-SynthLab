"""Procedural industrial surface defects with exact ground truth (pure NumPy / OpenCV).

Classes: 0 background, 1 good_metal, 2 scratch, 3 dent_pit, 4 burr_chip, 5 stain_blister.

Texture defects (scratch, pinhole pits, stains, blisters) are rasterised in a square crop of the
part's UV chart (millimetres). One binary-shape raster drives BOTH the renderer (blend weight /
normal / roughness / darkening textures) and the ground truth (label raster looked up at the exact
primary-ray UV), so mask and image are consistent by construction.

Geometric defects (dents, edge chips, burrs) displace a locally refined mesh with a position-only
displacement field (crack-free across unwelded B-rep / chart seams); the displaced faces form the
labelled sub-mesh.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from recipes_geom.step_aoi_defect.mesh_refine import EditableMesh, weld_ids

C_BG, C_GOOD, C_SCRATCH, C_DENT_PIT, C_BURR_CHIP, C_STAIN_BLISTER = 0, 1, 2, 3, 4, 5
CLASS_NAMES = ["background", "good_metal", "scratch", "dent_pit", "burr_chip", "stain_blister"]
MAX_TEX = 1536


def _loguni(rng, a, b):
    return float(math.exp(rng.uniform(math.log(a), math.log(b))))


def _smooth_noise(rng, n: int, cells: int) -> np.ndarray:
    lo = rng.standard_normal((cells + 3, cells + 3)).astype(np.float32)
    up = cv2.resize(lo, (n + 3 * n // cells, n + 3 * n // cells), interpolation=cv2.INTER_CUBIC)[:n, :n]
    return (up - up.mean()) / (up.std() + 1e-6)


def _grid(n: int, tau: float):
    c = (np.arange(n, dtype=np.float32) + 0.5) * tau
    return np.meshgrid(c, c)  # X (cols, u), Y (rows, v) in mm from crop origin


def height_to_normalmap(h: np.ndarray, tau: float, chart_sign: int) -> np.ndarray:
    """Tangent-space normal map in [0,1] (x <-> dp/du, y <-> n x s) from a height field in mm."""
    gy, gx = np.gradient(h.astype(np.float32), tau)
    nx, ny, nz = -gx, -float(chart_sign) * gy, np.ones_like(gx)
    ln = np.sqrt(nx * nx + ny * ny + nz * nz)
    return (np.stack([nx / ln, ny / ln, nz / ln], -1) * 0.5 + 0.5).astype(np.float32)


def _crop(S: float, min_feat: float) -> tuple[int, float]:
    tau = min(min_feat / 4.0, 0.012)
    n = int(math.ceil(S / tau))
    if n > MAX_TEX:
        tau = S / MAX_TEX
        n = MAX_TEX
    return n, tau


# ---------------------------------------------------------------------------
# Texture defect rasters
# ---------------------------------------------------------------------------


def tex_scratch(rng: np.random.Generator, metal: dict[str, Any], px: float = 0.0) -> dict[str, Any]:
    """px = effective camera footprint (mm / pixel): width >= 1.5 px, length >= 30 px (no sub-pixel truth)."""
    cluster = rng.random() < 0.30
    n_str = int(rng.integers(2, 5)) if cluster else 1
    L = max(_loguni(rng, 1.6, 11.0), min(30 * px, 14.0))
    w0 = _loguni(rng, 0.04, 0.18) * (0.75 if cluster else 1.0)
    w0 = float(np.clip(max(w0, 1.5 * px), 0.04, 0.26))
    ang = float(rng.uniform(0, math.pi))
    bend = float(rng.uniform(-0.12, 0.12)) * L
    spread = float(rng.uniform(0.15, 0.8)) if cluster else 0.0
    S = L + 2 * abs(bend) + 2 * spread + 1.4
    n, tau = _crop(S, w0)
    S = n * tau
    X, Y = _grid(n, tau)
    d_ = np.array([math.cos(ang), math.sin(ang)])
    nrm = np.array([-d_[1], d_[0]])
    cen = np.array([S / 2, S / 2])
    H = np.zeros((n, n), np.float32)
    lab = np.zeros((n, n), bool)
    wbl = np.zeros((n, n), np.float32)
    strokes = []
    for k in range(n_str):
        off = (k - (n_str - 1) / 2) * spread / max(n_str - 1, 1) * 2 if cluster else 0.0
        Lk = L * (float(rng.uniform(0.55, 1.0)) if k else 1.0)
        sh = float(rng.uniform(-0.15, 0.15)) * L if cluster else 0.0
        a = cen + nrm * off + d_ * (sh - Lk / 2)
        b = cen + nrm * off + d_ * (sh + Lk / 2)
        ctrl = 0.5 * (a + b) + nrm * bend * float(rng.uniform(0.6, 1.2))
        tt = np.linspace(0, 1, 600)[:, None]
        pts = (1 - tt) ** 2 * a + 2 * (1 - tt) * tt * ctrl + tt ** 2 * b
        canvas = np.full((n, n), 255, np.uint8)
        pix = np.round(pts / tau - 0.5).astype(np.int32)
        cv2.polylines(canvas, [pix.reshape(-1, 1, 2)], False, 0, 1, lineType=cv2.LINE_8)
        dist = cv2.distanceTransform(canvas, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * tau
        s = np.clip(((X - a[0]) * (b[0] - a[0]) + (Y - a[1]) * (b[1] - a[1])) / max(Lk * Lk, 1e-9), 0, 1)
        e_in, e_out = float(rng.uniform(0.02, 0.3)), float(rng.uniform(0.04, 0.4))
        tap = np.clip(s / e_in, 0, 1) ** 0.5 * np.clip((1 - s) / e_out, 0, 1) ** 0.6
        wk = max(w0 * float(rng.uniform(0.6, 1.0) if k else 1.0), min(1.3 * px, 0.26))
        wob = 1.0 + 0.18 * np.sin(2 * math.pi * s * float(rng.uniform(2, 9)) + float(rng.uniform(0, 6.3)))
        hw = 0.5 * wk * tap * wob
        inside = (dist < hw) & (tap > 0.08)
        wall = math.radians(float(rng.uniform(12.0, 40.0)))
        depth = hw * math.tan(wall)
        prof = np.clip(1.0 - dist / np.maximum(hw, 1e-6), 0.0, 1.0) ** float(rng.uniform(0.7, 1.6))
        H = np.minimum(H, np.where(inside, -depth * prof, 0.0).astype(np.float32))
        lab |= inside
        wbl = np.maximum(wbl, np.where(tap > 0.08, np.clip((hw - dist) / tau + 0.5, 0, 1), 0.0).astype(np.float32))
        strokes.append({"len_mm": round(Lk, 2), "width_mm": round(wk, 3), "wall_deg": round(math.degrees(wall), 1)})
    kind = str(rng.choice(["burnished", "matte", "plating_through"], p=[0.42, 0.38, 0.20]))
    base_a = float(metal["alpha_mean"])
    if kind == "burnished":
        a_in, dark, spec_mul = float(rng.uniform(0.015, 0.05)), 0.0, float(rng.uniform(0.95, 1.05))
    elif kind == "matte":
        a_in, dark, spec_mul = float(rng.uniform(max(0.22, base_a * 1.6), 0.55)), 0.0, float(rng.uniform(0.75, 0.95))
    else:
        a_in, dark, spec_mul = float(rng.uniform(0.2, 0.45)), float(rng.uniform(0.25, 0.6)), float(rng.uniform(0.55, 0.85))
    return {
        "cls": C_SCRATCH, "type": "scratch", "S": S, "n": n, "tau": tau, "label": lab, "w": wbl, "height": H,
        "dark": (wbl * dark).astype(np.float32), "alpha": np.full((n, n), a_in, np.float32),
        "spec_mul": spec_mul, "dark_rgb": [0.05, 0.05, 0.055], "radius_mm": 0.5 * (L + 2 * abs(bend)) + spread,
        "meta": {"kind": kind, "n_strokes": n_str, "strokes": strokes, "S_mm": round(S, 2), "tau_mm": round(tau, 4)},
    }


def tex_pits(rng: np.random.Generator, metal: dict[str, Any], px: float = 0.0) -> dict[str, Any]:
    k = int(rng.choice([1, 2, 3, 4, 6, 8], p=[0.32, 0.2, 0.16, 0.14, 0.1, 0.08]))
    rs = np.array([float(np.clip(max(_loguni(rng, 0.06, 0.32), 1.4 * px), 0.06, 0.42)) for _ in range(k)])
    Rc = 0.0 if k == 1 else float(rng.uniform(0.25, 1.6))
    S = 2 * (Rc + rs.max()) + 1.0
    n, tau = _crop(S, float(rs.min()) * 1.2)
    S = n * tau
    X, Y = _grid(n, tau)
    H = np.zeros((n, n), np.float32)
    lab = np.zeros((n, n), bool)
    wbl = np.zeros((n, n), np.float32)
    dk = np.zeros((n, n), np.float32)
    pits = []
    for i in range(k):
        th, rr = float(rng.uniform(0, 2 * math.pi)), Rc * math.sqrt(float(rng.random()))
        cx, cy = S / 2 + rr * math.cos(th), S / 2 + rr * math.sin(th)
        r = float(rs[i])
        d = np.hypot(X - cx, Y - cy)
        ins = d < r
        depth = r * float(rng.uniform(0.45, 1.1))
        H = np.minimum(H, np.where(ins, -depth * np.sqrt(np.clip(1 - (d / r) ** 2, 0, 1)), 0).astype(np.float32))
        lab |= ins
        wbl = np.maximum(wbl, np.clip((r - d) / tau + 0.5, 0, 1).astype(np.float32))
        dk = np.maximum(dk, (np.clip(1 - d / r, 0, 1) ** float(rng.uniform(0.25, 0.7)) * float(rng.uniform(0.55, 0.95))).astype(np.float32))
        pits.append(round(2 * r, 3))
    return {
        "cls": C_DENT_PIT, "type": "pinhole_pits", "S": S, "n": n, "tau": tau, "label": lab, "w": wbl, "height": H,
        "dark": (dk * wbl).astype(np.float32), "alpha": np.full((n, n), float(rng.uniform(0.18, 0.45)), np.float32),
        "spec_mul": float(rng.uniform(0.6, 0.9)), "dark_rgb": [0.015, 0.015, 0.017], "radius_mm": Rc + float(rs.max()),
        "meta": {"n_pits": k, "diam_mm": pits, "S_mm": round(S, 2), "tau_mm": round(tau, 4)},
    }


STAIN_KINDS = {  # albedo (linear), opacity range, alpha (defect conductor roughness) range
    "oxide_white": ([0.50, 0.50, 0.47], (0.55, 0.9), (0.3, 0.5)),
    "rust_brown": ([0.26, 0.11, 0.04], (0.6, 0.95), (0.35, 0.55)),
    "oil_dark": ([0.018, 0.017, 0.014], (0.55, 0.88), (0.02, 0.07)),
    "dark_oxide": ([0.035, 0.032, 0.03], (0.6, 0.92), (0.25, 0.45)),
    "heat_tint": (None, (1.0, 1.0), (0.05, 0.15)),
    "water_ring": ([0.42, 0.42, 0.40], (0.5, 0.8), (0.25, 0.45)),
}
STAIN_PROBS = {"oxide_white": 0.2, "rust_brown": 0.16, "oil_dark": 0.24, "dark_oxide": 0.14, "heat_tint": 0.14, "water_ring": 0.12}


def tex_stain(rng: np.random.Generator, metal: dict[str, Any], px: float = 0.0) -> dict[str, Any]:
    names = list(STAIN_PROBS)
    kind = str(rng.choice(names, p=[STAIN_PROBS[k] for k in names]))
    D = float(np.clip(max(_loguni(rng, 0.8, 6.0), 12 * px), 0.8, 7.0))
    asp = float(rng.uniform(0.5, 1.0))
    S = D * 1.35 + 0.8
    n, tau = _crop(S, max(D / 120.0, 0.03))
    S = n * tau
    X, Y = _grid(n, tau)
    th = float(rng.uniform(0, math.pi))
    u = (X - S / 2) * math.cos(th) + (Y - S / 2) * math.sin(th)
    v = -(X - S / 2) * math.sin(th) + (Y - S / 2) * math.cos(th)
    rn = np.sqrt((u / (D / 2)) ** 2 + (v / (D * asp / 2)) ** 2)
    nz = _smooth_noise(rng, n, int(rng.integers(5, 11))) * 0.22 + _smooth_noise(rng, n, int(rng.integers(16, 30))) * 0.07
    if kind == "water_ring":
        r0, wr = float(rng.uniform(0.75, 0.9)), float(rng.uniform(0.07, 0.16))
        field = wr - np.abs(rn + 0.6 * nz * 0.3 - r0)
        edge = wr * 0.35
    else:
        field = 1.0 - rn + nz
        edge = float(rng.uniform(0.04, 0.16))
    lab = field > 0
    soft = np.clip(0.5 + field / (2 * edge), 0, 1).astype(np.float32)
    alb, (o0, o1), (a0, a1) = STAIN_KINDS[kind]
    opa = float(rng.uniform(o0, o1))
    fine = 0.85 + 0.15 * _smooth_noise(rng, n, int(rng.integers(30, 60)))
    if kind == "heat_tint":
        tint = [[1.0, 0.72, 0.30], [0.55, 0.38, 0.85], [0.32, 0.48, 0.95], [0.95, 0.55, 0.45]][int(rng.integers(0, 4))]
        spec_rgb = [float(c) for c in np.clip(np.array(tint) * float(rng.uniform(0.6, 0.95)), 0.05, 1.0)]
        dark = np.zeros((n, n), np.float32)
        dark_rgb = [0.05, 0.05, 0.05]
    else:
        spec_rgb = None
        dark = (soft * opa * fine).astype(np.float32)
        dark_rgb = [float(c) for c in np.clip(np.array(alb) * rng.uniform(0.7, 1.25, 3), 0.005, 0.85)]
    H = (0.0015 * _smooth_noise(rng, n, int(rng.integers(40, 80))) * soft).astype(np.float32)
    return {
        "cls": C_STAIN_BLISTER, "type": "stain", "S": S, "n": n, "tau": tau, "label": lab, "w": soft, "height": H,
        "dark": dark, "alpha": np.full((n, n), float(rng.uniform(a0, a1)), np.float32),
        "spec_mul": float(rng.uniform(0.6, 0.95)), "spec_rgb": spec_rgb, "dark_rgb": dark_rgb, "radius_mm": 0.55 * D,
        "meta": {"kind": kind, "diam_mm": round(D, 2), "opacity": round(opa, 2), "S_mm": round(S, 2), "tau_mm": round(tau, 4)},
    }


def tex_blister(rng: np.random.Generator, metal: dict[str, Any], px: float = 0.0) -> dict[str, Any]:
    k = int(rng.choice([1, 2, 3, 5, 7], p=[0.34, 0.24, 0.2, 0.14, 0.08]))
    rs = np.array([float(np.clip(max(_loguni(rng, 0.12, 0.8), 1.8 * px), 0.12, 0.95)) for _ in range(k)])
    Rc = 0.0 if k == 1 else float(rng.uniform(0.4, 2.2))
    S = 2 * (Rc + rs.max()) + 1.0
    n, tau = _crop(S, float(rs.min()))
    S = n * tau
    X, Y = _grid(n, tau)
    H = np.zeros((n, n), np.float32)
    lab = np.zeros((n, n), bool)
    wbl = np.zeros((n, n), np.float32)
    dk = np.zeros((n, n), np.float32)
    burst = rng.random() < 0.25
    for i in range(k):
        th, rr = float(rng.uniform(0, 2 * math.pi)), Rc * math.sqrt(float(rng.random()))
        cx, cy = S / 2 + rr * math.cos(th), S / 2 + rr * math.sin(th)
        r = float(rs[i])
        d = np.hypot(X - cx, Y - cy)
        ins = d < r
        hb = r * float(rng.uniform(0.12, 0.35))
        H = np.maximum(H, np.where(ins, hb * np.clip(1 - (d / r) ** 2, 0, 1) ** float(rng.uniform(0.8, 1.5)), 0).astype(np.float32))
        lab |= ins
        wbl = np.maximum(wbl, np.clip((r - d) / tau + 0.5, 0, 1).astype(np.float32))
        if burst and rng.random() < 0.6:
            ring = np.exp(-((d / r - 0.78) / 0.07) ** 2) * ins
            dk = np.maximum(dk, (ring * float(rng.uniform(0.5, 0.9))).astype(np.float32))
    return {
        "cls": C_STAIN_BLISTER, "type": "blister", "S": S, "n": n, "tau": tau, "label": lab, "w": wbl, "height": H,
        "dark": dk, "alpha": np.full((n, n), max(0.02, float(metal["alpha_mean"]) * float(rng.uniform(0.4, 0.9))), np.float32),
        "spec_mul": float(rng.uniform(0.92, 1.05)), "dark_rgb": [0.03, 0.03, 0.03], "radius_mm": Rc + float(rs.max()),
        "meta": {"n_blisters": k, "diam_mm": [round(2 * float(r), 3) for r in rs], "burst": bool(burst), "S_mm": round(S, 2)},
    }


TEX_GENERATORS = {"scratch": tex_scratch, "pinhole_pits": tex_pits, "stain": tex_stain, "blister": tex_blister}


# ---------------------------------------------------------------------------
# Texture-defect patch selection on the mesh
# ---------------------------------------------------------------------------


def select_patch(m: EditableMesh, c: np.ndarray, g: int, u0: np.ndarray, S: float, margin: float) -> np.ndarray | None:
    """Faces of chart g, fully inside the crop box, unowned, connected to the face nearest c."""
    F = m.F
    UVf = m.UV[F]  # (M,3,2)
    lo, hi = u0 + margin, u0 + S - margin
    inbox = np.all((UVf >= lo) & (UVf <= hi), axis=(1, 2)) & (m.FA["g"] == g) & (m.FA["o"] < 0)
    cand = np.nonzero(inbox)[0]
    if len(cand) < 2:
        return None
    cen = m.V[F[cand]].mean(1)
    seed = int(np.argmin(np.linalg.norm(cen - c, axis=1)))
    if np.linalg.norm(cen[seed] - c) > 0.6:
        return None
    Fc = F[cand]
    pid = weld_ids(m.V[Fc.reshape(-1)], 1e-6).reshape(-1, 3)
    E = np.sort(np.concatenate([pid[:, [0, 1]], pid[:, [1, 2]], pid[:, [2, 0]]]), 1)
    key = E[:, 0].astype(np.int64) * (int(pid.max()) + 1) + E[:, 1]
    fi = np.tile(np.arange(len(cand)), 3)
    o = np.argsort(key, kind="stable")
    ks = key[o]
    same = np.nonzero(ks[1:] == ks[:-1])[0]
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    a, b = fi[o[same]], fi[o[same + 1]]
    A = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(cand), len(cand)))
    _, comp = connected_components(A, directed=False)
    return cand[comp == comp[seed]]


# ---------------------------------------------------------------------------
# Geometric defects
# ---------------------------------------------------------------------------


class PosNoise:
    """Smooth band-limited 3-D noise (sum of random plane waves) -> identical for welded duplicates."""

    def __init__(self, rng: np.random.Generator, wavelength_mm: float, n: int = 6):
        dirs = rng.standard_normal((n, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        self.k = dirs * (2 * math.pi / wavelength_mm) * rng.uniform(0.6, 1.6, (n, 1))
        self.ph = rng.uniform(0, 2 * math.pi, n)
        self.a = rng.uniform(0.5, 1.0, n)
        self.a /= np.sqrt((self.a ** 2).sum() / 2)

    def __call__(self, P: np.ndarray) -> np.ndarray:
        return (np.sin(P @ self.k.T + self.ph) * self.a).sum(1)


def _region_vertices(m: EditableMesh, c: np.ndarray, R: float) -> np.ndarray:
    return np.nonzero(np.linalg.norm(m.V - c, axis=1) < R)[0]


def geom_dent(rng, m: EditableMesh, c: np.ndarray, n0: np.ndarray, owner: int, px: float = 0.0) -> dict[str, Any] | None:
    R = float(np.clip(max(_loguni(rng, 0.3, 1.5), 6 * px), 0.3, 2.0))
    depth = R * float(rng.uniform(0.06, 0.22))
    slab = 0.25 + depth
    m.refine(c, R * 1.35, max(R / 3.0, 0.08))
    near = m.faces_near(c, R * 1.3)
    if len(near) == 0:
        return None
    cen = m.V[m.F[near]].mean(1)
    rel = cen - c
    h = rel @ n0
    rin = np.linalg.norm(rel - h[:, None] * n0, axis=1)
    sel = (np.abs(h) < slab) & (rin < R * 1.25)
    if sel.sum() < 3:
        return None
    fnz = m.face_normals(m.F[near[sel]]) @ n0
    if fnz.min() < 0.93 or np.any(m.FA["o"][near[sel]] >= 0):
        return None
    m.refine(c, R * 1.15, max(R / 12.0, 0.025))
    vid = _region_vertices(m, c, R * 1.2)
    rel = m.V[vid] - c
    h = rel @ n0
    rin = np.linalg.norm(rel - h[:, None] * n0, axis=1)
    ell = float(rng.uniform(0.65, 1.0))
    t0 = np.cross(n0, [0.31, 0.57, 0.76]); t0 /= np.linalg.norm(t0)
    t1 = np.cross(n0, t0)
    th = float(rng.uniform(0, math.pi))
    ax = math.cos(th) * t0 + math.sin(th) * t1
    a_ = rel @ ax
    b_ = np.sqrt(np.maximum(rin ** 2 - a_ ** 2, 0))
    re = np.sqrt((a_ / R) ** 2 + (b_ / (R * ell)) ** 2)
    nz = PosNoise(rng, R * 0.8)(m.V[vid])
    dsp = np.where((np.abs(h) < slab) & (re < 1), depth * np.clip(1 - re ** 2, 0, 1) ** 2 * (1 + 0.12 * nz), 0.0)
    mv = dsp > 1e-6
    m.V[vid[mv]] -= dsp[mv, None] * n0
    disp = np.zeros(len(m.V))
    disp[vid] = dsp
    m.recompute_normals(vid[mv])
    fl = disp[m.F].mean(1) > 0.12 * depth
    fl &= m.FA["o"] < 0
    m.FA["o"][fl] = owner
    m.FA["l"][fl] = C_DENT_PIT
    return {"cls": C_DENT_PIT, "type": "dent", "n_faces": int(fl.sum()), "radius_mm": R,
            "meta": {"diam_mm": round(2 * R, 3), "depth_mm": round(depth, 4), "ellipticity": round(ell, 2)}}


def geom_chip(rng, m: EditableMesh, c: np.ndarray, p: np.ndarray, t: np.ndarray, owner: int, px: float = 0.0) -> dict[str, Any] | None:
    hl = float(np.clip(max(_loguni(rng, 0.25, 1.3), 4 * px), 0.25, 1.6))
    d0 = float(np.clip(max(_loguni(rng, 0.1, 0.55), 2.5 * px), 0.1, 0.7))
    R = hl + 2.5 * d0
    m.refine(c, R, 0.035)
    vid = _region_vertices(m, c, R)
    if len(vid) < 10 or np.any(m.FA["o"][m.faces_near(c, R)] >= 0):
        return None
    rel = m.V[vid] - c
    s = rel @ t
    k = float(rng.uniform(1.4, 3.0))
    prof = np.clip(1 - np.abs(s / hl) ** k, 0, 1)
    # conchoidal fracture: gentle long-wave undulation + faint fine grain (no dimple clusters)
    nz = 0.08 * PosNoise(rng, float(rng.uniform(0.2, 0.6)))(m.V[vid]) + 0.03 * PosNoise(rng, float(rng.uniform(0.05, 0.12)))(m.V[vid])
    q = p + float(rng.uniform(-0.25, 0.25)) * np.cross(p, t)
    q /= np.linalg.norm(q)
    delta = rel @ q + d0 * prof * (1 + nz) * (prof > 0)
    mv = (delta > 0) & (prof > 0)
    if mv.sum() < 6:
        return None
    D = np.zeros(len(m.V))
    D[vid[mv]] = delta[mv]
    fl = ((D[m.F] > 0).sum(1) >= 2) & (D[m.F].mean(1) > 0.06 * d0) & (m.FA["o"] < 0)
    if fl.sum() < 3:  # decided before the mesh is touched
        return None
    m.V[vid[mv]] -= delta[mv, None] * q
    m.recompute_normals(vid[mv])
    m.FA["o"][fl] = owner
    m.FA["l"][fl] = C_BURR_CHIP
    return {"cls": C_BURR_CHIP, "type": "chip", "n_faces": int(fl.sum()), "radius_mm": R,
            "meta": {"length_mm": round(2 * hl, 3), "depth_mm": round(d0, 3)}}


def geom_burr(rng, m: EditableMesh, c: np.ndarray, p: np.ndarray, t: np.ndarray, owner: int, px: float = 0.0) -> dict[str, Any] | None:
    hl = float(np.clip(max(_loguni(rng, 0.2, 1.0), 4 * px), 0.2, 1.3))
    h = float(np.clip(max(_loguni(rng, 0.06, 0.3), 2.0 * px), 0.06, 0.4))
    w = float(np.clip(max(_loguni(rng, 0.05, 0.15), 1.4 * px), 0.05, 0.2))
    R = hl + 4 * w + h
    m.refine(c, R, max(min(w / 2.5, 0.03), 0.015))
    vid = _region_vertices(m, c, R)
    if len(vid) < 10 or np.any(m.FA["o"][m.faces_near(c, R)] >= 0):
        return None
    rel = m.V[vid] - c
    s = rel @ t
    perp = np.linalg.norm(rel - s[:, None] * t, axis=1)
    jag = PosNoise(rng, float(rng.uniform(0.06, 0.2)))(m.V[vid])
    b = np.exp(-(perp / w) ** 1.6) * np.clip(1 - (s / hl) ** 2, 0, 1) ** 0.5 * np.clip(0.6 + 0.4 * jag, 0.15, 1.2)
    q = p + float(rng.uniform(-0.5, 0.5)) * np.cross(p, t)
    q /= np.linalg.norm(q)
    disp = h * b
    mv = disp > 1e-5
    D = np.zeros(len(m.V))
    D[vid] = disp
    fl = (D[m.F].mean(1) > 0.2 * h) & (m.FA["o"] < 0)
    if fl.sum() < 3:  # decided before the mesh is touched
        return None
    m.V[vid[mv]] += disp[mv, None] * q
    m.recompute_normals(vid[mv])
    m.FA["o"][fl] = owner
    m.FA["l"][fl] = C_BURR_CHIP
    return {"cls": C_BURR_CHIP, "type": "burr", "n_faces": int(fl.sum()), "radius_mm": R,
            "meta": {"length_mm": round(2 * hl, 3), "height_mm": round(h, 3), "width_mm": round(w, 3)}}
