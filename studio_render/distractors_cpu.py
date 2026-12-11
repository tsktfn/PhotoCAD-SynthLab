"""v1.1 background distractors (CPU, plain NumPy meshes + material specs). Every distractor pixel is class 0.

Gate 3 of metal_aoi_defect v1.0 raised defect alarms on things the v1 studio never contained: fingers,
woven zipper tape / fabric and zipper teeth. v1.1 adds them as real geometry next to (and partly over)
the inspected part:

  fabric_sheet   wrinkled woven cloth under the part (flat where things rest on it)        aux 1
  zipper chain   two woven tapes + a row of interlocking metal / moulded-plastic teeth     aux 2 / 3 / 4
  fingers        bare skin or gloves (nitrile / latex / cotton), lying beside the part or
                 pinching it from above (occluding the part edge)                          aux 5 / 6
  adhesive tape  masking / painter's / PVC / Kapton / warning-stripe tape, marker writing  aux 7
  plastic block  POM / nylon / ABS / PU fixture blocks                                     aux 8

Every mesh is also traced by the exact-truth pass (studio_render.truth) with label 0, so occlusion of
the part by a finger is exact. The ``aux`` code goes to a separate analysis map (not a training label).
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt, gaussian_filter
from shapely.geometry import LineString, MultiPoint, Polygon

from src.textures_v2 import make_fabric_tile

AUX_DIS = {"fabric_sheet": 1, "zipper_tape": 2, "zipper_teeth_metal": 3, "zipper_teeth_plastic": 4, "skin": 5, "glove": 6,
           "adhesive_tape": 7, "plastic_block": 8}
P_DIS = {"fabric": 0.20, "chain": 0.22, "fingers": 0.28, "tape": 0.18, "block": 0.10}

SKIN_SRGB = [(0.89, 0.72, 0.62), (0.80, 0.60, 0.48), (0.68, 0.48, 0.36), (0.52, 0.35, 0.25), (0.36, 0.24, 0.17)]
GLOVES = {  # sRGB, alpha range, weight
    "nitrile_blue": ((0.22, 0.42, 0.82), (0.12, 0.3), 0.32), "nitrile_purple": ((0.42, 0.33, 0.72), (0.12, 0.3), 0.12),
    "nitrile_black": ((0.05, 0.05, 0.06), (0.15, 0.32), 0.2), "latex_white": ((0.90, 0.88, 0.80), (0.2, 0.4), 0.16),
    "cotton_white": ((0.92, 0.92, 0.90), None, 0.2),
}
CLOTH_SRGB = [(0.93, 0.93, 0.92), (0.88, 0.83, 0.72), (0.55, 0.55, 0.56), (0.06, 0.06, 0.07), (0.10, 0.13, 0.28),
              (0.62, 0.55, 0.40), (0.35, 0.45, 0.62), (0.55, 0.10, 0.10), (0.20, 0.32, 0.20)]
TAPE_COL_SRGB = [(0.04, 0.04, 0.045), (0.08, 0.09, 0.16), (0.30, 0.30, 0.31), (0.80, 0.74, 0.60), (0.62, 0.08, 0.07),
                 (0.55, 0.48, 0.33), (0.90, 0.90, 0.88)]
TEETH_METALS = {  # eta, k, spec sRGB-ish, alpha
    "brass": ([0.44, 0.53, 1.10], [3.70, 2.82, 1.85], [0.92, 0.85, 0.62], (0.06, 0.2)),
    "nickel": ([1.97, 1.83, 1.62], [3.77, 3.33, 2.88], [0.85, 0.85, 0.84], (0.05, 0.18)),
    "antique_brass": ([0.44, 0.53, 1.10], [3.70, 2.82, 1.85], [0.45, 0.38, 0.26], (0.15, 0.35)),
    "gunmetal": ([2.40, 2.35, 2.30], [2.45, 2.40, 2.38], [0.32, 0.32, 0.34], (0.1, 0.3)),
    "aluminium": ([1.66, 0.88, 0.52], [9.22, 6.27, 4.84], [0.88, 0.88, 0.89], (0.08, 0.22)),
}
ADH_TAPES = {  # sRGB, alpha, weight
    "masking_paper": ((0.86, 0.78, 0.58), (0.45, 0.65), 0.3), "painters_blue": ((0.25, 0.52, 0.86), (0.4, 0.6), 0.16),
    "pvc_black": ((0.03, 0.03, 0.035), (0.07, 0.15), 0.18), "kapton": ((0.72, 0.42, 0.08), (0.03, 0.08), 0.14),
    "warning_stripes": ((0.95, 0.78, 0.05), (0.12, 0.25), 0.1), "pvc_red": ((0.70, 0.06, 0.05), (0.08, 0.16), 0.12),
}
BLOCKS = {"pom_white": ((0.90, 0.90, 0.88), 0.25), "pom_black": ((0.03, 0.03, 0.035), 0.18), "nylon": ((0.82, 0.76, 0.62), 0.35),
          "abs_grey": ((0.45, 0.46, 0.48), 0.3), "pu_orange": ((0.90, 0.45, 0.10), 0.4), "esd_blue": ((0.12, 0.22, 0.45), 0.35)}


def srgb2lin(c) -> np.ndarray:
    c = np.asarray(c, np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


def _pick(rng, d: dict[str, Any], wi: int = -1) -> str:
    k = list(d)
    p = np.array([d[x][wi] for x in k], float)
    return str(rng.choice(k, p=p / p.sum()))


def draw_flags(rng) -> dict[str, bool]:
    return {k: bool(rng.random() < p) for k, p in P_DIS.items()}


# ---------------------------------------------------------------------------
# mesh helpers
# ---------------------------------------------------------------------------


def grid_faces(nu: int, nv: int, wrap_v: bool = False) -> np.ndarray:
    I, J = np.meshgrid(np.arange(nu - 1), np.arange(nv if wrap_v else nv - 1), indexing="ij")
    J1 = (J + 1) % nv
    a, b, c, d = I * nv + J, (I + 1) * nv + J, (I + 1) * nv + J1, I * nv + J1
    return np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)]).astype(np.uint32)


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V, dtype=np.float64)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    ln = np.linalg.norm(N, axis=1, keepdims=True)
    return (N / np.where(ln < 1e-12, 1.0, ln)).astype(np.float32)


def _closed(V: np.ndarray, F: np.ndarray, centre: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Outward winding + vertex normals for a closed star-shaped mesh."""
    N = vertex_normals(V, F)
    if float(np.mean(np.sum(N * (V - centre), 1))) < 0:
        F = F[:, [0, 2, 1]].copy()
        N = -N
    return F, N


def _upward(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    N = vertex_normals(V, F)
    if float(N[:, 2].mean()) < 0:
        F = F[:, [0, 2, 1]].copy()
        N = -N
    return F, N


def _mesh(name: str, aux: int, V, F, N, UV, mat: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    return {"name": name, "aux": int(aux), "verts": np.asarray(V, np.float32), "faces": np.asarray(F, np.uint32),
            "normals": np.asarray(N, np.float32), "uvs": np.asarray(UV, np.float32), "mat": mat, "meta": meta}


def superellipsoid(centre, axes, radii, e1: float, e2: float, nu: int = 18, nv: int = 28, bulge=None):
    """Rounded box. axes: 3x3 rows = local x, y, z unit vectors; radii (rx, ry, rz)."""
    eta = np.linspace(-math.pi / 2, math.pi / 2, nu)
    om = np.linspace(-math.pi, math.pi, nv, endpoint=False)
    E, O = np.meshgrid(eta, om, indexing="ij")

    def sp(x, e):
        return np.sign(x) * np.abs(x) ** e

    x = radii[0] * sp(np.cos(E), e1) * sp(np.cos(O), e2)
    y = radii[1] * sp(np.cos(E), e1) * sp(np.sin(O), e2)
    z = radii[2] * sp(np.sin(E), e1)
    if bulge is not None:
        z = z + bulge(x, y) * (z > 0)
    P = np.stack([x, y, z], -1).reshape(-1, 3)
    V = np.asarray(centre, float) + P @ np.asarray(axes, float)
    F = grid_faces(nu, nv, wrap_v=True)
    F, N = _closed(V, F, np.asarray(centre, float))
    UV = np.stack([(E + math.pi / 2) / math.pi, (O + math.pi) / (2 * math.pi)], -1).reshape(-1, 2)
    return V, F, N, UV


def strip_mesh(p0, h, e, length: float, width: float, z: float, du: float, dv: float, zfun=None):
    """Flat-ish strip centred at p0 (xy), along h, across e (unit 2-D)."""
    u = np.arange(-length / 2, length / 2 + 1e-6, du)
    v = np.linspace(-width / 2, width / 2, max(3, int(width / dv) + 1))
    U, Vv = np.meshgrid(u, v, indexing="ij")
    X = p0[0] + U * h[0] + Vv * e[0]
    Y = p0[1] + U * h[1] + Vv * e[1]
    Z = np.full_like(X, z) + (zfun(U, Vv) if zfun is not None else 0.0)
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    F = grid_faces(len(u), len(v))
    F, N = _upward(V, F)
    UV = np.stack([U, Vv], -1).reshape(-1, 2)
    return V, F, N, UV


def _poly_strip(p0, h, e, length, width) -> Polygon:
    p0, h, e = np.asarray(p0[:2], float), np.asarray(h, float), np.asarray(e, float)
    c = [p0 + a * h * length / 2 + b * e * width / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    return Polygon(c)


# ---------------------------------------------------------------------------
# materials
# ---------------------------------------------------------------------------


def _cloth_maps(rng, col_srgb, res: int = 512):
    alb, bump, m = make_fabric_tile(rng, res=res)
    lum = alb.mean(-1, keepdims=True)
    alb = np.clip(lum / (lum.mean() + 1e-6) * srgb2lin(np.clip(np.array(col_srgb) * rng.uniform(0.9, 1.08, 3), 0, 1)), 0.003, 0.95)
    return alb.astype(np.float32), bump.astype(np.float32), float(m["tile_mm"])


def _cloth_mat(rng, col_srgb) -> tuple[dict[str, Any], float]:
    alb, bump, tile = _cloth_maps(rng, col_srgb)
    if rng.random() < 0.5:
        mat = {"kind": "diffuse", "albedo_map": alb, "bump_map": bump, "bump_scale": float(rng.uniform(0.02, 0.06))}
    else:
        mat = {"kind": "plastic", "albedo_map": alb, "alpha": float(rng.uniform(0.35, 0.6)), "ior": 1.46, "bump_map": bump,
               "bump_scale": float(rng.uniform(0.02, 0.06))}
    return mat, tile


def _noise(rng, h: int, w: int, sigma: float) -> np.ndarray:
    n = gaussian_filter(rng.standard_normal((h, w)).astype(np.float32), sigma, mode="wrap")
    return n / (n.std() + 1e-6)


# ---------------------------------------------------------------------------
# fingers
# ---------------------------------------------------------------------------


def finger_mesh(rng, base, d, L: float, a: float, b: float, taper: float, nu: int = 72, nv: int = 40):
    """Sausage finger from base centre along unit d (tip at base + L d). a lateral, b vertical half-size."""
    d = _unit(d)
    up = np.array([0.0, 0.0, 1.0])
    e2 = _unit(up - np.dot(up, d) * d)
    e1 = np.cross(e2, d)
    k_cap = 12
    nb = nu - 2 * k_cap
    c0, c1 = a, a * taper * 0.95
    phi0 = np.linspace(-math.pi / 2, 0, k_cap, endpoint=False)
    xb = np.linspace(0, L, nb)
    phi1 = np.linspace(0, math.pi / 2, k_cap + 1)[1:]
    xs = np.concatenate([c0 * np.sin(phi0), xb, L + c1 * np.sin(phi1)])
    sb = 1.0 + (taper - 1.0) * xb / L
    knuck = 1.0 + 0.035 * (np.exp(-((xb - (L - 0.33 * min(L, 75))) / 4.0) ** 2) + np.exp(-((xb - (L - 0.6 * min(L, 75))) / 5.0) ** 2))
    sc = np.concatenate([np.cos(phi0), sb * knuck, taper * np.cos(phi1)])
    th = np.linspace(0, 2 * math.pi, nv, endpoint=False)
    X, T = np.meshgrid(xs, th, indexing="ij")
    S = np.repeat(sc[:, None], nv, 1)
    lat = a * S * np.cos(T)
    ver = b * S * np.sin(T) * np.where(np.sin(T) < 0, 0.82, 1.0)
    P = base + X[..., None] * d + lat[..., None] * e1 + ver[..., None] * e2
    V = P.reshape(-1, 3)
    F = grid_faces(len(xs), nv, wrap_v=True)
    F, N = _closed(V, F, base + d * L / 2)
    U = np.repeat(((np.arange(len(xs))) / (len(xs) - 1))[:, None], nv, 1)
    Vt = np.repeat((th / (2 * math.pi))[None, :], len(xs), 0)
    UV = np.stack([U, Vt], -1).reshape(-1, 2)
    return V, F, N, UV, xs


def _finger_maps(rng, xs: np.ndarray, L: float, glove: str | None, col_srgb, Wu: int = 768, Hv: int = 192):
    uu = np.linspace(0, 1, Wu)
    x_of_col = np.interp(uu, np.linspace(0, 1, len(xs)), xs)
    vv = (np.arange(Hv) + 0.5) / Hv
    Xc = np.repeat(x_of_col[None, :], Hv, 0)
    Vr = np.repeat(vv[:, None], Wu, 1)
    dorsal = np.exp(-((Vr - 0.25) / 0.12) ** 2)  # theta = pi/2 -> v = 0.25 is the top of the finger
    base_lin = srgb2lin(np.clip(np.array(col_srgb) * rng.uniform(0.94, 1.06, 3), 0, 1))
    mott = 1.0 + 0.05 * _noise(rng, Hv, Wu, 6.0) + 0.02 * _noise(rng, Hv, Wu, 1.2)
    alb = base_lin[None, None, :] * mott[..., None]
    bump = 0.5 + 0.05 * _noise(rng, Hv, Wu, 0.8)
    if glove is None:
        tipw = np.clip((Xc - (L - 14.0)) / 14.0, 0, 1)
        alb = alb * (1.0 + np.stack([0.10 * tipw, -0.03 * tipw, -0.03 * tipw], -1))
        for xc in (L - 0.33 * min(L, 75), L - 0.6 * min(L, 75)):  # knuckle creases (dorsal)
            for k in range(int(rng.integers(2, 5))):
                wv = np.exp(-((Xc - xc - float(rng.uniform(-2.5, 2.5)) - 0.6 * np.sin(Vr * 40 + k)) / 0.35) ** 2) * dorsal
                alb = alb * (1.0 - 0.25 * wv[..., None])
                bump = bump - 0.25 * wv
        nail_len = float(rng.uniform(9.0, 13.0))
        nail = (np.clip((Xc - (L - nail_len)) / 1.2, 0, 1) * np.clip((L + 3.0 - Xc) / 0.8, 0, 1) * (np.abs(Vr - 0.25) < 0.075))
        nail = gaussian_filter(nail.astype(np.float32), 1.2)
        alb = alb * (1 - nail[..., None]) + (alb * 1.05 + srgb2lin([0.85, 0.72, 0.70]) * 0.25)[...] * nail[..., None]
        bump = bump + 0.25 * nail
        ridges = 0.5 + 0.5 * np.sin(2 * math.pi * np.hypot(Xc - L, (Vr - 0.75) * 50) / 0.45)  # fingerprint (palmar)
        bump = bump + 0.12 * ridges * np.exp(-((Vr - 0.75) / 0.12) ** 2) * np.clip((Xc - (L - 18)) / 6, 0, 1)
    elif glove == "cotton_white":
        cl, cb, _ = _cloth_maps(rng, col_srgb, res=256)
        reps = (Hv // 256 + 1, Wu // 256 + 1)
        alb = np.tile(cl, (*reps, 1))[:Hv, :Wu] * mott[..., None]
        bump = np.tile(cb[..., 0], reps)[:Hv, :Wu]
    else:
        tex = 0.5 + 0.5 * (np.sin(Xc * 9.0) * np.sin(Vr * 120)) * np.clip((Xc - (L - 15)) / 4, 0, 1)
        bump = bump + 0.1 * tex
        for xc in (L - 0.33 * min(L, 75), L - 0.6 * min(L, 75)):  # glove wrinkles
            bump = bump - 0.3 * np.exp(-((Xc - xc + 2.0 * np.sin(Vr * 18)) / 0.8) ** 2) * dorsal
    return np.clip(alb, 0.003, 0.95).astype(np.float32), np.clip(bump, 0, 1).astype(np.float32)[..., None]


def make_hand(rng, part_poly: Polygon, part_top: float, foot_keep: list, view: float):
    pinch = rng.random() < 0.35
    glove = None if rng.random() < 0.6 else _pick(rng, GLOVES)
    col = SKIN_SRGB[int(rng.integers(0, len(SKIN_SRGB)))] if glove is None else GLOVES[glove][0]
    aux = AUX_DIS["skin"] if glove is None else AUX_DIS["glove"]
    az = float(rng.uniform(0, 2 * math.pi))
    h = np.array([math.cos(az), math.sin(az)])
    e = np.array([-h[1], h[0]])
    hull = np.asarray(part_poly.exterior.coords)
    cen = np.asarray(part_poly.centroid.coords[0])
    L = float(max(60.0, 1.25 * view))
    out, metas = [], []
    if pinch:  # 1-2 fingers resting on the part edge from opposite sides (above the part)
        sides = [1.0] if rng.random() < 0.45 else [1.0, -1.0]
        for k, sg in enumerate(sides):
            hh = h * sg
            proj = hull @ hh
            a = float(rng.uniform(7.0, 9.5)) * (1.12 if k == 1 else 1.0)
            b = a * float(rng.uniform(0.78, 0.9))
            overlap = float(rng.uniform(0.6, 4.0))
            ee = np.array([-hh[1], hh[0]])
            lat = float(rng.uniform(-0.25, 0.25)) * float(np.ptp(hull @ ee))
            taper = float(rng.uniform(0.84, 0.94))
            s_front = float(proj.min()) + overlap  # finger front reaches this far into the part (2-D, along hh)
            tip_c2 = hh * (s_front - a * taper * 0.95) + ee * (float(cen @ ee) + lat)
            pitch = math.radians(float(rng.uniform(3, 15)))
            zc_tip = part_top + b * 0.82 + float(rng.uniform(0.25, 1.2))
            d3 = np.array([hh[0] * math.cos(pitch), hh[1] * math.cos(pitch), -math.sin(pitch)])
            base = np.array([tip_c2[0], tip_c2[1], zc_tip]) - d3 * L
            V, F, N, UV, xs = finger_mesh(rng, base, d3, L, a, b, taper)
            alb, bump = _finger_maps(rng, xs, L, glove, col)
            out.append(_mesh(f"finger_pinch_{k}", aux, V, F, N, UV, _skin_mat(rng, glove, alb, bump), {"mode": "pinch", "glove": glove or "bare"}))
        metas.append({"hand": "pinch", "n_fingers": len(sides), "glove": glove or "bare"})
        return out, metas
    nf = int(rng.choice([1, 2, 3, 4], p=[0.25, 0.3, 0.3, 0.15]))
    a0 = float(rng.uniform(7.0, 9.5))
    spacing = 2 * a0 + float(rng.uniform(0.5, 3.0))
    proj_h = hull @ h
    gap = float(rng.uniform(0.4, 6.0))
    lat0 = cen @ e + float(rng.uniform(-0.6, 0.6)) * float(np.ptp(hull @ e))
    for k in range(nf):
        a = a0 * float(rng.uniform(0.93, 1.05))
        b = a * float(rng.uniform(0.78, 0.9))
        latk = lat0 + (k - (nf - 1) / 2) * spacing
        stag = float(rng.uniform(0, 10.0)) * (abs(k - (nf - 1) / 2) / max(nf / 2, 1))
        dirj = h + e * float(rng.normal(0, 0.06))
        dirj = dirj / np.linalg.norm(dirj)
        s_tip = float(proj_h.min()) - gap - stag - a
        pitch = math.radians(float(rng.uniform(6, 18)))
        for _ in range(80):  # slide back until the finger footprint clears the part and the other things on the table
            tip2 = h * s_tip + e * latk
            base2 = tip2 - dirj * L
            fp = LineString([tuple(base2), tuple(tip2 + dirj * a)]).buffer(a)
            if fp.distance(part_poly) >= gap and all(fp.distance(q) > 0.3 for q in foot_keep):
                break
            s_tip -= 1.0
        else:
            continue
        zt = b * 0.82 * float(rng.uniform(0.88, 0.95))
        d3 = np.array([dirj[0] * math.cos(pitch), dirj[1] * math.cos(pitch), -math.sin(pitch)])
        tip3 = np.array([tip2[0], tip2[1], zt])
        base = tip3 - d3 * L
        V, F, N, UV, xs = finger_mesh(rng, base, d3, L, a, b, float(rng.uniform(0.84, 0.94)))
        alb, bump = _finger_maps(rng, xs, L, glove, col)
        out.append(_mesh(f"finger_{k}", aux, V, F, N, UV, _skin_mat(rng, glove, alb, bump), {"mode": "lying", "glove": glove or "bare"}))
        foot_keep.append(fp)
    metas.append({"hand": "lying", "n_fingers": len(out), "glove": glove or "bare", "gap_mm": round(gap, 2)})
    return out, metas


def _skin_mat(rng, glove, alb, bump) -> dict[str, Any]:
    if glove == "cotton_white":
        return {"kind": "diffuse", "albedo_map": alb, "bump_map": bump, "bump_scale": float(rng.uniform(0.03, 0.06))}
    if glove is None:
        return {"kind": "plastic", "albedo_map": alb, "alpha": float(rng.uniform(0.28, 0.5)), "ior": 1.44, "bump_map": bump,
                "bump_scale": float(rng.uniform(0.02, 0.05))}
    lo, hi = GLOVES[glove][1]
    return {"kind": "plastic", "albedo_map": alb, "alpha": float(rng.uniform(lo, hi)), "ior": 1.5, "bump_map": bump,
            "bump_scale": float(rng.uniform(0.02, 0.05))}


# ---------------------------------------------------------------------------
# zipper chain, adhesive tape, plastic blocks
# ---------------------------------------------------------------------------


def _beside(rng, part_poly: Polygon, foot_keep: list, width: float, gap: float, az: float):
    """Centre (2-D) of a long band of the given width along azimuth az that clears the part by >= gap."""
    h = np.array([math.cos(az), math.sin(az)])
    e = np.array([-h[1], h[0]])
    cen = np.asarray(part_poly.centroid.coords[0])
    side = 1.0 if rng.random() < 0.5 else -1.0
    off = 0.0
    for _ in range(400):
        c = cen + side * off * e + h * float(rng.uniform(-3, 3))
        poly = _poly_strip(c, h, e, 400.0, width)
        if poly.distance(part_poly) >= gap and all(poly.distance(q) > 0.2 for q in foot_keep):
            return c, h, e, poly
        off += 0.5
    return None


def make_chain(rng, part_poly: Polygon, foot_keep: list, view: float, part_len: float):
    size = str(rng.choice(["#3", "#5", "#8"], p=[0.3, 0.5, 0.2]))
    cw = {"#3": 3.6, "#5": 5.2, "#8": 7.0}[size] * float(rng.uniform(0.92, 1.08))
    tw = float(rng.uniform(6.0, 12.0))
    gap = float(rng.uniform(0.3, 8.0))
    res = _beside(rng, part_poly, foot_keep, cw + 2 * tw, gap, float(rng.uniform(0, math.pi)))
    if res is None:
        return [], {}
    c, h, e, poly = res
    length = 2.0 * (view + part_len) + 20.0
    plastic = rng.random() < 0.3
    tcol = TAPE_COL_SRGB[int(rng.integers(0, len(TAPE_COL_SRGB)))]
    tape_mat, tile = _cloth_mat(rng, tcol)
    tile *= float(rng.uniform(0.45, 0.8))
    out = []
    z_t = 0.35
    for sg in (-1.0, 1.0):
        pc = c + e * sg * (cw / 2 + tw / 2 - 0.8)
        wav = float(rng.uniform(0.0, 0.12))
        ph = float(rng.uniform(0, 6.3))
        V, F, N, UV = strip_mesh(pc, h, e, length, tw + 1.6, z_t, 0.5, 0.3,
                                 zfun=lambda U, Vv: wav * np.sin(U / 7.0 + ph) * np.clip((Vv * sg + (tw + 1.6) / 2) / 3.0, 0, 1))
        out.append(_mesh(f"zip_tape_{int(sg)}", AUX_DIS["zipper_tape"], V, F, N, UV / tile, tape_mat, {}))
    pitch = {"#3": 2.4, "#5": 3.0, "#8": 3.8}[size] * float(rng.uniform(0.95, 1.05))
    tk = pitch * 0.5 * float(rng.uniform(0.85, 0.98))
    hz = {"#3": 1.2, "#5": 1.6, "#8": 2.1}[size] * float(rng.uniform(0.9, 1.1))
    if plastic:
        col = tcol if rng.random() < 0.6 else TAPE_COL_SRGB[int(rng.integers(0, len(TAPE_COL_SRGB)))]
        tmat = {"kind": "plastic", "albedo": [float(x) for x in srgb2lin(col)], "alpha": float(rng.uniform(0.08, 0.25)), "ior": 1.5}
        aux, tname = AUX_DIS["zipper_teeth_plastic"], "plastic"
    else:
        tname = str(rng.choice(list(TEETH_METALS)))
        eta, k, spec, (a0, a1) = TEETH_METALS[tname]
        tmat = {"kind": "metal", "eta": eta, "k": k, "spec": spec, "alpha": float(rng.uniform(a0, a1))}
        aux = AUX_DIS["zipper_teeth_metal"]
    n_el = int(length / (pitch / 2))
    Vs, Fs, Ns, UVs = [], [], [], []
    off = 0
    axes = np.array([[h[0], h[1], 0.0], [e[0], e[1], 0.0], [0.0, 0.0, 1.0]])
    e1, e2 = float(rng.uniform(0.25, 0.4)), float(rng.uniform(0.2, 0.32))
    for i in range(n_el):
        s = -length / 2 + i * pitch / 2
        lat = (0.28 if i % 2 else -0.28) * float(rng.uniform(0.8, 1.2))
        cc = np.array([c[0] + s * h[0] + lat * e[0], c[1] + s * h[1] + lat * e[1], z_t + hz / 2])
        V, F, N, UV = superellipsoid(cc, axes, (tk / 2, cw / 2, hz / 2), e1, e2, nu=12, nv=20,
                                     bulge=lambda x, y: 0.12 * hz * np.exp(-(y / (0.3 * cw)) ** 2))
        Vs.append(V); Fs.append(F + off); Ns.append(N); UVs.append(UV)
        off += len(V)
    out.append(_mesh("zip_teeth", aux, np.vstack(Vs), np.vstack(Fs), np.vstack(Ns), np.vstack(UVs), tmat, {}))
    foot_keep.append(_poly_strip(c, h, e, length, cw + 2 * tw))
    return out, {"zipper": size, "teeth": tname, "tape_rgb": [round(x, 2) for x in tcol], "gap_mm": round(gap, 2)}


def _tape_maps(rng, kind: str, col_srgb, Lmm: float, Wmm: float, res_u: int = 1024, res_v: int = 128):
    base = srgb2lin(np.clip(np.array(col_srgb) * rng.uniform(0.93, 1.06, 3), 0, 1))
    alb = np.repeat(np.repeat(base[None, None, :], res_v, 0), res_u, 1) * (1.0 + 0.03 * _noise(rng, res_v, res_u, 1.0))[..., None]
    bump = 0.5 + 0.03 * _noise(rng, res_v, res_u, 0.8)
    U = np.repeat((np.arange(res_u) / res_u * Lmm)[None, :], res_v, 0)
    Vv = np.repeat((np.arange(res_v) / res_v * Wmm)[:, None], res_u, 1)
    if kind == "masking_paper":  # crepe
        bump = bump + 0.15 * np.sin(U * 2 * math.pi / float(rng.uniform(0.6, 1.2)) + 0.8 * _noise(rng, res_v, res_u, 3.0))
    if kind == "warning_stripes":
        st = (np.floor((U + Vv) / float(rng.uniform(4.0, 7.0))) % 2) == 0
        alb = np.where(st[..., None], alb, srgb2lin([0.03, 0.03, 0.03])[None, None, :])
    if kind in ("masking_paper", "painters_blue") and rng.random() < 0.4:  # marker writing
        img = Image.new("L", (res_u, res_v), 0)
        dd = ImageDraw.Draw(img)
        try:
            f = ImageFont.truetype(r"C:\Windows\Fonts\segoeui.ttf", int(res_v * 0.55))
        except OSError:
            f = ImageFont.load_default()
        txt = str(rng.choice(["OK", "QC", "LOT 7", "B-12", "NG?", "#3", "A2", "CHK"]))
        dd.text((int(rng.uniform(0.05, 0.6) * res_u), int(res_v * 0.15)), txt, fill=255, font=f)
        ink = np.asarray(img, np.float32) / 255.0
        inkc = srgb2lin([[0.02, 0.02, 0.02], [0.05, 0.08, 0.45], [0.55, 0.03, 0.03]][int(rng.integers(0, 3))])
        alb = alb * (1 - ink[..., None]) + inkc[None, None, :] * ink[..., None]
    return np.clip(alb, 0.003, 0.95).astype(np.float32), np.clip(bump, 0, 1).astype(np.float32)[..., None]


def make_adhesive_tape(rng, part_poly: Polygon, foot_keep: list, view: float, part_len: float):
    kind = _pick(rng, ADH_TAPES)
    col, (a0, a1), _ = ADH_TAPES[kind]
    Wt = float(rng.uniform(9.0, 25.0))
    res = _beside(rng, part_poly, foot_keep, Wt, float(rng.uniform(0.3, 8.0)), float(rng.uniform(0, math.pi)))
    if res is None:
        return [], {}
    c, h, e, poly = res
    length = 2.0 * (view + part_len) + 20.0
    V, F, N, UV = strip_mesh(c, h, e, length, Wt, 0.06, max(0.5, length / 300), Wt / 2)
    alb, bump = _tape_maps(rng, kind, col, length, Wt)
    UVn = np.stack([(UV[:, 0] + length / 2) / length, (UV[:, 1] + Wt / 2) / Wt], 1)
    mat = {"kind": "plastic", "albedo_map": alb, "alpha": float(rng.uniform(a0, a1)), "ior": 1.5, "bump_map": bump,
           "bump_scale": float(rng.uniform(0.01, 0.04))}
    foot_keep.append(_poly_strip(c, h, e, length, Wt))
    return [_mesh("adhesive_tape", AUX_DIS["adhesive_tape"], V, F, N, UVn, mat, {})], {"tape": kind, "width_mm": round(Wt, 1)}


def make_block(rng, part_poly: Polygon, foot_keep: list):
    name = str(rng.choice(list(BLOCKS)))
    col, alpha = BLOCKS[name]
    rx, ry, rz = float(rng.uniform(4, 20)), float(rng.uniform(4, 15)), float(rng.uniform(1.5, 7.5))
    az = float(rng.uniform(0, math.pi))
    h = np.array([math.cos(az), math.sin(az)])
    e = np.array([-h[1], h[0]])
    cen = np.asarray(part_poly.centroid.coords[0])
    dirn = _unit(rng.standard_normal(2))
    gap = float(rng.uniform(0.3, 6.0))
    for r in np.arange(0, 200, 0.5):
        c = cen + dirn * r
        fp = Polygon([tuple(c + a * h * rx + b * e * ry) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        if fp.distance(part_poly) >= gap and all(fp.distance(q) > 0.2 for q in foot_keep):
            break
    else:
        return [], {}
    axes = np.array([[h[0], h[1], 0.0], [e[0], e[1], 0.0], [0.0, 0.0, 1.0]])
    V, F, N, UV = superellipsoid(np.array([c[0], c[1], rz]), axes, (rx, ry, rz), float(rng.uniform(0.12, 0.4)), float(rng.uniform(0.12, 0.4)), nu=28, nv=48)
    mat = {"kind": "plastic", "albedo": [float(x) for x in srgb2lin(np.clip(np.array(col) * rng.uniform(0.92, 1.06, 3), 0, 1))],
           "alpha": float(alpha * rng.uniform(0.7, 1.3)), "ior": 1.5}
    foot_keep.append(fp)
    return [_mesh("plastic_block", AUX_DIS["plastic_block"], V, F, N, UV, mat, {})], {"block": name, "size_mm": [round(2 * rx, 1), round(2 * ry, 1), round(2 * rz, 1)]}


# ---------------------------------------------------------------------------
# fabric sheet (built last: flat wherever something rests on it)
# ---------------------------------------------------------------------------


def make_fabric_sheet(rng, centre_xy: np.ndarray, half: float, keep: list, z_drop: float):
    du = float(np.clip(2 * half / 520, 0.12, 0.6))
    xs = np.arange(centre_xy[0] - half, centre_xy[0] + half + 1e-6, du)
    ys = np.arange(centre_xy[1] - half, centre_xy[1] + half + 1e-6, du)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    flat = np.zeros(X.shape, np.uint8)
    for q in keep:
        geoms = getattr(q, "geoms", [q])
        for g in geoms:
            if g.is_empty or not hasattr(g, "exterior"):
                continue
            pts = (np.asarray(g.exterior.coords)[:, :2] - [xs[0], ys[0]]) / du
            cv2.fillPoly(flat, [np.round(pts[:, ::-1] * 16).astype(np.int32).reshape(-1, 1, 2)], 1, cv2.LINE_8, shift=4)
    dist = distance_transform_edt(flat == 0) * du
    hgt = np.zeros_like(X)
    for _ in range(int(rng.integers(6, 14))):
        phi = float(rng.uniform(0, math.pi))
        p0 = centre_xy + rng.uniform(-half, half, 2) * 0.8
        A, sig, Lenv = float(rng.uniform(0.4, 4.0)), float(rng.uniform(0.8, 5.0)), float(rng.uniform(12, 90))
        dx, dy = X - p0[0], Y - p0[1]
        dperp = -dx * math.sin(phi) + dy * math.cos(phi)
        dal = dx * math.cos(phi) + dy * math.sin(phi)
        prof = np.exp(-np.sqrt((dperp / sig) ** 2 + 0.02)) if rng.random() < 0.5 else (1 + (dperp / sig) ** 2) ** -1.5
        hgt += A * prof * np.exp(-((dal / Lenv) ** 2))
    hgt += float(rng.uniform(0.1, 0.8)) * (cv2.resize(rng.standard_normal((8, 8)).astype(np.float32), X.shape[::-1], interpolation=cv2.INTER_CUBIC) + 1) * 0.5
    m0, ramp = float(rng.uniform(0.3, 1.5)), float(rng.uniform(3.0, 12.0))
    t = np.clip((dist - m0) / ramp, 0, 1)
    Z = hgt * t * t * (3 - 2 * t)
    edge = np.minimum.reduce([X - xs[0], xs[-1] - X, Y - ys[0], ys[-1] - Y])
    Z = Z - (1 - np.clip(edge / 3.0, 0, 1)) * (abs(z_drop) - 0.1)
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    F = grid_faces(len(xs), len(ys))
    F, N = _upward(V, F)
    col = CLOTH_SRGB[int(rng.integers(0, len(CLOTH_SRGB)))]
    mat, tile = _cloth_mat(rng, col)
    rot = float(rng.uniform(0, math.pi))
    cr, sr = math.cos(rot), math.sin(rot)
    UV = np.stack([(X * cr + Y * sr) / tile, (-X * sr + Y * cr) / tile], -1).reshape(-1, 2)
    return [_mesh("fabric_sheet", AUX_DIS["fabric_sheet"], V, F, N, UV, mat, {})], {"cloth_rgb": [round(x, 2) for x in col], "sheet_half_mm": round(half, 1)}


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def build_distractors(rng, flags: dict[str, bool], part_xy: np.ndarray, part_top: float, cam: dict[str, Any], view: float,
                      part_len: float) -> tuple[list[dict[str, Any]], dict[str, Any], float]:
    """-> (meshes, meta, base_z for the background plate). Fingers that would crowd the lens are dropped."""
    hull = cv2.convexHull(part_xy.astype(np.float32)).reshape(-1, 2).astype(float)
    part_poly = Polygon(hull) if len(hull) >= 3 else MultiPoint(part_xy).convex_hull.buffer(0.5)
    keep: list = []
    meshes: list[dict[str, Any]] = []
    meta: dict[str, Any] = {}
    if flags.get("chain"):
        ms, mm = make_chain(rng, part_poly, keep, view, part_len)
        meshes += ms
        if mm:
            meta["chain"] = mm
    if flags.get("tape"):
        for j in range(int(rng.integers(1, 3))):
            ms, mm = make_adhesive_tape(rng, part_poly, keep, view, part_len)
            meshes += ms
            if mm:
                meta.setdefault("tape", []).append(mm)
    if flags.get("block"):
        ms, mm = make_block(rng, part_poly, keep)
        meshes += ms
        if mm:
            meta["block"] = mm
    if flags.get("fingers"):
        ms, mm = make_hand(rng, part_poly, part_top, keep, view)
        cam_o = np.asarray(cam["origin"], float)
        ok = []
        for f in ms:  # drop fingers that reach above half the camera height or come within 6 mm of the lens
            top = float(f["verts"][:, 2].max())
            dmin = float(np.min(np.linalg.norm(f["verts"] - cam_o, axis=1)))
            if top < 0.5 * cam_o[2] and dmin > 6.0:
                ok.append(f)
        meshes += ok
        if ok:
            meta["hand"] = {**mm[0], "n_kept": len(ok)}
    base_z = 0.0
    if flags.get("fabric"):
        tilt = math.radians(float(cam.get("tilt_deg", 0.0)))
        half = float(np.clip(1.6 * view / max(math.cos(tilt), 0.5) + 0.6 * part_len, 30.0, 160.0))
        keep_all = [part_poly.buffer(0.2)] + keep
        ms, mm = make_fabric_sheet(rng, np.asarray(part_poly.centroid.coords[0]), half, keep_all, -1.5)
        meshes += ms
        meta["fabric_sheet"] = mm
        base_z = -1.5
    return meshes, meta, base_z
