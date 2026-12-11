"""SynthLab v2 pure-CPU asset preparation (NO Mitsuba / DrJit / PyTorch imports).

Adds three domain-randomisation upgrades on top of the v1 asset recipe:
  1. Transparent tape strips (~45%) + metal fixture press blocks / pull rings / slider bodies (~20%)
  2. Natural cluttered tabletops (~30%): lacquered wood, wrinkled light fabric, dark metal bench
  3. Narrow small tail slots 1.2~2.2 mm (~20%) over bright halftone board or glossy wood

Every tape / fixture / ring / slider / table / fabric pixel is labelled 0 = background.
Tapes are transparent and never change the label of what is seen through them.
"""

from __future__ import annotations

import math
import time
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from shapely.affinity import rotate as shp_rotate
from shapely.affinity import translate as shp_translate
from shapely.geometry import Point, Polygon

from src.cpu_assets import ALLOY_PRESETS, ALLOY_PROBS
from src.gen_mesh import (
    GeneratedPart,
    _clean_polygon,
    _compute_vertex_normals,
    _densify_ring,
    _loft_closed_rings,
    _rounded_rect_poly,
    _triangulate_polygon_2d,
    generate_random_metal_part,
)
from src.textures import (
    make_baseplate_texture,
    make_edm_frosted_maps,
    make_electroplated_maps,
    make_metal_brushed_maps,
    make_workshop_hdr_envmap,
)
from src.textures_v2 import (
    TAPE_KINDS,
    TAPE_PROBS,
    make_bench_texture,
    make_fabric_tile,
    make_tape_haze_map,
    make_wood_texture,
)

BOARD_SIZE_MM = 260.0
P_TAPE = 0.45
P_DISTRACTOR = 0.20
P_SMALL_HOLE = 0.20
# natural backgrounds: small-hole samples use wood 50%; others use natural 25% -> overall 0.2*0.5+0.8*0.25 = 30%
P_NATURAL_NON_HOLE = 0.25
NATURAL_MIX = (("wood", 0.34), ("fabric", 0.40), ("bench", 0.26))
P_FABRIC_BAND_ON_WOOD = 0.45


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class PartRaster:
    """0.1 mm raster of the part footprint -> fast outside-distance lookups (mm)."""

    def __init__(self, outline_xy: np.ndarray, step: float = 0.1, margin: float = 30.0):
        self.step = step
        self.x0, self.y0 = outline_xy.min(axis=0) - margin
        self.x1, self.y1 = outline_xy.max(axis=0) + margin
        nx = int(math.ceil((self.x1 - self.x0) / step)) + 1
        ny = int(math.ceil((self.y1 - self.y0) / step)) + 1
        mask = np.zeros((ny, nx), dtype=np.uint8)
        pts = np.round((outline_xy - [self.x0, self.y0]) / step).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
        self.dist_out = (cv2.distanceTransform((1 - mask).astype(np.uint8), cv2.DIST_L2, 5) * step).astype(np.float32)

    def dist(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        gx = (np.asarray(x) - self.x0) / self.step
        gy = (np.asarray(y) - self.y0) / self.step
        d = map_coordinates(self.dist_out, [gy.ravel(), gx.ravel()], order=1, mode="nearest").reshape(np.shape(x))
        over = np.hypot(
            np.maximum(0.0, np.maximum(self.x0 - x, x - self.x1)),
            np.maximum(0.0, np.maximum(self.y0 - y, y - self.y1)),
        )
        return d + over


class BgHeight:
    """Height of the background surface stack (base plane + fabric layers) at world (x, y)."""

    def __init__(self, base_z: float):
        self.base_z = float(base_z)
        self.layers: list[dict[str, Any]] = []

    def add_layer(self, origin: np.ndarray, ang: float, u_min: float, v_min: float, du: float, dv: float, Z: np.ndarray):
        self.layers.append(dict(o=np.asarray(origin, float), c=math.cos(ang), s=math.sin(ang),
                                u_min=u_min, v_min=v_min, du=du, dv=dv, Z=Z))

    def sample(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        z = np.full(x.shape, self.base_z, dtype=np.float64)
        for L in self.layers:
            dx, dy = x - L["o"][0], y - L["o"][1]
            u = dx * L["c"] + dy * L["s"]
            v = -dx * L["s"] + dy * L["c"]
            gu = (u - L["u_min"]) / L["du"]
            gv = (v - L["v_min"]) / L["dv"]
            nu, nv = L["Z"].shape
            inside = (gu >= 0) & (gu <= nu - 1) & (gv >= 0) & (gv <= nv - 1)
            val = map_coordinates(L["Z"], [gu.ravel(), gv.ravel()], order=1, mode="nearest").reshape(x.shape)
            z = np.where(inside, np.maximum(z, val), z)
        return z


def _grid_normals_world(Z: np.ndarray, du: float, dv: float, ang: float) -> np.ndarray:
    dz_du, dz_dv = np.gradient(Z, du, dv)
    c, s = math.cos(ang), math.sin(ang)
    # local u axis -> world (c, s); local v axis -> world (-s, c)
    nx = -dz_du * c + dz_dv * s
    ny = -dz_du * s - dz_dv * c
    nz = np.ones_like(Z)
    n = np.stack([nx, ny, nz], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    return n.reshape(-1, 3).astype(np.float32)


def _local_to_world(U: np.ndarray, V: np.ndarray, origin: np.ndarray, ang: float) -> tuple[np.ndarray, np.ndarray]:
    c, s = math.cos(ang), math.sin(ang)
    return origin[0] + U * c - V * s, origin[1] + U * s + V * c


# ---------------------------------------------------------------------------
# Fabric sheet / zipper-tape band heightfields
# ---------------------------------------------------------------------------


def _fold_field(rng: np.random.Generator, U: np.ndarray, V: np.ndarray, mode: str, band_w: float,
                center_uv: tuple[float, float]) -> np.ndarray:
    h = np.zeros_like(U)
    n_folds = int(rng.integers(7, 15)) if mode == "sheet" else int(rng.integers(4, 10))
    for _ in range(n_folds):
        if mode == "sheet":
            phi = float(rng.uniform(0, math.pi))
            p0 = (center_uv[0] + float(rng.uniform(-50, 50)), center_uv[1] + float(rng.uniform(-50, 50)))
            A, sig, Lenv = float(rng.uniform(1.0, 6.0)), float(rng.uniform(1.0, 5.0)), float(rng.uniform(15, 90))
        else:
            phi = math.pi / 2 + float(rng.normal(0, 0.45))
            p0 = (center_uv[0] + float(rng.uniform(-70, 70)), float(rng.uniform(-band_w / 2, band_w / 2)))
            A, sig, Lenv = float(rng.uniform(0.4, 2.5)), float(rng.uniform(0.7, 3.0)), float(rng.uniform(6, 40))
        du_, dv_ = U - p0[0], V - p0[1]
        d_perp = -du_ * math.sin(phi) + dv_ * math.cos(phi)
        d_along = du_ * math.cos(phi) + dv_ * math.sin(phi)
        if rng.random() < 0.5:  # sharp creased fold crest
            prof = np.exp(-np.sqrt((d_perp / sig) ** 2 + 0.02))
        else:  # rounded soft fold
            prof = np.power(1.0 + (d_perp / sig) ** 2, -1.5)
        h += A * prof * np.exp(-((d_along / Lenv) ** 2))
    nu, nv = U.shape
    lo = rng.standard_normal((max(2, nu // 60), max(2, nv // 60))).astype(np.float32)
    und = cv2.resize(lo, (nv, nu), interpolation=cv2.INTER_CUBIC)
    und = (und - und.min()) / (und.max() - und.min() + 1e-6) * (float(rng.uniform(0.2, 1.1)) if mode == "sheet" else 0.25)
    mid = rng.standard_normal((max(2, nu // 8), max(2, nv // 8))).astype(np.float32)
    crumple = cv2.resize(mid, (nv, nu), interpolation=cv2.INTER_CUBIC) * float(rng.uniform(0.04, 0.16))
    return np.maximum(h + und + crumple, 0.0)


def make_fabric_layer(
    rng: np.random.Generator,
    raster: PartRaster,
    part_center: np.ndarray,
    mode: str,
    part_poly: Polygon,
    tile_mm: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a wrinkled fabric 'sheet' (covers the table) or zipper-tape 'band' heightfield layer."""
    E = BOARD_SIZE_MM
    meta: dict[str, Any] = {"fabric_layer": mode}
    if mode == "sheet":
        ang = 0.0
        origin = np.array([0.0, 0.0])
        du = dv = 0.4
        u = np.arange(-E / 2, E / 2 + 1e-6, du)
        v = np.arange(-E / 2, E / 2 + 1e-6, dv)
        band_w = E
        top_base = -0.03
        table_z = -0.60
        under = True
    else:
        # zipper tape / fabric strip either under the part (part lies on it) or clearly beside it
        under = bool(rng.random() < 0.55)
        if under:
            ang = float(np.clip(rng.normal(0.0, 0.10), -0.22, 0.22))
            outline = np.asarray(part_poly.exterior.coords)
            proj_v = (outline - part_center) @ np.array([-math.sin(ang), math.cos(ang)])
            part_w = float(proj_v.max() - proj_v.min())
            mid_v = 0.5 * float(proj_v.max() + proj_v.min())
            band_w = float(rng.uniform(part_w + 4.0, part_w + 20.0))
            off_v = mid_v + float(rng.uniform(-(band_w - part_w) / 2 + 1.5, (band_w - part_w) / 2 - 1.5))
        else:
            ang = float(rng.uniform(0, math.pi))
            band_w = float(rng.uniform(14.0, 36.0))
            off_v = 0.0
        du, dv = 0.4, 0.3
        u = np.arange(-E / 2, E / 2 + 1e-6, du)
        v = np.arange(-band_w / 2, band_w / 2 + 1e-6, dv)
        nrm = np.array([-math.sin(ang), math.cos(ang)])
        if under:
            origin = part_center + off_v * nrm
            top_base, table_z = -0.03, -0.50
        else:
            # push the band sideways until it clears the part footprint by >= 1 mm
            side = 1.0 if rng.random() < 0.5 else -1.0
            gap = float(rng.uniform(1.0, 14.0))
            dist = 0.0
            for _ in range(200):
                origin = part_center + side * dist * nrm
                band_poly = Polygon(
                    [tuple(origin + a * np.array([math.cos(ang), math.sin(ang)]) + b * nrm)
                     for a, b in [(-E / 2, -band_w / 2), (E / 2, -band_w / 2), (E / 2, band_w / 2), (-E / 2, band_w / 2)]]
                )
                if band_poly.distance(part_poly) >= gap:
                    break
                dist += 0.5
            top_base, table_z = 0.47, 0.0
        meta.update({"band_under_part": under, "band_width_mm": round(band_w, 1)})

    U, V = np.meshgrid(u, v, indexing="ij")
    c_loc = part_center - origin
    cu = c_loc[0] * math.cos(ang) + c_loc[1] * math.sin(ang)
    cvv = -c_loc[0] * math.sin(ang) + c_loc[1] * math.cos(ang)
    h = _fold_field(rng, U, V, "sheet" if mode == "sheet" else "band", band_w, (cu, cvv))

    X, Y = _local_to_world(U, V, origin, ang)
    if under:
        d = raster.dist(X, Y)
        m0 = float(rng.uniform(0.3, 1.6))
        h = h * _smoothstep(m0, m0 + float(rng.uniform(3.0, 10.0)), d)
    Z = top_base + h
    if mode == "band":
        e = band_w / 2 - np.abs(V)
        Z = Z - (1.0 - _smoothstep(0.0, 0.8, e)) * (top_base - table_z - 0.02)
    Z = Z.astype(np.float32)

    verts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3).astype(np.float32)
    normals = _grid_normals_world(Z.astype(np.float64), du, dv, ang)
    uvs = np.stack([U / tile_mm, V / tile_mm], axis=-1).reshape(-1, 2).astype(np.float32)
    layer = {
        "verts": verts, "normals": normals, "uvs": uvs, "nu": len(u), "nv": len(v),
        "origin": origin, "ang": ang, "u_min": float(u[0]), "v_min": float(v[0]), "du": du, "dv": dv, "Z": Z,
        "table_z": table_z,
    }
    return layer, meta


# ---------------------------------------------------------------------------
# Transparent tape strips
# ---------------------------------------------------------------------------


def make_tape_strip(
    rng: np.random.Generator,
    outline_xy: np.ndarray,
    raster: PartRaster,
    bgh: BgHeight,
    z_top: float,
    over_part: bool,
) -> dict[str, Any]:
    kind = str(rng.choice(list(TAPE_KINDS.keys()), p=TAPE_PROBS))
    w = float(rng.uniform(8.0, 20.0))
    L = float(rng.uniform(35.0, 110.0))
    ang = float(rng.uniform(0.0, math.pi))
    d_dir = np.array([math.cos(ang), math.sin(ang)])
    n_dir = np.array([-math.sin(ang), math.cos(ang)])
    pc = 0.5 * (outline_xy.min(axis=0) + outline_xy.max(axis=0))
    pn = (outline_xy - pc) @ n_dir
    pd = (outline_xy - pc) @ d_dir
    half_n = 0.5 * float(pn.max() - pn.min())
    c_n = 0.5 * float(pn.max() + pn.min())
    c_d = 0.5 * float(pd.max() + pd.min())

    if over_part:
        place = "over_part"
        s = c_n + float(rng.uniform(-0.80, 0.80)) * half_n
        L = max(L, float(pd.max() - pd.min()) + float(rng.uniform(20.0, 60.0)))
        shift = c_d + float(rng.uniform(-0.18, 0.18)) * L
    else:
        r = float(rng.random())
        sign = 1.0 if rng.random() < 0.5 else -1.0
        if r < 0.45:
            place = "edge_abut"  # tape edge pressed right against / slightly under the part edge
            s = c_n + sign * (half_n + w / 2 + float(rng.uniform(-2.5, 1.5)))
        elif r < 0.80:
            place = "nearby"
            s = c_n + sign * (half_n + w / 2 + float(rng.uniform(1.5, 14.0)))
        else:
            place = "under_part"
            s = c_n + float(rng.uniform(-half_n, half_n))
        shift = c_d + float(rng.uniform(-0.40, 0.40)) * L
    center = pc + s * n_dir + shift * d_dir

    du, dv = 0.30, 0.25
    nu = int(L / du) + 1
    nv = int(w / dv) + 1
    uu = np.linspace(-L / 2, L / 2, nu)
    vv = np.linspace(-w / 2, w / 2, nv)
    U, V = np.meshgrid(uu, vv, indexing="ij")

    # torn (zig-zag) or straight cut ends
    if rng.random() < 0.5:
        amp, freq = float(rng.uniform(0.2, 0.8)), float(rng.uniform(0.6, 1.6))
        zig_a = amp * np.abs(((vv * freq + rng.uniform(0, 1)) % 1.0) - 0.5) * 2.0
        zig_b = amp * np.abs(((vv * freq + rng.uniform(0, 1)) % 1.0) - 0.5) * 2.0
        scale = np.where(U >= 0, (L / 2 - zig_a[None, :]) / (L / 2), (L / 2 - zig_b[None, :]) / (L / 2))
        U = U * scale
    X = center[0] + U * d_dir[0] + V * n_dir[0]
    Y = center[1] + U * d_dir[1] + V * n_dir[1]

    # Physical micro-relief (geometry) + exaggerated shading relief (creases / edge bevel)
    creases = np.zeros_like(U)
    for _ in range(int(rng.integers(0, 7))):
        phi = math.pi / 2 + float(rng.normal(0, 0.55))
        u0, v0 = float(rng.uniform(-L / 2, L / 2)), float(rng.uniform(-w / 2, w / 2))
        dperp = -(U - u0) * math.sin(phi) + (V - v0) * math.cos(phi)
        wc, hc = float(rng.uniform(0.2, 1.0)), float(rng.uniform(0.01, 0.09))
        creases += hc * np.maximum(0.0, 1.0 - np.abs(dperp) / wc) * (1 if rng.random() < 0.6 else -1)
    bubbles = np.zeros_like(U)
    for _ in range(int(rng.integers(0, 6))):
        u0, v0 = float(rng.uniform(-L / 2, L / 2)), float(rng.uniform(-w / 2, w / 2))
        rb, hb = float(rng.uniform(0.4, 2.5)), float(rng.uniform(0.02, 0.14))
        rr = np.hypot(U - u0, V - v0) / rb
        bubbles += hb * np.clip(1.0 - rr * rr, 0.0, 1.0)
    lift = np.zeros_like(U)
    if rng.random() < 0.40:
        side = 1.0 if rng.random() < 0.5 else -1.0
        u0, lu = float(rng.uniform(-L / 2, L / 2)), float(rng.uniform(4.0, 25.0))
        lift = float(rng.uniform(0.05, 0.45)) * _smoothstep(w / 2 - 3.0, w / 2, side * V) * np.exp(-((U - u0) / lu) ** 2)
    e_bev = float(rng.uniform(0.2, 0.5))
    edge_d = np.minimum(w / 2 - np.abs(V), L / 2 - np.abs(U))
    bevel = -float(rng.uniform(0.02, 0.07)) * (1.0 - _smoothstep(0.0, e_bev, edge_d))

    z_bg = bgh.sample(X, Y)
    Z = z_bg + 0.035 + creases + bubbles + lift
    tent_len = float(rng.uniform(0.8, 4.0))
    if over_part:
        d = raster.dist(X, Y)
        Z = np.maximum(Z, z_top + 0.035 - d * (z_top / tent_len))
    k_ex = float(rng.uniform(2.0, 5.0))
    Z_shade = Z + (k_ex - 1.0) * (creases + bubbles) + k_ex * bevel

    # shading normals from exaggerated relief (normal maps would block thin-dielectric transmission)
    dz_du, dz_dv = np.gradient(Z_shade, uu, vv)
    nx = -dz_du * d_dir[0] - dz_dv * n_dir[0]
    ny = -dz_du * d_dir[1] - dz_dv * n_dir[1]
    nrm = np.stack([nx, ny, np.ones_like(nx)], axis=-1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)

    verts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3).astype(np.float32)
    uvs = np.stack([(U + L / 2) / L, (V + w / 2) / w], axis=-1).reshape(-1, 2).astype(np.float32)
    eta = TAPE_KINDS[kind][2]
    tint = [float(c) for c in TAPE_KINDS[kind][1]]
    haze = make_tape_haze_map(rng, kind, L, w)
    return {
        "verts": verts, "normals": nrm.reshape(-1, 3).astype(np.float32), "uvs": uvs, "nu": nu, "nv": nv,
        "haze": haze, "eta": eta, "tint": tint, "milky": float(rng.uniform(0.70, 0.92)),
        "meta": {"tape_kind": kind, "tape_place": place, "tape_w_mm": round(w, 1), "tape_len_mm": round(L, 1)},
    }


# ---------------------------------------------------------------------------
# Distractors: fixture press blocks, pull rings, zipper slider bodies (all class 0)
# ---------------------------------------------------------------------------

DISTRACTOR_METALS = {
    "alu_machined": ([1.66, 0.88, 0.52], [9.22, 6.27, 4.84], [0.90, 0.91, 0.92], (0.10, 0.30)),
    "black_oxide": ([2.40, 2.35, 2.30], [2.45, 2.40, 2.38], [0.20, 0.21, 0.23], (0.18, 0.40)),
    "brass": ([0.44, 0.53, 1.10], [3.70, 2.82, 1.85], [0.92, 0.88, 0.80], (0.07, 0.20)),
    "steel_zinc": ([2.12, 2.08, 2.00], [5.35, 5.18, 4.95], [0.88, 0.88, 0.90], (0.08, 0.22)),
}


def _param_grid_faces(nu: int, nv: int, wrap_u: bool, wrap_v: bool) -> np.ndarray:
    iu = np.arange(nu if wrap_u else nu - 1)
    iv = np.arange(nv if wrap_v else nv - 1)
    I, J = np.meshgrid(iu, iv, indexing="ij")
    I1 = (I + 1) % nu
    J1 = (J + 1) % nv
    a = I * nv + J
    b = I1 * nv + J
    c = I1 * nv + J1
    d = I * nv + J1
    f = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
    return f.astype(np.uint32)


def _orient_outward(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    c = verts.mean(axis=0)
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    tc = (v0 + v1 + v2) / 3.0
    if float(np.sum(fn * (tc - c))) < 0:
        faces = faces[:, [0, 2, 1]]
    return faces


def _press_block_mesh(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, Polygon, float, dict[str, Any]]:
    lb, wb = float(rng.uniform(12.0, 40.0)), float(rng.uniform(6.0, 16.0))
    hb = float(rng.uniform(3.0, 9.0))
    ch = float(rng.uniform(0.25, 0.9))
    poly = _rounded_rect_poly(0.0, 0.0, lb, wb, float(rng.uniform(0.3, 2.0)))
    top = _clean_polygon(poly.buffer(-ch, join_style=1)) or poly
    r_b = _densify_ring(np.asarray(poly.exterior.coords), max_edge=0.6)
    r_t = _densify_ring(np.asarray(top.exterior.coords), max_edge=0.6)
    chunks = [
        _loft_closed_rings(np.column_stack([r_b, np.zeros(len(r_b))]), np.column_stack([r_b, np.full(len(r_b), hb - ch)])),
        _loft_closed_rings(np.column_stack([r_b, np.full(len(r_b), hb - ch)]), np.column_stack([r_t, np.full(len(r_t), hb)])),
        _triangulate_polygon_2d(top, lambda x, y: hb, up=True, max_edge=1.0),
    ]
    has_screw = bool(rng.random() < 0.55)
    if has_screw:
        rs, hs = float(rng.uniform(2.0, 4.0)), float(rng.uniform(1.5, 3.5))
        cx = float(rng.uniform(-lb * 0.25, lb * 0.25))
        cyl = Point(cx, 0.0).buffer(rs, quad_segs=12)
        r_c = _densify_ring(np.asarray(cyl.exterior.coords), max_edge=0.5)
        chunks.append(_loft_closed_rings(np.column_stack([r_c, np.full(len(r_c), hb)]), np.column_stack([r_c, np.full(len(r_c), hb + hs)])))
        chunks.append(_triangulate_polygon_2d(cyl.buffer(-0.01), lambda x, y: hb + hs, up=True, max_edge=0.8))
    vs, fs, off = [], [], 0
    for v, f, _, _ in chunks:
        if len(f) == 0:
            continue
        vs.append(v)
        fs.append(f + off)
        off += len(v)
    return np.vstack(vs).astype(np.float32), np.vstack(fs).astype(np.uint32), poly, hb, {"lb": round(lb, 1), "wb": round(wb, 1), "hb": round(hb, 1), "screw": has_screw}


def _torus_mesh(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, Polygon, float, dict[str, Any]]:
    R, r = float(rng.uniform(2.5, 8.0)), float(rng.uniform(0.45, 1.3))
    ell = float(rng.uniform(1.0, 1.6))
    nu, nv = 72, 20
    u = np.linspace(0, 2 * math.pi, nu, endpoint=False)
    v = np.linspace(0, 2 * math.pi, nv, endpoint=False)
    Uu, Vv = np.meshgrid(u, v, indexing="ij")
    x = (R * ell + r * np.cos(Vv)) * np.cos(Uu)
    y = (R + r * np.cos(Vv)) * np.sin(Uu)
    z = r * np.sin(Vv)
    tilt = math.radians(float(rng.uniform(0.0, 18.0)))
    y2 = y * math.cos(tilt) - z * math.sin(tilt)
    z2 = y * math.sin(tilt) + z * math.cos(tilt)
    verts = np.stack([x, y2, z2], -1).reshape(-1, 3)
    verts[:, 2] -= verts[:, 2].min()
    faces = _param_grid_faces(nu, nv, True, True)
    # torus: outward = away from the tube centre circle
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    tc = (v0 + v1 + v2) / 3.0
    ang_t = np.arctan2(tc[:, 1], tc[:, 0] / ell)
    ring_c = np.stack([R * ell * np.cos(ang_t), R * np.sin(ang_t) * math.cos(tilt), np.full(len(tc), tc[:, 2].mean())], -1)
    if float(np.sum(fn * (tc - ring_c))) < 0:
        faces = faces[:, [0, 2, 1]]
    fp = Polygon([(float((R * ell + r) * math.cos(a)), float((R + r) * math.sin(a))) for a in np.linspace(0, 2 * math.pi, 40, endpoint=False)])
    return verts.astype(np.float32), faces, fp, float(verts[:, 2].max()), {"R": round(R, 2), "r": round(r, 2)}


def _slider_mesh(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, Polygon, float, dict[str, Any]]:
    a, b, h = float(rng.uniform(4.0, 7.5)), float(rng.uniform(2.8, 5.0)), float(rng.uniform(2.2, 4.0))
    e1, e2 = float(rng.uniform(0.35, 0.8)), float(rng.uniform(0.30, 0.70))
    cut = float(rng.uniform(0.25, 0.65))
    ne, nw = 34, 72
    eta = np.linspace(-math.pi / 2, math.pi / 2, ne)
    om = np.linspace(-math.pi, math.pi, nw, endpoint=False)
    E_, W_ = np.meshgrid(eta, om, indexing="ij")

    def C(t, e):
        return np.sign(np.cos(t)) * np.abs(np.cos(t)) ** e

    def S(t, e):
        return np.sign(np.sin(t)) * np.abs(np.sin(t)) ** e

    x = a * C(E_, e1) * C(W_, e2)
    y = b * C(E_, e1) * S(W_, e2)
    z = h * S(E_, e1)
    z = np.maximum(z, -h * cut) + h * cut
    verts = np.stack([x, y, z], -1).reshape(-1, 3)
    faces = _orient_outward(verts, _param_grid_faces(ne, nw, False, True))
    # pull-tab lug arch on top
    Rl, rl = float(rng.uniform(1.4, 2.8)), float(rng.uniform(0.45, 0.85))
    nu, nv = 28, 14
    u = np.linspace(0.0, math.pi, nu)
    v = np.linspace(0, 2 * math.pi, nv, endpoint=False)
    Uu, Vv = np.meshgrid(u, v, indexing="ij")
    ztop = h * (1.0 + cut) - 0.3
    lx = (Rl + rl * np.cos(Vv)) * np.cos(Uu)
    lz = ztop + (Rl + rl * np.cos(Vv)) * np.sin(Uu)
    ly = rl * np.sin(Vv)
    lverts = np.stack([lx, ly, lz], -1).reshape(-1, 3)
    lfaces = _param_grid_faces(nu, nv, False, True)
    v0, v1, v2 = lverts[lfaces[:, 0]], lverts[lfaces[:, 1]], lverts[lfaces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    tc = (v0 + v1 + v2) / 3.0
    ang_t = np.arctan2(tc[:, 2] - ztop, tc[:, 0])
    cc = np.stack([Rl * np.cos(ang_t), np.zeros(len(tc)), ztop + Rl * np.sin(ang_t)], -1)
    if float(np.sum(fn * (tc - cc))) < 0:
        lfaces = lfaces[:, [0, 2, 1]]
    all_v = np.vstack([verts, lverts]).astype(np.float32)
    all_f = np.vstack([faces, lfaces + len(verts)]).astype(np.uint32)
    fp = Polygon([(float(a * C(t, e2)), float(b * S(t, e2))) for t in np.linspace(-math.pi, math.pi, 48, endpoint=False)])
    fp = _clean_polygon(fp) or Point(0, 0).buffer(a)
    return all_v, all_f, fp, float(all_v[:, 2].max()), {"a": round(a, 2), "b": round(b, 2), "h": round(h, 2)}


def make_distractors(
    rng: np.random.Generator,
    part_poly: Polygon,
    z_top: float,
    bgh: BgHeight,
    part_metal: tuple[list[float], list[float], list[float]],
) -> list[dict[str, Any]]:
    n = 1 if rng.random() < 0.65 else 2
    out: list[dict[str, Any]] = []
    occupied: list[Polygon] = [part_poly]
    minx, miny, maxx, maxy = part_poly.bounds
    pc = np.array([0.5 * (minx + maxx), 0.5 * (miny + maxy)])
    for _ in range(n):
        kind = str(rng.choice(["press_block", "ring", "slider"], p=[0.38, 0.32, 0.30]))
        if kind == "press_block":
            verts, faces, fp, hmax, km = _press_block_mesh(rng)
        elif kind == "ring":
            verts, faces, fp, hmax, km = _torus_mesh(rng)
        else:
            verts, faces, fp, hmax, km = _slider_mesh(rng)

        clamp_on_edge = kind == "press_block" and rng.random() < 0.35
        placed = None
        for _try in range(60):
            if kind == "slider" and rng.random() < 0.6:
                rot = float(rng.normal(0.0, 18.0))
                gap = float(rng.uniform(0.0, 2.5))
                fp_r = shp_rotate(fp, rot, origin=(0, 0))
                fw = fp_r.bounds[2] - fp_r.bounds[0]
                cx, cy = minx - gap - fw / 2, pc[1] + float(rng.uniform(-2.5, 2.5))
            else:
                rot = float(rng.uniform(0, 360))
                th = float(rng.uniform(0, 2 * math.pi))
                fp_r = shp_rotate(fp, rot, origin=(0, 0))
                rad = 0.5 * max(maxx - minx, maxy - miny) + 0.5 * max(fp_r.bounds[2] - fp_r.bounds[0], fp_r.bounds[3] - fp_r.bounds[1])
                if clamp_on_edge:
                    rad *= float(rng.uniform(0.55, 0.85))
                else:
                    rad += float(rng.uniform(0.3, 14.0))
                cx, cy = pc[0] + rad * math.cos(th), pc[1] + rad * math.sin(th)
            fp_w = shp_translate(fp_r, cx, cy)
            if any(fp_w.intersects(o) for o in occupied[1:]):
                continue
            inter = fp_w.intersection(part_poly).area
            if clamp_on_edge:
                if not (0.5 < inter < 0.35 * part_poly.area):
                    continue
            elif fp_w.distance(part_poly) < 0.3:
                continue
            placed = (rot, cx, cy, fp_w)
            break
        if placed is None:
            continue
        rot, cx, cy, fp_w = placed
        c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))
        vw = verts.copy()
        vw[:, 0] = verts[:, 0] * c - verts[:, 1] * s + cx
        vw[:, 1] = verts[:, 0] * s + verts[:, 1] * c + cy
        samp = np.asarray(fp_w.exterior.coords)[::3]
        z0 = float(bgh.sample(samp[:, 0], samp[:, 1]).max())
        z0 = max(z0, float(bgh.sample(np.array([cx]), np.array([cy]))[0]))
        if clamp_on_edge:
            z0 = max(z0, z_top + 0.01)
        vw[:, 2] += z0
        occupied.append(fp_w)

        if kind in ("ring", "slider") and rng.random() < 0.6:
            eta, k, spec = part_metal
            mat_name = "same_as_part"
            alpha = float(rng.uniform(0.06, 0.15))
        else:
            mat_name = str(rng.choice(list(DISTRACTOR_METALS.keys())))
            eta, k, spec, a_rng = DISTRACTOR_METALS[mat_name]
            alpha = float(rng.uniform(*a_rng))
        out.append(
            {
                "verts": vw.astype(np.float32),
                "faces": faces.astype(np.uint32),
                "normals": _compute_vertex_normals(vw.astype(np.float32), faces.astype(np.uint32)),
                "eta": [float(x) for x in eta], "k": [float(x) for x in k], "spec": [float(x) for x in spec],
                "alpha": alpha,
                "meta": {"kind": kind, "material": mat_name, "clamp_on_edge": bool(clamp_on_edge), **km},
            }
        )
    return out


# ---------------------------------------------------------------------------
# Main entry: one v2 sample
# ---------------------------------------------------------------------------


def prepare_sample_assets_v2(sample_idx: int, seed: int, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """CPU-side v2 scene recipe. ``overrides`` (preview only) can force feature flags."""
    t0 = time.perf_counter()
    ov = overrides or {}
    rng_v2 = np.random.default_rng(seed + 424_242)

    small_hole = bool(ov.get("small_hole", rng_v2.random() < P_SMALL_HOLE))
    has_tape = bool(ov.get("tape", rng_v2.random() < P_TAPE))
    has_distr = bool(ov.get("distractor", rng_v2.random() < P_DISTRACTOR))
    if small_hole:
        bg_kind = "wood" if rng_v2.random() < 0.5 else "board_bright"
    else:
        if rng_v2.random() < P_NATURAL_NON_HOLE:
            names, probs = zip(*NATURAL_MIX)
            bg_kind = str(rng_v2.choice(names, p=probs))
        else:
            bg_kind = "board"
    bg_kind = str(ov.get("bg_kind", bg_kind))
    r_fr = float(rng_v2.random())
    framing_mode = "macro_aligned" if r_fr < 0.42 else ("oblique_free" if r_fr < 0.82 else "wide_context")
    framing_mode = str(ov.get("framing_mode", framing_mode))

    # ---- part (v1 recipe; independent extra stream for the small slot) ----
    rng_top = np.random.default_rng(seed + 131)
    force_frosted = bool(rng_top.random() < 0.88)
    part_seed = seed
    part: GeneratedPart = generate_random_metal_part(seed=part_seed, force_frosted=force_frosted, small_tail_hole=small_hole)
    k_retry = 0
    while small_hole and part.metadata.get("small_hole_id", -1) < 0 and k_retry < 6:
        k_retry += 1
        part_seed = seed + 1_000_003 * k_retry
        part = generate_random_metal_part(seed=part_seed, force_frosted=force_frosted, small_tail_hole=True)

    rng = np.random.default_rng(seed + 7919)
    alloy_idx = int(rng.choice(len(ALLOY_PRESETS), p=ALLOY_PROBS))
    alloy_name, finish_type, _, eta_rgb, k_rgb, ru_rng, rv_rng, spec_tint = ALLOY_PRESETS[alloy_idx]
    eta_j = [float(v * rng.uniform(0.93, 1.07)) for v in eta_rgb]
    k_j = [float(v * rng.uniform(0.93, 1.07)) for v in k_rgb]
    spec_j = [float(np.clip(v * rng.uniform(0.92, 1.05), 0.38, 1.0)) for v in spec_tint]
    if finish_type == "electroplated":
        base_r = float(rng.uniform(*ru_rng))
        alpha_u_map, alpha_v_map, bump_map = make_electroplated_maps(rng, base_r, size=512)
        bump_scale_body = float(rng.uniform(0.004, 0.014))
        bump_scale_bevel = float(rng.uniform(0.003, 0.010))
    else:
        base_ru, base_rv = float(rng.uniform(*ru_rng)), float(rng.uniform(*rv_rng))
        alpha_u_map, alpha_v_map, bump_map = make_metal_brushed_maps(rng, base_ru, base_rv, size=512)
        bump_scale_body = float(rng.uniform(0.015, 0.036))
        bump_scale_bevel = float(rng.uniform(0.010, 0.024))
    edm_nmap, edm_rmap = make_edm_frosted_maps(rng, base_rough=float(rng.uniform(0.24, 0.36)), size=512)
    env_hdr, env_meta = make_workshop_hdr_envmap(rng, width=512, height=256)
    force_harsh_glare = bool(
        (alloy_name.startswith("electroplated") and float(rng.random()) < 0.55) or (float(rng.random()) < 0.25)
    )

    outline = part.outline_xy
    part_poly = _clean_polygon(Polygon(outline)) or Polygon(outline).convex_hull
    raster = PartRaster(outline)
    pc = 0.5 * (outline.min(axis=0) + outline.max(axis=0))
    z_top = float(part.bbox_max[2])

    # ---- background ----
    bg: dict[str, Any] = {"kind": bg_kind, "base_z": 0.0}
    bg_meta: dict[str, Any] = {"bg_kind": bg_kind}
    fabric_layers: list[dict[str, Any]] = []
    fabric_tile = None
    if bg_kind in ("board", "board_bright"):
        override = None
        if bg_kind == "board_bright":
            override = str(rng_v2.choice(["halftone_dot_paper", "mm_grid_paper", "charuco_paper"], p=[0.70, 0.18, 0.12]))
        board_tex, board_meta = make_baseplate_texture(rng_v2, board_size_mm=BOARD_SIZE_MM, res=1536, board_override=override)
        bg.update({"board_tex": board_tex, "board_roughness": float(board_meta["board_roughness"])})
        bg_meta.update(board_meta)
    elif bg_kind == "wood":
        alb, bump, wmeta = make_wood_texture(rng_v2, board_size_mm=BOARD_SIZE_MM, res=1536)
        bg.update({"wood_albedo": alb, "wood_bump": bump, "wood_alpha": wmeta["wood_gloss_alpha"]})
        bg_meta.update(wmeta)
    elif bg_kind == "bench":
        maps, bmeta = make_bench_texture(rng_v2, board_size_mm=BOARD_SIZE_MM, res=1536)
        bg.update({"bench_maps": maps, "bench_meta": bmeta})
        bg_meta.update(bmeta)
    elif bg_kind == "fabric":
        bg.update({"base_color": [float(x) for x in rng_v2.uniform(0.05, 0.25, size=3)]})

    want_sheet = bg_kind == "fabric"
    want_band = bg_kind == "wood" and (not small_hole) and rng_v2.random() < P_FABRIC_BAND_ON_WOOD
    if want_sheet or want_band:
        f_alb, f_bump, f_meta = make_fabric_tile(rng_v2, res=1024)
        fabric_tile = {"albedo": f_alb, "bump": f_bump, "meta": f_meta}
        bg_meta.update(f_meta)
        layer, lmeta = make_fabric_layer(rng_v2, raster, pc, "sheet" if want_sheet else "band", part_poly, f_meta["tile_mm"])
        fabric_layers.append(layer)
        bg_meta.update(lmeta)
        bg["base_z"] = float(layer["table_z"])
    bgh = BgHeight(bg["base_z"])
    for L_ in fabric_layers:
        bgh.add_layer(L_["origin"], L_["ang"], L_["u_min"], L_["v_min"], L_["du"], L_["dv"], L_["Z"].astype(np.float64))

    # ---- tapes ----
    tapes: list[dict[str, Any]] = []
    if has_tape:
        n_t = int(rng_v2.choice([1, 2, 3], p=[0.50, 0.33, 0.17]))
        for _ in range(n_t):
            tapes.append(make_tape_strip(rng_v2, outline, raster, bgh, z_top, over_part=bool(rng_v2.random() < 0.35)))

    # ---- distractors ----
    distractors: list[dict[str, Any]] = []
    if has_distr:
        distractors = make_distractors(rng_v2, part_poly, z_top, bgh, (eta_j, k_j, spec_j))

    # ---- glare targets (mirror key light) ----
    glare_mode = "none"
    glare_points = np.zeros((0, 2), dtype=np.float64)
    sh_id = int(part.metadata.get("small_hole_id", -1))
    if small_hole and sh_id >= 0 and rng_v2.random() < 0.5:
        glare_mode = "small_hole"
        glare_points = np.array([part.hole_centers_xy[sh_id]], dtype=np.float64)
    elif bg_kind == "wood" and rng_v2.random() < 0.5:
        glare_mode = "table"
        pts = []
        for _ in range(64):
            th = float(rng_v2.uniform(0, 2 * math.pi))
            rr = float(rng_v2.uniform(8.0, 45.0))
            p = pc + rr * np.array([math.cos(th), math.sin(th)])
            if raster.dist(np.array([p[0]]), np.array([p[1]]))[0] > 3.0:
                pts.append(p)
            if len(pts) >= 12:
                break
        glare_points = np.array(pts, dtype=np.float64).reshape(-1, 2)

    return {
        "sample_idx": sample_idx,
        "seed": seed,
        "part_seed": part_seed,
        "part": part,
        "alloy_name": alloy_name,
        "finish_type": finish_type,
        "eta_j": eta_j, "k_j": k_j, "spec_j": spec_j,
        "alpha_u_map": alpha_u_map, "alpha_v_map": alpha_v_map, "bump_map": bump_map,
        "bump_scale_body": bump_scale_body, "bump_scale_bevel": bump_scale_bevel,
        "edm_nmap": edm_nmap, "edm_rmap": edm_rmap,
        "board_size_mm": BOARD_SIZE_MM,
        "bg": bg, "bg_meta": bg_meta,
        "fabric_tile": fabric_tile, "fabric_layers": [{k: v for k, v in L_.items() if k != "Z"} for L_ in fabric_layers],
        "tapes": tapes,
        "distractors": distractors,
        "glare_mode": glare_mode, "glare_points": glare_points,
        "env_hdr": env_hdr, "env_meta": env_meta,
        "framing_mode": framing_mode,
        "force_harsh_glare": force_harsh_glare,
        "v2_flags": {
            "small_hole": bool(small_hole and sh_id >= 0),
            "small_hole_requested": small_hole,
            "has_tape": len(tapes) > 0,
            "n_tapes": len(tapes),
            "has_distractor": len(distractors) > 0,
            "n_distractors": len(distractors),
            "natural_bg": bg_kind in ("wood", "fabric", "bench"),
            "bg_kind": bg_kind,
            "fabric_present": len(fabric_layers) > 0,
            "glare_mode": glare_mode,
        },
        "cpu_prep_s": time.perf_counter() - t0,
    }
