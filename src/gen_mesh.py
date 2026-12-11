"""Parametric CAD-grade random metal part generator for PhotoCAD-SynthLab (Gate 1.5).

Generates realistic die-cast / stamped metal pull tabs and industrial hardware parts
with exact per-triangle semantic IDs and hole aperture membranes:
  0 = background (handled by scene baseplate)
  1 = metal_body (flat metal, 360° outer walls/fillets, raised rail tops, reliefs, AND inner hole walls!)
  2 = see_through_hole (exact ray-traced true aperture through hole top+bottom membranes)
  3 = rail_bevel_slope (ONLY localized rail-end fade-out ramps 6°~22°, localized shoulder ramps,
                        inner basin beveled side walls, or localized partial flank bevels — NEVER 360° outer ring!)
  4 = frosted_recess (recessed EDM / frosted anti-slip textured zone)

Topology mix:
  - ~45% u_rail_fadeout_basin: raised U-shaped perimeter rails + recessed inner basin +
         left/right localized longitudinal rail fade-out ramps (6°~22°) into thin mounting head
  - ~30% o_frame_shoulder_basin: thin head -> localized transverse shoulder ramp (6°~22°) ->
         raised O-frame rails + recessed inner basin with beveled basin walls
  - ~10% twin_rail_valley: parallel left/right raised side rails fading longitudinally (6°~22°)
         into thin head, framing an open central recessed EDM valley
  - ~15% local_flank_bevel: localized partial side bevel facets along mid-body (never full 360° ring)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import mapbox_earcut as earcut
import numpy as np
from shapely.affinity import translate as shp_translate
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import unary_union


SEM_BACKGROUND = 0
SEM_METAL_BODY = 1
SEM_SEE_THROUGH_HOLE = 2
SEM_RAIL_BEVEL_SLOPE = 3
SEM_FROSTED_RECESS = 4


@dataclass
class SubMesh:
    """Triangle mesh chunk with explicit normals, UVs, and semantic ID."""

    name: str
    material_tag: str  # "metal_body", "hole_wall", "rail_bevel_slope", "frosted_recess"
    semantic_id: int
    vertices: np.ndarray  # (V, 3) float32
    faces: np.ndarray  # (F, 3) uint32
    normals: np.ndarray  # (V, 3) float32
    uvs: np.ndarray  # (V, 2) float32


@dataclass
class ApertureDisk:
    """Planar aperture triangulation for exact ray-traced see-through-hole tests."""

    hole_id: int
    vertices: np.ndarray  # (V, 3) float32
    faces: np.ndarray  # (F, 3) uint32


@dataclass
class GeneratedPart:
    """Complete generated metal part ready for Mitsuba rendering & exact masking."""

    seed: int
    submeshes: list[SubMesh]
    hole_top_apertures: list[ApertureDisk]
    hole_bot_apertures: list[ApertureDisk]
    bbox_min: np.ndarray  # (3,) float32
    bbox_max: np.ndarray  # (3,) float32
    hole_centers_xy: list[tuple[float, float]]
    metadata: dict[str, Any] = field(default_factory=dict)
    # v2: bottom outer footprint ring (N, 2) for tape draping / distractor placement (None in v1 callers)
    outline_xy: np.ndarray | None = None


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def _ensure_ccw(coords: np.ndarray) -> np.ndarray:
    """Ensure 2D ring (N, 2) without duplicate closing point is CCW."""
    if len(coords) >= 2 and np.allclose(coords[0], coords[-1], atol=1e-7):
        coords = coords[:-1]
    x = coords[:, 0]
    y = coords[:, 1]
    area2 = np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    if area2 < 0:
        coords = coords[::-1].copy()
    return coords


def _densify_ring(coords: np.ndarray, max_edge: float = 0.30) -> np.ndarray:
    """Densify a closed 2D ring (no duplicate end point) so every edge <= max_edge."""
    coords = _ensure_ccw(coords)
    out: list[np.ndarray] = []
    n = len(coords)
    for i in range(n):
        p0 = coords[i]
        p1 = coords[(i + 1) % n]
        dist = float(np.linalg.norm(p1 - p0))
        if dist < 1e-6:
            continue
        steps = max(1, int(math.ceil(dist / max_edge)))
        for s in range(steps):
            t = s / steps
            out.append((1.0 - t) * p0 + t * p1)
    return np.asarray(out, dtype=np.float64)


def _clean_polygon(geom: Any) -> Polygon | None:
    if geom is None or geom.is_empty:
        return None
    if not geom.is_valid:
        geom = geom.buffer(0)
    if geom.is_empty:
        return None
    if isinstance(geom, Polygon):
        return geom if geom.area > 1e-4 else None
    if isinstance(geom, MultiPolygon):
        polys = [p for p in geom.geoms if p.area > 1e-4]
        return max(polys, key=lambda p: p.area) if polys else None
    if hasattr(geom, "geoms"):
        polys = [g for g in geom.geoms if isinstance(g, Polygon) and g.area > 1e-4]
        return max(polys, key=lambda p: p.area) if polys else None
    return None


def _all_polygons(geom: Any) -> list[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if not geom.is_valid:
        geom = geom.buffer(0)
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > 1e-4 else []
    if isinstance(geom, MultiPolygon):
        return [p for p in geom.geoms if p.area > 1e-4]
    if hasattr(geom, "geoms"):
        return [g for g in geom.geoms if isinstance(g, Polygon) and g.area > 1e-4]
    return []


def _compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    normals = np.zeros_like(verts, dtype=np.float64)
    if len(faces) == 0:
        return normals.astype(np.float32)
    v0 = verts[faces[:, 0]].astype(np.float64)
    v1 = verts[faces[:, 1]].astype(np.float64)
    v2 = verts[faces[:, 2]].astype(np.float64)
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, faces[:, 0], fn)
    np.add.at(normals, faces[:, 1], fn)
    np.add.at(normals, faces[:, 2], fn)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    lens = np.where(lens < 1e-12, 1.0, lens)
    return (normals / lens).astype(np.float32)


def _triangulate_polygon_2d(
    poly: Polygon,
    z_func: Any,
    up: bool = True,
    max_edge: float = 0.35,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Triangulate a 2D Shapely Polygon with holes using mapbox-earcut."""
    ext = _densify_ring(np.asarray(poly.exterior.coords, dtype=np.float64), max_edge=max_edge)
    rings = [ext]
    ring_ends = [len(ext)]

    for interior in poly.interiors:
        hole_pts = _densify_ring(np.asarray(interior.coords, dtype=np.float64), max_edge=max_edge)
        hole_pts = hole_pts[::-1].copy()  # CW for earcut holes
        rings.append(hole_pts)
        ring_ends.append(ring_ends[-1] + len(hole_pts))

    pts2d = np.vstack(rings)
    flat_idx = earcut.triangulate_float64(pts2d, np.asarray(ring_ends, dtype=np.uint32))
    if len(flat_idx) == 0:
        empty_v = np.zeros((0, 3), dtype=np.float32)
        return empty_v, np.zeros((0, 3), dtype=np.uint32), empty_v, np.zeros((0, 2), dtype=np.float32)

    tris = flat_idx.reshape(-1, 3).astype(np.uint32)
    zs = np.asarray([z_func(x, y) for x, y in pts2d], dtype=np.float64)
    verts = np.column_stack([pts2d[:, 0], pts2d[:, 1], zs]).astype(np.float32)

    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    nz = np.cross(v1 - v0, v2 - v0)[:, 2]
    flip = (nz < 0) if up else (nz > 0)
    tris[flip] = tris[flip][:, [0, 2, 1]]

    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    area2 = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    tris = tris[area2 > 1e-7]

    normals = _compute_vertex_normals(verts, tris)
    uvs = pts2d.astype(np.float32)
    return verts, tris, normals, uvs


def _loft_closed_rings(
    ring_a: np.ndarray,
    ring_b: np.ndarray,
    outward_from_center: bool = True,
    planar_uv: bool = False,
    smooth_normals: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Arc-length synchronized monotone strip loft between two closed 3D loops."""
    m = len(ring_a)
    k = len(ring_b)
    if m < 3 or k < 3:
        empty_v = np.zeros((0, 3), dtype=np.float32)
        return empty_v, np.zeros((0, 3), dtype=np.uint32), empty_v, np.zeros((0, 2), dtype=np.float32)

    dists0 = np.linalg.norm(ring_b[:, :2] - ring_a[0, :2], axis=1)
    j0 = int(np.argmin(dists0))
    ring_b = np.roll(ring_b, -j0, axis=0)

    verts = np.vstack([ring_a, ring_b]).astype(np.float32)

    def _norm_arc(r: np.ndarray) -> np.ndarray:
        seg = np.linalg.norm(np.diff(r[:, :2], axis=0, append=r[:1, :2]), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        total = max(float(cum[-1]), 1e-6)
        return cum / total

    s_a = _norm_arc(ring_a)
    s_b = _norm_arc(ring_b)

    faces: list[tuple[int, int, int]] = []
    i = 0
    j = 0
    while i < m or j < k:
        ai = i % m
        ai1 = (i + 1) % m
        bj = m + (j % k)
        bj1 = m + ((j + 1) % k)
        if i == m:
            faces.append((ai, bj, bj1))
            j += 1
        elif j == k:
            faces.append((ai, ai1, bj))
            i += 1
        else:
            p_a = ring_a[ai]
            p_a1 = ring_a[ai1]
            p_b = ring_b[j % k]
            p_b1 = ring_b[(j + 1) % k]
            d_adv_a = float(np.linalg.norm(p_a1 - p_b))
            d_adv_b = float(np.linalg.norm(p_a - p_b1))
            cost_a = d_adv_a + 12.0 * abs(s_a[i + 1] - s_b[j])
            cost_b = d_adv_b + 12.0 * abs(s_a[i] - s_b[j + 1])
            if cost_a <= cost_b:
                faces.append((ai, ai1, bj))
                i += 1
            else:
                faces.append((ai, bj1, bj))
                j += 1

    tris = np.asarray(faces, dtype=np.uint32)
    v0 = verts[tris[:, 0]].astype(np.float64)
    v1 = verts[tris[:, 1]].astype(np.float64)
    v2 = verts[tris[:, 2]].astype(np.float64)
    fn = np.cross(v1 - v0, v2 - v0)
    area2 = np.linalg.norm(fn, axis=1)
    valid = area2 > 1e-8
    tris = tris[valid]
    fn = fn[valid]

    if len(tris) > 0:
        cx, cy = float(ring_a[:, 0].mean()), float(ring_a[:, 1].mean())
        tri_c = (verts[tris[:, 0]] + verts[tris[:, 1]] + verts[tris[:, 2]]) / 3.0
        rad = np.column_stack([tri_c[:, 0] - cx, tri_c[:, 1] - cy, np.zeros(len(tris))])

        # Predominantly upward/downward sloped (bevel/chamfer) vs vertical radial wall
        if np.mean(np.abs(fn[:, 2])) > 0.30 * np.mean(np.linalg.norm(fn, axis=1)):
            want_up = outward_from_center
            avg_nz = float(fn[:, 2].mean())
            if (want_up and avg_nz < 0) or ((not want_up) and avg_nz > 0):
                tris = tris[:, [0, 2, 1]]
        else:
            radial_dot = float(np.sum(fn * rad))
            if (outward_from_center and radial_dot < 0) or (
                (not outward_from_center) and radial_dot > 0
            ):
                tris = tris[:, [0, 2, 1]]

    normals = _compute_vertex_normals(verts, tris) if smooth_normals else _compute_vertex_normals(verts, tris)

    if planar_uv:
        uvs = verts[:, :2].astype(np.float32)
    else:
        def _arc_s(r: np.ndarray) -> np.ndarray:
            diffs = np.diff(r[:, :2], axis=0, prepend=r[:1, :2])
            return np.cumsum(np.linalg.norm(diffs, axis=1))

        uvs = np.vstack(
            [
                np.column_stack([_arc_s(ring_a), ring_a[:, 2]]),
                np.column_stack([_arc_s(ring_b), ring_b[:, 2]]),
            ]
        ).astype(np.float32)

    return verts, tris, normals, uvs


def _loft_multi_rings(
    rings_3d: list[np.ndarray],
    outward: bool = True,
    planar_uv: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Loft a sequence of closed 3D rings cleanly with smooth vertex normals."""
    all_v, all_f, all_uv = [], [], []
    v_off = 0
    for idx in range(len(rings_3d) - 1):
        v, f, _, uv = _loft_closed_rings(
            rings_3d[idx], rings_3d[idx + 1], outward_from_center=outward, planar_uv=planar_uv
        )
        if len(f) == 0:
            continue
        all_v.append(v)
        all_f.append(f + v_off)
        all_uv.append(uv)
        v_off += len(v)
    if not all_v:
        empty_v = np.zeros((0, 3), dtype=np.float32)
        return empty_v, np.zeros((0, 3), dtype=np.uint32), empty_v, np.zeros((0, 2), dtype=np.float32)
    verts = np.vstack(all_v)
    tris = np.vstack(all_f)
    normals = _compute_vertex_normals(verts, tris)
    uvs = np.vstack(all_uv)
    return verts, tris, normals, uvs


def _merge_chunks(
    chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    name: str,
    material_tag: str,
    semantic_id: int,
) -> SubMesh:
    vs, fs, ns, uvs = [], [], [], []
    offset = 0
    for v, f, n, uv in chunks:
        if len(v) == 0 or len(f) == 0:
            continue
        vs.append(v.astype(np.float32))
        fs.append((f + offset).astype(np.uint32))
        ns.append(n.astype(np.float32))
        uvs.append(uv.astype(np.float32))
        offset += len(v)
    if not vs:
        empty3 = np.zeros((0, 3), dtype=np.float32)
        return SubMesh(
            name=name,
            material_tag=material_tag,
            semantic_id=semantic_id,
            vertices=empty3,
            faces=np.zeros((0, 3), dtype=np.uint32),
            normals=empty3,
            uvs=np.zeros((0, 2), dtype=np.float32),
        )
    return SubMesh(
        name=name,
        material_tag=material_tag,
        semantic_id=semantic_id,
        vertices=np.vstack(vs),
        faces=np.vstack(fs),
        normals=np.vstack(ns),
        uvs=np.vstack(uvs),
    )


def _offset_ring_smooth(poly: Polygon, dist: float) -> Polygon | None:
    res = _clean_polygon(poly.buffer(dist, quad_segs=10, join_style=1))
    if res is None:
        return None
    return _clean_polygon(res.simplify(0.02, preserve_topology=True))


def _rounded_rect_poly(cx: float, cy: float, w: float, h: float, r: float) -> Polygon:
    r = float(np.clip(r, 0.05, min(w, h) * 0.49))
    inner = Polygon(
        [
            (cx - w / 2 + r, cy - h / 2 + r),
            (cx + w / 2 - r, cy - h / 2 + r),
            (cx + w / 2 - r, cy + h / 2 - r),
            (cx - w / 2 + r, cy + h / 2 - r),
        ]
    )
    return _clean_polygon(inner.buffer(r, quad_segs=12))


# ---------------------------------------------------------------------------
# 2D Silhouette, Hole & Relief Generators
# ---------------------------------------------------------------------------


def _make_outer_silhouette(rng: np.random.Generator) -> tuple[Polygon, dict[str, Any]]:
    """Generate 6 diverse parametric industrial metal tab silhouettes."""
    family = str(
        rng.choice(
            [
                "waisted_tab",
                "v_tail_tab",
                "square_tail_tab",
                "round_tail_tab",
                "stepped_shoulder_tab",
                "octagonal_chamfer_tab",
            ],
            p=[0.24, 0.18, 0.18, 0.16, 0.14, 0.10],
        )
    )
    L = float(rng.uniform(24.0, 44.0))
    aspect = float(rng.uniform(1.75, 3.15))
    W = float(np.clip(L / aspect, 10.2, 21.0))
    x0, x1 = -L / 2.0, L / 2.0

    if family == "waisted_tab":
        w_head = W * float(rng.uniform(0.62, 0.80))
        w_waist = W * float(rng.uniform(0.58, 0.78))
        w_tail = W * float(rng.uniform(0.92, 1.05))
        xs = np.linspace(x0 + 1.8, x1 - 2.2, 48)
        t = (xs - xs[0]) / (xs[-1] - xs[0])
        waist_pos = float(rng.uniform(0.28, 0.40))
        waist_dip = np.exp(-((t - waist_pos) / 0.22) ** 2)
        base_w = (1.0 - t) * w_head + t * w_tail
        half_w = 0.5 * (base_w - (base_w - w_waist) * 0.62 * waist_dip)
        pts_top = list(zip(xs, half_w))
        r_tail = half_w[-1]
        ang_t = np.linspace(math.pi / 2, -math.pi / 2, 20)
        tail_arc = [(xs[-1] + r_tail * 0.70 * math.cos(a), r_tail * math.sin(a)) for a in ang_t]
        pts_bot = list(zip(xs[::-1], -half_w[::-1]))
        r_head = half_w[0]
        ang_h = np.linspace(-math.pi / 2, -3 * math.pi / 2, 20)
        head_arc = [(xs[0] + r_head * 0.62 * math.cos(a), r_head * math.sin(a)) for a in ang_h]
        poly = _clean_polygon(Polygon(pts_top + tail_arc + pts_bot + head_arc))
        poly = _clean_polygon(poly.buffer(0.05).buffer(-0.05))

    elif family == "v_tail_tab":
        w_head = W * float(rng.uniform(0.70, 0.88))
        w_mid = W * float(rng.uniform(0.95, 1.05))
        x_peak = float(rng.uniform(-0.02 * L, 0.22 * L))
        tip_w = W * float(rng.uniform(0.24, 0.42))
        fillet_r = float(rng.uniform(1.3, 2.5))
        raw = Polygon(
            [
                (x0, -w_head / 2),
                (x_peak, -w_mid / 2),
                (x1, -tip_w / 2),
                (x1, tip_w / 2),
                (x_peak, w_mid / 2),
                (x0, w_head / 2),
            ]
        )
        poly = _clean_polygon(raw.buffer(-fillet_r, join_style=2).buffer(fillet_r, quad_segs=12))

    elif family == "square_tail_tab":
        w_head = W * float(rng.uniform(0.76, 0.96))
        w_tail = W * float(rng.uniform(0.95, 1.04))
        corner_r = float(rng.uniform(1.0, 2.3))
        raw = Polygon([(x0, -w_head / 2), (x1, -w_tail / 2), (x1, w_tail / 2), (x0, w_head / 2)])
        poly = _clean_polygon(raw.buffer(-corner_r, join_style=2).buffer(corner_r, quad_segs=10))

    elif family == "round_tail_tab":
        w_head = W * float(rng.uniform(0.68, 0.90))
        w_tail = W * float(rng.uniform(0.92, 1.05))
        c_head = Point(x0 + w_head / 2, 0.0).buffer(w_head / 2, quad_segs=16)
        c_tail = Point(x1 - w_tail / 2, 0.0).buffer(w_tail / 2, quad_segs=16)
        poly = _clean_polygon(unary_union([c_head, c_tail]).convex_hull)

    elif family == "stepped_shoulder_tab":
        w_head = W * float(rng.uniform(0.60, 0.76))
        w_body = W * float(rng.uniform(0.95, 1.05))
        x_sh0 = float(rng.uniform(-0.22 * L, -0.08 * L))
        x_sh1 = x_sh0 + float(rng.uniform(0.11 * L, 0.18 * L))
        fillet_r = float(rng.uniform(1.5, 2.4))
        raw = Polygon(
            [
                (x0, -w_head / 2),
                (x_sh0, -w_head / 2),
                (x_sh1, -w_body / 2),
                (x1, -w_body / 2),
                (x1, w_body / 2),
                (x_sh1, w_body / 2),
                (x_sh0, w_head / 2),
                (x0, w_head / 2),
            ]
        )
        poly = _clean_polygon(raw.buffer(-fillet_r, join_style=1).buffer(fillet_r, quad_segs=14))
        poly = _clean_polygon(poly.buffer(1.4, join_style=1).buffer(-1.4, quad_segs=14))

    else:  # octagonal_chamfer_tab
        w_head = W * float(rng.uniform(0.82, 0.98))
        w_tail = W * float(rng.uniform(0.92, 1.04))
        ch = float(rng.uniform(1.8, 3.4))
        fillet_r = float(rng.uniform(0.5, 1.1))
        raw = Polygon(
            [
                (x0 + ch, -w_head / 2),
                (x1 - ch, -w_tail / 2),
                (x1, -w_tail / 2 + ch),
                (x1, w_tail / 2 - ch),
                (x1 - ch, w_tail / 2),
                (x0 + ch, w_head / 2),
                (x0, w_head / 2 - ch),
                (x0, -w_head / 2 + ch),
            ]
        )
        poly = _clean_polygon(raw.buffer(-fillet_r, join_style=2).buffer(fillet_r, quad_segs=8))

    minx, miny, maxx, maxy = poly.bounds
    poly = shp_translate(poly, xoff=-0.5 * (minx + maxx), yoff=-0.5 * (miny + maxy))
    minx, miny, maxx, maxy = poly.bounds
    return poly, {
        "silhouette_family": family,
        "length_mm": round(maxx - minx, 2),
        "width_mm": round(maxy - miny, 2),
    }


def _make_hole_poly(
    rng: np.random.Generator,
    cx: float,
    cy: float,
    max_w: float,
    max_h: float,
    role: str = "head",
) -> tuple[Polygon, dict[str, Any]]:
    shape_type = str(
        rng.choice(
            ["rounded_rect", "d_slot", "trapezoid_slot", "stadium_oblong", "circle", "arch_slot"],
            p=[0.30, 0.22, 0.16, 0.12, 0.10, 0.10],
        )
    )
    hw = max(float(rng.uniform(0.50, 0.84) * max_w), 2.3)
    hh = max(float(rng.uniform(0.52, 0.84) * max_h), 2.2)
    corner_r = float(rng.uniform(0.15, min(1.20, 0.42 * min(hw, hh))))

    if shape_type == "rounded_rect":
        poly = _rounded_rect_poly(cx, cy, hw, hh, corner_r)
    elif shape_type == "d_slot":
        r_arc = min(hh * 0.48, hw * 0.55)
        raw = Polygon(
            [
                (cx - hw / 2, cy - hh / 2),
                (cx + hw / 2 - r_arc, cy - hh / 2),
                (cx + hw / 2, cy - hh * 0.28),
                (cx + hw / 2, cy + hh * 0.28),
                (cx + hw / 2 - r_arc, cy + hh / 2),
                (cx - hw / 2, cy + hh / 2),
            ]
        )
        poly = _clean_polygon(raw.buffer(-corner_r, join_style=2).buffer(corner_r, quad_segs=12))
    elif shape_type == "trapezoid_slot":
        taper = float(rng.uniform(0.68, 0.88))
        raw = Polygon(
            [
                (cx - hw / 2, cy - hh * taper / 2),
                (cx + hw / 2, cy - hh / 2),
                (cx + hw / 2, cy + hh / 2),
                (cx - hw / 2, cy + hh * taper / 2),
            ]
        )
        poly = _clean_polygon(raw.buffer(-corner_r, join_style=2).buffer(corner_r, quad_segs=12))
    elif shape_type == "stadium_oblong":
        r_end = min(hw, hh) * 0.49
        poly = _rounded_rect_poly(cx, cy, hw, hh, r_end)
        corner_r = round(r_end, 3)
    elif shape_type == "circle":
        rad = float(np.clip(0.5 * min(hw, hh), 1.2, 2.9))
        poly = Point(cx, cy).buffer(rad, quad_segs=20)
        corner_r = round(rad, 3)
    else:
        raw = Polygon(
            [
                (cx - hw / 2, cy - hh / 2),
                (cx + hw * 0.15, cy - hh / 2),
                (cx + hw / 2, cy - hh * 0.22),
                (cx + hw / 2, cy + hh * 0.22),
                (cx + hw * 0.15, cy + hh / 2),
                (cx - hw / 2, cy + hh / 2),
            ]
        )
        poly = _clean_polygon(raw.buffer(-corner_r, join_style=2).buffer(corner_r, quad_segs=12))

    if poly is None or poly.area < 1.8:
        poly = _rounded_rect_poly(cx, cy, max(2.6, hw), max(2.4, hh), min(0.5, corner_r))

    return poly, {
        "role": role,
        "shape": shape_type,
        "corner_r_mm": round(corner_r, 3),
        "area_mm2": round(float(poly.area), 2),
    }


def _make_stroke_glyph_polygons(
    rng: np.random.Generator,
    cx: float,
    cy: float,
    avail_w: float,
    avail_h: float,
) -> tuple[list[Polygon], str]:
    """Generate clean procedural embossed/debossed characters or geometric reliefs."""
    mode = str(rng.choice(["alphanum", "ribs", "chevron_bars", "ring_badge", "diamond_bars"]))

    if mode == "ribs":
        n_ribs = int(rng.integers(3, 6))
        rib_len = min(avail_h * 0.65, 5.8)
        span_x = min(avail_w * 0.70, n_ribs * 1.55)
        xs = np.linspace(cx - span_x / 2, cx + span_x / 2, n_ribs)
        thick = float(rng.uniform(0.26, 0.42))
        polys = [
            LineString([(x, cy - rib_len / 2), (x, cy + rib_len / 2)]).buffer(thick, cap_style=1)
            for x in xs
        ]
        return polys, "parallel_ribs"

    if mode == "chevron_bars":
        n_chev = int(rng.integers(2, 4))
        ch_h = min(avail_h * 0.60, 5.0)
        dx = min(avail_w / (n_chev + 1.5), 2.0)
        thick = float(rng.uniform(0.24, 0.38))
        polys = []
        start_x = cx - 0.5 * (n_chev - 1) * dx
        for k in range(n_chev):
            xk = start_x + k * dx
            line = LineString(
                [(xk - dx * 0.35, cy - ch_h / 2), (xk + dx * 0.35, cy), (xk - dx * 0.35, cy + ch_h / 2)]
            )
            polys.append(line.buffer(thick, cap_style=1, join_style=1))
        return polys, "chevron_bars"

    if mode == "ring_badge":
        rad = float(np.clip(min(avail_w, avail_h) * 0.32, 1.3, 2.6))
        ring = Point(cx, cy).buffer(rad, quad_segs=16).difference(
            Point(cx, cy).buffer(rad * 0.52, quad_segs=16)
        )
        dot = Point(cx, cy).buffer(rad * 0.25, quad_segs=12)
        return [_clean_polygon(ring), _clean_polygon(dot)], "ring_badge"

    if mode == "diamond_bars":
        d_w = min(avail_w * 0.52, 4.8)
        d_h = min(avail_h * 0.50, 3.8)
        outer = Polygon([(cx - d_w / 2, cy), (cx, cy - d_h / 2), (cx + d_w / 2, cy), (cx, cy + d_h / 2)])
        inner = outer.buffer(-0.52)
        res = _clean_polygon(outer.difference(inner)) if inner and not inner.is_empty else outer
        return [res], "diamond_badge"

    glyph_strokes: dict[str, list[list[tuple[float, float]]]] = {
        "A": [[(-0.4, -0.5), (0.0, 0.5), (0.4, -0.5)], [(-0.24, -0.08), (0.24, -0.08)]],
        "H": [[(-0.35, -0.5), (-0.35, 0.5)], [(0.35, -0.5), (0.35, 0.5)], [(-0.35, 0.0), (0.35, 0.0)]],
        "M": [[(-0.42, -0.5), (-0.42, 0.5), (0.0, -0.05), (0.42, 0.5), (0.42, -0.5)]],
        "N": [[(-0.35, -0.5), (-0.35, 0.5), (0.35, -0.5), (0.35, 0.5)]],
        "T": [[(-0.4, 0.5), (0.4, 0.5)], [(0.0, 0.5), (0.0, -0.5)]],
        "V": [[(-0.38, 0.5), (0.0, -0.5), (0.38, 0.5)]],
        "X": [[(-0.36, -0.5), (0.36, 0.5)], [(-0.36, 0.5), (0.36, -0.5)]],
        "Z": [[(-0.38, 0.5), (0.38, 0.5), (-0.38, -0.5), (0.38, -0.5)]],
        "K": [[(-0.35, -0.5), (-0.35, 0.5)], [(0.35, 0.5), (-0.32, 0.0), (0.38, -0.5)]],
        "5": [[(0.35, 0.5), (-0.35, 0.5), (-0.35, 0.05), (0.32, 0.05), (0.35, -0.45), (-0.35, -0.45)]],
        "7": [[(-0.35, 0.5), (0.35, 0.5), (-0.1, -0.5)]],
        "3": [[(-0.35, 0.5), (0.35, 0.5), (0.35, 0.0), (-0.1, 0.0)], [(0.35, 0.0), (0.35, -0.5), (-0.35, -0.5)]],
    }
    alphabet = list(glyph_strokes.keys())
    n_chars = int(rng.integers(2, 4))
    code = "".join(rng.choice(alphabet, size=n_chars))
    char_h = float(np.clip(min(avail_h * 0.54, avail_w / (n_chars * 1.18)), 1.35, 3.1))
    char_w = char_h * 0.78
    spacing = char_w * 1.18
    stroke_r = float(np.clip(char_h * 0.11, 0.13, 0.25))

    polys: list[Polygon] = []
    start_x = cx - 0.5 * (n_chars - 1) * spacing
    for idx, ch in enumerate(code):
        x_ch = start_x + idx * spacing
        segs = []
        for stroke in glyph_strokes[ch]:
            pts = [(x_ch + px * char_w, cy + py * char_h) for px, py in stroke]
            segs.append(LineString(pts).buffer(stroke_r, cap_style=1, join_style=1))
        polys.extend(_all_polygons(unary_union(segs)))
    return polys, f"code_{code}"


# ---------------------------------------------------------------------------
# Main Parametric Metal Part Builder (Gate 1.5 Real Die-Cast Framed Rail + Basin)
# ---------------------------------------------------------------------------


def generate_random_metal_part(
    seed: int,
    force_frosted: bool = False,
    topology_override: str | None = None,
    small_tail_hole: bool = False,
) -> GeneratedPart:
    """Generate a watertight die-cast/stamped metal part with real rail-basin bevel semantics.

    v2: ``small_tail_hole=True`` adds one extra narrow trapezoid/rectangular tail slot
    (narrow width 1.2~2.2 mm) drawn from an independent RNG stream, so the default
    (False) path is bit-identical to v1.
    """
    rng = np.random.default_rng(seed)

    # 1. Outer 2D silhouette
    p_outer, meta = _make_outer_silhouette(rng)
    minx, miny, maxx, maxy = p_outer.bounds
    L = maxx - minx
    W = maxy - miny

    # 2. Thickness, outer draft & top edge micro-fillet (360° outer wall/fillet = ALWAYS class 1!)
    H_base = float(rng.uniform(1.65, 2.75))
    draft_outer_deg = float(rng.uniform(1.5, 5.0))
    r_outer_fillet = float(rng.uniform(0.16, 0.36))

    p_top_edge = _offset_ring_smooth(p_outer, -r_outer_fillet)
    if p_top_edge is None or p_top_edge.area < 0.65 * p_outer.area:
        r_outer_fillet = 0.14
        p_top_edge = _offset_ring_smooth(p_outer, -r_outer_fillet) or p_outer

    # 3. Choose Gate 1.5 Die-Cast Rail-Basin Topology
    #    >= 75% genuine framed rail + recessed inner basin + localized fade-out/shoulder ramps!
    #    <= 15% localized partial flank bevel (NEVER full 360° outer orange halo!)
    if topology_override is not None:
        topo = topology_override
    else:
        topo = str(
            rng.choice(
                [
                    "u_rail_fadeout_basin",
                    "o_frame_shoulder_basin",
                    "twin_rail_valley",
                    "local_flank_bevel",
                ],
                p=[0.46, 0.29, 0.10, 0.15],
            )
        )

    # Transition ramp slope angle strictly in 6° ~ 22°
    bevel_angle_deg = float(rng.uniform(6.5, 21.5))
    tan_b = math.tan(math.radians(bevel_angle_deg))

    # Height step between thin head (H_base) and raised body rails (H_rail)
    dz_rail = float(rng.uniform(0.32, 0.88))
    L_ramp = float(np.clip(dz_rail / tan_b, 2.0, min(6.8, L * 0.24)))
    bevel_angle_deg = math.degrees(math.atan2(dz_rail, L_ramp))
    H_rail = H_base + dz_rail

    # Longitudinal stations for head -> ramp -> body
    x_head_end = minx + L * float(rng.uniform(0.28, 0.38))
    x_ramp_end = min(x_head_end + L_ramp, maxx - L * 0.34)
    L_ramp = max(x_ramp_end - x_head_end, 1.5)
    bevel_angle_deg = math.degrees(math.atan2(dz_rail, L_ramp))

    # Continuous outer-contour top height function z_env(x):
    # guarantees 100% watertight outer wall & outer top-edge micro-fillet across head -> ramp -> body!
    if topo == "local_flank_bevel":
        def z_env(x: float, y: float = 0.0) -> float:
            return H_base
    else:
        def z_env(x: float, y: float = 0.0) -> float:
            if x <= x_head_end:
                return H_base
            if x >= x_ramp_end:
                return H_rail
            t = (x - x_head_end) / (x_ramp_end - x_head_end)
            return H_base + dz_rail * t

    # Helper x-slice clip boxes
    def _xbox(xa: float, xb: float) -> Polygon:
        return Polygon([(xa, miny - 10), (xb, miny - 10), (xb, maxy + 10), (xa, maxy + 10)])

    # Geometry containers for exact semantic assembly
    body_chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    hole_wall_chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    bevel_chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    frosted_chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    top_apertures: list[ApertureDisk] = []
    bot_apertures: list[ApertureDisk] = []

    # -----------------------------------------------------------------------
    # 4. Partition top surface by topology (exact watertight regions!)
    # -----------------------------------------------------------------------
    # Each topology defines:
    #   - p_head_flat: thin mounting head polygon at z = H_base (class 1)
    #   - rail_ramp_polys: localized rail-end / shoulder ramp polygons using z_env(x) (class 3!)
    #   - p_rail_flat: raised perimeter rail flat top polygon at z = H_rail (class 1)
    #   - basin_outer_poly, basin_floor_poly, z_basin_floor, basin_wall_is_bevel:
    #       inner recessed basin & its beveled side wall (class 3!)
    #   - basin_floor_is_frosted: whether basin floor (or an inner pad) is frosted EDM (class 4)

    w_rail = float(np.clip(rng.uniform(1.4, 2.7), 1.25, W * 0.24))
    basin_depth = float(rng.uniform(0.18, 0.42))
    basin_wall_angle_deg = float(rng.uniform(14.0, 28.0))
    w_basin_wall = float(np.clip(basin_depth / math.tan(math.radians(basin_wall_angle_deg)), 0.42, 1.15))

    p_head_flat: Polygon | None = None
    p_rail_flat: Polygon | None = None
    rail_ramp_polys: list[Polygon] = []
    basin_outer_poly: Polygon | None = None
    basin_floor_poly: Polygon | None = None
    z_basin_floor: float = H_base
    basin_outer_z_func = lambda x, y: H_rail
    local_bevel_strips: list[tuple[Polygon, Polygon, float, float]] = []  # (skirt, top, z_low, z_high)

    if topo in ("u_rail_fadeout_basin", "twin_rail_valley"):
        # REAL DIE-CAST U-RAIL / TWIN-RAIL WITH LONGITUDINAL FADE-OUT RAMPS!
        # - Head (x <= x_head_end): flat at z = H_base (class 1)
        # - Central recessed inner basin (x >= x_head_end, inset by w_rail on left/right & tail):
        #     sits at z_basin_floor = H_rail - basin_depth (or H_base if open valley!).
        # - Left & right raised rails (width w_rail) ramp UP linearly over [x_head_end, x_ramp_end]
        #     from H_base -> H_rail (CLASS 3 = localized longitudinal rail fade-out slopes!),
        #     then continue flat at H_rail around body/tail (CLASS 1 = raised rail flat top!).
        # - Inner beveled wall between rails (z_env(x)) and basin floor (z_basin_floor) -> CLASS 3!
        p_head_flat = _clean_polygon(p_top_edge.intersection(_xbox(minx - 5, x_head_end)))
        p_body_zone = _clean_polygon(p_top_edge.intersection(_xbox(x_head_end, maxx + 5)))

        # Construct recessed inner basin strictly inside p_body_zone with side/tail rail width w_rail
        inset_all = _offset_ring_smooth(p_top_edge, -w_rail)
        if inset_all is not None:
            if topo == "twin_rail_valley":
                # Open valley running from x_head_end toward tail (leaving small tail bridge)
                tail_stop = maxx - max(w_rail * 0.9, 1.6)
                b_raw = _clean_polygon(inset_all.intersection(_xbox(x_head_end + 0.35, tail_stop)))
            else:
                # U-shaped framed basin starting near the ramp and enclosed by tail rail
                basin_start = x_head_end + L_ramp * float(rng.uniform(0.12, 0.42))
                b_raw = _clean_polygon(inset_all.intersection(_xbox(basin_start, maxx + 5)))
            if b_raw is not None:
                b_raw = _clean_polygon(b_raw.buffer(-0.6, join_style=1).buffer(0.6, quad_segs=12))
            if b_raw is not None and b_raw.area > 14.0:
                b_flr = _offset_ring_smooth(b_raw, -w_basin_wall)
                if b_flr is not None and b_flr.area > 7.0:
                    basin_outer_poly = b_raw
                    basin_floor_poly = b_flr
                    z_basin_floor = H_rail - basin_depth
                    # Wait: ensure basin_outer_poly sits cleanly behind x_ramp_end OR match z_env(x)!
                    # If basin starts inside [x_head_end, x_ramp_end], z_env(x) smoothly transitions
                    # so inner basin wall height feathers naturally as rails fade out!
                    # Ensure z_basin_floor <= min(z_env(x)) on basin_outer_poly to keep wall sloping down:
                    bx0 = basin_outer_poly.bounds[0]
                    min_edge_z = z_env(bx0)
                    z_basin_floor = min(z_basin_floor, min_edge_z - 0.14)
                    z_basin_floor = max(z_basin_floor, H_base - 0.18)
                    basin_outer_z_func = z_env

        # Subtract basin_outer_poly from ramp zone & rail flat zone
        ramp_raw = p_top_edge.intersection(_xbox(x_head_end, x_ramp_end))
        rail_raw = p_top_edge.intersection(_xbox(x_ramp_end, maxx + 5))
        if basin_outer_poly is not None:
            ramp_raw = ramp_raw.difference(basin_outer_poly)
            rail_raw = rail_raw.difference(basin_outer_poly)
        rail_ramp_polys = _all_polygons(ramp_raw)
        p_rail_flat = _clean_polygon(rail_raw)

    elif topo == "o_frame_shoulder_basin":
        # Thin flat mounting head (x <= x_head_end, z = H_base)
        # -> Localized transverse shoulder bevel slope (x in [x_head_end, x_ramp_end], 6°~22°, CLASS 3!)
        # -> Raised O-frame body rails (x >= x_ramp_end, z = H_rail, CLASS 1!)
        # -> Recessed inner basin with beveled side walls (CLASS 3!) + basin floor (CLASS 4!)
        p_head_flat = _clean_polygon(p_top_edge.intersection(_xbox(minx - 5, x_head_end)))
        rail_ramp_polys = _all_polygons(p_top_edge.intersection(_xbox(x_head_end, x_ramp_end)))
        p_body_raised = _clean_polygon(p_top_edge.intersection(_xbox(x_ramp_end, maxx + 5)))

        if p_body_raised is not None:
            b_raw = _offset_ring_smooth(p_body_raised, -w_rail)
            if b_raw is not None and b_raw.area > 14.0:
                b_flr = _offset_ring_smooth(b_raw, -w_basin_wall)
                if b_flr is not None and b_flr.area > 7.0:
                    basin_outer_poly = b_raw
                    basin_floor_poly = b_flr
                    z_basin_floor = H_rail - basin_depth
                    basin_outer_z_func = lambda x, y: H_rail
        if p_body_raised is not None:
            p_rail_flat = _clean_polygon(
                p_body_raised.difference(basin_outer_poly) if basin_outer_poly is not None else p_body_raised
            )

    else:  # local_flank_bevel (<=15% generalization: localized side bevels ONLY, never 360°!)
        # Flat base metal body at H_base, with a localized raised central pad/bar on the grip body
        # whose localized bevel skirt (left/right/front/back of the pad) is 6°~22° (CLASS 3),
        # while the entire outer margin & mounting head remain flat CLASS 1 metal!
        p_head_flat = p_top_edge
        pad_x0 = minx + L * float(rng.uniform(0.32, 0.42))
        pad_x1 = maxx - L * float(rng.uniform(0.08, 0.16))
        margin_y = float(rng.uniform(0.8, 1.8))
        pad_skirt = _clean_polygon(
            p_top_edge.buffer(-margin_y, quad_segs=10).intersection(_xbox(pad_x0, pad_x1))
        )
        if pad_skirt is not None:
            pad_skirt = _clean_polygon(pad_skirt.buffer(-0.6, join_style=1).buffer(0.6, quad_segs=12))
        w_loc_bev = float(np.clip(dz_rail / tan_b, 1.0, 2.2))
        pad_top = _offset_ring_smooth(pad_skirt, -w_loc_bev) if pad_skirt is not None else None
        if pad_skirt is not None and pad_top is not None and pad_top.area > 12.0:
            local_bevel_strips.append((pad_skirt, pad_top, H_base, H_rail))
            p_head_flat = _clean_polygon(p_top_edge.difference(pad_skirt))
            p_rail_flat = pad_top
            # Optional recessed frosted pocket inside pad_top
            b_raw = _offset_ring_smooth(pad_top, -0.85)
            if b_raw is not None and b_raw.area > 8.0:
                b_flr = _offset_ring_smooth(b_raw, -0.35)
                if b_flr is not None and b_flr.area > 4.5:
                    basin_outer_poly = b_raw
                    basin_floor_poly = b_flr
                    z_basin_floor = H_rail - basin_depth
                    basin_outer_z_func = lambda x, y: H_rail
                    p_rail_flat = _clean_polygon(pad_top.difference(b_raw))

    # -----------------------------------------------------------------------
    # 5. Place 1~2 Drafted Through-Holes (100% guaranteed >=1 hole!)
    # -----------------------------------------------------------------------
    n_holes_target = int(rng.choice([1, 2], p=[0.48, 0.52]))
    holes_spec: list[dict[str, Any]] = []
    existing_hole_rims: list[Polygon] = []

    def _try_place_hole(
        host_poly: Polygon | None,
        host_z: float,
        host_tag: str,
        target_x: float,
        role: str,
    ) -> dict[str, Any] | None:
        if host_poly is None or host_poly.is_empty:
            return None
        h_minx, h_miny, h_maxx, h_maxy = host_poly.bounds
        if (h_maxx - h_minx) < 3.4 or (h_maxy - h_miny) < 3.4:
            return None
        cx = float(np.clip(target_x, h_minx + 1.8, h_maxx - 1.8))
        cy = float(rng.uniform(-0.25, 0.25))
        v_slice = host_poly.intersection(LineString([(cx, h_miny - 1), (cx, h_maxy + 1)]))
        if v_slice.is_empty:
            return None
        local_h = v_slice.length
        max_h = min(local_h - 1.7, W * 0.60)
        max_w = min((h_maxx - h_minx) * 0.62, L * 0.24, max_h * 1.45)
        if max_h < 2.0 or max_w < 2.0:
            return None

        for _ in range(12):
            hp, hmeta = _make_hole_poly(rng, cx, cy, max_w, max_h, role=role)
            r_h_fillet = float(rng.uniform(0.10, 0.26))
            draft_h_deg = float(rng.uniform(2.0, 6.5))
            hp_outer_rim = _clean_polygon(hp.buffer(r_h_fillet, quad_segs=10))
            if hp_outer_rim is None:
                continue
            if not host_poly.buffer(-0.55).contains(hp_outer_rim):
                max_w *= 0.86
                max_h *= 0.86
                continue
            if any(hp_outer_rim.distance(ex) < 1.8 for ex in existing_hole_rims):
                continue
            draft_in = host_z * math.tan(math.radians(draft_h_deg))
            hp_bot = _clean_polygon(hp.buffer(-draft_in, quad_segs=10))
            if hp_bot is None or hp_bot.area < 1.0:
                draft_h_deg = 2.0
                draft_in = host_z * math.tan(math.radians(draft_h_deg))
                hp_bot = _clean_polygon(hp.buffer(-draft_in, quad_segs=10))
            if hp_bot is None or hp_bot.area < 1.0:
                continue
            return {
                "poly_throat": hp,
                "poly_top_rim": hp_outer_rim,
                "poly_bot": hp_bot,
                "host_tag": host_tag,
                "host_z": host_z,
                "r_fillet": r_h_fillet,
                "draft_deg": draft_h_deg,
                "meta": hmeta,
            }
        return None

    # Primary mounting hole in the thin head (classic real zipper pull mounting eye!)
    if p_head_flat is not None:
        hm_x0, _, hm_x1, _ = p_head_flat.bounds
        head_x_target = hm_x0 + (hm_x1 - hm_x0) * float(rng.uniform(0.42, 0.56))
        if topo == "local_flank_bevel":
            head_x_target = minx + L * float(rng.uniform(0.14, 0.22))
        h1 = _try_place_hole(p_head_flat, H_base, "head_flat", head_x_target, "head_mount")
        if h1 is not None:
            holes_spec.append(h1)
            existing_hole_rims.append(h1["poly_top_rim"])

    # Secondary hole (e.g., tail/lanyard hole inside recessed basin or tail flat)
    if n_holes_target == 2 and basin_floor_poly is not None:
        b_minx, _, b_maxx, _ = basin_floor_poly.bounds
        tail_x_target = b_maxx - (b_maxx - b_minx) * float(rng.uniform(0.20, 0.34))
        h2 = _try_place_hole(basin_floor_poly, z_basin_floor, "basin_floor", tail_x_target, "tail_slot")
        if h2 is not None:
            holes_spec.append(h2)
            existing_hole_rims.append(h2["poly_top_rim"])

    # Fallback guarantee if head hole couldn't fit
    if not holes_spec and basin_floor_poly is not None:
        h_fb = _try_place_hole(
            basin_floor_poly, z_basin_floor, "basin_floor", float(basin_floor_poly.centroid.x), "center_hole"
        )
        if h_fb is not None:
            holes_spec.append(h_fb)
            existing_hole_rims.append(h_fb["poly_top_rim"])
    if not holes_spec and p_head_flat is not None:
        pt = p_head_flat.representative_point()
        hp = _rounded_rect_poly(float(pt.x), float(pt.y), 2.8, 2.4, 0.45)
        hp_rim = _clean_polygon(hp.buffer(0.14, quad_segs=10))
        hp_bot = _clean_polygon(hp.buffer(-H_base * math.tan(math.radians(3.0)), quad_segs=10))
        if hp_rim is not None and hp_bot is not None and p_head_flat.buffer(-0.3).contains(hp_rim):
            holes_spec.append(
                {
                    "poly_throat": hp,
                    "poly_top_rim": hp_rim,
                    "poly_bot": hp_bot,
                    "host_tag": "head_flat",
                    "host_z": H_base,
                    "r_fillet": 0.14,
                    "draft_deg": 3.0,
                    "meta": {"role": "head_mount", "shape": "rounded_rect", "corner_r_mm": 0.45, "area_mm2": round(float(hp.area), 2)},
                }
            )
            existing_hole_rims.append(hp_rim)

    # 5b. (v2) Narrow small tail slot, width 1.2~2.2 mm, near the tail end (independent RNG stream!)
    small_hole_id = -1
    small_hole_meta: dict[str, Any] | None = None
    if small_tail_hole:
        rng_sh = np.random.default_rng(seed + 50551)
        narrow = float(rng_sh.uniform(1.2, 2.2))
        long_dim = float(rng_sh.uniform(max(2.3, narrow * 1.35), 5.6))
        transverse = bool(rng_sh.random() < 0.70)
        is_trap = bool(rng_sh.random() < 0.55)
        taper = float(rng_sh.uniform(0.58, 0.88)) if is_trap else 1.0
        corner = float(rng_sh.uniform(0.08, min(0.32, 0.40 * narrow)))
        r_fil = float(rng_sh.uniform(0.06, 0.14))
        draft_deg = float(rng_sh.uniform(0.8, 2.8))
        cy_jit = float(rng_sh.uniform(-0.5, 0.5))
        flip_v = bool(rng_sh.random() < 0.5)

        def _small_slot_poly(cx: float, cy: float, ln: float) -> Polygon | None:
            sv = -1.0 if flip_v else 1.0
            loc = [
                (-ln / 2, -sv * narrow / 2),
                (ln / 2, -sv * narrow / 2),
                (ln / 2 * taper, sv * narrow / 2),
                (-ln / 2 * taper, sv * narrow / 2),
            ]
            # transverse: long dim along y (classic lanyard slot), narrow along x
            pts = [(cx + v, cy + u) for u, v in loc] if transverse else [(cx + u, cy + v) for u, v in loc]
            raw = _clean_polygon(Polygon(pts))
            if raw is None:
                return None
            return _clean_polygon(raw.buffer(-corner, join_style=2).buffer(corner, quad_segs=8))

        hosts: list[tuple[Polygon, float, str]] = []
        if basin_floor_poly is not None:
            hosts.append((basin_floor_poly, z_basin_floor, "basin_floor"))
        if p_rail_flat is not None:
            for rp_piece in _all_polygons(p_rail_flat):
                hosts.append((rp_piece, H_rail, "rail_flat"))
        if p_head_flat is not None:
            hosts.append((p_head_flat, H_base, "head_flat"))

        placed = None
        ln_try = long_dim
        for _shrink in range(5):
            for host_poly, host_z, host_tag in hosts:
                hx0, _, hx1, _ = host_poly.bounds
                safe_host = host_poly.buffer(-0.40)
                for frac in np.linspace(0.94, 0.40, 12):
                    cx = hx0 + float(frac) * (hx1 - hx0)
                    sp = _small_slot_poly(cx, cy_jit, ln_try)
                    if sp is None or sp.area < 0.9:
                        continue
                    sp_rim = _clean_polygon(sp.buffer(r_fil, quad_segs=8))
                    if sp_rim is None or not safe_host.contains(sp_rim):
                        continue
                    if any(sp_rim.distance(ex) < 1.0 for ex in existing_hole_rims):
                        continue
                    d_in = host_z * math.tan(math.radians(draft_deg))
                    sp_bot = _clean_polygon(sp.buffer(-d_in, quad_segs=8))
                    if sp_bot is None or sp_bot.area < 0.35 * sp.area:
                        continue
                    placed = (sp, sp_rim, sp_bot, host_z, host_tag)
                    break
                if placed is not None:
                    break
            if placed is not None:
                break
            ln_try = max(narrow * 1.15, ln_try * 0.82)

        if placed is not None:
            sp, sp_rim, sp_bot, host_z, host_tag = placed
            small_hole_id = len(holes_spec)
            small_hole_meta = {
                "role": "small_tail_slot",
                "shape": "trapezoid_slot" if is_trap else "rect_slot",
                "corner_r_mm": round(corner, 3),
                "area_mm2": round(float(sp.area), 2),
                "narrow_width_mm": round(narrow, 2),
                "long_mm": round(ln_try, 2),
                "transverse": transverse,
                "host": host_tag,
            }
            holes_spec.append(
                {
                    "poly_throat": sp,
                    "poly_top_rim": sp_rim,
                    "poly_bot": sp_bot,
                    "host_tag": host_tag,
                    "host_z": host_z,
                    "r_fillet": r_fil,
                    "draft_deg": draft_deg,
                    "meta": small_hole_meta,
                }
            )
            existing_hole_rims.append(sp_rim)

    # -----------------------------------------------------------------------
    # 6. Frosted / EDM Anti-Slip Recess (4 = frosted_recess) & Embossed Reliefs
    # -----------------------------------------------------------------------
    # Inside the recessed inner basin: either the ENTIRE recessed basin floor is frosted EDM (~75%),
    # OR a crisp sub-pad inside the basin is frosted EDM (~15%), OR plain smooth basin (~10% negative).
    want_frosted = force_frosted or (float(rng.random()) < 0.88)
    frosted_polys: list[Polygon] = []
    frosted_style = "none"
    basin_plain_floor: Polygon | None = None

    if basin_floor_poly is not None:
        # Subtract any hole sitting in the basin floor
        clean_floor = basin_floor_poly
        for hs in holes_spec:
            if hs["host_tag"] == "basin_floor":
                clean_floor = clean_floor.difference(hs["poly_top_rim"].buffer(0.45, quad_segs=8))
        if want_frosted:
            if float(rng.random()) < 0.78:
                # Entire recessed inner basin floor is frosted EDM (classic die-cast puller!)
                frosted_polys = _all_polygons(clean_floor)
                frosted_style = "full_basin_edm"
            else:
                # Inset frosted grip pad inside smooth recessed basin floor
                sub_pad = _clean_polygon(clean_floor.buffer(-0.65, quad_segs=8))
                if sub_pad is not None and sub_pad.area > 6.0:
                    frosted_polys = [sub_pad]
                    basin_plain_floor = _clean_polygon(clean_floor.difference(sub_pad))
                    frosted_style = "inset_basin_pad"
                else:
                    frosted_polys = _all_polygons(clean_floor)
                    frosted_style = "full_basin_edm"
        else:
            basin_plain_floor = _clean_polygon(clean_floor)

    # Embossed / Debossed Characters or Geometric Reliefs (1 = metal_body)
    relief_polys: list[Polygon] = []
    relief_host = "none"
    relief_dz = 0.0
    relief_tag = "none"

    if frosted_polys and float(rng.random()) < 0.75:
        fp0 = max(frosted_polys, key=lambda p: p.area)
        safe_fp = _clean_polygon(fp0.buffer(-0.55, quad_segs=8))
        if safe_fp is not None and safe_fp.area > 7.5:
            f_minx, f_miny, f_maxx, f_maxy = safe_fp.bounds
            fw, fh = f_maxx - f_minx, f_maxy - f_miny
            if fw > 3.0 and fh > 2.4:
                raw_rels, relief_tag = _make_stroke_glyph_polygons(
                    rng, float(safe_fp.centroid.x), float(safe_fp.centroid.y), fw * 0.72, fh * 0.72
                )
                valid_rels = [
                    p for p in raw_rels if p is not None and p.area > 0.08 and safe_fp.contains(p.buffer(0.14))
                ]
                if valid_rels:
                    relief_polys = valid_rels
                    relief_host = "frosted_island"
                    relief_dz = float(rng.uniform(0.16, min(0.36, basin_depth + 0.05)))

    # -----------------------------------------------------------------------
    # 7. Assemble exact 3D triangle meshes
    # -----------------------------------------------------------------------

    # 7a. 360° Outer drafted wall + smooth 3-ring top edge micro-fillet (ALWAYS class 1 = metal_body!)
    draft_out = H_rail * math.tan(math.radians(draft_outer_deg))
    p_bot_outer = _offset_ring_smooth(p_outer, draft_out) or p_outer

    outer_rings_3d: list[np.ndarray] = []
    for k_step in range(4):
        ang = (math.pi / 2.0) * (k_step / 3.0)
        inset = r_outer_fillet * (1.0 - math.sin(ang))
        dz_f = r_outer_fillet * (1.0 - math.cos(ang))
        p_r = p_top_edge if k_step == 0 else (_offset_ring_smooth(p_outer, -inset) or p_outer)
        pts = _densify_ring(np.asarray(p_r.exterior.coords, dtype=np.float64), max_edge=0.30)
        zs = np.array([z_env(x, y) - dz_f for x, y in pts], dtype=np.float64)
        outer_rings_3d.append(np.column_stack([pts, zs]))

    pts_bot_out = _densify_ring(np.asarray(p_bot_outer.exterior.coords, dtype=np.float64), max_edge=0.32)
    outer_rings_3d.append(np.column_stack([pts_bot_out, np.zeros(len(pts_bot_out))]))
    body_chunks.append(_loft_multi_rings(outer_rings_3d, outward=True, planar_uv=False))

    # 7b. Thin head flat surface at z = H_base (1 = metal_body)
    if p_head_flat is not None:
        head_cut = p_head_flat
        for hs in holes_spec:
            if hs["host_tag"] == "head_flat":
                head_cut = head_cut.difference(hs["poly_top_rim"])
        for piece in _all_polygons(head_cut):
            body_chunks.append(_triangulate_polygon_2d(piece, lambda x, y: H_base, up=True, max_edge=0.30))

    # 7c. Localized Rail Fade-Out Ramps & Transverse Shoulder Ramps (3 = rail_bevel_slope!)
    for rp_poly in rail_ramp_polys:
        bevel_chunks.append(_triangulate_polygon_2d(rp_poly, z_env, up=True, max_edge=0.28))

    # 7d. Localized flank bevel strips (only for local_flank_bevel topology)
    for skirt_p, top_p, z_lo, z_hi in local_bevel_strips:
        r_sk = _densify_ring(np.asarray(skirt_p.exterior.coords, dtype=np.float64), max_edge=0.28)
        r_tp = _densify_ring(np.asarray(top_p.exterior.coords, dtype=np.float64), max_edge=0.28)
        bevel_chunks.append(
            _loft_closed_rings(
                np.column_stack([r_sk, np.full(len(r_sk), z_lo)]),
                np.column_stack([r_tp, np.full(len(r_tp), z_hi)]),
                outward_from_center=True,
                planar_uv=True,
                smooth_normals=True,
            )
        )

    # 7e. Raised perimeter rail flat top at z = H_rail (1 = metal_body)
    if p_rail_flat is not None:
        rail_cut = p_rail_flat
        for hs in holes_spec:
            if hs["host_tag"] == "rail_flat":  # only v2 small tail slot can be hosted here
                rail_cut = rail_cut.difference(hs["poly_top_rim"])
        for piece in _all_polygons(rail_cut):
            body_chunks.append(_triangulate_polygon_2d(piece, lambda x, y: H_rail, up=True, max_edge=0.30))

    # 7f. Inner Basin Beveled Side Wall (3 = rail_bevel_slope!)
    if basin_outer_poly is not None and basin_floor_poly is not None:
        r_bo = _densify_ring(np.asarray(basin_outer_poly.exterior.coords, dtype=np.float64), max_edge=0.28)
        r_bf = _densify_ring(np.asarray(basin_floor_poly.exterior.coords, dtype=np.float64), max_edge=0.28)
        z_bo = np.array([basin_outer_z_func(x, y) for x, y in r_bo], dtype=np.float64)
        z_bf = np.full(len(r_bf), z_basin_floor, dtype=np.float64)
        bevel_chunks.append(
            _loft_closed_rings(
                np.column_stack([r_bo, z_bo]),
                np.column_stack([r_bf, z_bf]),
                outward_from_center=True,
                planar_uv=True,
                smooth_normals=True,
            )
        )

    # 7g. Plain smooth part of basin floor if any (1 = metal_body)
    if basin_plain_floor is not None:
        for piece in _all_polygons(basin_plain_floor):
            body_chunks.append(
                _triangulate_polygon_2d(piece, lambda x, y, zb=z_basin_floor: zb, up=True, max_edge=0.32)
            )

    # 7h. Frosted / EDM Anti-Slip Floor (4 = frosted_recess)
    for fp in frosted_polys:
        f_cut = fp
        if relief_host == "frosted_island":
            for rp in relief_polys:
                f_cut = f_cut.difference(rp.buffer(0.10, quad_segs=6))
        for piece in _all_polygons(f_cut):
            frosted_chunks.append(
                _triangulate_polygon_2d(piece, lambda x, y, zb=z_basin_floor: zb, up=True, max_edge=0.32)
            )

    # 7i. Smooth metal annulus around any basin_floor hole (clean rim inside basin)
    for hs in holes_spec:
        if hs["host_tag"] == "basin_floor":
            ann = hs["poly_top_rim"].buffer(0.45, quad_segs=8).difference(hs["poly_top_rim"])
            if basin_floor_poly is not None:
                ann = ann.intersection(basin_floor_poly)
            for piece in _all_polygons(ann):
                body_chunks.append(
                    _triangulate_polygon_2d(piece, lambda x, y, zb=z_basin_floor: zb, up=True, max_edge=0.25)
                )

    # 7j. Embossed Characters / Geometric Reliefs inside frosted basin (1 = metal_body)
    if relief_polys:
        top_z = z_basin_floor + relief_dz
        for rp in relief_polys:
            rp_base = _clean_polygon(rp.buffer(0.10, quad_segs=6))
            if rp_base is None:
                continue
            r_b_2d = _densify_ring(np.asarray(rp_base.exterior.coords, dtype=np.float64), max_edge=0.24)
            r_t_2d = _densify_ring(np.asarray(rp.exterior.coords, dtype=np.float64), max_edge=0.24)
            body_chunks.append(
                _loft_closed_rings(
                    np.column_stack([r_b_2d, np.full(len(r_b_2d), z_basin_floor)]),
                    np.column_stack([r_t_2d, np.full(len(r_t_2d), top_z)]),
                    outward_from_center=True,
                    planar_uv=True,
                    smooth_normals=True,
                )
            )
            body_chunks.append(_triangulate_polygon_2d(rp, lambda x, y, z=top_z: z, up=True, max_edge=0.28))

    # 7k. Drafted Through-Holes: smooth top entry micro-fillet + drafted inner wall -> 1 = metal_body!
    #     PLUS exact top & bottom aperture membranes for 2 = see_through_hole!
    bot_holes_for_subtraction: list[Polygon] = []
    hole_centers_xy: list[tuple[float, float]] = []

    for hole_id, hs in enumerate(holes_spec):
        hp_throat: Polygon = hs["poly_throat"]
        hp_top_rim: Polygon = hs["poly_top_rim"]
        hp_bot: Polygon = hs["poly_bot"]
        hz: float = hs["host_z"]
        rf: float = hs["r_fillet"]

        c_pt = hp_throat.centroid
        hole_centers_xy.append((float(c_pt.x), float(c_pt.y)))

        hole_rings_3d: list[np.ndarray] = []
        for k_step in range(4):
            ang = (math.pi / 2.0) * (k_step / 3.0)
            z_r = hz - rf * (1.0 - math.cos(ang))
            outset = rf * (1.0 - math.sin(ang))
            p_ring = hp_top_rim if k_step == 0 else (_clean_polygon(hp_throat.buffer(outset, quad_segs=10)) or hp_throat)
            pts = _densify_ring(np.asarray(p_ring.exterior.coords, dtype=np.float64), max_edge=0.22)
            hole_rings_3d.append(np.column_stack([pts, np.full(len(pts), z_r)]))

        pts_bot_h = _densify_ring(np.asarray(hp_bot.exterior.coords, dtype=np.float64), max_edge=0.22)
        hole_rings_3d.append(np.column_stack([pts_bot_h, np.zeros(len(pts_bot_h))]))

        hole_wall_chunks.append(_loft_multi_rings(hole_rings_3d, outward=False, planar_uv=False))
        bot_holes_for_subtraction.append(hp_bot)

        tv, tf, _, _ = _triangulate_polygon_2d(hp_top_rim, lambda x, y, z=hz: z, up=True, max_edge=0.32)
        bv, bf, _, _ = _triangulate_polygon_2d(hp_bot, lambda x, y: 0.0, up=True, max_edge=0.32)
        top_apertures.append(ApertureDisk(hole_id=hole_id, vertices=tv, faces=tf))
        bot_apertures.append(ApertureDisk(hole_id=hole_id, vertices=bv, faces=bf))

    # 7l. Bottom face at z = 0.0 (1 = metal_body)
    bot_poly = p_bot_outer
    for bh in bot_holes_for_subtraction:
        bot_poly = bot_poly.difference(bh)
    for piece in _all_polygons(bot_poly):
        body_chunks.append(_triangulate_polygon_2d(piece, lambda x, y: 0.0, up=False, max_edge=0.42))

    submeshes = [
        _merge_chunks(body_chunks, "metal_body", "metal_body", SEM_METAL_BODY),
        _merge_chunks(hole_wall_chunks, "hole_wall", "hole_wall", SEM_METAL_BODY),
        _merge_chunks(bevel_chunks, "rail_bevel_slope", "rail_bevel_slope", SEM_RAIL_BEVEL_SLOPE),
        _merge_chunks(frosted_chunks, "frosted_recess", "frosted_recess", SEM_FROSTED_RECESS),
    ]
    submeshes = [sm for sm in submeshes if len(sm.faces) > 0]

    all_verts = np.vstack([sm.vertices for sm in submeshes])
    bbox_min = all_verts.min(axis=0).astype(np.float32)
    bbox_max = all_verts.max(axis=0).astype(np.float32)

    meta.update(
        {
            "seed": seed,
            "topology": topo,
            "thickness_base_mm": round(H_base, 2),
            "thickness_rail_mm": round(H_rail, 2),
            "bevel_angle_deg": round(bevel_angle_deg, 1),
            "rail_width_mm": round(w_rail, 2),
            "basin_depth_mm": round(basin_depth, 2) if basin_floor_poly is not None else 0.0,
            "n_holes": len(holes_spec),
            "holes": [h["meta"] for h in holes_spec],
            "hole_draft_degs": [round(h["draft_deg"], 1) for h in holes_spec],
            "has_frosted_recess": len(frosted_polys) > 0,
            "frosted_style": frosted_style,
            "relief_host": relief_host,
            "relief_tag": relief_tag,
            "total_faces": int(sum(len(sm.faces) for sm in submeshes)),
        }
    )
    if small_tail_hole:
        meta["small_hole_id"] = int(small_hole_id)
        meta["small_hole"] = small_hole_meta

    return GeneratedPart(
        seed=seed,
        submeshes=submeshes,
        hole_top_apertures=top_apertures,
        hole_bot_apertures=bot_apertures,
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        hole_centers_xy=hole_centers_xy,
        metadata=meta,
        outline_xy=np.asarray(p_bot_outer.exterior.coords, dtype=np.float64)[:-1],
    )
