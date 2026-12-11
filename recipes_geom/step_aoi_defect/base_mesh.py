"""Base-part library for the STEP -> AOI recipe (pure NumPy, cached per worker process).

Each cached base mesh (``assets/aoi_base_meshes/*.npz`` produced by ``ocp_mesher.py``) is turned into:
  * an unwelded triangle mesh split into 6 box-projection UV charts (+-X, +-Y, +-Z by dominant face
    normal). UVs are in millimetres of the projection plane, so tiling metal textures and per-defect
    crop textures share one physical scale; charts may overlap in UV (textures tile, defect crops
    live on their own sub-meshes).
  * rim candidates: convex mesh edges (sharp B-rep edges and the facets of convex fillets) where
    chips / burrs are injected, with bisector normal p and edge tangent t.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from recipes_geom.step_aoi_defect.mesh_refine import EditableMesh, weld_ids

ROOT = Path(r"E:\PhotoCAD-SynthLab")
ASSET_DIR = ROOT / "assets" / "aoi_base_meshes"
_CACHE: dict[str, "BaseMesh"] = {}

# chart g = 2*axis + (normal component < 0); uv = (P[(a+1)%3], P[(a+2)%3]) in mm
CHART_SIGN = np.array([1, -1, 1, -1, 1, -1], np.int8)  # tangent-frame handedness of each chart


@dataclass
class BaseMesh:
    name: str
    kind: str
    family: str
    mesh: EditableMesh
    bbox: np.ndarray
    rim_p0: np.ndarray
    rim_p1: np.ndarray
    rim_n: np.ndarray
    rim_w: np.ndarray
    rim_dihedral: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)


def list_bases() -> list[dict[str, Any]]:
    out = []
    for j in sorted(ASSET_DIR.glob("*.json")):
        m = json.loads(j.read_text(encoding="utf-8"))
        if (ASSET_DIR / f"{m['name']}.npz").exists():
            out.append(m)
    return out


def chart_uv(P: np.ndarray, g: np.ndarray) -> np.ndarray:
    a = g // 2
    i1, i2 = (a + 1) % 3, (a + 2) % 3
    r = np.arange(len(P))
    return np.stack([P[r, i1], P[r, i2]], 1)


def _rim_candidates(V: np.ndarray, F: np.ndarray, fn: np.ndarray):
    pid = weld_ids(V, 1e-4)
    npid = int(pid.max()) + 1
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    fi = np.tile(np.arange(len(F)), 3)
    pe = np.sort(pid[E], 1)
    key = pe[:, 0].astype(np.int64) * npid + pe[:, 1]
    o = np.argsort(key, kind="stable")
    ks = key[o]
    eq = ks[1:] == ks[:-1]
    i = np.nonzero(eq)[0]
    # exactly-two-face edges only
    prev_eq = np.r_[False, eq][i]
    next_eq = np.r_[eq, False][i + 1]
    i = i[~prev_eq & ~next_eq]
    fa, fb = fi[o[i]], fi[o[i + 1]]
    ea = E[o[i]]
    p0, p1 = V[ea[:, 0]], V[ea[:, 1]]
    nA, nB = fn[fa], fn[fb]
    cosd = np.clip(np.einsum("ij,ij->i", nA, nB), -1, 1)
    dih = np.degrees(np.arccos(cosd))
    cB = V[F[fb]].mean(1)
    mid = 0.5 * (p0 + p1)
    convex = np.einsum("ij,ij->i", cB - mid, nA) < -1e-7
    keep = convex & (dih > 4.0) & (dih < 150.0)
    p0, p1, nA, nB, dih = p0[keep], p1[keep], nA[keep], nB[keep], dih[keep]
    n = nA + nB
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    ln = np.linalg.norm(p1 - p0, axis=1)
    rxy = np.linalg.norm(0.5 * (p0 + p1)[:, :2], axis=1)
    w = ln * np.minimum(dih, 35.0) / 35.0 * (0.35 + 0.65 * rxy / max(float(rxy.max()), 1e-6))
    return p0, p1, n, w, dih


def load_base(name: str) -> BaseMesh:
    if name in _CACHE:
        return _CACHE[name]
    d = np.load(ASSET_DIR / f"{name}.npz")
    meta = json.loads((ASSET_DIR / f"{name}.json").read_text(encoding="utf-8"))
    V = d["verts"].astype(np.float64)
    N = d["normals"].astype(np.float64)
    F = d["faces"].astype(np.int64)
    FB = d["face_brep"].astype(np.int32)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    # outward orientation check (signed volume)
    vol = float(np.einsum("ij,ij->i", V[F].mean(1), fn).sum() / 6.0)
    if vol < 0:
        F = F[:, [0, 2, 1]]
        N = -N
        fn = -fn
    fn_u = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-20)
    ax = np.argmax(np.abs(fn_u), 1)
    g = (2 * ax + (fn_u[np.arange(len(F)), ax] < 0)).astype(np.int8)
    # unweld by chart
    keys = F * 6 + g[:, None]
    uk, inv = np.unique(keys.reshape(-1), return_inverse=True)
    vsrc, vg = uk // 6, (uk % 6).astype(np.int8)
    Vg = V[vsrc]
    mesh = EditableMesh(Vg, N[vsrc], chart_uv(Vg, vg), inv.reshape(-1, 3), g, FB)
    p0, p1, rn, rw, dih = _rim_candidates(V, F, fn_u)
    bm = BaseMesh(name=name, kind=meta.get("kind", "step"), family=meta.get("family", name), mesh=mesh,
                  bbox=np.stack([V.min(0), V.max(0)]), rim_p0=p0, rim_p1=p1, rim_n=rn, rim_w=rw, rim_dihedral=dih,
                  meta={**meta, "signed_volume_mm3": round(abs(vol), 2), "n_rim_edges": int(len(p0))})
    _CACHE[name] = bm
    return bm


def posed_copy(bm: BaseMesh, yaw_deg: float, flip: bool, scale: float):
    """Rigidly posed (and uniformly scaled) copy, resting on z = 0. UVs scale with the part."""
    m = bm.mesh.copy()
    R = np.eye(3)
    if flip:  # 180 deg about X (proper rotation -> handedness preserved)
        R = np.diag([1.0, -1.0, -1.0])
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    R = Rz @ R
    m.V = (m.V * scale) @ R.T
    m.N = m.N @ R.T
    m.UV = m.UV * scale
    z0 = m.V[:, 2].min()
    m.V[:, 2] -= z0
    rim = {
        "p0": (bm.rim_p0 * scale) @ R.T - [0, 0, z0],
        "p1": (bm.rim_p1 * scale) @ R.T - [0, 0, z0],
        "n": bm.rim_n @ R.T,
        "w": bm.rim_w.copy(),
        "dih": bm.rim_dihedral.copy(),
    }
    return m, R, rim
