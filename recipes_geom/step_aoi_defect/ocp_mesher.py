"""Offline STEP -> high-precision triangle mesh cache (+ procedural CNC / die-cast STEP blocks).

Runs ONLY with the read-only ``zipper-cad`` interpreter (OCP 7.9, LGPL-2.1 runtime used as an
external offline tool, never imported by SynthLab code) and always with ``-B`` so no byte-code is
written into that environment:

    <zipper-cad>/python.exe -B recipes_geom/step_aoi_defect/ocp_mesher.py step  <in.stp> <out.npz> --name N
    <zipper-cad>/python.exe -B recipes_geom/step_aoi_defect/ocp_mesher.py blocks <out_dir> --per_family 5 --seed 7

Output .npz (all in millimetres, part centred in XY, resting on z = 0):
    verts (N,3) f32, normals (N,3) f32 (analytic B-rep normals, unwelded across B-rep faces so sharp
    edges stay sharp), faces (M,3) i32, face_brep (M,) i32
plus a sidecar ``<name>.json`` with bbox / triangle counts / source.
Writes only inside E:\\PhotoCAD-SynthLab.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
from OCP.BRepLib import BRepLib_ToolTriangulatedShape
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeWire
from OCP.Bnd import Bnd_Box
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Vec
from OCP.IFSelect import IFSelect_RetDone
from OCP.Interface import Interface_Static
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Reader, STEPControl_Writer
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS

ROOT = Path(r"E:\PhotoCAD-SynthLab").resolve()


def _inside(p: Path) -> Path:
    p = Path(p).resolve()
    p.relative_to(ROOT)  # raises if outside the workspace
    return p


# ---------------------------------------------------------------------------
# Meshing
# ---------------------------------------------------------------------------


def mesh_shape(shape, lin_defl: float = 0.004, ang_defl: float = 0.12):
    BRepMesh_IncrementalMesh(shape, lin_defl, False, ang_defl, True).Perform()
    V, N, F, FB = [], [], [], []
    off = 0
    fid = 0
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face_s(exp.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is None:
            exp.Next()
            continue
        try:
            if not tri.HasNormals():
                BRepLib_ToolTriangulatedShape.ComputeNormals_s(face, tri)
        except Exception:
            pass
        trsf = loc.Transformation()
        rev = face.Orientation() == TopAbs_REVERSED
        nn = tri.NbNodes()
        pts = np.empty((nn, 3), np.float64)
        nrm = np.zeros((nn, 3), np.float64)
        has_n = tri.HasNormals()
        for i in range(1, nn + 1):
            p = tri.Node(i).Transformed(trsf)
            pts[i - 1] = (p.X(), p.Y(), p.Z())
            if has_n:
                d = tri.Normal(i).Transformed(trsf)
                nrm[i - 1] = (d.X(), d.Y(), d.Z())
        nt = tri.NbTriangles()
        tris = np.empty((nt, 3), np.int64)
        for i in range(1, nt + 1):
            a, b, c = tri.Triangle(i).Get()
            tris[i - 1] = (a - 1, c - 1, b - 1) if rev else (a - 1, b - 1, c - 1)
        # geometric face normals -> fix orientation of analytic normals / fill missing ones
        e1 = pts[tris[:, 1]] - pts[tris[:, 0]]
        e2 = pts[tris[:, 2]] - pts[tris[:, 0]]
        fn = np.cross(e1, e2)
        acc = np.zeros_like(pts)
        for k in range(3):
            np.add.at(acc, tris[:, k], fn)
        accn = acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)
        if has_n:
            nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
            if float(np.mean(np.sum(nrm * accn, axis=1))) < 0:
                nrm = -nrm
            bad = np.sum(nrm * accn, axis=1) < 0.2
            nrm[bad] = accn[bad]
        else:
            nrm = accn
        V.append(pts)
        N.append(nrm)
        F.append(tris + off)
        FB.append(np.full(nt, fid, np.int32))
        off += nn
        fid += 1
        exp.Next()
    V = np.concatenate(V)
    N = np.concatenate(N)
    F = np.concatenate(F)
    FB = np.concatenate(FB)
    # drop degenerate triangles
    a = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    keep = a > 1e-12
    return V, N, F[keep], FB[keep], fid


def save_mesh(V, N, F, FB, n_brep, out_npz: Path, name: str, source: str, extra: dict | None = None) -> dict:
    out_npz = _inside(out_npz)
    lo, hi = V.min(0), V.max(0)
    c = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    V = V - c
    area = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum()
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, verts=V.astype(np.float32), normals=N.astype(np.float32),
                        faces=F.astype(np.int32), face_brep=FB.astype(np.int32))
    meta = {"name": name, "source": source, "n_verts": int(len(V)), "n_tris": int(len(F)), "n_brep_faces": int(n_brep),
            "bbox_mm": [round(float(x), 3) for x in (V.max(0) - V.min(0))], "surface_area_mm2": round(float(area), 2),
            "units": "mm", "frame": "XY-centred, resting on z=0", **(extra or {})}
    out_npz.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def read_step(path: str):
    r = STEPControl_Reader()
    if r.ReadFile(path) != IFSelect_RetDone:
        raise RuntimeError(f"STEP read failed: {path}")
    r.TransferRoots()
    return r.OneShape()


def write_step(shape, path: Path) -> None:
    path = _inside(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    w = STEPControl_Writer()
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    w.Transfer(shape, STEPControl_AsIs)
    w.Write(str(path))


# ---------------------------------------------------------------------------
# Procedural CNC / die-cast blocks (4 families)
# ---------------------------------------------------------------------------


def _bbox(shape):
    b = Bnd_Box()
    BRepBndLib.Add_s(shape, b)
    return b.Get()


def _edges(shape):
    out = []
    e = TopExp_Explorer(shape, TopAbs_EDGE)
    seen = set()
    while e.More():
        ed = TopoDS.Edge_s(e.Current())
        h = ed.HashCode(1 << 30) if hasattr(ed, "HashCode") else id(ed)
        if h not in seen:
            seen.add(h)
            out.append(ed)
        e.Next()
    return out


def _edge_info(ed):
    c = BRepAdaptor_Curve(ed)
    u0, u1 = c.FirstParameter(), c.LastParameter()
    p0, pm, p1 = c.Value(u0), c.Value(0.5 * (u0 + u1)), c.Value(u1)
    return (np.array([p0.X(), p0.Y(), p0.Z()]), np.array([pm.X(), pm.Y(), pm.Z()]), np.array([p1.X(), p1.Y(), p1.Z()]), c.GetType())


def _try(op_builder, shape, label: str, log: list):
    try:
        mk = op_builder(shape)
        mk.Build()
        if mk.IsDone():
            out = mk.Shape()
            if not out.IsNull():
                return out
    except Exception as exc:  # OCC fillet/chamfer failures are expected on some random edge sets
        log.append(f"{label} failed: {type(exc).__name__}")
        return shape
    log.append(f"{label} not done")
    return shape


def _fillet(shape, pred, r, label, log):
    eds = [ed for ed in _edges(shape) if pred(*_edge_info(ed))]
    if not eds:
        return shape

    def b(s):
        mk = BRepFilletAPI_MakeFillet(s)
        for ed in eds:
            mk.Add(r, ed)
        return mk
    return _try(b, shape, label, log)


def _chamfer(shape, pred, d, label, log):
    eds = [ed for ed in _edges(shape) if pred(*_edge_info(ed))]
    if not eds:
        return shape

    def b(s):
        mk = BRepFilletAPI_MakeChamfer(s)
        for ed in eds:
            mk.Add(d, ed)
        return mk
    return _try(b, shape, label, log)


def _cyl(x, y, z0, r, h):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, z0), gp_Dir(0, 0, 1)), r, h).Shape()


def _box(x0, y0, z0, dx, dy, dz):
    return BRepPrimAPI_MakeBox(gp_Pnt(x0, y0, z0), dx, dy, dz).Shape()


def _cut(a, b):
    op = BRepAlgoAPI_Cut(a, b)
    op.Build()
    return op.Shape() if op.IsDone() else a


def _fuse(a, b):
    op = BRepAlgoAPI_Fuse(a, b)
    op.Build()
    return op.Shape() if op.IsDone() else a


def _is_line(t):
    return int(t) == 0  # GeomAbs_Line


def _is_circle(t):
    return int(t) == 1  # GeomAbs_Circle


def block_flange_plate(rng: np.random.Generator, log: list):
    L, W, T = rng.uniform(30, 52), rng.uniform(20, 36), rng.uniform(4.0, 7.5)
    s = _box(-L / 2, -W / 2, 0, L, W, T)
    rc = float(rng.uniform(1.5, min(5.0, W * 0.18)))
    s = _fillet(s, lambda p0, pm, p1, t: _is_line(t) and abs(p0[2] - p1[2]) > T * 0.9, rc, "corner_fillet", log)
    dh = float(rng.uniform(2.6, 5.0))
    mx, my = L / 2 - max(rc, dh) - 2.2, W / 2 - max(rc, dh) - 2.2
    holes = [(sx * mx, sy * my) for sx in (-1, 1) for sy in (-1, 1)]
    for (x, y) in holes:
        s = _cut(s, _cyl(x, y, -1, dh / 2, T + 2))
    rb = float(rng.uniform(2.6, min(6.5, W * 0.2)))
    s = _cut(s, _cyl(0, 0, -1, rb, T + 2))
    if rng.random() < 0.7:  # counter-bore
        s = _cut(s, _cyl(0, 0, T - rng.uniform(0.8, 0.45 * T), rb + rng.uniform(1.5, 3.5), T))
    ch = float(rng.uniform(0.35, 1.0))
    s = _chamfer(s, lambda p0, pm, p1, t: abs(pm[2] - T) < 1e-3 and (abs(pm[0]) > L / 2 - rc - 0.2 or abs(pm[1]) > W / 2 - rc - 0.2 or _is_line(t)) and
                 (abs(pm[0]) > L / 2 - 1e-3 or abs(pm[1]) > W / 2 - 1e-3 or not _is_circle(t)), ch, "top_chamfer", log)
    s = _chamfer(s, lambda p0, pm, p1, t: _is_circle(t) and abs(pm[2] - T) < 1e-3 and math.hypot(pm[0], pm[1]) > 1.0 and
                 any(math.hypot(pm[0] - x, pm[1] - y) < dh / 2 + 0.05 for x, y in holes), float(rng.uniform(0.25, 0.6)), "hole_chamfer", log)
    return s, {"L": L, "W": W, "T": T}


def block_stepped(rng: np.random.Generator, log: list):
    L, W, H = rng.uniform(26, 48), rng.uniform(16, 30), rng.uniform(7, 14)
    s = _box(-L / 2, -W / 2, 0, L, W, H)
    sl = float(rng.uniform(0.3, 0.45)) * L
    sd = float(rng.uniform(0.3, 0.55)) * H
    s = _cut(s, _box(L / 2 - sl, -W / 2 - 1, H - sd, sl + 1, W + 2, sd + 1))
    if rng.random() < 0.6:  # second step on the other side
        s = _cut(s, _box(-L / 2 - 1, -W / 2 - 1, H - sd * rng.uniform(0.3, 0.7), rng.uniform(0.12, 0.22) * L + 1, W + 2, H))
    # slot through the high part
    sw = float(rng.uniform(2.5, 5.0))
    slen = float(rng.uniform(0.25, 0.4)) * L
    sx = -L / 2 + rng.uniform(0.28, 0.38) * L
    slot = _fuse(_fuse(_box(sx - slen / 2, -sw / 2, -1, slen, sw, H + 2), _cyl(sx - slen / 2, 0, -1, sw / 2, H + 2)), _cyl(sx + slen / 2, 0, -1, sw / 2, H + 2))
    if rng.random() < 0.75:
        s = _cut(s, slot)
    dh = float(rng.uniform(2.5, 4.5))
    for yy in (-W / 4, W / 4):
        s = _cut(s, _cyl(L / 2 - sl / 2, yy, -1, dh / 2, H + 2))
    ch = float(rng.uniform(0.4, 1.1))
    s = _chamfer(s, lambda p0, pm, p1, t: _is_line(t) and abs(p0[2] - p1[2]) < 1e-4 and pm[2] > 1e-3 and
                 (abs(pm[1]) > W / 2 - 1e-3 or abs(pm[0]) > L / 2 - 1e-3), ch, "edge_chamfer", log)
    return s, {"L": L, "W": W, "H": H}


def block_bracket(rng: np.random.Generator, log: list):
    L, W, T = rng.uniform(28, 50), rng.uniform(18, 32), rng.uniform(3.0, 5.5)
    Hw = rng.uniform(9, 18)
    base = _box(-L / 2, -W / 2, 0, L, W, T)
    wall = _box(-L / 2, -W / 2, 0, T, W, Hw)
    s = _fuse(base, wall)
    # triangular rib
    if rng.random() < 0.8:
        rt = float(rng.uniform(2.0, 3.5))
        rl, rh = rng.uniform(0.35, 0.55) * L, rng.uniform(0.55, 0.85) * Hw
        poly = BRepBuilderAPI_MakePolygon()
        for (x, z) in ((-L / 2 + T, T), (-L / 2 + T + rl, T), (-L / 2 + T, rh)):
            poly.Add(gp_Pnt(x, -rt / 2, z))
        poly.Close()
        face = BRepBuilderAPI_MakeFace(poly.Wire()).Face()
        rib = BRepPrimAPI_MakePrism(face, gp_Vec(0, rt, 0)).Shape()
        s = _fuse(s, rib)
    for yy in (-W / 3.2, W / 3.2):
        sw, slen = rng.uniform(2.8, 4.5), rng.uniform(4, 8)
        cx = L / 2 - rng.uniform(6, 10)
        sl = _fuse(_fuse(_box(cx - slen / 2, yy - sw / 2, -1, slen, sw, T + 2), _cyl(cx - slen / 2, yy, -1, sw / 2, T + 2)),
                   _cyl(cx + slen / 2, yy, -1, sw / 2, T + 2))
        s = _cut(s, sl)
    rf = float(rng.uniform(0.5, 1.4))
    s = _fillet(s, lambda p0, pm, p1, t: _is_line(t) and (abs(pm[0] - L / 2) < 1e-3 or abs(pm[2] - Hw) < 1e-3) and abs(p0[2] - p1[2]) < 1e-4,
                rf, "outer_fillet", log)
    return s, {"L": L, "W": W, "T": T, "Hw": Hw}


def block_turned_hub(rng: np.random.Generator, log: list):
    R, H = rng.uniform(12, 24), rng.uniform(5, 11)
    s = _cyl(0, 0, 0, R, H)
    rb = float(rng.uniform(0.45, 0.7)) * R
    hb = float(rng.uniform(2.0, 6.0))
    s = _fuse(s, _cyl(0, 0, H - 0.01, rb, hb + 0.01))
    rbore = float(rng.uniform(0.35, 0.6)) * rb
    s = _cut(s, _cyl(0, 0, -1, rbore, H + hb + 2))
    n = int(rng.integers(3, 7))
    pcd = 0.5 * (rb + R) + rng.uniform(-0.5, 0.5)
    dh = float(rng.uniform(2.2, min(4.5, (R - rb) * 0.7)))
    ph0 = float(rng.uniform(0, 2 * math.pi))
    for k in range(n):
        a = ph0 + 2 * math.pi * k / n
        s = _cut(s, _cyl(pcd * math.cos(a), pcd * math.sin(a), -1, dh / 2, H + 2))
    ch = float(rng.uniform(0.4, 1.1))
    s = _chamfer(s, lambda p0, pm, p1, t: _is_circle(t) and pm[2] > 1e-3 and
                 abs(math.hypot(pm[0], pm[1]) - R) < 1e-2 or (_is_circle(t) and abs(math.hypot(pm[0], pm[1]) - rb) < 1e-2 and pm[2] > H + 0.5),
                 ch, "rim_chamfer", log)
    s = _chamfer(s, lambda p0, pm, p1, t: _is_circle(t) and abs(math.hypot(pm[0], pm[1]) - rbore) < 1e-2 and pm[2] > H, float(rng.uniform(0.3, 0.8)),
                 "bore_chamfer", log)
    return s, {"R": R, "H": H, "boss_r": rb}


FAMILIES = {"cnc_flange_plate": block_flange_plate, "cnc_stepped_block": block_stepped,
            "diecast_bracket": block_bracket, "turned_hub": block_turned_hub}


def main() -> int:
    mode = sys.argv[1]
    if mode == "step":
        src, out = sys.argv[2], Path(sys.argv[3])
        name = sys.argv[sys.argv.index("--name") + 1] if "--name" in sys.argv else out.stem
        t = time.time()
        V, N, F, FB, nb = mesh_shape(read_step(src))
        meta = save_mesh(V, N, F, FB, nb, out, name, source=os.path.basename(src), extra={"kind": "step", "mesh_s": round(time.time() - t, 1)})
        print(json.dumps(meta))
        return 0
    if mode == "blocks":
        out_dir = _inside(Path(sys.argv[2]))
        per = int(sys.argv[sys.argv.index("--per_family") + 1]) if "--per_family" in sys.argv else 5
        seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 7
        for fi, (fam, fn) in enumerate(FAMILIES.items()):
            for k in range(per):
                rng = np.random.default_rng(seed * 1000 + fi * 100 + k)
                log: list = []
                t = time.time()
                shape, params = fn(rng, log)
                name = f"{fam}_{k:02d}"
                write_step(shape, out_dir / "procedural_step" / f"{name}.stp")
                V, N, F, FB, nb = mesh_shape(shape)
                meta = save_mesh(V, N, F, FB, nb, out_dir / f"{name}.npz", name, source=f"procedural_step/{name}.stp",
                                 extra={"kind": "procedural", "family": fam, "params": {k_: round(float(v), 3) for k_, v in params.items()},
                                        "ocp_log": log, "mesh_s": round(time.time() - t, 1)})
                print(json.dumps({k_: meta[k_] for k_ in ("name", "n_tris", "bbox_mm", "ocp_log")}))
        return 0
    raise SystemExit(f"unknown mode {mode}")


if __name__ == "__main__":
    raise SystemExit(main())
