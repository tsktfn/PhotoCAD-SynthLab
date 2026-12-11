"""Exact per-pixel ground truth by primary-ray casting (GPU 0, Mitsuba 3 OptiX).

Every pixel centre is traced against a merged copy of exactly the triangles that were rendered:
  * face label / instance arrays give the class of geometric regions (good metal, dents, chips, burrs)
  * faces that carry a texture defect store a crop index; the hit UV (same float32 mesh texcoords the
    BSDF textures read) is mapped into that crop's label raster with nearest-texel lookup, i.e. the
    texel whose footprint the renderer's bilinear lookup is centred on.
Misses (and anything that is not part of the inspected part) are class 0.
"""

from __future__ import annotations

from typing import Any

import drjit as dr
import mitsuba as mi
import numpy as np

from src.render_scene import _build_mi_mesh


def pixel_rays(sensor: Any, W: int, H: int):
    xs = (np.arange(W, dtype=np.float32) + 0.5) / W
    ys = (np.arange(H, dtype=np.float32) + 0.5) / H
    gx, gy = np.meshgrid(xs, ys)
    rays, _ = sensor.sample_ray(0.0, 0.0, mi.Point2f(gx.ravel(), gy.ravel()), mi.Point2f(0.5, 0.5))
    return rays


def uv_to_texel(u: np.ndarray, v: np.ndarray, u0: float, v0: float, S: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    col = np.clip(np.floor((u - u0) / S * n), 0, n - 1).astype(np.int64)
    row = np.clip(np.floor((v - v0) / S * n), 0, n - 1).astype(np.int64)
    return row, col


def exact_truth(rays, chunks: list[dict[str, Any]], texdefs: list[dict[str, Any]], W: int, H: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """chunks: dicts with verts, faces, uvs, face_label (uint8), face_inst (uint8), face_tex (int16, -1 = none)."""
    Vs, Fs, UVs, fl, fi, ft = [], [], [], [], [], []
    off = 0
    for ch in chunks:
        if len(ch["faces"]) == 0:
            continue
        Vs.append(ch["verts"]); UVs.append(ch["uvs"]); Fs.append(ch["faces"].astype(np.uint32) + off)
        fl.append(ch["face_label"]); fi.append(ch["face_inst"]); ft.append(ch["face_tex"])
        off += len(ch["verts"])
    face_label, face_inst, face_tex = np.concatenate(fl), np.concatenate(fi), np.concatenate(ft)
    mesh = _build_mi_mesh("truth_all", np.vstack(Vs).astype(np.float32), np.vstack(Fs), uvs=np.vstack(UVs).astype(np.float32))
    sc = mi.load_dict({"type": "scene", "m": mesh})
    si = sc.ray_intersect(rays)
    dr.sync_thread()
    hit = np.array(si.is_valid(), dtype=bool)
    prim = np.array(si.prim_index, dtype=np.int64)
    uv = np.array(si.uv, dtype=np.float32)
    uv = uv.T if uv.shape[0] == 2 else uv
    lab = np.zeros(W * H, np.uint8)
    inst = np.zeros(W * H, np.uint8)
    lab[hit] = face_label[prim[hit]]
    inst[hit] = face_inst[prim[hit]]
    tex = np.full(W * H, -1, np.int64)
    tex[hit] = face_tex[prim[hit]]
    stats = {}
    for k in np.unique(tex[tex >= 0]):
        td = texdefs[int(k)]
        px = np.nonzero(tex == k)[0]
        row, col = uv_to_texel(uv[px, 0], uv[px, 1], td["u0"], td["v0"], td["S"], td["n"])
        r = td["label_raster"][row, col]
        lab[px] = np.where(r > 0, r, lab[px])
        inst[px] = np.where(r > 0, td["inst"], 0)
        stats[int(k)] = int((r > 0).sum())
    return lab.reshape(H, W), inst.reshape(H, W), {"tex_defect_px": stats, "part_px": int(hit.sum())}
