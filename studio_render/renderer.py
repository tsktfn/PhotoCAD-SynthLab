"""Scene-spec -> Mitsuba 3 render (GPU 0 only) + exact semantic / instance truth.

The spec is plain NumPy data produced by a recipe in CPU worker processes (see
recipes_geom/step_aoi_defect/scene_assets.py). This module turns it into Mitsuba objects:
  part chunks  : clean tiled metal (v1/v2 bumpmap + anisotropic roughconductor), texture-defect
                 patches (blendbsdf(w, clean, normalmap(blendbsdf(dark, defect conductor, film)))),
                 geometric-defect patches (own conductor)
  background   : v2 board / wood / bench BSDFs (re-used) + conveyor belt
  lights       : rectangle emitters from camera_lights, workshop HDR env map (v1)
  distractors  : (v1.1, optional spec["distractors"]) fabric / zipper chain / fingers / tape / blocks from
                 distractors_cpu; also traced by the exact-truth pass as class 0 (exact occlusion)
"""

from __future__ import annotations

from src.gpu_guard import enforce_gpu0

enforce_gpu0()

import time
from typing import Any

import mitsuba as mi
import numpy as np

from src.render_scene import _build_mi_mesh, init_mitsuba_gpu0
from src.render_v2 import _background_bsdf as v2_background_bsdf
from studio_render.truth import exact_truth, pixel_rays


def _bmp(arr: np.ndarray, to_uv: Any = None, clamp: bool = False) -> dict[str, Any]:
    d: dict[str, Any] = {"type": "bitmap", "bitmap": mi.Bitmap(np.ascontiguousarray(arr, dtype=np.float32)), "raw": True}
    if to_uv is not None:
        d["to_uv"] = to_uv
    if clamp:
        d["wrap_mode"] = "clamp"
    return d


def _rgb(v) -> dict[str, Any]:
    return {"type": "rgb", "value": [float(x) for x in v]}


def _refl(v) -> dict[str, Any]:
    """Reflectance-type RGB (Mitsuba rejects components outside [0, 1])."""
    return {"type": "rgb", "value": [float(min(max(x, 0.0), 1.0)) for x in v]}


def clean_metal_bsdf(metal: dict[str, Any]) -> Any:
    s = metal["uv_scale"]
    tf = mi.ScalarTransform4f().scale([s, s, 1.0])
    return mi.load_dict({
        "type": "bumpmap", "texture": _bmp(metal["bump_map"], tf), "scale": metal["bump_scale"],
        "bsdf": {"type": "roughconductor", "distribution": "ggx", "eta": _rgb(metal["eta"]), "k": _rgb(metal["k"]),
                 "specular_reflectance": _refl(metal["spec"]),
                 "alpha_u": _bmp(metal["alpha_u_map"], tf), "alpha_v": _bmp(metal["alpha_v_map"], tf)},
    })


def texdefect_bsdf(clean: Any, metal: dict[str, Any], td: dict[str, Any]) -> Any:
    S = float(td["S"])
    tf = mi.ScalarTransform4f().scale([1.0 / S, 1.0 / S, 1.0]) @ mi.ScalarTransform4f().translate([-float(td["u0"]), -float(td["v0"]), 0.0])
    spec = td.get("spec_rgb") or [c * float(td["spec_mul"]) for c in metal["spec"]]
    film = {"type": "roughplastic", "distribution": "ggx", "alpha": float(td.get("film_alpha", 0.35)), "int_ior": 1.5,
            "diffuse_reflectance": _refl(td["dark_rgb"])}
    cond = {"type": "roughconductor", "distribution": "ggx", "eta": _rgb(metal["eta"]), "k": _rgb(metal["k"]),
            "specular_reflectance": _refl(spec), "alpha": float(td["alpha_const"])}
    inner: dict[str, Any] = {"type": "blendbsdf", "weight": _bmp(td["dark"], tf, True), "bsdf_0": cond, "bsdf_1": film} if td["has_dark"] else cond
    defect = {"type": "normalmap", "normalmap": _bmp(td["normal"], tf, True), "bsdf": inner}
    return mi.load_dict({"type": "blendbsdf", "weight": _bmp(td["w"], tf, True), "bsdf_0": clean, "bsdf_1": defect})


def geom_bsdf(metal: dict[str, Any], gm: dict[str, Any]) -> Any:
    return mi.load_dict({"type": "roughconductor", "distribution": "ggx", "eta": _rgb(gm.get("eta", metal["eta"])),
                         "k": _rgb(gm.get("k", metal["k"])), "specular_reflectance": _refl(gm["spec"]), "alpha": float(gm["alpha"])})


def background_bsdf(bg: dict[str, Any], rng: np.random.Generator) -> Any:
    if bg["kind"] == "conveyor":
        return mi.load_dict({"type": "bumpmap", "texture": _bmp(bg["conv_bump"]), "scale": float(bg["bump_scale"]),
                             "bsdf": {"type": "roughplastic", "distribution": "ggx", "alpha": float(bg["conv_alpha"]), "int_ior": float(bg["ior"]),
                                      "diffuse_reflectance": _bmp(bg["conv_albedo"])}})
    return v2_background_bsdf(bg, rng)


def distractor_bsdf(mat: dict[str, Any]) -> Any:
    if mat["kind"] == "metal":
        return mi.load_dict({"type": "roughconductor", "distribution": "ggx", "eta": _rgb(mat["eta"]), "k": _rgb(mat["k"]),
                             "specular_reflectance": _refl(mat["spec"]), "alpha": float(mat["alpha"])})
    refl = _bmp(mat["albedo_map"]) if mat.get("albedo_map") is not None else _refl(mat["albedo"])
    if mat["kind"] == "diffuse":
        inner: dict[str, Any] = {"type": "diffuse", "reflectance": refl}
    else:
        inner = {"type": "roughplastic", "distribution": "ggx", "alpha": float(mat["alpha"]), "int_ior": float(mat.get("ior", 1.5)),
                 "diffuse_reflectance": refl}
    if mat.get("bump_map") is not None:
        return mi.load_dict({"type": "bumpmap", "texture": _bmp(mat["bump_map"]), "scale": float(mat["bump_scale"]), "bsdf": inner})
    return mi.load_dict(inner)


def _light_dict(L: dict[str, Any]) -> dict[str, Any]:
    o, t = np.asarray(L["origin"], float), np.asarray(L["target"], float)
    d = (t - o) / (np.linalg.norm(t - o) + 1e-12)
    up = [0.0, 0.0, 1.0] if abs(d[2]) < 0.98 else [1.0, 0.0, 0.0]
    tw = (mi.ScalarTransform4f().look_at(origin=o.tolist(), target=t.tolist(), up=up)
          @ mi.ScalarTransform4f().rotate([0, 0, 1], float(L["rot_deg"]))
          @ mi.ScalarTransform4f().scale([float(L["sx"]), float(L["sy"]), 1.0]))
    return {"type": "rectangle", "to_world": tw, "emitter": {"type": "area", "radiance": _rgb(L["radiance"])}}


def render_spec_gpu(spec: dict[str, Any], resolution: int = 1024, spp: int = 128, max_depth: int = 6):
    """Returns (hdr float32 HxWx3, depth HxW, mask uint8, inst uint8, meta)."""
    init_mitsuba_gpu0()
    t0 = time.perf_counter()
    rng = np.random.default_rng(int(spec["seed"]) + 19_381)
    metal = spec["metal"]
    cam = spec["camera"]
    sensor = {
        "type": "perspective", "fov": float(cam["fov"]),
        "to_world": mi.ScalarTransform4f().look_at(origin=np.asarray(cam["origin"], float).tolist(),
                                                   target=np.asarray(cam["target"], float).tolist(), up=np.asarray(cam["up"], float).tolist()),
        "film": {"type": "hdrfilm", "width": resolution, "height": resolution, "rfilter": {"type": "gaussian", "stddev": 0.45}},
        "sampler": {"type": "independent", "sample_count": spp},
    }
    bg = spec["background"]
    hs = bg["board_size_mm"] * 0.5
    ext = 800.0
    corners = np.array([[-ext, -ext], [ext, -ext], [ext, ext], [-ext, ext]], np.float32)
    plate = _build_mi_mesh("baseplate", np.column_stack([corners, np.full(4, bg["base_z"], np.float32)]).astype(np.float32),
                           np.array([[0, 1, 2], [0, 2, 3]], np.uint32), normals=np.array([[0, 0, 1]] * 4, np.float32),
                           uvs=((corners + hs) / (2 * hs)).astype(np.float32), bsdf=background_bsdf(bg, rng))
    env = spec["env"]
    scene: dict[str, Any] = {
        "type": "scene",
        "integrator": {"type": "path", "max_depth": max_depth, "rr_depth": 4},
        "sensor": sensor,
        "envmap": {"type": "envmap", "bitmap": mi.Bitmap(env["hdr"]), "scale": float(env["scale"]),
                   "to_world": mi.ScalarTransform4f().rotate([0, 0, 1], float(env["rot_z"])) @ mi.ScalarTransform4f().rotate([1, 0, 0], 90.0)},
        "baseplate": plate,
    }
    for i, L in enumerate(spec["lights"]):
        scene[f"light_{i}"] = _light_dict(L)
    clean = clean_metal_bsdf(metal)
    chunks = []
    for i, ch in enumerate(spec["chunks"]):
        mat = ch["material"]
        if mat["kind"] == "clean":
            b = clean
        elif mat["kind"] == "texdefect":
            b = texdefect_bsdf(clean, metal, spec["texdefects"][mat["tex"]])
        else:
            b = geom_bsdf(metal, mat)
        scene[f"part_{i}"] = _build_mi_mesh(f"part_{i}", ch["verts"], ch["faces"], normals=ch["normals"], uvs=ch["uvs"], bsdf=b)
        chunks.append(ch)
    for j, d in enumerate(spec.get("distractors", [])):
        scene[f"dis_{j}"] = _build_mi_mesh(f"dis_{j}", d["verts"], d["faces"], normals=d["normals"], uvs=d["uvs"], bsdf=distractor_bsdf(d["mat"]))
        nf = len(d["faces"])
        chunks.append({"verts": d["verts"], "faces": d["faces"], "uvs": d["uvs"], "face_label": np.zeros(nf, np.uint8),
                       "face_inst": np.zeros(nf, np.uint8), "face_tex": np.full(nf, -1, np.int16), "face_aux": np.full(nf, d["aux"], np.uint8)})
    sc = mi.load_dict(scene)
    hdr = np.array(mi.render(sc, seed=int(spec["seed"]) % 1_000_000), dtype=np.float32)
    t_render = time.perf_counter() - t0
    rays = pixel_rays(sc.sensors()[0], resolution, resolution)
    depth = np.array(sc.ray_intersect(rays).t, dtype=np.float32).reshape(resolution, resolution)
    mask, inst, tstats = exact_truth(rays, chunks, spec["texdefects"], resolution, resolution)
    meta = {"render_s": round(t_render, 3), "gpu_time_s": round(time.perf_counter() - t0, 3), "spp": spp, "integrator": "path",
            "class_pixel_pct": {int(c): round(float((mask == c).mean() * 100), 4) for c in range(6)}, **tstats}
    return hdr, depth, mask, inst, meta
