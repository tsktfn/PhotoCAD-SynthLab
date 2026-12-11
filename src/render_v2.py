"""SynthLab v2 GPU 0 renderer: v1 physical metal pipeline + tape / fixtures / natural tabletops.

- Mitsuba 3 cuda_ad_rgb (BSD-3), OptiX on GPU 0 only (CUDA_VISIBLE_DEVICES=0).
- Integrator: ``volpath`` so clear tape (thindielectric, a null-transmission BSDF) passes
  shadow rays with Fresnel attenuation instead of casting fake black shadows (path tracer
  would block NEE behind the tape and produce fireflies).
- Exact semantic mask by primary-ray casting against part + opaque occluders:
    * part faces -> 1/3/4, see-through apertures -> 2 (v1 rule)
    * fixtures / rings / sliders / fabric folds occlude everything behind them -> 0
    * transparent tape never changes labels (what you see through it keeps its class)
- Auxiliary uint8 bit-map per pixel (for hard-negative metrics only, never a training label):
    1 = tape over background, 2 = fixture/ring/slider, 4 = natural tabletop (wood/fabric/bench),
    8 = tape over part, 16 = pixel of the v2 small tail slot (class 2)
"""

from __future__ import annotations

from src.gpu_guard import enforce_gpu0

enforce_gpu0()

import math
import time
from typing import Any

import drjit as dr
import mitsuba as mi
import numpy as np

from src.gen_mesh import SEM_BACKGROUND, SEM_SEE_THROUGH_HOLE, ApertureDisk, GeneratedPart
from src.render_scene import _build_mi_mesh, _make_baseplate_mesh, init_mitsuba_gpu0

AUX_TAPE_BG = 1
AUX_DISTRACTOR = 2
AUX_NATURAL_BG = 4
AUX_TAPE_FG = 8
AUX_SMALL_HOLE = 16

_FACE_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _grid_faces(nu: int, nv: int) -> np.ndarray:
    key = (nu, nv)
    if key not in _FACE_CACHE:
        I, J = np.meshgrid(np.arange(nu - 1), np.arange(nv - 1), indexing="ij")
        a = I * nv + J
        b = (I + 1) * nv + J
        c = (I + 1) * nv + J + 1
        d = I * nv + J + 1
        _FACE_CACHE[key] = np.concatenate(
            [np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)]
        ).astype(np.uint32)
    return _FACE_CACHE[key]


def _bmp(arr: np.ndarray, to_uv: Any = None, clamp: bool = False) -> dict[str, Any]:
    d: dict[str, Any] = {"type": "bitmap", "bitmap": mi.Bitmap(np.ascontiguousarray(arr, dtype=np.float32)), "raw": True}
    if to_uv is not None:
        d["to_uv"] = to_uv
    if clamp:
        d["wrap_mode"] = "clamp"
    return d


def _part_bsdfs(assets: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    """Identical material recipe to v1 render_prepared_gpu_only."""
    eta_j, k_j, spec_j = assets["eta_j"], assets["k_j"], assets["spec_j"]
    uv_metal_scale = float(rng.uniform(1.0 / 18.0, 1.0 / 10.0))
    uv_metal_tf = mi.ScalarTransform4f().scale([uv_metal_scale, uv_metal_scale, 1.0])
    uv_edm_scale = float(rng.uniform(1.0 / 9.0, 1.0 / 5.5))
    uv_edm_tf = mi.ScalarTransform4f().scale([uv_edm_scale, uv_edm_scale, 1.0])

    body = mi.load_dict({
        "type": "bumpmap", "texture": _bmp(assets["bump_map"], uv_metal_tf), "scale": assets["bump_scale_body"],
        "bsdf": {"type": "roughconductor", "distribution": "ggx",
                 "eta": {"type": "rgb", "value": eta_j}, "k": {"type": "rgb", "value": k_j},
                 "specular_reflectance": {"type": "rgb", "value": spec_j},
                 "alpha_u": _bmp(assets["alpha_u_map"], uv_metal_tf), "alpha_v": _bmp(assets["alpha_v_map"], uv_metal_tf)},
    })
    hole_tint = float(rng.uniform(0.50, 0.80))
    hole_wall = mi.load_dict({
        "type": "roughconductor", "distribution": "ggx",
        "eta": {"type": "rgb", "value": eta_j}, "k": {"type": "rgb", "value": k_j},
        "specular_reflectance": {"type": "rgb", "value": [c * hole_tint for c in spec_j]},
        "alpha": float(rng.uniform(0.20, 0.38)),
    })
    bm = float(rng.uniform(0.75, 1.15))
    bevel = mi.load_dict({
        "type": "bumpmap", "texture": _bmp(assets["bump_map"], uv_metal_tf), "scale": assets["bump_scale_bevel"],
        "bsdf": {"type": "roughconductor", "distribution": "ggx",
                 "eta": {"type": "rgb", "value": eta_j}, "k": {"type": "rgb", "value": k_j},
                 "specular_reflectance": {"type": "rgb", "value": spec_j},
                 "alpha_u": _bmp(np.clip(assets["alpha_u_map"] * bm, 0.035, 0.45), uv_metal_tf),
                 "alpha_v": _bmp(np.clip(assets["alpha_v_map"] * bm, 0.035, 0.45), uv_metal_tf)},
    })
    ft = float(rng.uniform(0.74, 0.92))
    frosted = mi.load_dict({
        "type": "normalmap", "normalmap": _bmp(assets["edm_nmap"], uv_edm_tf),
        "bsdf": {"type": "roughconductor", "distribution": "ggx",
                 "eta": {"type": "rgb", "value": eta_j}, "k": {"type": "rgb", "value": k_j},
                 "specular_reflectance": {"type": "rgb", "value": [c * ft for c in spec_j]},
                 "alpha": _bmp(assets["edm_rmap"], uv_edm_tf)},
    })
    return {"metal_body": body, "hole_wall": hole_wall, "rail_bevel_slope": bevel, "frosted_recess": frosted}


def _background_bsdf(bg: dict[str, Any], rng: np.random.Generator) -> Any:
    kind = bg["kind"]
    if kind in ("board", "board_bright"):
        return mi.load_dict({"type": "roughplastic", "distribution": "ggx", "alpha": float(bg["board_roughness"]),
                             "int_ior": 1.49, "diffuse_reflectance": _bmp(bg["board_tex"])})
    if kind == "wood":
        return mi.load_dict({
            "type": "bumpmap", "texture": _bmp(bg["wood_bump"]), "scale": float(rng.uniform(0.03, 0.08)),
            "bsdf": {"type": "roughplastic", "distribution": "ggx", "alpha": float(bg["wood_alpha"]),
                     "int_ior": float(rng.uniform(1.48, 1.56)), "diffuse_reflectance": _bmp(bg["wood_albedo"])},
        })
    if kind == "bench":
        maps, bm = bg["bench_maps"], bg["bench_meta"]
        if bm["bench_kind"] == "bare_steel":
            inner = {"type": "roughconductor", "distribution": "ggx",
                     "eta": {"type": "rgb", "value": [2.87, 2.91, 2.57]}, "k": {"type": "rgb", "value": [3.18, 2.95, 2.75]},
                     "specular_reflectance": _bmp(maps["spec"]), "alpha": _bmp(maps["alpha"])}
        else:
            inner = {"type": "roughplastic", "distribution": "ggx", "alpha": float(bm["bench_alpha"]),
                     "int_ior": 1.5, "diffuse_reflectance": _bmp(maps["albedo"])}
        return mi.load_dict({"type": "bumpmap", "texture": _bmp(maps["bump"]), "scale": float(rng.uniform(0.03, 0.08)), "bsdf": inner})
    # fabric: the base table under the full sheet is essentially hidden
    return mi.load_dict({"type": "diffuse", "reflectance": {"type": "rgb", "value": bg.get("base_color", [0.1, 0.1, 0.1])}})


def _fabric_bsdf(tile: dict[str, Any], rng: np.random.Generator) -> Any:
    if rng.random() < 0.5:
        inner: dict[str, Any] = {"type": "diffuse", "reflectance": _bmp(tile["albedo"])}
    else:
        inner = {"type": "roughplastic", "distribution": "beckmann", "alpha": float(rng.uniform(0.35, 0.6)),
                 "int_ior": 1.46, "diffuse_reflectance": _bmp(tile["albedo"])}
    return mi.load_dict({"type": "bumpmap", "texture": _bmp(tile["bump"]), "scale": float(rng.uniform(0.02, 0.06)), "bsdf": inner})


def _tape_bsdf(tp: dict[str, Any]) -> Any:
    # NOTE: no normalmap/bumpmap wrapper here: they break thindielectric null transmission (verified).
    return mi.load_dict({
        "type": "blendbsdf",
        "weight": _bmp(tp["haze"], clamp=True),
        "bsdf_0": {"type": "thindielectric", "int_ior": float(tp["eta"]),
                   "specular_transmittance": {"type": "rgb", "value": tp["tint"]}},
        "bsdf_1": {"type": "twosided", "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [tp["milky"]] * 3}}},
    })


def _push_light_out_of_view(pos: np.ndarray, aim: np.ndarray, cam_origin: np.ndarray, fwd: np.ndarray,
                            fov_deg: float, size: float) -> tuple[np.ndarray, int]:
    """Slide an area light away from its aim point until it (incl. its extent) is outside the camera frustum.

    One-sided rectangle emitters seen from behind render as black slabs; v2 wide shots exposed this.
    """
    half_diag = math.radians(fov_deg * 0.5) * 1.42
    n_push = 0
    for _ in range(12):
        v = pos - cam_origin
        dist = float(np.linalg.norm(v))
        ang = math.acos(float(np.clip(np.dot(v / dist, fwd), -1.0, 1.0)))
        if ang - math.atan2(size * 0.75, dist) > half_diag:
            break
        pos = aim + (pos - aim) * 1.4
        n_push += 1
    return pos, n_push


def _sample_camera(part: GeneratedPart, framing_mode: str, rng: np.random.Generator):
    part_len = float(max(part.bbox_max[0] - part.bbox_min[0], part.bbox_max[1] - part.bbox_min[1]))
    part_center = 0.5 * (part.bbox_min + part.bbox_max)
    fov_deg = float(rng.uniform(24.0, 40.0))
    half_fov = math.radians(fov_deg * 0.5)

    if framing_mode == "macro_aligned":
        tilt_deg = float(rng.uniform(0.8, 14.0))
        cam_azim_deg = float(rng.uniform(0.0, 360.0))
        fill = float(rng.uniform(0.68, 0.85))
        jitter = part_len * float(rng.uniform(0.0, 0.032))
        tz = 0.55
    elif framing_mode == "oblique_free":
        tilt_deg = float(rng.uniform(20.0, 40.0))
        cam_azim_deg = float(rng.uniform(0.0, 360.0))
        fill = float(rng.uniform(0.62, 0.80))
        jitter = part_len * float(rng.uniform(0.0, 0.045))
        tz = 0.50
    else:  # wide_context: more cluttered background in frame, part smaller & off-centre
        tilt_deg = float(rng.uniform(0.8, 32.0))
        cam_azim_deg = float(rng.uniform(0.0, 360.0))
        fill = float(rng.uniform(0.30, 0.55))
        jitter = part_len * float(rng.uniform(0.0, 0.35))
        tz = 0.50
    cam_dist = (0.5 * part_len / fill) / math.tan(half_fov)
    j_ang = float(rng.uniform(0.0, 2 * math.pi))
    target = np.array([part_center[0] + jitter * math.cos(j_ang), part_center[1] + jitter * math.sin(j_ang),
                       part_center[2] * tz], dtype=np.float64)
    tr, ar = math.radians(tilt_deg), math.radians(cam_azim_deg)
    cam_dir = np.array([math.sin(tr) * math.cos(ar), math.sin(tr) * math.sin(ar), math.cos(tr)], dtype=np.float64)
    cam_origin = target + cam_dist * cam_dir

    if framing_mode == "macro_aligned":
        align_axis = int(rng.choice([0, 1, 2, 3], p=[0.35, 0.35, 0.15, 0.15]))
        u0 = [np.array([1.0, 0, 0]), np.array([-1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, -1.0, 0])][align_axis]
        u_o = u0 - np.dot(u0, cam_dir) * cam_dir
        u_o /= np.linalg.norm(u_o) + 1e-8
        r_o = np.cross(cam_dir, u_o)
        r_o /= np.linalg.norm(r_o) + 1e-8
        jr = math.radians(float(rng.uniform(-8.5, 8.5)))
        cam_up = math.cos(jr) * u_o + math.sin(jr) * r_o
    else:
        roll = math.radians(float(rng.uniform(0.0, 360.0)))
        ref_up = np.array([0.0, 1.0, 0.0]) if abs(cam_dir[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        right_v = np.cross(ref_up, cam_dir)
        right_v /= np.linalg.norm(right_v)
        up_v = np.cross(cam_dir, right_v)
        cam_up = math.cos(roll) * up_v + math.sin(roll) * right_v
    return fov_deg, tilt_deg, cam_azim_deg, target, cam_origin, cam_up


def _build_occluder_scene_parts(assets: dict[str, Any]) -> list[tuple[np.ndarray, np.ndarray, int, int]]:
    """(verts, faces, label, aux_code) chunks for the exact semantic scene."""
    part: GeneratedPart = assets["part"]
    chunks = [(sm.vertices, sm.faces, int(sm.semantic_id), 0) for sm in part.submeshes]
    for d in assets["distractors"]:
        chunks.append((d["verts"], d["faces"], SEM_BACKGROUND, AUX_DISTRACTOR))
    for L in assets["fabric_layers"]:
        chunks.append((L["verts"], _grid_faces(L["nu"], L["nv"]), SEM_BACKGROUND, AUX_NATURAL_BG))
    return chunks


def render_v2_gpu(
    assets: dict[str, Any],
    resolution: int = 1024,
    spp: int = 128,
    max_depth: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Returns (hdr, depth, mask_u8, aux_u8, meta_partial)."""
    init_mitsuba_gpu0()
    t0 = time.perf_counter()
    seed: int = assets["seed"]
    part: GeneratedPart = assets["part"]
    rng = np.random.default_rng(seed + 19381)

    bsdf_map = _part_bsdfs(assets, rng)
    fov_deg, tilt_deg, cam_azim_deg, target, cam_origin, cam_up = _sample_camera(part, assets["framing_mode"], rng)

    sensor_dict = {
        "type": "perspective", "fov": fov_deg,
        "to_world": mi.ScalarTransform4f().look_at(origin=cam_origin.tolist(), target=target.tolist(), up=cam_up.tolist()),
        "film": {"type": "hdrfilm", "width": resolution, "height": resolution, "rfilter": {"type": "gaussian", "stddev": 0.45}},
        "sampler": {"type": "independent", "sample_count": spp},
    }

    # ---------------- lights ----------------
    force_harsh_glare = assets["force_harsh_glare"]
    finish_type = assets["finish_type"]
    key_elev_deg = float(rng.uniform(22.0, 70.0))
    if force_harsh_glare:
        key_azim_deg = (cam_azim_deg + 180.0 + float(rng.uniform(-35.0, 35.0))) % 360.0
        key_elev_deg = float(np.clip(90.0 - tilt_deg + rng.uniform(-18.0, 12.0), 26.0, 76.0))
    else:
        key_azim_deg = float(rng.uniform(0.0, 360.0))
    key_dist = float(rng.uniform(95.0, 160.0))
    if float(rng.random()) < 0.65:
        key_w, key_h = float(rng.uniform(6.0, 14.0)), float(rng.uniform(28.0, 56.0))
    else:
        key_w = key_h = float(rng.uniform(9.0, 24.0))
    ke_r, ka_r = math.radians(key_elev_deg), math.radians(key_azim_deg)
    key_pos = np.array([key_dist * math.cos(ke_r) * math.cos(ka_r), key_dist * math.cos(ke_r) * math.sin(ka_r),
                        key_dist * math.sin(ke_r)], dtype=np.float64)
    key_target = np.zeros(3)

    # v2: mirror-placed key light so a specular glare spot lands on the table / inside the small slot
    glare_used = "none"
    gp = assets.get("glare_points")
    if assets.get("glare_mode", "none") != "none" and gp is not None and len(gp) > 0:
        fwd = (target - cam_origin) / np.linalg.norm(target - cam_origin)
        for p2 in gp:
            P = np.array([p2[0], p2[1], 0.0])
            dvec = P - cam_origin
            dvec /= np.linalg.norm(dvec)
            if math.degrees(math.acos(float(np.clip(np.dot(dvec, fwd), -1, 1)))) < fov_deg * 0.5 * 0.80:
                refl = np.array([dvec[0], dvec[1], -dvec[2]])
                key_pos = P + refl * key_dist
                key_target = P
                glare_used = assets["glare_mode"]
                break

    if glare_used == "none":
        vec_ct = target - cam_origin
        vec_ck = key_pos - cam_origin
        if np.dot(vec_ck, vec_ct) > 0:
            proj_t = np.dot(vec_ck, vec_ct) / (np.dot(vec_ct, vec_ct) + 1e-8)
            if 0.0 < proj_t < 1.0 and np.linalg.norm(vec_ck - proj_t * vec_ct) < max(key_w, key_h) * 1.1:
                key_pos = key_pos * 1.65

    fwd_cam = (target - cam_origin) / np.linalg.norm(target - cam_origin)
    key_pos, key_push = _push_light_out_of_view(key_pos, key_target, cam_origin, fwd_cam, fov_deg, max(key_w, key_h))

    key_temp = float(rng.uniform(-0.12, 0.12))
    key_flux = float(rng.uniform(10000.0, 26000.0))
    if force_harsh_glare or finish_type == "electroplated":
        key_flux *= float(rng.uniform(1.15, 1.60))
    key_power = key_flux / max(key_w * key_h, 30.0)
    key_rad = [key_power * (1.0 + key_temp), key_power, key_power * (1.0 - key_temp)]
    up_k = [0.0, 0.0, 1.0] if abs((key_pos - key_target)[2]) / (np.linalg.norm(key_pos - key_target) + 1e-9) < 0.98 else [1.0, 0.0, 0.0]
    key_look = (
        mi.ScalarTransform4f().look_at(origin=key_pos.tolist(), target=key_target.tolist(), up=up_k)
        @ mi.ScalarTransform4f().rotate([0, 0, 1], float(rng.uniform(0, 180)))
        @ mi.ScalarTransform4f().scale([key_w * 0.5, key_h * 0.5, 1.0])
    )

    bg = assets["bg"]
    hs = assets["board_size_mm"] * 0.5
    bz = float(bg["base_z"])
    # v2: extend the tabletop to 1.6 m (UVs continue with 'repeat' wrapping at the same physical scale)
    # so wide-context oblique shots never see past the 260 mm textured board.
    ext = 800.0
    corners = np.array([[-ext, -ext], [ext, -ext], [ext, ext], [-ext, ext]], dtype=np.float32)
    base_plate = _build_mi_mesh(
        "baseplate",
        np.column_stack([corners, np.full(4, bz, dtype=np.float32)]).astype(np.float32),
        np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32),
        normals=np.array([[0, 0, 1]] * 4, dtype=np.float32),
        uvs=((corners + hs) / (2 * hs)).astype(np.float32),
        bsdf=_background_bsdf(bg, rng),
    )

    scene_dict: dict[str, Any] = {
        "type": "scene",
        "integrator": {"type": "volpath", "max_depth": max_depth, "rr_depth": 4},
        "sensor": sensor_dict,
        "envmap": {
            "type": "envmap", "bitmap": mi.Bitmap(assets["env_hdr"]), "scale": float(rng.uniform(0.75, 1.35)),
            "to_world": mi.ScalarTransform4f().rotate([0, 0, 1], float(rng.uniform(0, 360)))
            @ mi.ScalarTransform4f().rotate([1, 0, 0], 90.0),
        },
        "key_light": {"type": "rectangle", "to_world": key_look,
                      "emitter": {"type": "area", "radiance": {"type": "rgb", "value": key_rad}}},
        "baseplate": base_plate,
    }
    if float(rng.random()) < 0.65:
        rim_az = (key_azim_deg + float(rng.uniform(85.0, 230.0))) % 360.0
        rim_el = float(rng.uniform(20.0, 56.0))
        rim_dist = float(rng.uniform(105.0, 165.0))
        rim_w, rim_h = float(rng.uniform(8.0, 22.0)), float(rng.uniform(18.0, 44.0))
        ra_r, re_r = math.radians(rim_az), math.radians(rim_el)
        rim_pos = np.array([rim_dist * math.cos(re_r) * math.cos(ra_r), rim_dist * math.cos(re_r) * math.sin(ra_r), rim_dist * math.sin(re_r)])
        rim_pos = _push_light_out_of_view(rim_pos, np.zeros(3), cam_origin, fwd_cam, fov_deg, max(rim_w, rim_h))[0].tolist()
        rim_pwr = float(rng.uniform(6000.0, 18000.0)) / max(rim_w * rim_h, 40.0)
        rt = -key_temp * 0.5
        scene_dict["rim_light"] = {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().look_at(origin=rim_pos, target=[0.0, 0.0, 0.0], up=[0.0, 0.0, 1.0])
            @ mi.ScalarTransform4f().scale([rim_w * 0.5, rim_h * 0.5, 1.0]),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [rim_pwr * (1 + rt), rim_pwr, rim_pwr * (1 - rt)]}},
        }

    for sm in part.submeshes:
        scene_dict[f"part_{sm.name}"] = _build_mi_mesh(sm.name, sm.vertices, sm.faces, normals=sm.normals, uvs=sm.uvs,
                                                       bsdf=bsdf_map[sm.material_tag])
    if assets["fabric_layers"]:
        fb = _fabric_bsdf(assets["fabric_tile"], rng)
        for i, L in enumerate(assets["fabric_layers"]):
            scene_dict[f"fabric_{i}"] = _build_mi_mesh(f"fabric_{i}", L["verts"], _grid_faces(L["nu"], L["nv"]),
                                                       normals=L["normals"], uvs=L["uvs"], bsdf=fb)
    for i, d in enumerate(assets["distractors"]):
        dbsdf = mi.load_dict({"type": "roughconductor", "distribution": "ggx",
                              "eta": {"type": "rgb", "value": d["eta"]}, "k": {"type": "rgb", "value": d["k"]},
                              "specular_reflectance": {"type": "rgb", "value": d["spec"]}, "alpha": float(d["alpha"])})
        scene_dict[f"distractor_{i}"] = _build_mi_mesh(f"distractor_{i}", d["verts"], d["faces"], normals=d["normals"], bsdf=dbsdf)
    for i, tp in enumerate(assets["tapes"]):
        scene_dict[f"tape_{i}"] = _build_mi_mesh(f"tape_{i}", tp["verts"], _grid_faces(tp["nu"], tp["nv"]),
                                                 normals=tp["normals"], uvs=tp["uvs"], bsdf=_tape_bsdf(tp))

    scene_rgb = mi.load_dict(scene_dict)
    hdr_np = np.array(mi.render(scene_rgb, seed=int(seed % 1_000_000)), dtype=np.float32)
    t_render = time.perf_counter() - t0

    # ---------------- exact semantic + aux masks ----------------
    sensor = scene_rgb.sensors()[0]
    W = H = resolution
    xs = (np.arange(W, dtype=np.float32) + 0.5) / W
    ys = (np.arange(H, dtype=np.float32) + 0.5) / H
    gx, gy = np.meshgrid(xs, ys)
    rays, _ = sensor.sample_ray(0.0, 0.0, mi.Point2f(gx.ravel(), gy.ravel()), mi.Point2f(0.5, 0.5))
    depth_np = np.array(scene_rgb.ray_intersect(rays).t, dtype=np.float32).reshape(H, W)

    chunks = _build_occluder_scene_parts(assets)
    all_v, all_f, f_lab, f_code = [], [], [], []
    off = 0
    for v, f, lab, code in chunks:
        if len(f) == 0:
            continue
        all_v.append(v)
        all_f.append(f.astype(np.uint32) + off)
        f_lab.append(np.full(len(f), lab, dtype=np.uint8))
        f_code.append(np.full(len(f), code, dtype=np.uint8))
        off += len(v)
    face_lab = np.concatenate(f_lab)
    face_code = np.concatenate(f_code)
    scene_sem = mi.load_dict({"type": "scene", "m": _build_mi_mesh("sem_all", np.vstack(all_v), np.vstack(all_f))})
    si = scene_sem.ray_intersect(rays)
    dr.sync_thread()
    hit = np.array(si.is_valid(), dtype=bool)
    prim = np.array(si.prim_index, dtype=np.uint32)
    t_hit = np.array(si.t, dtype=np.float32)
    lab = np.zeros(H * W, dtype=np.uint8)
    code = np.zeros(H * W, dtype=np.uint8)
    lab[hit] = face_lab[prim[hit]]
    code[hit] = face_code[prim[hit]]
    is_occ = hit & (code > 0)
    mask_flat = np.where(is_occ, SEM_BACKGROUND, lab).astype(np.uint8)

    hole_px_id = np.full(H * W, -1, dtype=np.int32)
    if part.hole_top_apertures and part.hole_bot_apertures:
        def _ap(disks: list[ApertureDisk], tag: str):
            dv, df, dh = [], [], []
            o = 0
            for d in disks:
                dv.append(d.vertices)
                df.append(d.faces + o)
                dh.append(np.full(len(d.faces), d.hole_id, dtype=np.int32))
                o += len(d.vertices)
            return mi.load_dict({"type": "scene", "d": _build_mi_mesh(tag, np.vstack(dv), np.vstack(df))}), np.concatenate(dh)

        sc_top, top_ids = _ap(part.hole_top_apertures, "hole_top")
        sc_bot, bot_ids = _ap(part.hole_bot_apertures, "hole_bot")
        si_t = sc_top.ray_intersect(rays)
        si_b = sc_bot.ray_intersect(rays)
        dr.sync_thread()
        h_top = np.array(si_t.is_valid(), dtype=bool)
        h_bot = np.array(si_b.is_valid(), dtype=bool)
        t_bot = np.array(si_b.t, dtype=np.float32)
        cand = h_top & h_bot & ((~hit) | (is_occ & (t_bot <= t_hit + 1e-3)))
        if np.any(cand):
            idx = np.flatnonzero(cand)
            id_t = top_ids[np.array(si_t.prim_index, dtype=np.uint32)[idx]]
            id_b = bot_ids[np.array(si_b.prim_index, dtype=np.uint32)[idx]]
            ok = id_t == id_b
            mask_flat[idx[ok]] = SEM_SEE_THROUGH_HOLE
            hole_px_id[idx[ok]] = id_t[ok]

    aux = np.zeros(H * W, dtype=np.uint8)
    if assets["tapes"]:
        tv, tf, o = [], [], 0
        for tp in assets["tapes"]:
            tv.append(tp["verts"])
            tf.append(_grid_faces(tp["nu"], tp["nv"]) + o)
            o += len(tp["verts"])
        sc_tape = mi.load_dict({"type": "scene", "t": _build_mi_mesh("tape_sem", np.vstack(tv), np.vstack(tf))})
        si_tp = sc_tape.ray_intersect(rays)
        dr.sync_thread()
        h_tp = np.array(si_tp.is_valid(), dtype=bool)
        t_tp = np.array(si_tp.t, dtype=np.float32)
        front = h_tp & ((~hit) | (t_tp < t_hit))
        aux[front & (mask_flat == 0)] |= AUX_TAPE_BG
        aux[front & (mask_flat > 0) & (mask_flat != SEM_SEE_THROUGH_HOLE)] |= AUX_TAPE_FG
    aux[is_occ & (code == AUX_DISTRACTOR) & (mask_flat == 0)] |= AUX_DISTRACTOR
    if assets["v2_flags"]["natural_bg"]:
        aux[(mask_flat == 0) & ((aux & AUX_DISTRACTOR) == 0)] |= AUX_NATURAL_BG
    sh_id = int(part.metadata.get("small_hole_id", -1))
    if sh_id >= 0:
        aux[(mask_flat == SEM_SEE_THROUGH_HOLE) & (hole_px_id == sh_id)] |= AUX_SMALL_HOLE

    mask_u8 = mask_flat.reshape(H, W)
    aux_u8 = aux.reshape(H, W)
    class_pcts = {int(c): round(float((mask_u8 == c).mean() * 100.0), 3) for c in range(5)}
    aux_pcts = {name: round(float(((aux_u8 & bit) > 0).mean() * 100.0), 3)
                for name, bit in [("tape_bg", AUX_TAPE_BG), ("distractor", AUX_DISTRACTOR), ("natural_bg", AUX_NATURAL_BG),
                                  ("tape_fg", AUX_TAPE_FG), ("small_hole", AUX_SMALL_HOLE)]}

    meta_partial = {
        **part.metadata,
        **assets["bg_meta"],
        **assets["env_meta"],
        "part_seed": assets["part_seed"],
        "alloy": assets["alloy_name"],
        "finish_type": finish_type,
        "framing_mode": assets["framing_mode"],
        "force_harsh_glare": force_harsh_glare,
        "glare_used": glare_used,
        "key_light_pushed": int(key_push),
        "cam_tilt_deg": round(tilt_deg, 1),
        "cam_azim_deg": round(cam_azim_deg, 1),
        "cam_fov_deg": round(fov_deg, 1),
        "key_elev_deg": round(key_elev_deg, 1),
        "key_azim_deg": round(key_azim_deg, 1),
        "spp": spp,
        "integrator": "volpath",
        "v2_flags": assets["v2_flags"],
        "tapes": [tp["meta"] for tp in assets["tapes"]],
        "distractors": [d["meta"] for d in assets["distractors"]],
        "render_s": round(t_render, 3),
        "gpu_time_s": round(time.perf_counter() - t0, 4),
        "class_pixel_pct": class_pcts,
        "aux_pixel_pct": aux_pcts,
    }
    return hdr_np, depth_np, mask_u8, aux_u8, meta_partial
