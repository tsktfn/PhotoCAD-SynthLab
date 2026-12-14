"""Light-table capture scene of the hardware_5families exam (Mitsuba 3, cuda_ad_rgb on GPU 0 only).

World frame: x = page x, y = -page y, z up (mm). The glass stage top is z = 0, the printed board film lies on it
(top at z = `FILM_MM`) with its window cut out; the part rests on the glass inside the window.

Camera: APS-C 24 MP body (23.5 mm sensor, 6000 x 4000) with a 100 mm macro lens, pinhole model (no distortion), about
500 mm from the board. Lighting per shot:
  front      coaxial ring light around the lens + two softboxes + a dim room: metal reflections, shadows, the board
  backlight  only a distant diffuse disk on the camera axis below the glass (subtends +-8 deg, a collimated-backlight
             emulation as on a profile projector): the part reads as a sharp silhouette
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

FILM_MM = 0.10
SENSOR_W_MM = 23.5
FOCAL_MM = 100.0
IMAGE_WH = (6000, 4000)
CAM_DIST_MM = 500.0
BACKLIGHT_DIST_MM = 420.0
BACKLIGHT_RADIUS_MM = 60.0


def fov_x_deg() -> float:
    return math.degrees(2.0 * math.atan(0.5 * SENSOR_W_MM / FOCAL_MM))


def _unit(v) -> np.ndarray:
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v)


def camera_pose(target: np.ndarray, tilt_deg: float, azim_deg: float, roll_deg: float) -> dict[str, Any]:
    """Camera `CAM_DIST_MM` from target, tilted from the nadir by tilt toward azimuth (world xy, deg), image up close
    to world +y (page up) turned by roll."""
    t, a = math.radians(tilt_deg), math.radians(azim_deg)
    back = np.array([math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), math.cos(t)])
    origin = np.asarray(target, np.float64) + CAM_DIST_MM * back
    fwd = -back
    up0 = np.array([0.0, 1.0, 0.0])
    up0 = _unit(up0 - fwd * float(up0 @ fwd))
    right = np.cross(fwd, up0)
    r = math.radians(roll_deg)
    up = _unit(math.cos(r) * up0 + math.sin(r) * right)
    return {"origin": origin.tolist(), "target": list(map(float, target)), "up": up.tolist(), "tilt_deg": tilt_deg,
            "azim_deg": azim_deg, "roll_deg": roll_deg}


def _ring_mesh(mi, r0: float, r1: float, n: int = 96):
    a = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    v = np.concatenate([np.c_[r0 * np.cos(a), r0 * np.sin(a), np.zeros(n)],
                        np.c_[r1 * np.cos(a), r1 * np.sin(a), np.zeros(n)]]).astype(np.float32)
    f = []
    for k in range(n):
        k2 = (k + 1) % n
        f += [[k, n + k, n + k2], [k, n + k2, k2]]
    return v, np.asarray(f, np.uint32)


def _frame_to_world(mi, origin, normal):
    """Transform whose local +z is `normal` (unit), placed at origin."""
    z = _unit(normal)
    x = _unit(np.cross([0.0, 0.0, 1.0], z) if abs(z[2]) < 0.99 else np.cross([1.0, 0.0, 0.0], z))
    y = np.cross(z, x)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, z, origin
    return mi.ScalarTransform4f(M.tolist())


def build_scene(mi, build_mesh, cam: dict, lighting: str, part: dict, film: dict, spp: int) -> Any:
    """part: {"verts","normals","faces","eta","k","alpha","tint"}; film: {"albedo","opacity","extent_mm"}."""
    W, H = IMAGE_WH
    origin = np.asarray(cam["origin"])
    target = np.asarray(cam["target"])
    fwd = _unit(target - origin)
    x0, y0, x1, y1 = film["extent_mm"]
    film_w, film_h = x1 - x0, y1 - y0
    film_centre = [0.5 * (x0 + x1), -0.5 * (y0 + y1), FILM_MM]
    film_tf = mi.ScalarTransform4f().translate(film_centre) @ mi.ScalarTransform4f().scale([0.5 * film_w, 0.5 * film_h, 1.0])
    scene: dict[str, Any] = {
        "type": "scene",
        "integrator": {"type": "path", "max_depth": 10},
        "sensor": {"type": "perspective", "fov": fov_x_deg(), "fov_axis": "x", "near_clip": 10.0, "far_clip": 5000.0,
                   "to_world": mi.ScalarTransform4f().look_at(origin=cam["origin"], target=cam["target"], up=cam["up"]),
                   "sampler": {"type": "independent", "sample_count": int(spp)},
                   "film": {"type": "hdrfilm", "width": W, "height": H, "pixel_format": "rgb",
                            "rfilter": {"type": "gaussian"}}},
        "film": {"type": "rectangle", "to_world": film_tf,
                 "bsdf": {"type": "mask",
                          "opacity": {"type": "bitmap", "data": mi.TensorXf(film["opacity"][..., None]), "raw": True,
                                      "filter_type": "bilinear", "wrap_mode": "clamp"},
                          "bsdf": {"type": "twosided", "bsdf": {"type": "diffuse", "reflectance": {
                              "type": "bitmap", "data": mi.TensorXf(film["albedo"][..., None]), "raw": True,
                              "filter_type": "bilinear", "wrap_mode": "clamp"}}}}},
        "glass": {"type": "rectangle", "to_world": mi.ScalarTransform4f().translate([film_centre[0], film_centre[1], 0.0])
                  @ mi.ScalarTransform4f().scale([160.0, 160.0, 1.0]),
                  "bsdf": {"type": "thindielectric", "int_ior": 1.52, "ext_ior": 1.0}},
    }
    part_bsdf = mi.load_dict({"type": "roughconductor", "distribution": "ggx", "alpha": float(part["alpha"]),
                              "eta": {"type": "rgb", "value": part["eta"]}, "k": {"type": "rgb", "value": part["k"]},
                              "specular_reflectance": {"type": "rgb", "value": part["tint"]}})
    scene["part"] = build_mesh("part", part["verts"], part["faces"], normals=part["normals"], bsdf=part_bsdf)
    if lighting == "front":
        scene["ring"] = ring_emitter_mesh(mi, build_mesh, cam, 0.6)
        az = math.atan2(origin[1] - target[1], origin[0] - target[0])
        for i, (daz, elev, rad) in enumerate(((math.radians(55.0), 50.0, 4.0), (math.radians(-125.0), 58.0, 2.5))):
            e = math.radians(elev)
            d = np.array([math.cos(az + daz) * math.cos(e), math.sin(az + daz) * math.cos(e), math.sin(e)])
            c = target + 360.0 * d
            scene[f"softbox{i}"] = {"type": "rectangle", "to_world": _frame_to_world(mi, c, -d)
                                    @ mi.ScalarTransform4f().scale([80.0, 80.0, 1.0]),
                                    "emitter": {"type": "area", "radiance": {"type": "rgb", "value": rad}}}
        scene["room"] = {"type": "constant", "radiance": {"type": "rgb", "value": 0.03}}
    elif lighting == "backlight":
        c = target + BACKLIGHT_DIST_MM * fwd
        scene["backlight"] = {"type": "disk", "to_world": _frame_to_world(mi, c, -fwd)
                              @ mi.ScalarTransform4f().scale([BACKLIGHT_RADIUS_MM, BACKLIGHT_RADIUS_MM, 1.0]),
                              "emitter": {"type": "area", "radiance": {"type": "rgb", "value": 1.0}}}
    else:
        raise ValueError(lighting)
    return scene


def ring_emitter_mesh(mi, build_mesh, cam: dict, radiance: float):
    """The coaxial ring light: an emitting annulus 4 mm in front of the lens (its inner radius clears the view cone)."""
    origin = np.asarray(cam["origin"])
    fwd = _unit(np.asarray(cam["target"]) - origin)
    rv, rf = _ring_mesh(mi, 26.0, 62.0)
    M = np.asarray(_frame_to_world(mi, origin + 4.0 * fwd, fwd).matrix, np.float64)
    V = (np.c_[rv, np.ones(len(rv))] @ M.T)[:, :3]
    nrm = np.tile(fwd, (len(V), 1))
    black = mi.load_dict({"type": "diffuse", "reflectance": {"type": "rgb", "value": 0.0}})
    emitter = mi.load_dict({"type": "area", "radiance": {"type": "rgb", "value": radiance}})
    return build_mesh("ring", V, rf, normals=nrm, bsdf=black, emitter=emitter)


def make_mesh(mi, dr, name: str, V: np.ndarray, F: np.ndarray, normals: np.ndarray | None = None, bsdf: Any = None,
              emitter: Any = None):
    props = mi.Properties()
    if bsdf is not None:
        props["bsdf"] = bsdf
    if emitter is not None:
        props["emitter"] = emitter
    has_n = normals is not None
    mesh = mi.Mesh(name, vertex_count=int(len(V)), face_count=int(len(F)), props=props, has_vertex_normals=has_n,
                   has_vertex_texcoords=False)
    mp = mi.traverse(mesh)
    mp["vertex_positions"] = dr.ravel(mi.Point3f(np.asarray(V, np.float32).T))
    mp["faces"] = dr.ravel(mi.Vector3u(np.asarray(F, np.uint32).T))
    if has_n:
        mp["vertex_normals"] = dr.ravel(mi.Normal3f(np.asarray(normals, np.float32).T))
    mp.update()
    mesh.initialize()
    return mesh


def tone_and_noise(hdr: np.ndarray, exposure: float, seed: int, full_well: float = 15000.0,
                   read_e: float = 3.0) -> np.ndarray:
    """Linear HDR -> 8-bit sRGB with shot + read noise of a 15 ke- sensor; the sensor clips at full well."""
    rng = np.random.default_rng(seed)
    lin = np.maximum(hdr * exposure, 0.0)
    e = rng.poisson(np.minimum(lin, 4.0) * full_well).astype(np.float64) + rng.normal(0.0, read_e, lin.shape)
    v = np.minimum(np.maximum(e / full_well, 0.0), 1.0)          # sensor saturation and black level: physical limits
    s = np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(v, 1.0 / 2.4) - 0.055)
    return np.round(s * 255.0).astype(np.uint8)
