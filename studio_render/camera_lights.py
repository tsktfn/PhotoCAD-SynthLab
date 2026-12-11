"""AOI camera framing + lighting rigs (CPU, NumPy only -> plain-data light/camera specs).

Camera modes
    full      whole part in frame (fill 0.62-0.92), near top-down (tilt 0-20 deg)
    closeup   6-16 mm field of view centred near a defect / random top point (tilt 0-25 deg)
    oblique   tilted 22-42 deg, whole part in frame (fill 0.6-0.88)
sample_view() draws the framing first so defect sizes can respect the pixel footprint (px_eff_mm).
Light rigs (combined)
    key       v2 rectangular LED panel; 40 % "glare" placement mirrors the camera ray off a surface
              point (often right on a defect) -> blown-out specular bar over the defect
    rim       v2 counter light (65 %)
    ring_bf   bright-field LED ring around the lens (30 %)
    ring_df   low-angle dark-field LED ring around the part (18 %): smooth metal goes dark, defects scatter
All emitters are pushed outside the camera frustum (one-sided rectangles seen from behind render black).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _unit(v):
    v = np.asarray(v, np.float64)
    return v / (np.linalg.norm(v) + 1e-12)


def push_light_out_of_view(pos, aim, cam_origin, fwd, fov_deg, size):
    half_diag = math.radians(fov_deg * 0.5) * 1.42
    n = 0
    for _ in range(14):
        v = pos - cam_origin
        dist = float(np.linalg.norm(v))
        ang = math.acos(float(np.clip(np.dot(v / dist, fwd), -1.0, 1.0)))
        if ang - math.atan2(size * 0.75, dist) > half_diag:
            break
        pos = aim + (pos - aim) * 1.4
        n += 1
    return pos, n


def sample_view(rng: np.random.Generator, lo: np.ndarray, hi: np.ndarray, mode: str) -> dict[str, Any]:
    """Field of view / framing / tilt, drawn BEFORE defects so the recipe knows the pixel footprint."""
    ext = hi - lo
    part_len = float(max(ext[0], ext[1]))
    fov = float(rng.uniform(16.0, 34.0))
    if mode == "closeup":
        view = float(min(rng.uniform(6.0, 16.0), part_len * 1.05))
        tilt = float(rng.uniform(0.0, 25.0))
    elif mode == "oblique":
        view = part_len / float(rng.uniform(0.6, 0.88))
        tilt = float(rng.uniform(22.0, 42.0))
    else:
        mode = "full"
        view = part_len / float(rng.uniform(0.62, 0.92))
        tilt = float(rng.uniform(0.0, 20.0))
    # effective mm per pixel at 1024 px, worst-case foreshortening of a top surface
    px = view / 1024.0 / max(math.cos(math.radians(tilt)), 0.5)
    return {"mode": mode, "fov": fov, "view": view, "tilt": tilt, "px_eff_mm": px}


def sample_camera(rng: np.random.Generator, lo: np.ndarray, hi: np.ndarray, focus_pts: np.ndarray, view_spec: dict[str, Any]) -> dict[str, Any]:
    ext = hi - lo
    part_len = float(max(ext[0], ext[1]))
    centre = 0.5 * (lo + hi)
    if view_spec["mode"] == "closeup" and not len(focus_pts):
        view_spec = sample_view(rng, lo, hi, "full")
    mode, fov, view, tilt = view_spec["mode"], view_spec["fov"], view_spec["view"], view_spec["tilt"]
    half = math.radians(fov * 0.5)
    if mode == "closeup":
        f = focus_pts[int(rng.integers(0, len(focus_pts)))]
        target = f + np.r_[rng.uniform(-0.25, 0.25, 2) * view, 0.0]
        target[2] = f[2]
    elif mode == "oblique":
        target = centre + np.r_[rng.uniform(-0.05, 0.05, 2) * part_len, 0.0]
        target[2] = centre[2] * 0.6
    else:
        target = centre + np.r_[rng.uniform(-0.06, 0.06, 2) * part_len, 0.0]
        target[2] = hi[2] * 0.7
    dist = 0.5 * view / math.tan(half)
    az = float(rng.uniform(0, 360))
    tr, ar = math.radians(tilt), math.radians(az)
    cdir = np.array([math.sin(tr) * math.cos(ar), math.sin(tr) * math.sin(ar), math.cos(tr)])
    origin = target + dist * cdir
    roll = math.radians(float(rng.uniform(0, 360)))
    ref = np.array([0.0, 1.0, 0.0]) if abs(cdir[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    right = _unit(np.cross(ref, cdir))
    up0 = np.cross(cdir, right)
    up = math.cos(roll) * up0 + math.sin(roll) * right
    return {"origin": origin, "target": target, "up": up, "fov": fov, "mode": mode, "tilt_deg": tilt, "azim_deg": az,
            "view_mm": view, "dist_mm": dist, "mm_per_px_1024": view / 1024.0}


def _rect(origin, target, sx, sy, radiance, rot=0.0, kind="rect"):
    return {"kind": kind, "origin": np.asarray(origin, float), "target": np.asarray(target, float), "sx": float(sx), "sy": float(sy),
            "rot_deg": float(rot), "radiance": [float(r) for r in radiance]}


def sample_lights(rng: np.random.Generator, cam: dict[str, Any], lo: np.ndarray, hi: np.ndarray, glare_pts: np.ndarray,
                  finish: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    lights: list[dict[str, Any]] = []
    meta: dict[str, Any] = {}
    origin, target, fov = cam["origin"], cam["target"], cam["fov"]
    fwd = _unit(target - origin)
    centre = 0.5 * (lo + hi)
    rig_r = float(rng.random())
    ring = "ring_df" if rig_r < 0.18 else ("ring_bf" if rig_r < 0.48 else "none")
    meta["ring"] = ring

    # ---- key light (v2 recipe + glare placement) ----
    key_w, key_h = (float(rng.uniform(6, 14)), float(rng.uniform(28, 56))) if rng.random() < 0.65 else (float(rng.uniform(9, 24)),) * 2
    key_dist = float(rng.uniform(95, 160))
    glare = "none"
    aim = np.array([centre[0], centre[1], 0.0])
    if len(glare_pts) and rng.random() < 0.40:
        for P in glare_pts[rng.permutation(len(glare_pts))]:
            d = _unit(P - origin)
            if math.degrees(math.acos(float(np.clip(d @ fwd, -1, 1)))) < fov * 0.4:
                refl = np.array([d[0], d[1], -d[2]])
                kp = P + refl * key_dist
                aim = P
                glare = "defect_or_top"
                break
    if glare == "none":
        el, az = math.radians(float(rng.uniform(22, 70))), math.radians(float(rng.uniform(0, 360)))
        kp = aim + key_dist * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    kp, npush = push_light_out_of_view(kp, aim, origin, fwd, fov, max(key_w, key_h))
    flux = float(rng.uniform(10000, 26000)) * (float(rng.uniform(1.15, 1.6)) if finish == "electroplated" else 1.0)
    if ring == "ring_df":
        flux *= float(rng.uniform(0.08, 0.35))
    p = flux / max(key_w * key_h, 30.0)
    tmp = float(rng.uniform(-0.12, 0.12))
    lights.append(_rect(kp, aim, key_w * 0.5, key_h * 0.5, [p * (1 + tmp), p, p * (1 - tmp)], rot=float(rng.uniform(0, 180)), kind="key"))
    meta.update({"key_glare": glare, "key_pushed": int(npush), "key_flux": round(flux)})

    # ---- rim ----
    if rng.random() < 0.65 and ring != "ring_df":
        el, az = math.radians(float(rng.uniform(20, 56))), math.radians(float(rng.uniform(0, 360)))
        rd = float(rng.uniform(105, 165))
        rp = rd * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        rw, rh = float(rng.uniform(8, 22)), float(rng.uniform(18, 44))
        rp, _ = push_light_out_of_view(rp, np.zeros(3), origin, fwd, fov, max(rw, rh))
        pw = float(rng.uniform(6000, 18000)) / max(rw * rh, 40.0)
        lights.append(_rect(rp, [0, 0, 0], rw * 0.5, rh * 0.5, [pw * (1 - tmp * 0.5), pw, pw * (1 + tmp * 0.5)], kind="rim"))

    # ---- LED rings ----
    if ring != "none":
        n = int(rng.integers(8, 17))
        ew, eh = float(rng.uniform(1.5, 3.5)), float(rng.uniform(4.0, 9.0))
        tot = float(rng.uniform(6000, 16000)) * (1.6 if ring == "ring_df" else 1.0)
        pw = tot / n / max(ew * eh * 4, 8.0)
        ph0 = float(rng.uniform(0, 2 * math.pi))
        if ring == "ring_bf":
            rr = float(rng.uniform(22, 60))
            right = _unit(np.cross(fwd, cam["up"]))
            upv = np.cross(right, fwd)
            for i in range(n):
                a = ph0 + 2 * math.pi * i / n
                pos = origin + rr * (math.cos(a) * right + math.sin(a) * upv) + fwd * float(rng.uniform(0, 8))
                lights.append(_rect(pos, target, ew, eh, [pw] * 3, rot=math.degrees(a), kind="ring"))
            meta["ring_radius_mm"] = round(rr, 1)
        else:
            rr = float(rng.uniform(55, 120))
            el = math.radians(float(rng.uniform(6, 24)))
            for i in range(n):
                a = ph0 + 2 * math.pi * i / n
                pos = np.array([centre[0] + rr * math.cos(el) * math.cos(a), centre[1] + rr * math.cos(el) * math.sin(a), rr * math.sin(el)])
                pos, _ = push_light_out_of_view(pos, np.array([centre[0], centre[1], 0.0]), origin, fwd, fov, eh)
                lights.append(_rect(pos, [centre[0], centre[1], centre[2] * 0.5], ew, eh, [pw] * 3, rot=90.0, kind="ring"))
            meta["ring_radius_mm"] = round(rr, 1)
            meta["ring_elev_deg"] = round(math.degrees(el), 1)
        meta["ring_n"] = n
    return lights, meta
