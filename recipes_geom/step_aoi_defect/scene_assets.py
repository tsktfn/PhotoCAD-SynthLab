"""STEP -> AOI defect recipe: CPU scene-spec builder (pure NumPy; runs in ProcessPool workers).

prepare_aoi_sample(index, seed, overrides) -> spec consumed by studio_render.renderer.render_spec_gpu.

overrides["recipe"] == "v1_1" switches on the v1.1 hard negatives (own RNG streams seed+79 / seed+83, so the
v1 parts of the stream are untouched): good-surface features on the part (good_features.py, class 1) and
background distractors around it (studio_render/distractors_cpu.py, class 0), plus wider hand-held framings.
"""

from __future__ import annotations

import math
import time
from typing import Any

import cv2
import numpy as np

from recipes_geom.step_aoi_defect.base_mesh import CHART_SIGN, list_bases, load_base, posed_copy
from recipes_geom.step_aoi_defect.defects import (
    C_BURR_CHIP, C_DENT_PIT, C_SCRATCH, C_STAIN_BLISTER, TEX_GENERATORS, geom_burr, geom_chip, geom_dent, height_to_normalmap,
    select_patch,
)
from recipes_geom.step_aoi_defect.good_features import GF_GENERATORS, GF_TYPE_P
from recipes_geom.step_aoi_defect.mesh_refine import smooth_normals_from_faces, submesh
from studio_render.backgrounds_cpu import sample_background
from studio_render.camera_lights import sample_camera, sample_lights, sample_view
from studio_render.distractors_cpu import build_distractors, draw_flags
from studio_render.materials_cpu import family_group, sample_metal
from studio_render.textures_aoi import make_workshop_hdr_envmap

P_GOOD = 0.15
N_DEFECT_P = ([1, 2, 3, 4], [0.34, 0.34, 0.2, 0.12])
CLASS_P = {"scratch": 0.30, "dent_pit": 0.26, "burr_chip": 0.22, "stain_blister": 0.22}
SUBTYPE_P = {"scratch": {"scratch": 1.0}, "dent_pit": {"pinhole_pits": 0.55, "dent": 0.45},
             "burr_chip": {"chip": 0.6, "burr": 0.4}, "stain_blister": {"stain": 0.6, "blister": 0.4}}
CAM_P = {"full": 0.36, "closeup": 0.49, "oblique": 0.15}
# max normal deviation (deg) of the surface under a texture defect: no pits / stains / blisters draped over knurls
FLAT_MAX_DEG = {"scratch": 40.0, "pinhole_pits": 24.0, "stain": 24.0, "blister": 24.0}
FLIP_OK = ("step", "cnc_flange_plate", "turned_hub")
# v1.1 hard negatives
P_GF = 0.6  # part carries 1-3 good-surface features
N_GF_P = ([1, 2, 3], [0.55, 0.3, 0.15])
GF_FLAT_DEG = 20.0
GF_OWNER0 = 1000  # face-owner ids of good features (defects use 0..n-1)
P_WIDE = 0.5  # hand-held style wide framing when a full-view scene has distractors
SUBTYPE_CLASS = {"scratch": C_SCRATCH, "pinhole_pits": C_DENT_PIT, "dent": C_DENT_PIT, "chip": C_BURR_CHIP, "burr": C_BURR_CHIP,
                 "stain": C_STAIN_BLISTER, "blister": C_STAIN_BLISTER}


def _choice(rng, d: dict[str, float]) -> str:
    k = list(d)
    p = np.array([d[x] for x in k], np.float64)
    return str(rng.choice(k, p=p / p.sum()))


def _pick_surface_point(rng, m, top_bias: float = 0.85):
    fn = m.face_normals()
    T = m.V[m.F]
    area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    free = m.FA["o"] < 0
    ok = free & ((fn[:, 2] > 0.5) if rng.random() < top_bias else (fn[:, 2] > -0.15)) & (T[:, :, 2].min(1) > 0.05)
    w = area * ok
    if w.sum() <= 0:
        return None
    f = int(rng.choice(len(w), p=w / w.sum()))
    r1, r2 = rng.random(), rng.random()
    s = math.sqrt(r1)
    b = np.array([1 - s, s * (1 - r2), s * r2])
    c = b @ T[f]
    uv = b @ m.UV[m.F[f]]
    return f, c, uv, fn[f], int(m.FA["g"][f])


def _patch_coverage(m, patch: np.ndarray, u0: np.ndarray, S: float, n: int) -> np.ndarray:
    cov = np.zeros((n, n), np.uint8)
    tri = ((m.UV[m.F[patch]] - u0) / S * n).astype(np.float32)
    pts = np.round(tri * 16).astype(np.int32)  # 4-bit sub-pixel precision
    cv2.fillPoly(cov, list(pts.reshape(-1, 3, 1, 2)), 1, lineType=cv2.LINE_8, shift=4)
    return cov.astype(bool)


def _label_flatness_ok(m, patch: np.ndarray, u0: np.ndarray, S: float, n: int, lab: np.ndarray, max_deg: float) -> tuple[bool, float]:
    """Fraction of label texels lying on faces tilted > max_deg from their mean normal must stay < 4 %."""
    F = m.F[patch]
    T = m.V[F]
    cr = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    fn = cr / (np.linalg.norm(cr, axis=1, keepdims=True) + 1e-12)
    idmap = np.full((n, n), -1, np.int32)
    pts = np.round(((m.UV[F] - u0) / S * n).astype(np.float32) * 16).astype(np.int32).reshape(-1, 3, 1, 2)
    for j in range(len(F)):
        cv2.fillPoly(idmap, [pts[j]], int(j), lineType=cv2.LINE_8, shift=4)
    ids = idmap[lab & (idmap >= 0)]
    if len(ids) == 0:
        return False, 1.0
    nn = fn[ids]
    mu = nn.mean(0)
    mu /= np.linalg.norm(mu) + 1e-12
    frac = float((nn @ mu < math.cos(math.radians(max_deg))).mean())
    return frac < 0.04, frac


def _geom_material(rng, kind: str, metal: dict[str, Any]) -> dict[str, Any]:
    if kind == "dent":
        return {"kind": "clean"}
    if kind == "chip":
        if metal["finish"] == "electroplated":  # plating gone -> grey zinc-alloy substrate
            return {"kind": "geom", "eta": [2.12, 2.08, 2.0], "k": [5.35, 5.18, 4.95],
                    "spec": [float(rng.uniform(0.5, 0.75))] * 3, "alpha": float(rng.uniform(0.28, 0.5))}
        return {"kind": "geom", "spec": [c * float(rng.uniform(0.7, 0.9)) for c in metal["spec"]], "alpha": float(rng.uniform(0.25, 0.5))}
    return {"kind": "geom", "spec": [min(1.0, c * float(rng.uniform(0.92, 1.03))) for c in metal["spec"]], "alpha": float(rng.uniform(0.08, 0.25))}


def prepare_aoi_sample(index: int, seed: int, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    ov = overrides or {}
    r_base = np.random.default_rng(seed + 11)
    r_def = np.random.default_rng(seed + 23)
    r_mat = np.random.default_rng(seed + 37)
    r_bg = np.random.default_rng(seed + 41)
    r_cam = np.random.default_rng(seed + 53)
    r_lit = np.random.default_rng(seed + 67)
    v11 = ov.get("recipe") == "v1_1"
    r_dis = np.random.default_rng(seed + 79)
    r_gf = np.random.default_rng(seed + 83)

    bases = list_bases()
    steps = [b["name"] for b in bases if b.get("kind") == "step"]
    procs = [b["name"] for b in bases if b.get("kind") != "step"]
    name = ov.get("base") or (str(r_base.choice(steps)) if r_base.random() < 0.5 else str(r_base.choice(procs)))
    bm = load_base(name)
    fam = str(bm.meta.get("family", "step"))
    flip = bool(any(fam.startswith(k) or bm.kind == k for k in FLIP_OK) and r_base.random() < 0.2)
    scale = 1.0 if bm.kind == "step" else float(r_base.uniform(0.8, 1.2))
    yaw = float(r_base.uniform(0, 360))
    m, _, rim = posed_copy(bm, yaw, flip, scale)
    metal = sample_metal(r_mat, family_group(bm.meta))

    good_draw = r_def.random() < P_GOOD  # always drawn: keeps the stream identical with / without overrides
    good = False if "defects" in ov else bool(ov.get("good", good_draw))

    # framing first: defect sizes respect the pixel footprint of the camera that will look at them
    lo0, hi0 = m.V.min(0), m.V.max(0)
    cam_mode = str(ov.get("cam_mode") or _choice(r_cam, CAM_P))
    view = sample_view(r_cam, lo0, hi0, cam_mode)
    dflags: dict[str, bool] = {}
    if v11:
        dflags = {k: (k in ov["distractors"]) for k in ("fabric", "chain", "fingers", "tape", "block")} if "distractors" in ov else draw_flags(r_dis)
        wide_draw = r_dis.random() < P_WIDE
        if view["mode"] == "full" and any(dflags.values()) and bool(ov.get("wide", wide_draw)):
            part_len0 = float(max(hi0[0] - lo0[0], hi0[1] - lo0[1]))
            view["view"] = part_len0 / float(r_dis.uniform(0.36, 0.62))
            view["px_eff_mm"] = view["view"] / 1024.0 / max(math.cos(math.radians(view["tilt"])), 0.5)
            view["wide"] = True
    px = float(view["px_eff_mm"])
    if good:
        wanted: list[str] = []
    elif "defects" in ov:
        wanted = list(ov["defects"])
    else:
        n_def = int(r_def.choice(N_DEFECT_P[0], p=N_DEFECT_P[1]))
        wanted = [_choice(r_def, SUBTYPE_P[_choice(r_def, CLASS_P)]) for _ in range(n_def)]

    placed: list[dict[str, Any]] = []
    texdefs: list[dict[str, Any]] = []
    rim_ok = (rim["n"][:, 2] > -0.2) & (np.minimum(rim["p0"][:, 2], rim["p1"][:, 2]) > 0.12)
    rim_w = rim["w"] * rim_ok
    failures = 0
    for kind in wanted:
        owner = len(placed)
        rec = None
        for _attempt in range(14):
            if kind in TEX_GENERATORS:
                pt = _pick_surface_point(r_def, m)
                if pt is None:
                    break
                f, c, uv, nrm, g = pt
                td = TEX_GENERATORS[kind](r_def, metal, px)
                if any(np.linalg.norm(c - p["center"]) < td["radius_mm"] + p["radius_mm"] + 0.3 for p in placed):
                    continue
                S, n = td["S"], td["n"]
                u0 = uv - S / 2
                m.refine(c, S * 0.72, min(0.35, S / 8))
                patch = select_patch(m, c, g, u0, S, margin=min(0.25, 0.06 * S))
                if patch is None or len(patch) < 3:
                    continue
                cov = _patch_coverage(m, patch, u0, S, n)
                lab = td["label"]
                lab_tot = int(lab.sum())
                vis = int((lab & cov).sum())
                if lab_tot == 0 or vis < 0.6 * lab_tot:
                    continue
                flat_ok, tilt_frac = _label_flatness_ok(m, patch, u0, S, n, lab, FLAT_MAX_DEG[kind])
                if not flat_ok:
                    continue
                m.FA["o"][patch] = owner
                has_dark = bool(td["dark"].max() > 0.02)
                texdefs.append({
                    "u0": float(u0[0]), "v0": float(u0[1]), "S": float(S), "n": int(n), "inst": owner + 1,
                    "label_raster": (lab.astype(np.uint8) * td["cls"]), "normal": height_to_normalmap(td["height"], td["tau"], int(CHART_SIGN[g])),
                    "w": td["w"].astype(np.float32), "dark": td["dark"].astype(np.float32), "has_dark": has_dark,
                    "alpha_const": float(td["alpha"].flat[0]), "spec_mul": float(td["spec_mul"]), "spec_rgb": td.get("spec_rgb"),
                    "dark_rgb": td["dark_rgb"], "film_alpha": float(r_def.uniform(0.2, 0.5)),
                })
                rec = {"type": kind, "cls": int(td["cls"]), "center": c, "radius_mm": float(td["radius_mm"]), "tex": len(texdefs) - 1,
                       "chart": g, "label_area_mm2": round(vis * td["tau"] ** 2, 4), "meta": td["meta"]}
                break
            if kind == "dent":
                pt = _pick_surface_point(r_def, m, top_bias=0.9)
                if pt is None:
                    break
                f, c, uv, nrm, g = pt
                if any(np.linalg.norm(c - p["center"]) < 1.9 + p["radius_mm"] for p in placed):
                    continue
                out = geom_dent(r_def, m, c, nrm, owner, px)
            else:
                if rim_w.sum() <= 0:
                    break
                e = int(r_def.choice(len(rim_w), p=rim_w / rim_w.sum()))
                u = float(r_def.uniform(0.15, 0.85))
                c = rim["p0"][e] + u * (rim["p1"][e] - rim["p0"][e])
                t = rim["p1"][e] - rim["p0"][e]
                t /= np.linalg.norm(t) + 1e-12
                if any(np.linalg.norm(c - p["center"]) < 1.6 + p["radius_mm"] for p in placed):
                    continue
                out = (geom_chip if kind == "chip" else geom_burr)(r_def, m, c, rim["n"][e], t, owner, px)
            if out is None:
                continue
            rec = {"type": kind, "cls": int(out["cls"]), "center": c, "radius_mm": float(out["radius_mm"]), "tex": -1,
                   "n_faces": out["n_faces"], "meta": out["meta"], "material": _geom_material(r_def, kind, metal)}
            break
        if rec is None:
            failures += 1
            continue
        placed.append(rec)

    # ---- v1.1: good-surface features (engraving / laser mark / frosted / ejector / tool marks), class 1 ----
    gfeats: list[dict[str, Any]] = []
    if v11:
        gf_req = ov.get("good_features")
        if gf_req is None:
            gf_req = ([] if r_gf.random() >= P_GF else
                      [_choice(r_gf, GF_TYPE_P[family_group(bm.meta)]) for _ in range(int(r_gf.choice(N_GF_P[0], p=N_GF_P[1])))])
        ext_xy = sorted([float(hi0[0] - lo0[0]), float(hi0[1] - lo0[1])], reverse=True)
        for kind in gf_req:
            for _attempt in range(18):
                pt = _pick_surface_point(r_gf, m, top_bias=0.92)
                if pt is None:
                    break
                f, c, uv, nrm, g = pt
                shrink = 1.0 if _attempt < 5 else (0.65 if _attempt < 11 else 0.4)  # narrow parts: retry with smaller markings
                td = GF_GENERATORS[kind](r_gf, metal, px, (ext_xy[0] * shrink, ext_xy[1] * shrink))
                if any(np.linalg.norm(c - p["center"]) < td["radius_mm"] + p["radius_mm"] + 0.2 for p in placed + gfeats):
                    continue
                S, n = td["S"], td["n"]
                u0 = uv - S / 2
                m.refine(c, S * 0.72, min(0.35, S / 8))
                patch = select_patch(m, c, g, u0, S, margin=min(0.25, 0.06 * S))
                if patch is None or len(patch) < 3:
                    continue
                cov = _patch_coverage(m, patch, u0, S, n)
                foot = td["foot"]
                tot = int(foot.sum())
                if tot == 0 or int((foot & cov).sum()) < 0.93 * tot:
                    continue
                flat_ok, _ = _label_flatness_ok(m, patch, u0, S, n, foot, GF_FLAT_DEG)
                if not flat_ok:
                    continue
                owner = GF_OWNER0 + len(gfeats)
                m.FA["o"][patch] = owner
                texdefs.append({
                    "u0": float(u0[0]), "v0": float(u0[1]), "S": float(S), "n": int(n), "inst": 0,
                    "label_raster": np.zeros((n, n), np.uint8), "aux_raster": foot.astype(np.uint8) * np.uint8(td["aux"]),
                    "normal": height_to_normalmap(td["height"], td["tau"], int(CHART_SIGN[g])),
                    "w": td["w"], "dark": td["dark"], "has_dark": bool(td["dark"].max() > 0.02),
                    "alpha_const": float(td["alpha"].flat[0]), "spec_mul": float(td["spec_mul"]), "spec_rgb": None,
                    "dark_rgb": td["dark_rgb"], "film_alpha": float(r_gf.uniform(0.2, 0.5)),
                })
                gfeats.append({"type": kind, "center": c, "radius_mm": float(td["radius_mm"]), "tex": len(texdefs) - 1, "owner": owner,
                               "meta": td["meta"]})
                break

    # ---- assemble render / truth chunks ----
    chunks: list[dict[str, Any]] = []

    def _add(face_idx: np.ndarray, material: dict[str, Any], label: int | None, inst: int, tex: int, own_normals: bool):
        V, N, UV, F = submesh(m.V, m.N, m.UV, m.F[face_idx])
        if own_normals:
            N = smooth_normals_from_faces(V, F, N)
        nf = len(F)
        chunks.append({
            "verts": V.astype(np.float32), "normals": N.astype(np.float32), "uvs": UV.astype(np.float32), "faces": F.astype(np.uint32),
            "face_label": (m.FA["l"][face_idx].astype(np.uint8) if label is None else np.full(nf, label, np.uint8)),
            "face_inst": np.full(nf, inst, np.uint8), "face_tex": np.full(nf, tex, np.int16), "material": material,
        })

    own = m.FA["o"]
    _add(np.nonzero(own < 0)[0], {"kind": "clean"}, 1, 0, -1, False)
    for k, p in enumerate(placed):
        idx = np.nonzero(own == k)[0]
        if len(idx) == 0:
            continue
        if p["tex"] >= 0:
            _add(idx, {"kind": "texdefect", "tex": p["tex"]}, 1, k + 1, p["tex"], False)
        else:
            _add(idx, p["material"], None, k + 1, -1, p["type"] == "chip")
    for q in gfeats:
        idx = np.nonzero(own == q["owner"])[0]
        if len(idx):
            _add(idx, {"kind": "texdefect", "tex": q["tex"]}, 1, 0, q["tex"], False)

    lo, hi = m.V.min(0), m.V.max(0)
    focus = np.array([p["center"] for p in placed]) if placed else np.zeros((0, 3))
    if len(focus) == 0:
        tops = [_pick_surface_point(r_cam, m) for _ in range(3)]
        focus = np.array([t_[1] for t_ in tops if t_ is not None]).reshape(-1, 3)
    if gfeats and (not placed or r_gf.random() < 0.3):  # v1.1: close-ups of legitimate markings too
        gf_c = np.array([q["center"] for q in gfeats])
        focus = gf_c if not placed else np.concatenate([focus, gf_c])
    cam = sample_camera(r_cam, lo, hi, focus, view)
    glare_pts = np.concatenate([focus, np.array([t_[1] for t_ in (_pick_surface_point(r_lit, m) for _ in range(2)) if t_ is not None]).reshape(-1, 3)])
    lights, lmeta = sample_lights(r_lit, cam, lo, hi, glare_pts, metal["finish"])
    bg, bg_meta = sample_background(r_bg, ov.get("bg_kind"))
    env_hdr, env_meta = make_workshop_hdr_envmap(r_lit, width=512, height=256)
    distractors: list[dict[str, Any]] = []
    dmeta: dict[str, Any] = {}
    if v11 and any(dflags.values()):
        part_len = float(max(hi[0] - lo[0], hi[1] - lo[1]))
        distractors, dmeta, base_z = build_distractors(r_dis, dflags, m.V[:, :2], float(hi[2]), cam, float(view["view"]), part_len)
        if base_z != 0.0:
            bg["base_z"] = float(base_z)

    meta = {
        "index": index, "seed": seed, "base": name, "base_kind": bm.kind, "base_family": fam, "pose": {"yaw": round(yaw, 1), "flip": flip, "scale": round(scale, 3)},
        "alloy": metal["alloy"], "finish": metal["finish"], "good": bool(good or not placed), "requested": wanted, "placement_failures": failures,
        "defects": [{"inst": k + 1, "type": p["type"], "cls": p["cls"], "center_mm": [round(float(x), 3) for x in p["center"]],
                     "radius_mm": round(p["radius_mm"], 3), **({"label_area_mm2": p["label_area_mm2"]} if "label_area_mm2" in p else {}),
                     **({"n_faces": p["n_faces"]} if "n_faces" in p else {}), "meta": p["meta"]} for k, p in enumerate(placed)],
        "camera": {**{k: (round(v, 3) if isinstance(v, float) else v) for k, v in cam.items() if k in ("mode", "tilt_deg", "azim_deg", "fov", "view_mm", "mm_per_px_1024")},
                   "px_eff_mm_for_sizing": round(px, 4)},
        "lights": lmeta, **bg_meta, **env_meta, "n_tris": int(len(m.F)),
    }
    if v11:
        meta["recipe"] = "v1_1"
        meta["wide_view"] = bool(view.get("wide", False))
        meta["good_features"] = [{"type": q["type"], "center_mm": [round(float(x), 3) for x in q["center"]], "radius_mm": round(q["radius_mm"], 3),
                                  "meta": q["meta"]} for q in gfeats]
        meta["distractor_flags"] = dflags
        meta["distractors"] = dmeta
        meta["n_distractor_tris"] = int(sum(len(d["faces"]) for d in distractors))
    return {
        "seed": seed, "index": index, "metal": metal, "camera": cam, "lights": lights, "background": bg,
        "env": {"hdr": env_hdr, "scale": float(r_lit.uniform(0.75, 1.35)), "rot_z": float(r_lit.uniform(0, 360))},
        "chunks": chunks, "texdefects": texdefs, "distractors": distractors, "meta": meta, "cpu_prep_s": round(time.perf_counter() - t0, 3),
        "force_harsh_glare": bool(lmeta.get("key_glare") != "none"),
    }
