"""Render the blind capture set of the hardware_5families exam (GPU 0 only, inside the gpu0_train heavy lock):

    .venv\\Scripts\\python.exe tools\\gpu0_locked.py --label hw5_render -- benchmarks\\hardware_5families\\render_blind.py

Per truth part (`make_truth.py` output) and its anonymous blind id: three camera poses x two lightings,

    top_front.png / top_back.png            part front face up, camera near the nadir
    oblique_front.png / oblique_back.png    same part pose, camera tilted ~35 deg
    flipped_front.png / flipped_back.png    part turned over (front face down), camera near the nadir

("_back" = backlight shot of the same camera pose) plus `capture_manifest.json` (camera metadata an EXIF block would
give, the board spec and the shot list). The blind folders get nothing else: truth camera poses stay in the truth
area, and the solver never sees the truth part id.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(r"E:\PhotoCAD-SynthLab")
BENCH = ROOT / "benchmarks" / "hardware_5families"
DATA = ROOT / "datasets" / "hardware_5families"
BLIND = DATA / "blind"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BENCH))

import board_texture as BT  # noqa: E402
import samples as SM  # noqa: E402
import scene as SC  # noqa: E402
from src.gpu_guard import assert_inside_synthlab, enforce_gpu0  # noqa: E402

EXPOSURE = {"front": 2.4, "backlight": 0.86}
VIEWS = (("top", "top", False), ("oblique", "top", True), ("flipped", "back", False))


def camera_plan(index: int) -> dict[str, dict]:
    rng = np.random.default_rng(1000 + index)
    x0, y0, w, h = BT.window_page_mm()
    centre = np.array([x0 + 0.5 * w, -(y0 + 0.5 * h), 0.0])

    def tgt():
        return centre + np.array([rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0), 0.0])

    return {"top": SC.camera_pose(tgt(), rng.uniform(1.0, 3.0), rng.uniform(0, 360), rng.uniform(-5.0, 5.0)),
            "oblique": SC.camera_pose(tgt(), rng.uniform(32.0, 38.0), rng.uniform(0, 360), rng.uniform(-4.0, 4.0)),
            "flipped": SC.camera_pose(tgt(), rng.uniform(1.0, 3.0), rng.uniform(0, 360), rng.uniform(-5.0, 5.0))}


def save_png(path: Path, rgb: np.ndarray) -> None:
    from PIL import Image
    path = assert_inside_synthlab(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path, compress_level=4)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma separated truth ids")
    ap.add_argument("--spp", type=int, default=256)
    ap.add_argument("--probe", action="store_true", help="render into the dev folder instead of the blind set")
    args = ap.parse_args()
    enforce_gpu0()
    import drjit as dr
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")

    truth = json.loads((BENCH / "truth" / "truth.json").read_text(encoding="utf-8"))
    albedo, opacity = BT.make_texture(64)
    # Mitsuba's rectangle puts bitmap row 0 on its local -y edge: rows flipped so the page top lands at world +y
    film = {"albedo": albedo[::-1].copy(), "opacity": opacity[::-1].copy(), "extent_mm": BT.EXTENT_MM}

    def build_mesh(name, V, F, normals=None, bsdf=None, emitter=None):
        return SC.make_mesh(mi, dr, name, V, F, normals=normals, bsdf=bsdf, emitter=emitter)

    only = {x for x in args.only.split(",") if x}
    for index, s in enumerate(SM.SAMPLES):
        if only and s["id"] not in only:
            continue
        rec = truth["parts"][s["id"]]
        bid = rec["blind_id"]
        out = (DATA / "_dev" / bid) if args.probe else (BLIND / bid)
        mesh = np.load(DATA / "truth_parts" / s["id"] / "mesh_world.npz")
        eta, k, alpha, tint = SM.MATERIALS[s["material"]]
        cams = camera_plan(index)
        shots = []
        t0 = time.time()
        for view, pose, _ in VIEWS:
            part = {"verts": mesh[f"verts_{pose}"], "normals": mesh[f"normals_{pose}"], "faces": mesh["faces"],
                    "eta": eta, "k": k, "alpha": alpha, "tint": tint}
            for lighting, suffix in (("front", "front"), ("backlight", "back")):
                sc = mi.load_dict(SC.build_scene(mi, build_mesh, cams[view], lighting, part, film, args.spp))
                hdr = np.asarray(mi.render(sc, seed=index * 17 + len(shots)), np.float32)
                rgb = SC.tone_and_noise(hdr, EXPOSURE[lighting], seed=index * 101 + len(shots))
                name = f"{view}_{suffix}.png"
                save_png(out / name, rgb)
                shots.append({"file": name, "pose_group": view, "lighting": lighting})
                del sc
        W, H = SC.IMAGE_WH
        manifest = {
            "schema": "photocad_capture_manifest/1", "sample": bid,
            "board": {"spec": "charuco-a4-v3", "board": "L", "film_thickness_mm": SC.FILM_MM,
                      "note": "film lies on the glass stage; its window is cut out; the part rests on the glass"},
            "camera": {"body": "APS-C 24 MP", "focal_length_mm": SC.FOCAL_MM, "sensor_width_mm": SC.SENSOR_W_MM,
                       "sensor_height_mm": round(SC.SENSOR_W_MM * H / W, 4), "image_size": [W, H],
                       "distortion_declared": "none", "color": "sRGB 8-bit"},
            "shots": shots,
            "protocol": {"top": "part front face up on the glass stage inside the board window, camera near the nadir",
                         "oblique": "same part pose as top, camera tilted about 35 deg",
                         "flipped": "part turned over (front face down) in the window, camera near the nadir",
                         "backlight": "distant diffuse source on the camera axis below the glass (+-8 deg)"},
        }
        (out / "capture_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        cam_truth = assert_inside_synthlab(DATA / "truth_parts" / s["id"] / ("camera_truth_dev.json" if args.probe
                                                                            else "camera_truth.json"))
        cam_truth.write_text(json.dumps({"blind_id": bid, "cameras": cams, "spp": args.spp,
                                         "exposure": EXPOSURE}, indent=2), encoding="utf-8")
        print(f"[render] {s['id']} -> {out.name}: {len(shots)} shots {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
