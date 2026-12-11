"""metal_aoi_defect v1 data factory (GPU 0 only; always launched through tools/gpu0_locked.py).

  --uvtest                     verify texture-v orientation + normal-map handedness of the exact-truth path
  --preview                    20 forced-coverage samples -> outputs/aoi_v1/aoi_20_samples_preview.jpg
  --split S --start a --end b  render indices [a, b) of split S into datasets/aoi_v1/S (resumable)

Pipeline per sample (as v2): CPU ProcessPool -> recipe spec (scene_assets.prepare_aoi_sample);
GPU main process -> studio_render.renderer.render_spec_gpu (128 spp, exact truth);
thread pool -> v1 dirty-camera post-process + JPG / mask PNG / instance PNG / metadata.jsonl.
Seeds: train 7_100_000 + 31 i, val 7_900_000 + 43 i, preview 8_500_000 + 59 i, val_good 7_950_000 + 47 i
(eval-only, forced defect-free) -- all disjoint from v1/v2.

  --recipe v1_1   v1.1 hard-negative recipe -> datasets/aoi_v1_1, outputs/aoi_v1_1, own seeds (train 7_200_000 + 37 i,
                  val 7_970_000 + 53 i, val_good 7_990_000 + 61 i, preview 8_600_000 + 67 i) and an extra aux/ map per
                  sample (1-8 distractor kind, 11-15 good-surface feature; analysis only, not a training label).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(r"E:\PhotoCAD-SynthLab")
sys.path.insert(0, str(ROOT))

from src.gpu_guard import assert_inside_synthlab, enforce_gpu0, query_gpu0_memory_mib

enforce_gpu0()

import cv2
import drjit as dr
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from recipes_geom.step_aoi_defect.defects import CLASS_NAMES
from recipes_geom.step_aoi_defect.scene_assets import prepare_aoi_sample
from studio_render.post import dirty_camera_postprocess
from studio_render.renderer import render_spec_gpu

DATA_ROOT = ROOT / "datasets" / "aoi_v1"
OUT_DIR = ROOT / "outputs" / "aoi_v1"
SEEDS = {"train": (7_100_000, 31), "val": (7_900_000, 43), "preview": (8_500_000, 59), "val_good": (7_950_000, 47)}
SPLIT_OVERRIDES = {"val_good": {"good": True}}  # eval-only split of defect-free parts (good-part false-alarm rate)
RECIPE = "v1"
RECIPES = {
    "v1": {"data": ROOT / "datasets" / "aoi_v1", "out": ROOT / "outputs" / "aoi_v1", "seeds": SEEDS, "ov": {}},
    "v1_1": {"data": ROOT / "datasets" / "aoi_v1_1", "out": ROOT / "outputs" / "aoi_v1_1", "ov": {"recipe": "v1_1"},
             "seeds": {"train": (7_200_000, 37), "val": (7_970_000, 53), "preview": (8_600_000, 67), "val_good": (7_990_000, 61)}},
}
AUX_NAMES = {1: "fabric", 2: "zip tape", 3: "zip teeth (metal)", 4: "zip teeth (plastic)", 5: "skin", 6: "glove", 7: "adh. tape",
             8: "plastic block", 11: "engraving", 12: "laser mark", 13: "frosted", 14: "ejector mark", 15: "tool marks"}
AUX_COL = {1: (200, 120, 60), 2: (230, 160, 40), 3: (255, 230, 120), 4: (180, 230, 90), 5: (255, 150, 150), 6: (150, 120, 255),
           7: (120, 220, 220), 8: (170, 170, 170), 11: (60, 255, 120), 12: (60, 200, 255), 13: (255, 255, 255), 14: (255, 120, 40),
           15: (255, 80, 220)}


def set_recipe(name: str) -> None:
    global RECIPE, DATA_ROOT, OUT_DIR, SEEDS
    RECIPE = name
    DATA_ROOT, OUT_DIR, SEEDS = RECIPES[name]["data"], RECIPES[name]["out"], RECIPES[name]["seeds"]


def job_overrides(split: str, extra: dict[str, Any] | None = None) -> dict[str, Any] | None:
    ov = {**RECIPES[RECIPE]["ov"], **(SPLIT_OVERRIDES.get(split) or {}), **(extra or {})}
    return ov or None
CLASS_COL = {1: (60, 120, 255), 2: (255, 40, 40), 3: (255, 220, 0), 4: (235, 60, 235), 5: (0, 235, 235)}


def _save(hdr, depth, mask, inst, spec_meta, rmeta, seed, force_glare, rgb_path, mask_path, inst_path, aux=None) -> dict[str, Any]:
    rng = np.random.default_rng(seed + 42_197)
    rgb, post = dirty_camera_postprocess(hdr, depth, mask, rng, force_harsh_glare=force_glare)
    Image.fromarray(rgb).save(rgb_path, quality=94)
    Image.fromarray(mask).save(mask_path)
    Image.fromarray(inst).save(inst_path)
    rec = {**spec_meta, **rmeta, **post}
    if aux is not None:
        aux_dir = mask_path.parent.parent / "aux"
        aux_dir.mkdir(exist_ok=True)
        Image.fromarray(aux).save(aux_dir / mask_path.name)
        rec["aux_file"] = mask_path.name
        rec["aux_px"] = {int(c): int((aux == c).sum()) for c in np.unique(aux) if c > 0}
    vis = []
    for d in rec["defects"]:
        px = int((inst == d["inst"]).sum())
        d["visible_px"] = px
        if px > 0:
            vis.append(d["cls"])
    rec["visible_classes"] = sorted(set(vis))
    rec["is_good"] = len(vis) == 0
    rec["rgb_file"], rec["mask_file"], rec["inst_file"] = rgb_path.name, mask_path.name, inst_path.name
    return rec


def run_jobs(jobs, img_dir, msk_dir, inst_dir, prefix, on_done, workers=14, spp=128, total=None, done0=0) -> int:
    t0 = time.perf_counter()
    peak = 0
    prep_q: deque = deque()
    post_q: deque = deque()
    it = iter(jobs)
    done = 0
    n_fail = [0]
    total = total or len(jobs)
    with ProcessPoolExecutor(max_workers=workers) as cpu, ThreadPoolExecutor(max_workers=4) as post_pool:
        for _ in range(min(workers * 2, len(jobs))):
            i, s, ov = next(it)
            prep_q.append(cpu.submit(prepare_aoi_sample, i, s, ov))
        while prep_q:
            spec = prep_q.popleft().result()
            try:
                i, s, ov = next(it)
                prep_q.append(cpu.submit(prepare_aoi_sample, i, s, ov))
            except StopIteration:
                pass
            try:
                hdr, depth, mask, inst, rmeta = render_spec_gpu(spec, resolution=1024, spp=spp)
                aux = rmeta.pop("_aux", None)
            except Exception as exc:  # one bad scene must not kill a 400-image chunk; logged, retried on resume
                print(f"[{prefix}] RENDER FAILED index={spec['index']} seed={spec['seed']}: {type(exc).__name__}: {str(exc)[:300]}", flush=True)
                n_fail[0] += 1
                del spec
                continue
            m = spec["meta"]
            m["split"] = prefix
            m["cpu_prep_s"] = spec["cpu_prep_s"]
            i = int(spec["index"])
            paths = (img_dir / f"{prefix}_{i:05d}.jpg", msk_dir / f"{prefix}_{i:05d}.png", inst_dir / f"{prefix}_{i:05d}.png")
            post_q.append(post_pool.submit(_save, hdr, depth, mask, inst, m, rmeta, int(spec["seed"]), spec["force_harsh_glare"], *paths, aux))
            del spec
            while len(post_q) >= 8:
                on_done(post_q.popleft().result())
            done += 1
            if done % 50 == 0:
                gc.collect()
                dr.flush_malloc_cache()
            if done % 25 == 0 or done == len(jobs):
                el = time.perf_counter() - t0
                used, tot = query_gpu0_memory_mib()
                peak = max(peak, used)
                print(f"[{prefix}] {done0 + done}/{total} | {done / el:.2f} img/s | ETA {(len(jobs) - done) / max(done / el, 1e-3) / 60:.1f} min | "
                      f"GPU0 {used}/{tot} MiB", flush=True)
        while post_q:
            on_done(post_q.popleft().result())
    return peak


def render_range(split: str, start: int, end: int, workers: int) -> None:
    sd = assert_inside_synthlab(DATA_ROOT / split)
    dirs = [assert_inside_synthlab(sd / d) for d in ("images", "masks", "inst")]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    meta_path = assert_inside_synthlab(sd / "metadata.jsonl")
    have = set()
    if meta_path.exists():
        for line in meta_path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                if all((sd / sub / r[k]).exists() for sub, k in (("images", "rgb_file"), ("masks", "mask_file"), ("inst", "inst_file"))):
                    have.add(int(r["index"]))
            except Exception:
                pass
    base, stride = SEEDS[split]
    jobs = [(i, base + stride * i, job_overrides(split)) for i in range(start, end) if i not in have]
    print(f"=== aoi_{RECIPE} {split} [{start},{end}) todo={len(jobs)} (done {end - start - len(jobs)}) ===", flush=True)
    if not jobs:
        return
    with meta_path.open("a", encoding="utf-8") as fh:
        def _on(rec):
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
        peak = run_jobs(jobs, *dirs, split, _on, workers=workers, total=end - start)
    print(f"=== chunk done: {split} [{start},{end}) peak GPU0 {peak} MiB ===", flush=True)


# ---------------------------------------------------------------------------
# Visualisation helpers (shared with eval_gates)
# ---------------------------------------------------------------------------


def font(sz: int, bold: bool = False):
    for p in ([r"C:\Windows\Fonts\msyhbd.ttc"] if bold else []) + [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\arial.ttf"]:
        if Path(p).exists():
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def overlay(rgb: np.ndarray, mask: np.ndarray, tint_good: bool = True, thick: int = 2) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    if tint_good:
        g = mask == 1
        out[g] = out[g] * 0.72 + np.array(CLASS_COL[1], np.float32) * 0.28
    for c in (2, 3, 4, 5):
        m = mask == c
        out[m] = out[m] * 0.35 + np.array(CLASS_COL[c], np.float32) * 0.65
    out = np.clip(out, 0, 255).astype(np.uint8)
    for c in (2, 3, 4, 5):
        m = (mask == c).astype(np.uint8)
        if m.any():
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(out, cs, -1, CLASS_COL[c], thick, cv2.LINE_AA)
    return out


def defect_zoom_box(inst: np.ndarray, mask: np.ndarray, min_win: int = 96) -> tuple[int, int, int]:
    ids = [i for i in np.unique(inst) if i > 0]
    if not ids:
        ys, xs = np.nonzero(mask == 1)
        if len(xs) == 0:
            return 512, 512, 256
        return int(np.median(xs)), int(np.median(ys)), 256
    best = max(ids, key=lambda i: (inst == i).sum())
    ys, xs = np.nonzero(inst == best)
    w = max(xs.max() - xs.min(), ys.max() - ys.min())
    win = int(np.clip(w * 1.6 + 24, min_win, 512))
    return int((xs.min() + xs.max()) // 2), int((ys.min() + ys.max()) // 2), win


def crop_sq(a: np.ndarray, cx: int, cy: int, win: int) -> np.ndarray:
    H, W = a.shape[:2]
    x0 = int(np.clip(cx - win // 2, 0, W - win))
    y0 = int(np.clip(cy - win // 2, 0, H - win))
    return a[y0:y0 + win, x0:x0 + win]


# ---------------------------------------------------------------------------
# Preview
# ---------------------------------------------------------------------------

PREVIEW: list[dict[str, Any]] = [
    dict(base="step_ykk_u50", defects=["scratch"], cam_mode="closeup", bg_kind="conveyor"),
    dict(base="step_diamond_knurl", defects=["scratch", "scratch"], cam_mode="full", bg_kind="bench"),
    dict(base="cnc_flange_plate_01", defects=["pinhole_pits"], cam_mode="closeup", bg_kind="board"),
    dict(base="turned_hub_02", defects=["dent"], cam_mode="closeup", bg_kind="wood"),
    dict(base="cnc_stepped_block_02", defects=["chip"], cam_mode="closeup", bg_kind="conveyor"),
    dict(base="step_arc_ribs", defects=["burr"], cam_mode="closeup", bg_kind="bench"),
    dict(base="diecast_bracket_03", defects=["stain"], cam_mode="closeup", bg_kind="board_bright"),
    dict(base="step_hex_dots", defects=["blister"], cam_mode="closeup", bg_kind="conveyor"),
    dict(base="cnc_flange_plate_03", good=True, cam_mode="full", bg_kind="conveyor"),
    dict(base="step_ykk_u50", defects=["scratch", "pinhole_pits", "stain"], cam_mode="full", bg_kind="wood"),
    dict(base="turned_hub_00", defects=["chip", "dent"], cam_mode="oblique", bg_kind="bench"),
    dict(base="cnc_stepped_block_00", defects=["burr", "scratch"], cam_mode="closeup", bg_kind="conveyor"),
    dict(base="step_diamond_knurl", defects=["stain", "blister"], cam_mode="closeup", bg_kind="bench"),
    dict(base="step_hex_dots", good=True, cam_mode="closeup", bg_kind="bench"),
    dict(base="diecast_bracket_01", defects=["pinhole_pits", "dent"], cam_mode="closeup", bg_kind="conveyor"),
    dict(base="cnc_flange_plate_04", defects=["scratch"], cam_mode="oblique", bg_kind="board"),
    dict(base="step_arc_ribs", defects=["chip", "burr"], cam_mode="full", bg_kind="wood"),
    dict(base="turned_hub_03", defects=["stain"], cam_mode="full", bg_kind="conveyor"),
    dict(base="step_ykk_u50", good=True, cam_mode="oblique", bg_kind="wood"),
    dict(base="cnc_stepped_block_04", defects=["scratch", "dent", "chip", "blister"], cam_mode="full", bg_kind="bench"),
]


def _caption(r: dict[str, Any]) -> str:
    ds = ", ".join(f"{d['type']}{'' if d['visible_px'] else '(hidden)'}" for d in r["defects"]) or "GOOD (no defect)"
    return f"#{r['index']:02d} {r['base']} | {r['alloy']} | {r['bg_kind']} | {r['camera']['mode']} {r['camera']['mm_per_px_1024'] * 1000:.0f}um/px | {ds}"


def run_preview(workers: int) -> None:
    base = assert_inside_synthlab(OUT_DIR / "preview_samples")
    dirs = [assert_inside_synthlab(base / d) for d in ("images", "masks", "inst")]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    b0, st = SEEDS["preview"]
    jobs = [(i, b0 + st * i, job_overrides("preview", ov)) for i, ov in enumerate(PREVIEW_V11 if RECIPE == "v1_1" else PREVIEW)]
    recs: dict[int, dict[str, Any]] = {}
    run_jobs(jobs, *dirs, "preview", lambda r: recs.__setitem__(int(r["index"]), r), workers=workers)
    (base / "preview_meta.json").write_text(json.dumps([recs[i] for i in sorted(recs)], indent=2, ensure_ascii=False), encoding="utf-8")
    if RECIPE == "v1_1":
        make_preview_sheet_v11(base, [recs[i] for i in sorted(recs)], OUT_DIR / "aoi_v1_1_20_samples_preview.jpg")
    else:
        make_preview_sheet(base, [recs[i] for i in sorted(recs)], OUT_DIR / "aoi_20_samples_preview.jpg")


def make_preview_sheet(base: Path, recs: list[dict[str, Any]], out_path: Path) -> None:
    cell, cap, pad, cols = 300, 24, 8, 2
    head = 92
    cw = 3 * cell + 2 * 4
    W = cols * (cw + pad) + pad
    rows = (len(recs) + cols - 1) // cols
    H = head + rows * (cell + cap + pad) + pad
    sheet = Image.new("RGB", (W, H), (16, 18, 22))
    d = ImageDraw.Draw(sheet)
    d.text((pad, 6), "metal_aoi_defect v1 | 20-sample preview: synthetic photo | exact GT overlay | 4x zoom on largest defect (GT contour)",
           fill=(244, 247, 252), font=font(22, True))
    leg = "  ".join(f"{c}={CLASS_NAMES[c]}" for c in range(6))
    d.text((pad, 40), f"Classes: {leg}.  Overlay: blue tint = 1 good_metal, red = 2 scratch, yellow = 3 dent_pit, magenta = 4 burr_chip, "
           f"cyan = 5 stain_blister; background (0) untinted.", fill=(190, 200, 214), font=font(14))
    d.text((pad, 62), "GT = primary-ray truth on the rendered triangles / UV label rasters (0.0 px registration by construction). "
           "Background stains / belt scuffs / bench scratches are class 0 hard negatives.", fill=(190, 200, 214), font=font(14))
    fc = font(13)
    for k, r in enumerate(recs):
        rgb = np.array(Image.open(base / "images" / r["rgb_file"]).convert("RGB"))
        msk = np.array(Image.open(base / "masks" / r["mask_file"]))
        ins = np.array(Image.open(base / "inst" / r["inst_file"]))
        cx, cy, win = defect_zoom_box(ins, msk)
        zr = crop_sq(rgb, cx, cy, win)
        zm = crop_sq(msk, cx, cy, win)
        zoom = cv2.resize(zr, (cell, cell), interpolation=cv2.INTER_NEAREST if win <= cell else cv2.INTER_AREA)
        zmask = cv2.resize(zm, (cell, cell), interpolation=cv2.INTER_NEAREST)
        for c in (2, 3, 4, 5):
            mm = (zmask == c).astype(np.uint8)
            if mm.any():
                cs, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(zoom, cs, -1, CLASS_COL[c], 1, cv2.LINE_AA)
        x = pad + (k % cols) * (cw + pad)
        y = head + (k // cols) * (cell + cap + pad)
        full = rgb.copy()
        s = 1024 / cell
        cv2.rectangle(full, (int(cx - win / 2), int(cy - win / 2)), (int(cx + win / 2), int(cy + win / 2)), (255, 255, 255), max(2, int(2 * s)))
        sheet.paste(Image.fromarray(full).resize((cell, cell), Image.LANCZOS), (x, y))
        sheet.paste(Image.fromarray(overlay(rgb, msk)).resize((cell, cell), Image.LANCZOS), (x + cell + 4, y))
        sheet.paste(Image.fromarray(zoom), (x + 2 * cell + 8, y))
        d.text((x + 2 * cell + 12, y + 4), f"zoom x{cell / win:.1f}", fill=(255, 255, 255), font=fc)
        d.rectangle([x, y + cell, x + cw, y + cell + cap], fill=(30, 34, 42))
        d.text((x + 4, y + cell + 4), _caption(r), fill=(228, 234, 244), font=fc)
    sheet.save(assert_inside_synthlab(out_path), quality=92)
    print(f"preview sheet -> {out_path}", flush=True)


PREVIEW_V11: list[dict[str, Any]] = [
    dict(base="step_ykk_u50", good=True, good_features=["engraving"], distractors=["fingers"], cam_mode="full", wide=True, bg_kind="wood"),
    dict(base="step_ykk_u50", defects=["scratch"], good_features=["engraving"], distractors=["chain"], cam_mode="full", wide=True, bg_kind="board"),
    dict(base="step_ykk_u50", good=True, good_features=["engraving", "frosted"], distractors=["fabric"], cam_mode="closeup", bg_kind="wood"),
    dict(base="cnc_flange_plate_02", defects=["pinhole_pits"], good_features=["lasermark", "toolmarks"], distractors=["tape"], cam_mode="full", bg_kind="bench"),
    dict(base="diecast_bracket_00", good=True, good_features=["ejector", "engraving"], distractors=["fingers"], cam_mode="full", wide=True, bg_kind="conveyor"),
    dict(base="turned_hub_01", defects=["stain"], good_features=["toolmarks"], distractors=["fabric", "fingers"], cam_mode="full", bg_kind="wood"),
    dict(base="cnc_stepped_block_01", defects=["chip"], good_features=["lasermark"], distractors=["block", "tape"], cam_mode="full", bg_kind="conveyor"),
    dict(base="step_ykk_u50", defects=["dent", "stain"], distractors=["chain", "fabric"], cam_mode="full", wide=True, bg_kind="wood"),
    dict(base="cnc_flange_plate_04", good=True, good_features=["toolmarks", "engraving"], cam_mode="closeup", bg_kind="bench"),
    dict(base="diecast_bracket_02", defects=["burr"], good_features=["ejector"], distractors=["fingers", "chain"], cam_mode="oblique", bg_kind="board"),
    dict(base="step_diamond_knurl", defects=["scratch", "pinhole_pits"], distractors=["fingers"], cam_mode="full", wide=True, bg_kind="bench"),
    dict(base="cnc_flange_plate_00", good=True, good_features=["lasermark"], cam_mode="closeup", bg_kind="conveyor"),
    dict(base="step_arc_ribs", defects=["blister"], distractors=["fabric", "tape"], cam_mode="full", bg_kind="board_bright"),
    dict(base="turned_hub_03", good=True, good_features=["frosted", "toolmarks"], distractors=["fingers"], cam_mode="full", wide=True, bg_kind="wood"),
    dict(base="step_ykk_u50", defects=["chip"], good_features=["engraving"], distractors=["fingers", "fabric"], cam_mode="full", wide=True, bg_kind="board"),
    dict(base="cnc_stepped_block_03", good=True, good_features=["engraving", "lasermark"], distractors=["chain"], cam_mode="full", bg_kind="conveyor"),
    dict(base="diecast_bracket_04", defects=["scratch", "dent"], good_features=["ejector"], distractors=["block"], cam_mode="full", bg_kind="bench"),
    dict(base="step_hex_dots", defects=["stain"], distractors=["fingers", "tape"], cam_mode="full", wide=True, bg_kind="conveyor"),
    dict(base="step_ykk_u50", good=True, good_features=["engraving"], distractors=["chain", "fingers"], cam_mode="oblique", bg_kind="wood"),
    dict(base="cnc_flange_plate_01", defects=["burr", "scratch"], good_features=["engraving"], distractors=["fabric"], cam_mode="full", bg_kind="board"),
]


def aux_vis(rgb: np.ndarray, aux: np.ndarray) -> np.ndarray:
    out = rgb.astype(np.float32) * 0.45
    for c, col in AUX_COL.items():
        m = aux == c
        if m.any():
            out[m] = out[m] * 0.4 + np.array(col, np.float32) * 0.6
    out = np.clip(out, 0, 255).astype(np.uint8)
    for c in range(11, 16):
        m = (aux == c).astype(np.uint8)
        if m.any():
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(out, cs, -1, AUX_COL[c], 2, cv2.LINE_AA)
    return out


def make_preview_sheet_v11(base: Path, recs: list[dict[str, Any]], out_path: Path) -> None:
    cell, cap, pad, cols = 300, 24, 8, 2
    head = 112
    cw = 4 * cell + 3 * 4
    W = cols * (cw + pad) + pad
    rows = (len(recs) + cols - 1) // cols
    H = head + rows * (cell + cap + pad) + pad
    sheet = Image.new("RGB", (W, H), (16, 18, 22))
    d = ImageDraw.Draw(sheet)
    d.text((pad, 6), "metal_aoi_defect v1.1 recipe | 20-sample preview: synthetic photo | exact GT | hard-negative map | 4x zoom",
           fill=(244, 247, 252), font=font(22, True))
    d.text((pad, 40), "GT overlay: blue tint = good_metal, red scratch, yellow dent_pit, magenta burr_chip, cyan stain_blister; distractors are class 0 "
           "(untinted), good-surface features stay good_metal.", fill=(190, 200, 214), font=font(14))
    leg = ", ".join(f"{AUX_NAMES[c]}" for c in sorted(AUX_NAMES))
    d.text((pad, 62), f"Hard-negative map (analysis only, not a label): filled = distractor kinds, outlined = good-surface features ({leg}).",
           fill=(190, 200, 214), font=font(14))
    x0 = pad
    for c in sorted(AUX_NAMES):
        d.rectangle([x0, 86, x0 + 14, 100], fill=AUX_COL[c])
        d.text((x0 + 18, 84), AUX_NAMES[c], fill=(220, 226, 236), font=font(13))
        x0 += 30 + int(d.textlength(AUX_NAMES[c], font=font(13)))
    fc = font(13)
    for k, r in enumerate(recs):
        rgb = np.array(Image.open(base / "images" / r["rgb_file"]).convert("RGB"))
        msk = np.array(Image.open(base / "masks" / r["mask_file"]))
        ins = np.array(Image.open(base / "inst" / r["inst_file"]))
        aux = np.array(Image.open(base / "aux" / r["aux_file"])) if r.get("aux_file") else np.zeros_like(msk)
        if ins.max() > 0:
            cx, cy, win = defect_zoom_box(ins, msk)
        else:
            gf = (aux >= 11).astype(np.uint8)
            if gf.any():
                ys, xs = np.nonzero(gf)
                win = int(np.clip(max(np.ptp(xs), np.ptp(ys)) * 1.3 + 24, 96, 512))
                cx, cy = int((xs.min() + xs.max()) // 2), int((ys.min() + ys.max()) // 2)
            else:
                cx, cy, win = defect_zoom_box(ins, msk)
        zoom = cv2.resize(crop_sq(rgb, cx, cy, win), (cell, cell), interpolation=cv2.INTER_NEAREST if win <= cell else cv2.INTER_AREA)
        zmask = cv2.resize(crop_sq(msk, cx, cy, win), (cell, cell), interpolation=cv2.INTER_NEAREST)
        for c in (2, 3, 4, 5):
            mm = (zmask == c).astype(np.uint8)
            if mm.any():
                cs, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(zoom, cs, -1, CLASS_COL[c], 1, cv2.LINE_AA)
        x = pad + (k % cols) * (cw + pad)
        y = head + (k // cols) * (cell + cap + pad)
        full = rgb.copy()
        cv2.rectangle(full, (int(cx - win / 2), int(cy - win / 2)), (int(cx + win / 2), int(cy + win / 2)), (255, 255, 255), 6)
        sheet.paste(Image.fromarray(full).resize((cell, cell), Image.LANCZOS), (x, y))
        sheet.paste(Image.fromarray(overlay(rgb, msk)).resize((cell, cell), Image.LANCZOS), (x + cell + 4, y))
        sheet.paste(Image.fromarray(aux_vis(rgb, aux)).resize((cell, cell), Image.LANCZOS), (x + 2 * cell + 8, y))
        sheet.paste(Image.fromarray(zoom), (x + 3 * cell + 12, y))
        d.text((x + 3 * cell + 16, y + 4), f"zoom x{cell / win:.1f}", fill=(255, 255, 255), font=fc)
        d.rectangle([x, y + cell, x + cw, y + cell + cap], fill=(30, 34, 42))
        gfs = "+".join(g["type"] for g in r.get("good_features", [])) or "-"
        dis = "+".join(k_ for k_, v in r.get("distractor_flags", {}).items() if v) or "-"
        ds = ",".join(f"{dd['type']}{'' if dd['visible_px'] else '(hid)'}" for dd in r["defects"]) or "GOOD"
        d.text((x + 4, y + cell + 4), f"#{r['index']:02d} {r['base']} | {r['camera']['mode']}{' wide' if r.get('wide_view') else ''} "
               f"{r['camera']['mm_per_px_1024'] * 1000:.0f}um/px | def: {ds} | good feat: {gfs} | distractors: {dis}", fill=(228, 234, 244), font=fc)
    sheet.save(assert_inside_synthlab(out_path), quality=92)
    print(f"preview sheet -> {out_path}", flush=True)


# ---------------------------------------------------------------------------
# UV / normal-map convention test
# ---------------------------------------------------------------------------


def run_uvtest() -> None:
    from recipes_geom.step_aoi_defect.defects import height_to_normalmap
    out = assert_inside_synthlab(OUT_DIR / "_dev")
    out.mkdir(parents=True, exist_ok=True)
    n, S = 800, 20.0
    tau = S / n
    X, Y = np.meshgrid((np.arange(n) + 0.5) * tau - 10, (np.arange(n) + 0.5) * tau - 10)  # world x (cols), world y (rows)
    lab = np.zeros((n, n), np.uint8)
    rect = (X > -9) & (X < -5) & (Y > -7) & (Y < -3)
    lab[rect] = 2
    marker = (X > 4) & (X < 6) & (Y > 1) & (Y < 3)
    lab[marker] = 4
    d = np.hypot(X - 5, Y + 5)
    dome = d < 2.5
    lab[dome] = 5
    H = np.where(dome, 0.9 * np.clip(1 - (d / 2.5) ** 2, 0, 1), 0).astype(np.float32)
    w = (lab > 0).astype(np.float32)
    dark = (rect | marker).astype(np.float32)
    V = np.array([[-10, -10, 0], [10, -10, 0], [10, 10, 0], [-10, 10, 0]], np.float32)
    F = np.array([[0, 1, 2], [0, 2, 3]], np.uint32)
    metal = {"eta": [1.66, 0.88, 0.52], "k": [9.22, 6.27, 4.84], "spec": [0.9] * 3, "alpha_u_map": np.full((8, 8), 0.45, np.float32),
             "alpha_v_map": np.full((8, 8), 0.45, np.float32), "bump_map": np.full((8, 8), 0.5, np.float32), "bump_scale": 0.0, "uv_scale": 0.1,
             "finish": "matte"}
    td = {"u0": -10.0, "v0": -10.0, "S": S, "n": n, "inst": 1, "label_raster": lab, "normal": height_to_normalmap(H, tau, +1), "w": w,
          "dark": dark, "has_dark": True, "alpha_const": 0.45, "spec_mul": 1.0, "spec_rgb": None, "dark_rgb": [0.0, 0.0, 0.0], "film_alpha": 0.5}
    chunk = {"verts": V, "normals": np.tile([0, 0, 1.0], (4, 1)).astype(np.float32), "uvs": V[:, :2].copy(), "faces": F,
             "face_label": np.ones(2, np.uint8), "face_inst": np.ones(2, np.uint8), "face_tex": np.zeros(2, np.int16), "material": {"kind": "texdefect", "tex": 0}}
    bg = {"kind": "board", "base_z": -0.5, "board_size_mm": 260.0, "board_tex": np.full((16, 16, 3), 0.05, np.float32), "board_roughness": 0.5}
    res = {}
    for light_dir in ("+x", "+y"):
        lp = np.array([140.0, 0, 60]) if light_dir == "+x" else np.array([0, 140.0, 60])
        spec = {"seed": 1, "metal": metal, "camera": {"origin": [0, 0, 80.0], "target": [0, 0, 0.0], "up": [0, 1.0, 0], "fov": 18.0},
                "lights": [{"kind": "key", "origin": lp, "target": [0, 0, 0.0], "sx": 20, "sy": 20, "rot_deg": 0, "radiance": [60.0] * 3}],
                "background": bg, "env": {"hdr": np.full((16, 32, 3), 0.01, np.float32), "scale": 1.0, "rot_z": 0.0},
                "chunks": [chunk], "texdefects": [td]}
        hdr, depth, mask, inst, meta = render_spec_gpu(spec, resolution=512, spp=64)
        lum = hdr.mean(-1)
        plate = mask >= 1
        rect_px, marker_px, dome_px = mask == 2, mask == 4, mask == 5
        flat = plate & ~(rect_px | marker_px | dome_px)
        cen = lambda m: np.array(np.nonzero(m)[::-1]).mean(1)
        ex = cen(dome_px) - cen(rect_px); ex[1] = ex[1]; ex /= np.linalg.norm(ex)      # image dir of world +x
        ey = cen(marker_px) - cen(dome_px); ey /= np.linalg.norm(ey)                    # image dir of world +y
        yy, xx = np.nonzero(dome_px)
        rel = np.stack([xx, yy], 1) - cen(dome_px)
        axis = ex if light_dir == "+x" else ey
        t = rel @ axis
        res[light_dir] = {
            "rect_GT_px": int(rect_px.sum()), "rect_mean_lum": float(lum[rect_px].mean()), "marker_mean_lum": float(lum[marker_px].mean()),
            "flat_mean_lum": float(lum[flat].mean()),
            "dome_lit_side_mean": float(lum[yy[t > 3], xx[t > 3]].mean()), "dome_far_side_mean": float(lum[yy[t < -3], xx[t < -3]].mean()),
            "img_dir_world_x": ex.round(3).tolist(), "img_dir_world_y": ey.round(3).tolist(),
        }
        Image.fromarray((np.clip(hdr / max(np.percentile(hdr, 99), 1e-6), 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)).save(out / f"uvtest_{light_dir[1]}.png")
        Image.fromarray(overlay(np.array(Image.open(out / f"uvtest_{light_dir[1]}.png")), mask)).save(out / f"uvtest_{light_dir[1]}_gt.png")
    ok_v = all(r["rect_mean_lum"] < 0.25 * r["flat_mean_lum"] and r["marker_mean_lum"] < 0.25 * r["flat_mean_lum"] for r in res.values())
    ok_n = all(r["dome_lit_side_mean"] > r["dome_far_side_mean"] for r in res.values())
    res["PASS_texture_v_orientation"] = bool(ok_v)
    res["PASS_normalmap_handedness"] = bool(ok_n)
    (out / "uvtest.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--uvtest", action="store_true")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--split", choices=["train", "val", "val_good"])
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=0)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--recipe", choices=list(RECIPES), default="v1")
    a = ap.parse_args()
    set_recipe(a.recipe)
    if a.uvtest:
        run_uvtest()
    if a.preview:
        run_preview(a.workers)
    if a.split:
        render_range(a.split, a.start, a.end, a.workers)


if __name__ == "__main__":
    main()
