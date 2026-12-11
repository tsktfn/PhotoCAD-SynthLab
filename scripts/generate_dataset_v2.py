"""SynthLab v2 dataset factory: 2,150 train + 250 val 1024x1024 samples -> datasets/v2/ (v1 data untouched).

Pipeline (same architecture as v1, GPU 0 only):
  - Stage 1: N pure-CPU worker processes  -> src.v2_assets.prepare_sample_assets_v2
  - Stage 2: main process, GPU 0 OptiX    -> src.render_v2.render_v2_gpu (volpath, 128 spp, exact masks)
  - Stage 3: CPU threads                  -> v1 dirty-camera post-process, save JPG + mask PNG + aux PNG

Fresh disjoint seeds: v2 train 2_100_000 + 29*i, v2 val 2_900_000 + 41*i, preview 3_500_000 + 53*i
(v1 used 100_000 + 31*i and 900_000 + 37*i).

Usage:
  python scripts/generate_dataset_v2.py --preview      # 20-sample preview -> outputs/v2/v2_20_samples_preview.jpg
  python scripts/generate_dataset_v2.py --full         # 250 val + 2,150 train (resumable)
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

from src.render_scene import _apply_dirty_camera_postprocess, init_mitsuba_gpu0
from src.render_v2 import AUX_DISTRACTOR, AUX_NATURAL_BG, AUX_SMALL_HOLE, AUX_TAPE_BG, AUX_TAPE_FG, render_v2_gpu
from src.v2_assets import prepare_sample_assets_v2

DATA_ROOT = ROOT / "datasets" / "v2"
OUT_DIR = ROOT / "outputs" / "v2"


def _postprocess_and_save(hdr, depth, mask_u8, aux_u8, meta_partial, seed, rgb_path, mask_path, aux_path) -> dict[str, Any]:
    rng = np.random.default_rng(seed + 42197)
    rgb_u8, post_meta = _apply_dirty_camera_postprocess(
        hdr, depth, mask_u8, rng, force_harsh_glare=bool(meta_partial.get("force_harsh_glare", False))
    )
    Image.fromarray(rgb_u8).save(rgb_path, quality=94)
    Image.fromarray(mask_u8).save(mask_path)
    Image.fromarray(aux_u8).save(aux_path)
    full = {**meta_partial, **post_meta}
    full["is_hard"] = bool(full.get("metal_clipped_pct", 0.0) >= 5.0 or full.get("cam_tilt_deg", 0.0) >= 25.0)
    f = full["v2_flags"]
    full["is_v2_distractor"] = bool(f["has_tape"] or f["has_distractor"] or f["natural_bg"] or f["small_hole"])
    full["rgb_file"] = rgb_path.name
    full["mask_file"] = mask_path.name
    full["aux_file"] = aux_path.name
    return full


def _run_pipeline(jobs: list[tuple[int, int, dict | None]], img_dir: Path, msk_dir: Path, aux_dir: Path, prefix: str,
                  on_done, n_cpu_workers: int, n_post_threads: int, spp: int, total: int, done0: int) -> int:
    init_mitsuba_gpu0()
    t0 = time.perf_counter()
    peak = 0
    prep_q: deque = deque()
    post_q: deque = deque()
    it = iter(jobs)
    max_prep = max(n_cpu_workers * 2, 10)
    max_post = max(n_post_threads * 2, 8)
    done = 0
    with ProcessPoolExecutor(max_workers=n_cpu_workers) as cpu_pool, ThreadPoolExecutor(max_workers=n_post_threads) as post_pool:
        for _ in range(min(max_prep, len(jobs))):
            i, s, ov = next(it)
            prep_q.append((i, s, cpu_pool.submit(prepare_sample_assets_v2, i, s, ov)))
        while prep_q:
            i, s, fut = prep_q.popleft()
            assets = fut.result()
            try:
                ni, ns, nov = next(it)
                prep_q.append((ni, ns, cpu_pool.submit(prepare_sample_assets_v2, ni, ns, nov)))
            except StopIteration:
                pass
            hdr, depth, mask, aux, meta = render_v2_gpu(assets, resolution=1024, spp=spp)
            meta["index"] = i
            meta["seed"] = s
            meta["split"] = prefix
            meta["cpu_prep_s"] = round(float(assets["cpu_prep_s"]), 3)
            del assets
            rp = img_dir / f"{prefix}_{i:05d}.jpg"
            mp = msk_dir / f"{prefix}_{i:05d}.png"
            ap = aux_dir / f"{prefix}_{i:05d}.png"
            post_q.append(post_pool.submit(_postprocess_and_save, hdr, depth, mask, aux, meta, s, rp, mp, ap))
            while len(post_q) >= max_post:
                on_done(post_q.popleft().result())
            done += 1
            if done % 100 == 0:
                gc.collect()
                dr.flush_malloc_cache()
            if done % 50 == 0 or done == len(jobs):
                el = time.perf_counter() - t0
                rate = done / max(el, 1e-3)
                used, tot = query_gpu0_memory_mib()
                peak = max(peak, used)
                print(f"[{prefix}] {done0 + done:4d}/{total} | {rate:.2f} img/s | ETA {(len(jobs) - done) / max(rate, 1e-3) / 60:.1f} min | "
                      f"GPU0 {used}/{tot} MiB", flush=True)
        while post_q:
            on_done(post_q.popleft().result())
    return peak


def generate_split(split: str, n: int, seed_base: int, stride: int, n_cpu_workers: int = 10, n_post_threads: int = 4,
                   spp: int = 128) -> dict[str, Any]:
    split_dir = assert_inside_synthlab(DATA_ROOT / split)
    img_dir, msk_dir, aux_dir = (assert_inside_synthlab(split_dir / d) for d in ("images", "masks", "aux"))
    for d in (img_dir, msk_dir, aux_dir):
        d.mkdir(parents=True, exist_ok=True)
    meta_path = assert_inside_synthlab(split_dir / "metadata.jsonl")
    existing: dict[int, dict[str, Any]] = {}
    if meta_path.exists():
        for line in meta_path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                if all((split_dir / sub / r[k]).exists() for sub, k in (("images", "rgb_file"), ("masks", "mask_file"), ("aux", "aux_file"))):
                    existing[int(r["index"])] = r
            except Exception:
                pass
    jobs = [(i, seed_base + i * stride, None) for i in range(n) if i not in existing]
    print(f"\n=== v2 split '{split}': total={n}, done={len(existing)}, todo={len(jobs)} ===", flush=True)
    t0 = time.perf_counter()
    peak = 0
    if jobs:
        with meta_path.open("a", encoding="utf-8") as fh:
            def _on_done(rec):
                existing[int(rec["index"])] = rec
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
            peak = _run_pipeline(jobs, img_dir, msk_dir, aux_dir, split, _on_done, n_cpu_workers, n_post_threads, spp, n, len(existing))
    ordered = [existing[i] for i in sorted(existing)]
    (split_dir / "manifest.json").write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")
    el = time.perf_counter() - t0

    def frac(key):
        return round(sum(1 for r in ordered if r["v2_flags"][key]) / max(len(ordered), 1), 4)

    bg_counts: dict[str, int] = {}
    for r in ordered:
        bg_counts[r["v2_flags"]["bg_kind"]] = bg_counts.get(r["v2_flags"]["bg_kind"], 0) + 1
    stats = {
        "split": split, "count": len(ordered), "elapsed_min": round(el / 60, 2), "peak_vram_mib": peak,
        "frac_tape": frac("has_tape"), "frac_distractor": frac("has_distractor"), "frac_natural_bg": frac("natural_bg"),
        "frac_small_hole": frac("small_hole"), "frac_fabric_present": frac("fabric_present"),
        "bg_kind_counts": bg_counts,
        "frac_is_hard_v1rule": round(sum(r["is_hard"] for r in ordered) / max(len(ordered), 1), 4),
        "frac_v2_distractor_subset": round(sum(r["is_v2_distractor"] for r in ordered) / max(len(ordered), 1), 4),
        "mean_gpu_s": round(float(np.mean([r["gpu_time_s"] for r in ordered])), 3) if ordered else None,
    }
    print(f"=== v2 split '{split}' DONE: {json.dumps(stats, ensure_ascii=False)}", flush=True)
    return stats


# ---------------------------------------------------------------------------
# Preview (20 samples with forced feature coverage)
# ---------------------------------------------------------------------------

PREVIEW_SCHEDULE: list[dict[str, Any]] = [
    dict(tape=True, distractor=False, small_hole=False, bg_kind="board", framing_mode="oblique_free"),
    dict(tape=True, distractor=False, small_hole=False, bg_kind="board", framing_mode="macro_aligned"),
    dict(tape=True, distractor=False, small_hole=False, bg_kind="board", framing_mode="wide_context"),
    dict(tape=True, distractor=False, small_hole=False, bg_kind="board_bright", framing_mode="oblique_free"),
    dict(tape=False, distractor=False, small_hole=False, bg_kind="wood", framing_mode="wide_context"),
    dict(tape=False, distractor=False, small_hole=False, bg_kind="wood", framing_mode="oblique_free"),
    dict(tape=True, distractor=False, small_hole=False, bg_kind="wood", framing_mode="macro_aligned"),
    dict(tape=False, distractor=False, small_hole=False, bg_kind="fabric", framing_mode="wide_context"),
    dict(tape=False, distractor=False, small_hole=False, bg_kind="fabric", framing_mode="oblique_free"),
    dict(tape=True, distractor=False, small_hole=False, bg_kind="fabric", framing_mode="macro_aligned"),
    dict(tape=False, distractor=False, small_hole=False, bg_kind="bench", framing_mode="oblique_free"),
    dict(tape=True, distractor=False, small_hole=False, bg_kind="bench", framing_mode="wide_context"),
    dict(tape=False, distractor=True, small_hole=False, bg_kind="board", framing_mode="wide_context"),
    dict(tape=False, distractor=True, small_hole=False, bg_kind="wood", framing_mode="wide_context"),
    dict(tape=True, distractor=True, small_hole=False, bg_kind="board", framing_mode="oblique_free"),
    dict(tape=False, distractor=False, small_hole=True, bg_kind="wood", framing_mode="macro_aligned"),
    dict(tape=False, distractor=False, small_hole=True, bg_kind="board_bright", framing_mode="macro_aligned"),
    dict(tape=False, distractor=False, small_hole=True, bg_kind="wood", framing_mode="oblique_free"),
    dict(tape=True, distractor=True, small_hole=False, bg_kind="fabric", framing_mode="wide_context"),
    dict(tape=True, distractor=True, small_hole=True, bg_kind="board_bright", framing_mode="wide_context"),
]

CLASS_COL = {1: (45, 130, 255), 2: (30, 245, 95), 3: (255, 155, 20), 4: (235, 50, 220)}


def _font(sz: int, bold: bool = False):
    for p in ([r"C:\Windows\Fonts\msyhbd.ttc"] if bold else []) + [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\arial.ttf"]:
        if Path(p).exists():
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def overlay_v2(rgb: np.ndarray, mask: np.ndarray, aux: np.ndarray) -> np.ndarray:
    """5-class overlay (classes 1-4 tinted, class 0 untouched) + contours proving tape/fixtures are class 0."""
    out = rgb.astype(np.float32).copy()
    for c, col in CLASS_COL.items():
        m = mask == c
        out[m] = out[m] * 0.5 + np.array(col, np.float32) * 0.5
    out = np.clip(out, 0, 255).astype(np.uint8)
    hole = (mask == 2).astype(np.uint8)
    cs, _ = cv2.findContours(hole, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cs, -1, (255, 25, 25), 2, cv2.LINE_AA)
    for bit, col in ((AUX_TAPE_BG, (255, 240, 0)), (AUX_DISTRACTOR, (255, 60, 60))):
        b = ((aux & bit) > 0).astype(np.uint8)
        if b.any():
            cs, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(out, cs, -1, col, 2, cv2.LINE_AA)
    sh = ((aux & AUX_SMALL_HOLE) > 0).astype(np.uint8)
    if sh.any():
        x, y, w, h = cv2.boundingRect(sh)
        cv2.rectangle(out, (x - 14, y - 14), (x + w + 14, y + h + 14), (0, 255, 255), 3)
    return out


def _describe(r: dict[str, Any]) -> str:
    f = r["v2_flags"]
    parts = [f"#{r['index']:02d} bg={f['bg_kind']}"]
    if f.get("fabric_present") and f["bg_kind"] == "wood":
        parts.append("+fabric band")
    if f["has_tape"]:
        parts.append("tape:" + "/".join(t["tape_kind"].split("_")[0] for t in r["tapes"]))
    if f["has_distractor"]:
        parts.append("+" + "/".join(d["kind"] for d in r["distractors"]))
    if f["small_hole"]:
        parts.append(f"slot {r['small_hole']['narrow_width_mm']}mm")
    if r.get("glare_used", "none") != "none":
        parts.append(f"glare:{r['glare_used']}")
    parts.append(r["framing_mode"].split("_")[0])
    return "  ".join(parts)


def run_preview() -> None:
    base = assert_inside_synthlab(OUT_DIR / "preview_samples")
    dirs = [assert_inside_synthlab(base / d) for d in ("images", "masks", "aux")]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    jobs = [(i, 3_500_000 + 53 * i, ov) for i, ov in enumerate(PREVIEW_SCHEDULE)]
    recs: dict[int, dict[str, Any]] = {}
    _run_pipeline(jobs, *dirs, "preview", lambda r: recs.__setitem__(int(r["index"]), r),
                  n_cpu_workers=8, n_post_threads=4, spp=128, total=len(jobs), done0=0)
    (base / "preview_meta.json").write_text(json.dumps([recs[i] for i in sorted(recs)], indent=2, ensure_ascii=False), encoding="utf-8")

    cell, cap_h, pad, cols = 384, 26, 10, 4
    rows = int(np.ceil(len(recs) / cols))
    head = 96
    W = cols * (2 * cell + pad) + pad
    H = head + rows * (cell + cap_h + pad) + pad
    canvas = Image.new("RGB", (W, H), (18, 20, 24))
    dr_ = ImageDraw.Draw(canvas)
    dr_.text((pad, 8), "SynthLab v2 | 20-sample domain-randomisation preview (RGB | 5-class overlay)", fill=(244, 247, 252), font=_font(24, True))
    dr_.text((pad, 42), "Overlay: blue=1 metal_body  green=2 see_through_hole (red contour)  orange=3 rail_bevel_slope  magenta=4 frosted_recess  "
             "| class 0 is left untinted: YELLOW contour = transparent tape on background (=0), RED contour = fixture/ring/slider (=0), "
             "CYAN box = v2 small tail slot", fill=(190, 200, 214), font=_font(14))
    dr_.text((pad, 64), "wood / fabric / bench tabletops are untinted (=0). Tape over the part keeps the class of the metal seen through it.",
             fill=(190, 200, 214), font=_font(14))
    fcap = _font(14)
    for k, i in enumerate(sorted(recs)):
        r = recs[i]
        rgb = np.array(Image.open(dirs[0] / r["rgb_file"]).convert("RGB"))
        m = np.array(Image.open(dirs[1] / r["mask_file"]))
        a = np.array(Image.open(dirs[2] / r["aux_file"]))
        ov = overlay_v2(rgb, m, a)
        x = pad + (k % cols) * (2 * cell + pad)
        y = head + (k // cols) * (cell + cap_h + pad)
        canvas.paste(Image.fromarray(rgb).resize((cell, cell), Image.LANCZOS), (x, y))
        canvas.paste(Image.fromarray(ov).resize((cell, cell), Image.LANCZOS), (x + cell, y))
        dr_.rectangle([x, y + cell, x + 2 * cell, y + cell + cap_h], fill=(32, 36, 44))
        dr_.text((x + 6, y + cell + 4), _describe(r), fill=(230, 236, 245), font=fcap)
    out = assert_inside_synthlab(OUT_DIR / "v2_20_samples_preview.jpg")
    canvas.save(out, quality=92)
    print(f"Preview saved: {out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--n_train", type=int, default=2150)
    ap.add_argument("--n_val", type=int, default=250)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    if args.preview:
        run_preview()
    if args.full:
        DATA_ROOT.mkdir(parents=True, exist_ok=True)
        t = time.perf_counter()
        val = generate_split("val", args.n_val, 2_900_000, 41, n_cpu_workers=args.workers)
        train = generate_split("train", args.n_train, 2_100_000, 29, n_cpu_workers=args.workers)
        summary = {"total_elapsed_min": round((time.perf_counter() - t) / 60, 2), "val": val, "train": train,
                   "seeds": {"train": "2_100_000 + 29*i", "val": "2_900_000 + 41*i"},
                   "labels": "0 background (incl. tape/fixtures/rings/sliders/wood/fabric/bench), 1 metal_body, "
                             "2 see_through_hole, 3 rail_bevel_slope, 4 frosted_recess",
                   "aux_bits": {"1": "tape over background", "2": "fixture/ring/slider", "4": "natural tabletop",
                                "8": "tape over part", "16": "v2 small tail slot pixel"}}
        assert_inside_synthlab(DATA_ROOT / "dataset_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\n=== v2 DATASET COMPLETE ===\n" + json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
