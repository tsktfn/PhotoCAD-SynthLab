"""Gate 2 dataset factory: generate 1,800 train + 200 val 1024x1024 synthetic samples.

Pipeline architecture (zero quality drop: 1024x1024 @ 128 spp, max_depth=6):
  - Stage 1 (6 pure-CPU worker processes): CAD mesh + PBR maps + 1536x1536 board + HDR envmap
  - Stage 2 (Main process, GPU 0 CUDA_VISIBLE_DEVICES=0 ONLY): Mitsuba 3 OptiX render + exact GPU mask
  - Stage 3 (4 CPU threads): dirty camera post-process + save RGB JPG (Q=94) & lossless uint8 mask PNG

Strictly disjoint RNG seeds between train (100_000+) and val (900_000+),
with explicit `is_hard` tagging (`metal_clipped_pct >= 5.0` or `cam_tilt_deg >= 25.0`).
"""

from __future__ import annotations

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

import drjit as dr
import numpy as np
from PIL import Image

from src.cpu_assets import prepare_sample_assets
from src.render_scene import (
    _apply_dirty_camera_postprocess,
    init_mitsuba_gpu0,
    render_prepared_gpu_only,
)


def _postprocess_and_save(
    hdr_np: np.ndarray,
    depth_np: np.ndarray,
    mask_u8: np.ndarray,
    meta_partial: dict[str, Any],
    seed: int,
    rgb_path: Path,
    mask_path: Path,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed + 42197)
    rgb_u8, post_meta = _apply_dirty_camera_postprocess(
        hdr_np,
        depth_np,
        mask_u8,
        rng,
        force_harsh_glare=bool(meta_partial.get("force_harsh_glare", False)),
    )
    Image.fromarray(rgb_u8).save(rgb_path, quality=94)
    Image.fromarray(mask_u8).save(mask_path)

    full_meta = {**meta_partial, **post_meta}
    full_meta["is_hard"] = bool(
        (full_meta.get("metal_clipped_pct", 0.0) >= 5.0)
        or (full_meta.get("cam_tilt_deg", 0.0) >= 25.0)
    )
    full_meta["rgb_file"] = rgb_path.name
    full_meta["mask_file"] = mask_path.name
    return full_meta


def generate_split(
    split_name: str,
    n_samples: int,
    seed_base: int,
    seed_stride: int,
    out_root: Path,
    n_cpu_workers: int = 6,
    n_post_threads: int = 4,
    spp: int = 128,
) -> dict[str, Any]:
    split_dir = assert_inside_synthlab(out_root / split_name)
    img_dir = assert_inside_synthlab(split_dir / "images")
    msk_dir = assert_inside_synthlab(split_dir / "masks")
    img_dir.mkdir(parents=True, exist_ok=True)
    msk_dir.mkdir(parents=True, exist_ok=True)
    meta_path = assert_inside_synthlab(split_dir / "metadata.jsonl")

    # Resume support: load any already-completed indices
    existing_meta: dict[int, dict[str, Any]] = {}
    if meta_path.exists():
        for line in meta_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                idx = int(rec["index"])
                if (img_dir / rec["rgb_file"]).exists() and (msk_dir / rec["mask_file"]).exists():
                    existing_meta[idx] = rec
            except Exception:
                pass

    todo = [
        (i, seed_base + i * seed_stride)
        for i in range(n_samples)
        if i not in existing_meta
    ]
    print(f"\n=== Split '{split_name}': total={n_samples}, already_done={len(existing_meta)}, todo={len(todo)} ===", flush=True)

    if not todo:
        return {"split": split_name, "count": len(existing_meta), "elapsed_s": 0.0}

    init_mitsuba_gpu0()
    t0 = time.perf_counter()
    completed = len(existing_meta)
    peak_vram = 0

    max_prep_in_flight = max(n_cpu_workers * 2, 10)
    max_post_in_flight = max(n_post_threads * 2, 8)

    prep_queue: deque = deque()
    post_queue: deque = deque()
    todo_iter = iter(todo)

    def _drain_one_post(meta_fh) -> None:
        fut = post_queue.popleft()
        rec = fut.result()
        existing_meta[int(rec["index"])] = rec
        meta_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        meta_fh.flush()

    with (
        ProcessPoolExecutor(max_workers=n_cpu_workers) as cpu_pool,
        ThreadPoolExecutor(max_workers=n_post_threads) as post_pool,
        meta_path.open("a", encoding="utf-8") as meta_fh,
    ):
        # Prime CPU preparation pipeline
        for _ in range(min(max_prep_in_flight, len(todo))):
            idx, seed = next(todo_iter)
            prep_queue.append((idx, seed, cpu_pool.submit(prepare_sample_assets, idx, seed)))

        done_this_run = 0
        while prep_queue:
            idx, seed, prep_fut = prep_queue.popleft()
            assets = prep_fut.result()

            # Keep CPU preparation pipeline topped up
            try:
                n_idx, n_seed = next(todo_iter)
                prep_queue.append((n_idx, n_seed, cpu_pool.submit(prepare_sample_assets, n_idx, n_seed)))
            except StopIteration:
                pass

            # GPU 0 OptiX render + exact ray-traced semantic mask
            hdr_np, depth_np, mask_u8, meta_partial = render_prepared_gpu_only(
                assets, resolution=1024, spp=spp
            )
            meta_partial["index"] = idx
            meta_partial["split"] = split_name

            rgb_p = img_dir / f"{split_name}_{idx:05d}.jpg"
            msk_p = msk_dir / f"{split_name}_{idx:05d}.png"
            post_queue.append(
                post_pool.submit(
                    _postprocess_and_save, hdr_np, depth_np, mask_u8, meta_partial, seed, rgb_p, msk_p
                )
            )
            while len(post_queue) >= max_post_in_flight:
                _drain_one_post(meta_fh)

            done_this_run += 1
            completed += 1
            if done_this_run % 100 == 0:
                gc.collect()
                dr.flush_malloc_cache()
            if done_this_run % 50 == 0 or completed == n_samples:
                elapsed = time.perf_counter() - t0
                rate = done_this_run / max(elapsed, 1e-3)
                rem_min = (len(todo) - done_this_run) / max(rate, 1e-3) / 60.0
                used_mib, tot_mib = query_gpu0_memory_mib()
                peak_vram = max(peak_vram, used_mib)
                print(
                    f"[{split_name}] {completed:4d}/{n_samples} | {rate:.2f} img/s ({1/max(rate,1e-6):.2f} s/img) | "
                    f"ETA {rem_min:.1f} min | GPU0 {used_mib}/{tot_mib} MiB",
                    flush=True,
                )

        while post_queue:
            _drain_one_post(meta_fh)

    # Rewrite clean sorted manifest JSON for deterministic dataset loading
    ordered = [existing_meta[i] for i in sorted(existing_meta.keys())]
    manifest_path = assert_inside_synthlab(split_dir / "manifest.json")
    manifest_path.write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")

    elapsed_total = time.perf_counter() - t0
    hard_cnt = sum(1 for r in ordered if r.get("is_hard", False))
    print(
        f"=== Split '{split_name}' DONE: {len(ordered)} samples (hard={hard_cnt}, {hard_cnt/max(len(ordered),1)*100:.1f}%) "
        f"in {elapsed_total/60.0:.2f} min | Peak GPU0 VRAM={peak_vram} MiB ===",
        flush=True,
    )
    return {
        "split": split_name,
        "count": len(ordered),
        "hard_count": hard_cnt,
        "elapsed_s": round(elapsed_total, 2),
        "peak_vram_mib": peak_vram,
    }


def main() -> None:
    dataset_root = assert_inside_synthlab(ROOT / "data" / "synth_2000")
    dataset_root.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    # Generate val (200) first to confirm fast end-to-end throughput & hard-subset stats, then train (1,800)
    val_stats = generate_split(
        split_name="val",
        n_samples=200,
        seed_base=900_000,
        seed_stride=37,
        out_root=dataset_root,
        n_cpu_workers=6,
        n_post_threads=4,
        spp=128,
    )
    train_stats = generate_split(
        split_name="train",
        n_samples=1800,
        seed_base=100_000,
        seed_stride=31,
        out_root=dataset_root,
        n_cpu_workers=6,
        n_post_threads=4,
        spp=128,
    )
    summary = {
        "total_elapsed_min": round((time.perf_counter() - t_all) / 60.0, 2),
        "val": val_stats,
        "train": train_stats,
    }
    summary_path = assert_inside_synthlab(dataset_root / "dataset_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== ALL 2,000 SAMPLES COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
