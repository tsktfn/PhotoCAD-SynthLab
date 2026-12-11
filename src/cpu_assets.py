"""Pure-CPU procedural asset preparation for multi-process Gate 2 dataset generation.

NEVER imports Mitsuba, DrJit, or PyTorch so Windows ProcessPoolExecutor workers
stay lightweight and create zero CUDA contexts.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from src.gen_mesh import GeneratedPart, generate_random_metal_part
from src.textures import (
    make_baseplate_texture,
    make_edm_frosted_maps,
    make_electroplated_maps,
    make_metal_brushed_maps,
    make_workshop_hdr_envmap,
)


# Identical Gate 1.5 calibrated alloy distribution:
# 65% smooth isotropic electroplated (chrome/nickel/zinc), 35% brushed/gunmetal/satin
ALLOY_PRESETS = [
    (
        "electroplated_chrome",
        "electroplated",
        0.24,
        [3.15, 3.15, 2.38],
        [3.35, 3.35, 3.15],
        (0.055, 0.13),
        (0.055, 0.13),
        [0.98, 0.98, 1.00],
    ),
    (
        "electroplated_nickel",
        "electroplated",
        0.22,
        [2.15, 1.88, 1.60],
        [4.28, 3.92, 3.52],
        (0.065, 0.155),
        (0.065, 0.155),
        [0.96, 0.94, 0.90],
    ),
    (
        "electroplated_zinc",
        "electroplated",
        0.19,
        [2.12, 2.08, 2.00],
        [5.35, 5.18, 4.95],
        (0.08, 0.18),
        (0.08, 0.18),
        [0.93, 0.93, 0.94],
    ),
    (
        "brushed_steel",
        "brushed",
        0.13,
        [2.55, 2.45, 2.30],
        [4.15, 3.95, 3.70],
        (0.09, 0.19),
        (0.17, 0.32),
        [0.90, 0.92, 0.95],
    ),
    (
        "dark_gunmetal",
        "electroplated",
        0.12,
        [2.40, 2.35, 2.30],
        [2.45, 2.40, 2.38],
        (0.065, 0.16),
        (0.065, 0.16),
        [0.48, 0.50, 0.55],
    ),
    (
        "satin_zamak",
        "brushed",
        0.10,
        [1.75, 1.62, 1.50],
        [6.10, 5.70, 5.20],
        (0.13, 0.23),
        (0.16, 0.27),
        [0.86, 0.86, 0.85],
    ),
]
ALLOY_PROBS = [a[2] for a in ALLOY_PRESETS]


def prepare_sample_assets(sample_idx: int, seed: int) -> dict[str, Any]:
    """Generate CAD mesh + all procedural PBR maps on CPU for a single sample."""
    t0 = time.perf_counter()
    rng_top = np.random.default_rng(seed + 131)

    # 88% with frosted EDM recess, 12% plain basin negative diversity
    force_frosted = bool(rng_top.random() < 0.88)
    part: GeneratedPart = generate_random_metal_part(seed=seed, force_frosted=force_frosted)

    rng = np.random.default_rng(seed + 7919)
    alloy_idx = int(rng.choice(len(ALLOY_PRESETS), p=ALLOY_PROBS))
    alloy_name, finish_type, _, eta_rgb, k_rgb, ru_rng, rv_rng, spec_tint = ALLOY_PRESETS[alloy_idx]

    eta_j = [float(v * rng.uniform(0.93, 1.07)) for v in eta_rgb]
    k_j = [float(v * rng.uniform(0.93, 1.07)) for v in k_rgb]
    spec_j = [float(np.clip(v * rng.uniform(0.92, 1.05), 0.38, 1.0)) for v in spec_tint]

    if finish_type == "electroplated":
        base_r = float(rng.uniform(*ru_rng))
        alpha_u_map, alpha_v_map, bump_map = make_electroplated_maps(rng, base_r, size=512)
        bump_scale_body = float(rng.uniform(0.004, 0.014))
        bump_scale_bevel = float(rng.uniform(0.003, 0.010))
    else:
        base_ru = float(rng.uniform(*ru_rng))
        base_rv = float(rng.uniform(*rv_rng))
        alpha_u_map, alpha_v_map, bump_map = make_metal_brushed_maps(rng, base_ru, base_rv, size=512)
        bump_scale_body = float(rng.uniform(0.015, 0.036))
        bump_scale_bevel = float(rng.uniform(0.010, 0.024))

    edm_nmap, edm_rmap = make_edm_frosted_maps(rng, base_rough=float(rng.uniform(0.24, 0.36)), size=512)
    board_size_mm = 260.0
    board_tex, board_meta = make_baseplate_texture(rng, board_size_mm=board_size_mm, res=1536)
    env_hdr, env_meta = make_workshop_hdr_envmap(rng, width=512, height=256)

    # 50% tight upright/horizontal macro, 50% oblique rotated
    framing_mode = "macro_aligned" if (float(rng.random()) < 0.50) else "oblique_free"
    force_harsh_glare = bool(
        (alloy_name.startswith("electroplated") and float(rng.random()) < 0.55)
        or (float(rng.random()) < 0.25)
    )

    return {
        "sample_idx": sample_idx,
        "seed": seed,
        "part": part,
        "alloy_name": alloy_name,
        "finish_type": finish_type,
        "eta_j": eta_j,
        "k_j": k_j,
        "spec_j": spec_j,
        "alpha_u_map": alpha_u_map,
        "alpha_v_map": alpha_v_map,
        "bump_map": bump_map,
        "bump_scale_body": bump_scale_body,
        "bump_scale_bevel": bump_scale_bevel,
        "edm_nmap": edm_nmap,
        "edm_rmap": edm_rmap,
        "board_size_mm": board_size_mm,
        "board_tex": board_tex,
        "board_meta": board_meta,
        "env_hdr": env_hdr,
        "env_meta": env_meta,
        "framing_mode": framing_mode,
        "force_harsh_glare": force_harsh_glare,
        "cpu_prep_s": time.perf_counter() - t0,
    }
