"""Background recipes for the AOI studio (CPU): conveyor belt / steel bench / calibration board / wood desk."""

from __future__ import annotations

from typing import Any

import numpy as np

from studio_render.textures_aoi import make_baseplate_texture, make_bench_texture, make_conveyor_texture, make_wood_texture

BOARD_SIZE_MM = 260.0
BG_MIX = (("conveyor", 0.32), ("bench", 0.24), ("board", 0.16), ("board_bright", 0.08), ("wood", 0.20))


def sample_background(rng: np.random.Generator, kind: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    if kind is None:
        names, p = zip(*BG_MIX)
        kind = str(rng.choice(names, p=p))
    bg: dict[str, Any] = {"kind": kind, "base_z": 0.0, "board_size_mm": BOARD_SIZE_MM}
    meta: dict[str, Any] = {"bg_kind": kind}
    if kind in ("board", "board_bright"):
        override = None
        if kind == "board_bright":
            override = str(rng.choice(["halftone_dot_paper", "mm_grid_paper", "charuco_paper"], p=[0.5, 0.3, 0.2]))
        tex, m = make_baseplate_texture(rng, board_size_mm=BOARD_SIZE_MM, res=1536, board_override=override)
        bg.update({"board_tex": tex, "board_roughness": float(m["board_roughness"])})
        meta.update(m)
    elif kind == "wood":
        alb, bump, m = make_wood_texture(rng, board_size_mm=BOARD_SIZE_MM, res=1536)
        bg.update({"wood_albedo": alb, "wood_bump": bump, "wood_alpha": m["wood_gloss_alpha"]})
        meta.update(m)
    elif kind == "bench":
        maps, m = make_bench_texture(rng, board_size_mm=BOARD_SIZE_MM, res=1536)
        bg.update({"bench_maps": maps, "bench_meta": m})
        meta.update(m)
    elif kind == "conveyor":
        alb, bump, m = make_conveyor_texture(rng, board_size_mm=BOARD_SIZE_MM, res=1536)
        bg.update({"conv_albedo": alb, "conv_bump": bump, "conv_alpha": m["conveyor_alpha"]})
        meta.update(m)
    else:
        raise ValueError(kind)
    bg["bump_scale"] = float(rng.uniform(0.03, 0.08))
    bg["ior"] = float(rng.uniform(1.48, 1.56))
    return bg, meta
