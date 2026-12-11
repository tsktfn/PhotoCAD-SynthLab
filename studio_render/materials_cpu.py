"""Metal finishes for the AOI studio (CPU). v1/v2 electroplated & brushed presets + CNC / die-cast alloys."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.cpu_assets import ALLOY_PRESETS as V2_ALLOYS
from studio_render.textures_aoi import make_electroplated_maps, make_metal_brushed_maps

# (name, finish, eta_rgb, k_rgb, rough_u_rng, rough_v_rng, spec_tint)
EXTRA_ALLOYS = [
    ("machined_aluminum", "brushed", [1.66, 0.88, 0.52], [9.22, 6.27, 4.84], (0.06, 0.14), (0.14, 0.30), [0.92, 0.92, 0.93]),
    ("bead_blasted_aluminum", "matte", [1.66, 0.88, 0.52], [9.22, 6.27, 4.84], (0.22, 0.38), (0.22, 0.38), [0.85, 0.85, 0.86]),
    ("stainless_brushed", "brushed", [2.75, 2.62, 2.45], [3.79, 3.62, 3.40], (0.07, 0.15), (0.16, 0.30), [0.88, 0.89, 0.90]),
    ("brass", "brushed", [0.44, 0.53, 1.09], [3.70, 2.77, 1.83], (0.06, 0.16), (0.10, 0.24), [0.95, 0.90, 0.78]),
]
_V2 = {a[0]: (a[0], a[1], a[3], a[4], a[5], a[6], a[7]) for a in V2_ALLOYS}
_EX = {a[0]: a for a in EXTRA_ALLOYS}
ALL_ALLOYS = {**_V2, **_EX}

MIX_BY_FAMILY = {
    "zipper": {"electroplated_chrome": 0.2, "electroplated_nickel": 0.2, "electroplated_zinc": 0.17, "dark_gunmetal": 0.12,
               "brushed_steel": 0.1, "satin_zamak": 0.1, "brass": 0.06, "machined_aluminum": 0.05},
    "cnc": {"machined_aluminum": 0.28, "bead_blasted_aluminum": 0.18, "stainless_brushed": 0.18, "brass": 0.1,
            "electroplated_zinc": 0.12, "dark_gunmetal": 0.07, "satin_zamak": 0.07},
    "diecast": {"satin_zamak": 0.3, "electroplated_zinc": 0.25, "bead_blasted_aluminum": 0.2, "dark_gunmetal": 0.15,
                "machined_aluminum": 0.1},
}


def family_group(base_meta: dict[str, Any]) -> str:
    fam = str(base_meta.get("family", base_meta.get("name", "")))
    if base_meta.get("kind") == "step":
        return "zipper"
    return "diecast" if "diecast" in fam else "cnc"


def sample_metal(rng: np.random.Generator, group: str) -> dict[str, Any]:
    mix = MIX_BY_FAMILY[group]
    names = list(mix)
    p = np.array([mix[k] for k in names], np.float64)
    name = str(rng.choice(names, p=p / p.sum()))
    _, finish, eta, k, ru, rv, spec = ALL_ALLOYS[name]
    eta_j = [float(v * rng.uniform(0.93, 1.07)) for v in eta]
    k_j = [float(v * rng.uniform(0.93, 1.07)) for v in k]
    spec_j = [float(np.clip(v * rng.uniform(0.92, 1.05), 0.38, 1.0)) for v in spec]
    if finish in ("electroplated", "matte"):
        base_r = float(rng.uniform(*ru))
        au, av, bump = make_electroplated_maps(rng, base_r, size=512)
        bump_scale = float(rng.uniform(0.004, 0.014)) if finish == "electroplated" else float(rng.uniform(0.02, 0.05))
    else:
        au, av, bump = make_metal_brushed_maps(rng, float(rng.uniform(*ru)), float(rng.uniform(*rv)), size=512)
        bump_scale = float(rng.uniform(0.015, 0.036))
    return {
        "alloy": name, "finish": finish, "eta": eta_j, "k": k_j, "spec": spec_j,
        "alpha_u_map": au.astype(np.float32), "alpha_v_map": av.astype(np.float32), "bump_map": bump.astype(np.float32),
        "bump_scale": bump_scale, "uv_scale": float(rng.uniform(1.0 / 18.0, 1.0 / 10.0)),
        "alpha_mean": float(0.5 * (au.mean() + av.mean())),
    }
