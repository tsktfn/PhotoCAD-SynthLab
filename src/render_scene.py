"""Physical PBR dirty metallic photo renderer & exact GPU semantic mask pipeline (Gate 1.5).

Uses Mitsuba 3 (BSD-3-Clause) with hardware-accelerated OptiX/CUDA path tracing
strictly locked to GPU 0 (CUDA_VISIBLE_DEVICES=0, RTX PRO 6000 Blackwell).

Gate 1.5 upgrades:
  - >=65% isotropic glossy electroplated chrome/nickel/zinc with crisp 1%~5% clipped white glare bars
  - ~35% brushed steel / dark gunmetal / satin Zamak for domain generalization
  - High-contrast sparkling EDM micro-facet normal + bimodal roughness rendering
  - ~25% printed fine grey halftone / dot-matrix calibration board
  - ~50% tight upright/horizontal macro framing (64%~86% frame height) + ~50% oblique rotated shots
"""

from __future__ import annotations

from src.gpu_guard import enforce_gpu0

enforce_gpu0()

import math
import time
from dataclasses import dataclass
from typing import Any

import cv2
import drjit as dr
import mitsuba as mi
import numpy as np
from scipy.ndimage import gaussian_filter

from src.gen_mesh import (
    SEM_BACKGROUND,
    SEM_FROSTED_RECESS,
    SEM_METAL_BODY,
    SEM_RAIL_BEVEL_SLOPE,
    SEM_SEE_THROUGH_HOLE,
    ApertureDisk,
    GeneratedPart,
)
from src.textures import (
    make_baseplate_texture,
    make_edm_frosted_maps,
    make_electroplated_maps,
    make_metal_brushed_maps,
    make_workshop_hdr_envmap,
)

_MITSUBA_READY = False


def init_mitsuba_gpu0() -> None:
    """Initialize Mitsuba 3 cuda_ad_rgb variant on GPU 0."""
    global _MITSUBA_READY
    if not _MITSUBA_READY:
        enforce_gpu0()
        mi.set_variant("cuda_ad_rgb")
        _MITSUBA_READY = True


# Gate 1.5 alloy table: (name, finish_type, prob, eta_rgb, k_rgb, rough_u_rng, rough_v_rng, spec_tint)
# Electroplated smooth total = 0.24 + 0.22 + 0.19 = 0.65 (>= 55% requirement!)
# Brushed / gunmetal / satin total = 0.13 + 0.12 + 0.10 = 0.35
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


@dataclass
class RenderResult:
    rgb_uint8: np.ndarray  # (H, W, 3) uint8 RGB
    mask_uint8: np.ndarray  # (H, W) uint8 in {0, 1, 2, 3, 4}
    render_time_s: float
    mask_time_s: float
    post_time_s: float
    total_time_s: float
    metadata: dict[str, Any]


def _build_mi_mesh(
    name: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray | None = None,
    uvs: np.ndarray | None = None,
    bsdf: Any = None,
) -> Any:
    has_n = normals is not None and len(normals) == len(vertices)
    has_uv = uvs is not None and len(uvs) == len(vertices)
    props = mi.Properties()
    if bsdf is not None:
        props["bsdf"] = bsdf
    mesh = mi.Mesh(
        name,
        vertex_count=int(len(vertices)),
        face_count=int(len(faces)),
        props=props,
        has_vertex_normals=has_n,
        has_vertex_texcoords=has_uv,
    )
    mp = mi.traverse(mesh)
    mp["vertex_positions"] = dr.ravel(mi.Point3f(vertices.astype(np.float32).T))
    mp["faces"] = dr.ravel(mi.Vector3u(faces.astype(np.uint32).T))
    if has_n:
        mp["vertex_normals"] = dr.ravel(mi.Normal3f(normals.astype(np.float32).T))
    if has_uv:
        mp["vertex_texcoords"] = dr.ravel(mi.Point2f(uvs.astype(np.float32).T))
    mp.update()
    mesh.initialize()
    return mesh


def _make_baseplate_mesh(board_size_mm: float, bsdf: Any) -> Any:
    hs = board_size_mm * 0.5
    verts = np.array(
        [[-hs, -hs, 0.0], [hs, -hs, 0.0], [hs, hs, 0.0], [-hs, hs, 0.0]],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
    normals = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0, 1]], dtype=np.float32)
    uvs = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    return _build_mi_mesh("baseplate", verts, faces, normals=normals, uvs=uvs, bsdf=bsdf)


def _filmic_with_real_clip(hdr: np.ndarray, white_point: float = 2.8) -> np.ndarray:
    """Filmic S-curve with realistic finite sensor white-clip point.

    Unlike pure ACES (which asymptotically approaches 1.0 and never truly clips),
    real smartphone/industrial CMOS sensors saturate to pure white (255) on strong
    metallic glare bars (> white_point) while preserving rich tonal contrast below.
    """
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    x = np.maximum(hdr, 0.0)
    mapped = (x * (a * x + b)) / (x * (c * x + d) + e)
    wp_val = (white_point * (a * white_point + b)) / (white_point * (c * white_point + d) + e)
    return np.clip(mapped / max(wp_val, 0.75), 0.0, 1.0)


def _apply_dirty_camera_postprocess(
    hdr_linear: np.ndarray,
    depth_map: np.ndarray,
    mask_u8: np.ndarray,
    rng: np.random.Generator,
    force_harsh_glare: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply realistic camera/sensor degradations with genuine localized white specular clipping."""
    H, W, _ = hdr_linear.shape

    luma = 0.2126 * hdr_linear[..., 0] + 0.7152 * hdr_linear[..., 1] + 0.0722 * hdr_linear[..., 2]
    metal_px = mask_u8 >= 1
    if int(metal_px.sum()) > 500:
        metal_p50 = float(np.percentile(luma[metal_px], 50))
        metal_p92 = float(np.percentile(luma[metal_px], 92))
        scene_p80 = float(np.percentile(luma, 80))
        ref_luma = max(0.55 * metal_p50 + 0.25 * scene_p80 + 0.20 * (metal_p92 * 0.42), 0.07)
    else:
        ref_luma = max(float(np.percentile(luma, 75)), 0.07)

    base_gain = 0.30 / ref_luma
    ev_shift = float(rng.uniform(0.08, 0.48) if force_harsh_glare else rng.uniform(-0.30, 0.35))
    gain = base_gain * (2.0 ** ev_shift)
    img = hdr_linear * gain

    # Subtle optical specular bloom around intense metallic glare strips
    bloom_thresh = float(rng.uniform(1.45, 2.25))
    hotspots = np.maximum(img - bloom_thresh, 0.0)
    if float(hotspots.max()) > 0.05:
        bloom_strength = float(rng.uniform(0.06, 0.15))
        bloom_s = gaussian_filter(hotspots, sigma=(3.2, 3.2, 0.0)) + 0.35 * gaussian_filter(
            hotspots, sigma=(10.0, 10.0, 0.0)
        )
        img = img + bloom_strength * bloom_s

    # White-balance drift
    wb_r = float(rng.uniform(0.94, 1.07))
    wb_g = float(rng.uniform(0.98, 1.02))
    wb_b = float(rng.uniform(0.93, 1.08))
    img = img * np.array([wb_r, wb_g, wb_b], dtype=np.float32)

    # Filmic curve with genuine sensor saturation white-point -> crisp 1%~5% clipped white glare bars!
    white_pt = float(rng.uniform(1.9, 2.7) if force_harsh_glare else rng.uniform(2.3, 3.4))
    srgb = _filmic_with_real_clip(img, white_point=white_pt)
    srgb = np.where(
        srgb <= 0.0031308,
        12.92 * srgb,
        1.055 * np.power(np.maximum(srgb, 1e-8), 1.0 / 2.4) - 0.055,
    )
    srgb = np.clip(srgb, 0.0, 1.0).astype(np.float32)

    # Depth-guided micro-DoF blur
    valid_d = depth_map[np.isfinite(depth_map) & (depth_map > 0)]
    dof_sigma_max = float(rng.uniform(0.20, 0.85))
    if len(valid_d) > 100 and dof_sigma_max > 0.15:
        focus_d = float(np.percentile(valid_d, rng.uniform(15, 65)))
        d_span = max(float(np.percentile(valid_d, 95) - np.percentile(valid_d, 5)), 3.0)
        coc = np.clip(np.abs(depth_map - focus_d) / d_span, 0.0, 1.0).astype(np.float32)
        blurred = cv2.GaussianBlur(srgb, (0, 0), sigmaX=dof_sigma_max)
        soft_base = cv2.GaussianBlur(srgb, (0, 0), sigmaX=float(rng.uniform(0.15, 0.35)))
        srgb = soft_base * (1.0 - coc[..., None]) + blurred * coc[..., None]

    # Subtle radial chromatic aberration
    ca_px = float(rng.uniform(0.10, 0.48))
    if ca_px > 0.15:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        cx, cy = W * 0.5, H * 0.5
        dx = (xx - cx) / cx
        dy = (yy - cy) / cy
        r2 = dx * dx + dy * dy
        scale_r = 1.0 + (ca_px / cx) * r2
        scale_b = 1.0 - (ca_px / cx) * r2
        srgb[..., 0] = cv2.remap(
            srgb[..., 0],
            (cx + (xx - cx) * scale_r).astype(np.float32),
            (cy + (yy - cy) * scale_r).astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
        srgb[..., 2] = cv2.remap(
            srgb[..., 2],
            (cx + (xx - cx) * scale_b).astype(np.float32),
            (cy + (yy - cy) * scale_b).astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )

    # Mild lens vignetting
    vig_strength = float(rng.uniform(0.04, 0.16))
    yy, xx = np.ogrid[0:H, 0:W]
    r2_norm = ((xx - W * 0.5) / (W * 0.5)) ** 2 + ((yy - H * 0.5) / (H * 0.5)) ** 2
    vignette = (1.0 - vig_strength * np.clip(r2_norm, 0.0, 1.5)).astype(np.float32)
    srgb = np.clip(srgb * vignette[..., None], 0.0, 1.0)

    # Camera sensor Poisson-Gaussian noise
    shot_sigma = float(rng.uniform(0.005, 0.016))
    read_sigma = float(rng.uniform(0.004, 0.012))
    noise_std = np.sqrt(shot_sigma * shot_sigma * np.maximum(srgb, 0.02) + read_sigma * read_sigma)
    srgb = np.clip(srgb + rng.standard_normal(srgb.shape).astype(np.float32) * noise_std, 0.0, 1.0)

    rgb_u8 = np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)

    # Authentic JPEG compression round-trip
    jpeg_q = int(rng.integers(78, 95))
    bgr_u8 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
    ok, enc = cv2.imencode(".jpg", bgr_u8, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])
    if ok:
        dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        rgb_u8 = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)

    metal_clipped_pct = (
        round(float(((rgb_u8.min(axis=-1) >= 248) & metal_px).sum() / max(int(metal_px.sum()), 1) * 100.0), 2)
    )
    post_meta = {
        "ev_shift": round(ev_shift, 2),
        "dof_sigma": round(dof_sigma_max, 2),
        "jpeg_quality": jpeg_q,
        "wb_rgb": [round(wb_r, 3), round(wb_g, 3), round(wb_b, 3)],
        "metal_clipped_pct": metal_clipped_pct,
    }
    return rgb_u8, post_meta


def render_part_sample(
    part: GeneratedPart,
    seed: int,
    resolution: int = 1024,
    spp: int = 128,
    framing_mode: str = "random",  # "random" | "macro_aligned" | "oblique_free"
    force_harsh_glare: bool = False,
    alloy_override: str | None = None,
    board_override: str | None = None,
) -> RenderResult:
    """Render a photorealistic dirty metal photo + exact 5-class semantic mask on GPU 0."""
    init_mitsuba_gpu0()
    t_start = time.perf_counter()
    rng = np.random.default_rng(seed + 7919)

    # 1. Sample alloy (>=65% smooth electroplated chrome/nickel/zinc, ~35% brushed/gunmetal)
    if alloy_override is not None:
        matches = [a for a in ALLOY_PRESETS if a[0] == alloy_override]
        alloy_spec = matches[0] if matches else ALLOY_PRESETS[0]
    else:
        alloy_idx = int(rng.choice(len(ALLOY_PRESETS), p=ALLOY_PROBS))
        alloy_spec = ALLOY_PRESETS[alloy_idx]

    alloy_name, finish_type, _, eta_rgb, k_rgb, ru_rng, rv_rng, spec_tint = alloy_spec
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

    # Crisp sparkling EDM micro-facet normal + bimodal roughness maps
    edm_nmap, edm_rmap = make_edm_frosted_maps(rng, base_rough=float(rng.uniform(0.24, 0.36)), size=512)

    board_size_mm = 260.0
    board_tex, board_meta = make_baseplate_texture(
        rng, board_size_mm=board_size_mm, res=1536, board_override=board_override
    )
    env_hdr, env_meta = make_workshop_hdr_envmap(rng, width=512, height=256)

    # UV tiling scales (meshes carry UVs in mm)
    uv_metal_scale = float(rng.uniform(1.0 / 18.0, 1.0 / 10.0))
    uv_metal_tf = mi.ScalarTransform4f().scale([uv_metal_scale, uv_metal_scale, 1.0])
    # EDM micro-pits sized cleanly so individual sparkling micro-craters resolve at 1024px & 4x zoom!
    uv_edm_scale = float(rng.uniform(1.0 / 9.0, 1.0 / 5.5))
    uv_edm_tf = mi.ScalarTransform4f().scale([uv_edm_scale, uv_edm_scale, 1.0])

    bsdf_metal_body = mi.load_dict(
        {
            "type": "bumpmap",
            "texture": {
                "type": "bitmap",
                "bitmap": mi.Bitmap(bump_map),
                "raw": True,
                "to_uv": uv_metal_tf,
            },
            "scale": bump_scale_body,
            "bsdf": {
                "type": "roughconductor",
                "distribution": "ggx",
                "eta": {"type": "rgb", "value": eta_j},
                "k": {"type": "rgb", "value": k_j},
                "specular_reflectance": {"type": "rgb", "value": spec_j},
                "alpha_u": {
                    "type": "bitmap",
                    "bitmap": mi.Bitmap(alpha_u_map),
                    "raw": True,
                    "to_uv": uv_metal_tf,
                },
                "alpha_v": {
                    "type": "bitmap",
                    "bitmap": mi.Bitmap(alpha_v_map),
                    "raw": True,
                    "to_uv": uv_metal_tf,
                },
            },
        }
    )

    # Inner hole wall: slightly rougher unpolished die-cast cavity (realistic dark interior shadow!)
    hole_wall_alpha = float(rng.uniform(0.20, 0.38))
    hole_tint_scale = float(rng.uniform(0.50, 0.80))
    bsdf_hole_wall = mi.load_dict(
        {
            "type": "roughconductor",
            "distribution": "ggx",
            "eta": {"type": "rgb", "value": eta_j},
            "k": {"type": "rgb", "value": k_j},
            "specular_reflectance": {
                "type": "rgb",
                "value": [c * hole_tint_scale for c in spec_j],
            },
            "alpha": hole_wall_alpha,
        }
    )

    # Localized rail fade-out slope & inner basin bevel wall: same alloy with crisp bevel sheen
    bevel_rough_mult = float(rng.uniform(0.75, 1.15))
    bevel_au = np.clip(alpha_u_map * bevel_rough_mult, 0.035, 0.45).astype(np.float32)
    bevel_av = np.clip(alpha_v_map * bevel_rough_mult, 0.035, 0.45).astype(np.float32)
    bsdf_bevel = mi.load_dict(
        {
            "type": "bumpmap",
            "texture": {
                "type": "bitmap",
                "bitmap": mi.Bitmap(bump_map),
                "raw": True,
                "to_uv": uv_metal_tf,
            },
            "scale": bump_scale_bevel,
            "bsdf": {
                "type": "roughconductor",
                "distribution": "ggx",
                "eta": {"type": "rgb", "value": eta_j},
                "k": {"type": "rgb", "value": k_j},
                "specular_reflectance": {"type": "rgb", "value": spec_j},
                "alpha_u": {
                    "type": "bitmap",
                    "bitmap": mi.Bitmap(bevel_au),
                    "raw": True,
                    "to_uv": uv_metal_tf,
                },
                "alpha_v": {
                    "type": "bitmap",
                    "bitmap": mi.Bitmap(bevel_av),
                    "raw": True,
                    "to_uv": uv_metal_tf,
                },
            },
        }
    )

    # Sparkling EDM / frosted anti-slip recess: high-contrast normalmap + bimodal metallic sparkle roughness
    frosted_tint_scale = float(rng.uniform(0.74, 0.92))
    bsdf_frosted = mi.load_dict(
        {
            "type": "normalmap",
            "normalmap": {
                "type": "bitmap",
                "bitmap": mi.Bitmap(edm_nmap),
                "raw": True,
                "to_uv": uv_edm_tf,
            },
            "bsdf": {
                "type": "roughconductor",
                "distribution": "ggx",
                "eta": {"type": "rgb", "value": eta_j},
                "k": {"type": "rgb", "value": k_j},
                "specular_reflectance": {
                    "type": "rgb",
                    "value": [c * frosted_tint_scale for c in spec_j],
                },
                "alpha": {
                    "type": "bitmap",
                    "bitmap": mi.Bitmap(edm_rmap),
                    "raw": True,
                    "to_uv": uv_edm_tf,
                },
            },
        }
    )

    bsdf_baseplate = mi.load_dict(
        {
            "type": "roughplastic",
            "distribution": "ggx",
            "alpha": float(board_meta["board_roughness"]),
            "int_ior": 1.49,
            "diffuse_reflectance": {
                "type": "bitmap",
                "bitmap": mi.Bitmap(board_tex),
                "raw": True,
            },
        }
    )

    bsdf_map = {
        "metal_body": bsdf_metal_body,
        "hole_wall": bsdf_hole_wall,
        "rail_bevel_slope": bsdf_bevel,
        "frosted_recess": bsdf_frosted,
    }

    # 2. Sample camera pose:
    #    ~50% tight upright/horizontal macro framing (64%~85% frame height/width!)
    #    ~50% free oblique (20°~40°) & full 360° rotated framing!
    if framing_mode == "random":
        framing_mode = "macro_aligned" if (float(rng.random()) < 0.50) else "oblique_free"

    part_len = float(max(part.bbox_max[0] - part.bbox_min[0], part.bbox_max[1] - part.bbox_min[1]))
    part_center = 0.5 * (part.bbox_min + part.bbox_max)
    fov_deg = float(rng.uniform(24.0, 40.0))
    half_fov_rad = math.radians(fov_deg * 0.5)

    if framing_mode == "macro_aligned":
        # Near-orthogonal to mild tilt (0.8°~14°), tight macro 66%~84% frame span, upright or horizontal!
        tilt_deg = float(rng.uniform(0.8, 14.0))
        cam_azim_deg = float(rng.uniform(0.0, 360.0))
        fill_frac = float(rng.uniform(0.68, 0.85))
        cam_dist = (0.5 * part_len / fill_frac) / math.tan(half_fov_rad)
        jitter_xy = part_len * float(rng.uniform(0.0, 0.032))
        j_ang = float(rng.uniform(0.0, 2 * math.pi))
        target = np.array(
            [
                float(part_center[0] + jitter_xy * math.cos(j_ang)),
                float(part_center[1] + jitter_xy * math.sin(j_ang)),
                float(part_center[2] * 0.55),
            ],
            dtype=np.float64,
        )
        tilt_rad = math.radians(tilt_deg)
        az_rad = math.radians(cam_azim_deg)
        cam_dir = np.array(
            [
                math.sin(tilt_rad) * math.cos(az_rad),
                math.sin(tilt_rad) * math.sin(az_rad),
                math.cos(tilt_rad),
            ],
            dtype=np.float64,
        )
        cam_origin = target + cam_dist * cam_dir

        # Align image UP close to +X/-X (upright vertical part) or +Y/-Y (horizontal part), ±8° jitter
        align_axis = int(rng.choice([0, 1, 2, 3], p=[0.35, 0.35, 0.15, 0.15]))
        base_ups = [
            np.array([1.0, 0.0, 0.0]),
            np.array([-1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, -1.0, 0.0]),
        ]
        u0 = base_ups[align_axis]
        # Project u0 orthogonal to cam_dir
        u_ortho = u0 - np.dot(u0, cam_dir) * cam_dir
        u_ortho /= np.linalg.norm(u_ortho) + 1e-8
        r_ortho = np.cross(cam_dir, u_ortho)
        r_ortho /= np.linalg.norm(r_ortho) + 1e-8
        jitter_roll = math.radians(float(rng.uniform(-8.5, 8.5)))
        cam_up = math.cos(jitter_roll) * u_ortho + math.sin(jitter_roll) * r_ortho
    else:
        # Oblique 20°~40° free rotation & azimuth
        tilt_deg = float(rng.uniform(20.0, 40.0))
        cam_azim_deg = float(rng.uniform(0.0, 360.0))
        cam_roll_deg = float(rng.uniform(0.0, 360.0))
        fill_frac = float(rng.uniform(0.62, 0.80))
        cam_dist = (0.5 * part_len / fill_frac) / math.tan(half_fov_rad)
        jitter_xy = part_len * float(rng.uniform(0.0, 0.045))
        j_ang = float(rng.uniform(0.0, 2 * math.pi))
        target = np.array(
            [
                float(part_center[0] + jitter_xy * math.cos(j_ang)),
                float(part_center[1] + jitter_xy * math.sin(j_ang)),
                float(part_center[2] * 0.50),
            ],
            dtype=np.float64,
        )
        tilt_rad = math.radians(tilt_deg)
        az_rad = math.radians(cam_azim_deg)
        cam_dir = np.array(
            [
                math.sin(tilt_rad) * math.cos(az_rad),
                math.sin(tilt_rad) * math.sin(az_rad),
                math.cos(tilt_rad),
            ],
            dtype=np.float64,
        )
        cam_origin = target + cam_dist * cam_dir
        ref_up = np.array([0.0, 1.0, 0.0]) if abs(cam_dir[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        right_v = np.cross(ref_up, cam_dir)
        right_v /= np.linalg.norm(right_v)
        up_v = np.cross(cam_dir, right_v)
        roll_rad = math.radians(cam_roll_deg)
        cam_up = math.cos(roll_rad) * up_v + math.sin(roll_rad) * right_v

    sensor_dict = {
        "type": "perspective",
        "fov": fov_deg,
        "to_world": mi.ScalarTransform4f().look_at(
            origin=cam_origin.tolist(),
            target=target.tolist(),
            up=cam_up.tolist(),
        ),
        "film": {
            "type": "hdrfilm",
            "width": resolution,
            "height": resolution,
            "rfilter": {"type": "gaussian", "stddev": 0.45},
        },
        "sampler": {"type": "independent", "sample_count": spp},
    }

    # 3. Sample challenging lighting:
    #    - Primary directional/area key light (drives hard deep hole-wall shadows + bevel light breaks)
    #    - Specular LED strip glare bar (creates authentic 1%~5% clipped white glare bands on electroplated chrome!)
    key_elev_deg = float(rng.uniform(22.0, 70.0))
    if force_harsh_glare:
        key_azim_deg = (cam_azim_deg + 180.0 + float(rng.uniform(-35.0, 35.0))) % 360.0
        key_elev_deg = float(np.clip(90.0 - tilt_deg + rng.uniform(-18.0, 12.0), 26.0, 76.0))
    else:
        key_azim_deg = float(rng.uniform(0.0, 360.0))

    key_dist = float(rng.uniform(95.0, 160.0))
    # Rectangular LED bar shape (elongated on ~60% of scenes -> realistic linear white glare bar!)
    if float(rng.random()) < 0.65:
        key_w = float(rng.uniform(6.0, 14.0))
        key_h = float(rng.uniform(28.0, 56.0))
    else:
        key_w = float(rng.uniform(9.0, 24.0))
        key_h = key_w

    ke_rad = math.radians(key_elev_deg)
    ka_rad = math.radians(key_azim_deg)
    key_pos = np.array(
        [
            key_dist * math.cos(ke_rad) * math.cos(ka_rad),
            key_dist * math.cos(ke_rad) * math.sin(ka_rad),
            key_dist * math.sin(ke_rad),
        ],
        dtype=np.float64,
    )
    vec_ct = target - cam_origin
    vec_ck = key_pos - cam_origin
    if np.dot(vec_ck, vec_ct) > 0:
        proj_t = np.dot(vec_ck, vec_ct) / (np.dot(vec_ct, vec_ct) + 1e-8)
        if 0.0 < proj_t < 1.0 and np.linalg.norm(vec_ck - proj_t * vec_ct) < max(key_w, key_h) * 1.1:
            key_pos = key_pos * 1.65

    key_temp = float(rng.uniform(-0.12, 0.12))
    key_flux = float(rng.uniform(10000.0, 26000.0))
    if force_harsh_glare or finish_type == "electroplated":
        key_flux *= float(rng.uniform(1.15, 1.60))
    key_power = key_flux / max(key_w * key_h, 30.0)
    key_rad_rgb = [key_power * (1.0 + key_temp), key_power, key_power * (1.0 - key_temp)]

    key_look = (
        mi.ScalarTransform4f().look_at(
            origin=key_pos.tolist(),
            target=[0.0, 0.0, 0.0],
            up=[0.0, 0.0, 1.0] if key_elev_deg < 82.0 else [1.0, 0.0, 0.0],
        )
        @ mi.ScalarTransform4f().rotate([0, 0, 1], float(rng.uniform(0, 180)))
        @ mi.ScalarTransform4f().scale([key_w * 0.5, key_h * 0.5, 1.0])
    )

    scene_dict: dict[str, Any] = {
        "type": "scene",
        "integrator": {"type": "path", "max_depth": 6, "rr_depth": 4},
        "sensor": sensor_dict,
        "envmap": {
            "type": "envmap",
            "bitmap": mi.Bitmap(env_hdr),
            "scale": float(rng.uniform(0.75, 1.35)),
            "to_world": mi.ScalarTransform4f().rotate([0, 0, 1], float(rng.uniform(0, 360)))
            @ mi.ScalarTransform4f().rotate([1, 0, 0], 90.0),
        },
        "key_light": {
            "type": "rectangle",
            "to_world": key_look,
            "emitter": {
                "type": "area",
                "radiance": {"type": "rgb", "value": key_rad_rgb},
            },
        },
        "baseplate": _make_baseplate_mesh(board_size_mm, bsdf_baseplate),
    }

    # Secondary crisp specular rim/bevel light on 65% of scenes (lights up EDM sparkle & rail bevels!)
    if float(rng.random()) < 0.65:
        rim_az = (key_azim_deg + float(rng.uniform(85.0, 230.0))) % 360.0
        rim_el = float(rng.uniform(20.0, 56.0))
        rim_dist = float(rng.uniform(105.0, 165.0))
        rim_w = float(rng.uniform(8.0, 22.0))
        rim_h = float(rng.uniform(18.0, 44.0))
        ra_r, re_r = math.radians(rim_az), math.radians(rim_el)
        rim_pos = [
            rim_dist * math.cos(re_r) * math.cos(ra_r),
            rim_dist * math.cos(re_r) * math.sin(ra_r),
            rim_dist * math.sin(re_r),
        ]
        rim_pwr = float(rng.uniform(6000.0, 18000.0)) / max(rim_w * rim_h, 40.0)
        rim_tint = -key_temp * 0.5
        scene_dict["rim_light"] = {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().look_at(
                origin=rim_pos, target=[0.0, 0.0, 0.0], up=[0.0, 0.0, 1.0]
            )
            @ mi.ScalarTransform4f().scale([rim_w * 0.5, rim_h * 0.5, 1.0]),
            "emitter": {
                "type": "area",
                "radiance": {
                    "type": "rgb",
                    "value": [rim_pwr * (1.0 + rim_tint), rim_pwr, rim_pwr * (1.0 - rim_tint)],
                },
            },
        }

    for sm in part.submeshes:
        scene_dict[f"part_{sm.name}"] = _build_mi_mesh(
            sm.name,
            sm.vertices,
            sm.faces,
            normals=sm.normals,
            uvs=sm.uvs,
            bsdf=bsdf_map[sm.material_tag],
        )

    # 4. Path-trace RGB HDR on GPU 0
    t_ren0 = time.perf_counter()
    scene_rgb = mi.load_dict(scene_dict)
    hdr_tensor = mi.render(scene_rgb, seed=int(seed % 1_000_000))
    dr.sync_thread()
    hdr_np = np.array(hdr_tensor, dtype=np.float32)
    t_ren1 = time.perf_counter()

    # 5. Exact GPU Primary-Ray Semantic Mask + Primary Depth Map (0.0 px alignment error!)
    t_msk0 = time.perf_counter()
    sensor = scene_rgb.sensors()[0]
    W = H = resolution
    xs = (np.arange(W, dtype=np.float32) + 0.5) / W
    ys = (np.arange(H, dtype=np.float32) + 0.5) / H
    gx, gy = np.meshgrid(xs, ys)
    pos_2d = mi.Point2f(gx.ravel(), gy.ravel())
    rays, _ = sensor.sample_ray(0.0, 0.0, pos_2d, mi.Point2f(0.5, 0.5))

    si_full = scene_rgb.ray_intersect(rays)
    depth_np = np.array(si_full.t, dtype=np.float32).reshape(H, W)

    all_v, all_f, face_sem = [], [], []
    v_off = 0
    for sm in part.submeshes:
        all_v.append(sm.vertices)
        all_f.append(sm.faces + v_off)
        face_sem.append(np.full(len(sm.faces), sm.semantic_id, dtype=np.uint8))
        v_off += len(sm.vertices)
    sem_metal_mesh = _build_mi_mesh("sem_metal", np.vstack(all_v), np.vstack(all_f))
    face_sem_arr = np.concatenate(face_sem)
    scene_sem_metal = mi.load_dict({"type": "scene", "m": sem_metal_mesh})

    si_m = scene_sem_metal.ray_intersect(rays)
    dr.sync_thread()
    hit_m = np.array(si_m.is_valid(), dtype=bool)
    prim_m = np.array(si_m.prim_index, dtype=np.uint32)

    mask_flat = np.full(H * W, SEM_BACKGROUND, dtype=np.uint8)
    mask_flat[hit_m] = face_sem_arr[prim_m[hit_m]]

    if part.hole_top_apertures and part.hole_bot_apertures:
        def _build_aperture_scene(disks: list[ApertureDisk], tag: str):
            dv, df, dh = [], [], []
            off = 0
            for d in disks:
                dv.append(d.vertices)
                df.append(d.faces + off)
                dh.append(np.full(len(d.faces), d.hole_id, dtype=np.int32))
                off += len(d.vertices)
            mesh_d = _build_mi_mesh(tag, np.vstack(dv), np.vstack(df))
            return mi.load_dict({"type": "scene", "d": mesh_d}), np.concatenate(dh)

        scene_htop, htop_ids = _build_aperture_scene(part.hole_top_apertures, "hole_top")
        scene_hbot, hbot_ids = _build_aperture_scene(part.hole_bot_apertures, "hole_bot")

        si_top = scene_htop.ray_intersect(rays)
        si_bot = scene_hbot.ray_intersect(rays)
        dr.sync_thread()
        hit_top = np.array(si_top.is_valid(), dtype=bool)
        hit_bot = np.array(si_bot.is_valid(), dtype=bool)
        prim_top = np.array(si_top.prim_index, dtype=np.uint32)
        prim_bot = np.array(si_bot.prim_index, dtype=np.uint32)

        cand = (~hit_m) & hit_top & hit_bot
        if np.any(cand):
            same_hole = htop_ids[prim_top[cand]] == hbot_ids[prim_bot[cand]]
            cand_idx = np.flatnonzero(cand)[same_hole]
            mask_flat[cand_idx] = SEM_SEE_THROUGH_HOLE

    mask_u8 = mask_flat.reshape(H, W)
    t_msk1 = time.perf_counter()

    # 6. Dirty camera post-processing
    t_post0 = time.perf_counter()
    rgb_u8, post_meta = _apply_dirty_camera_postprocess(
        hdr_np, depth_np, mask_u8, rng, force_harsh_glare=force_harsh_glare
    )
    t_post1 = time.perf_counter()

    class_pcts = {int(c): round(float((mask_u8 == c).mean() * 100.0), 3) for c in range(5)}

    meta = {
        **part.metadata,
        **board_meta,
        **env_meta,
        **post_meta,
        "alloy": alloy_name,
        "finish_type": finish_type,
        "framing_mode": framing_mode,
        "cam_tilt_deg": round(tilt_deg, 1),
        "cam_azim_deg": round(cam_azim_deg, 1),
        "cam_fov_deg": round(fov_deg, 1),
        "key_elev_deg": round(key_elev_deg, 1),
        "key_azim_deg": round(key_azim_deg, 1),
        "spp": spp,
        "class_pixel_pct": class_pcts,
    }

    return RenderResult(
        rgb_uint8=rgb_u8,
        mask_uint8=mask_u8,
        render_time_s=t_ren1 - t_ren0,
        mask_time_s=t_msk1 - t_msk0,
        post_time_s=t_post1 - t_post0,
        total_time_s=t_post1 - t_start,
        metadata=meta,
    )


def render_prepared_gpu_only(
    assets: dict[str, Any],
    resolution: int = 1024,
    spp: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Run GPU 0 Mitsuba OptiX path tracing + exact primary-ray mask on CPU-prepared assets.

    Returns (hdr_np, depth_np, mask_u8, meta_partial) for async CPU postprocessing.
    """
    init_mitsuba_gpu0()
    t0 = time.perf_counter()

    seed: int = assets["seed"]
    part: GeneratedPart = assets["part"]
    rng = np.random.default_rng(seed + 19381)

    eta_j = assets["eta_j"]
    k_j = assets["k_j"]
    spec_j = assets["spec_j"]
    alpha_u_map = assets["alpha_u_map"]
    alpha_v_map = assets["alpha_v_map"]
    bump_map = assets["bump_map"]
    bump_scale_body = assets["bump_scale_body"]
    bump_scale_bevel = assets["bump_scale_bevel"]
    edm_nmap = assets["edm_nmap"]
    edm_rmap = assets["edm_rmap"]
    board_size_mm = assets["board_size_mm"]
    board_tex = assets["board_tex"]
    board_meta = assets["board_meta"]
    env_hdr = assets["env_hdr"]
    env_meta = assets["env_meta"]
    framing_mode = assets["framing_mode"]
    force_harsh_glare = assets["force_harsh_glare"]
    finish_type = assets["finish_type"]

    uv_metal_scale = float(rng.uniform(1.0 / 18.0, 1.0 / 10.0))
    uv_metal_tf = mi.ScalarTransform4f().scale([uv_metal_scale, uv_metal_scale, 1.0])
    uv_edm_scale = float(rng.uniform(1.0 / 9.0, 1.0 / 5.5))
    uv_edm_tf = mi.ScalarTransform4f().scale([uv_edm_scale, uv_edm_scale, 1.0])

    bsdf_metal_body = mi.load_dict(
        {
            "type": "bumpmap",
            "texture": {"type": "bitmap", "bitmap": mi.Bitmap(bump_map), "raw": True, "to_uv": uv_metal_tf},
            "scale": bump_scale_body,
            "bsdf": {
                "type": "roughconductor",
                "distribution": "ggx",
                "eta": {"type": "rgb", "value": eta_j},
                "k": {"type": "rgb", "value": k_j},
                "specular_reflectance": {"type": "rgb", "value": spec_j},
                "alpha_u": {"type": "bitmap", "bitmap": mi.Bitmap(alpha_u_map), "raw": True, "to_uv": uv_metal_tf},
                "alpha_v": {"type": "bitmap", "bitmap": mi.Bitmap(alpha_v_map), "raw": True, "to_uv": uv_metal_tf},
            },
        }
    )

    hole_tint_scale = float(rng.uniform(0.50, 0.80))
    bsdf_hole_wall = mi.load_dict(
        {
            "type": "roughconductor",
            "distribution": "ggx",
            "eta": {"type": "rgb", "value": eta_j},
            "k": {"type": "rgb", "value": k_j},
            "specular_reflectance": {"type": "rgb", "value": [c * hole_tint_scale for c in spec_j]},
            "alpha": float(rng.uniform(0.20, 0.38)),
        }
    )

    bevel_rough_mult = float(rng.uniform(0.75, 1.15))
    bevel_au = np.clip(alpha_u_map * bevel_rough_mult, 0.035, 0.45).astype(np.float32)
    bevel_av = np.clip(alpha_v_map * bevel_rough_mult, 0.035, 0.45).astype(np.float32)
    bsdf_bevel = mi.load_dict(
        {
            "type": "bumpmap",
            "texture": {"type": "bitmap", "bitmap": mi.Bitmap(bump_map), "raw": True, "to_uv": uv_metal_tf},
            "scale": bump_scale_bevel,
            "bsdf": {
                "type": "roughconductor",
                "distribution": "ggx",
                "eta": {"type": "rgb", "value": eta_j},
                "k": {"type": "rgb", "value": k_j},
                "specular_reflectance": {"type": "rgb", "value": spec_j},
                "alpha_u": {"type": "bitmap", "bitmap": mi.Bitmap(bevel_au), "raw": True, "to_uv": uv_metal_tf},
                "alpha_v": {"type": "bitmap", "bitmap": mi.Bitmap(bevel_av), "raw": True, "to_uv": uv_metal_tf},
            },
        }
    )

    frosted_tint_scale = float(rng.uniform(0.74, 0.92))
    bsdf_frosted = mi.load_dict(
        {
            "type": "normalmap",
            "normalmap": {"type": "bitmap", "bitmap": mi.Bitmap(edm_nmap), "raw": True, "to_uv": uv_edm_tf},
            "bsdf": {
                "type": "roughconductor",
                "distribution": "ggx",
                "eta": {"type": "rgb", "value": eta_j},
                "k": {"type": "rgb", "value": k_j},
                "specular_reflectance": {"type": "rgb", "value": [c * frosted_tint_scale for c in spec_j]},
                "alpha": {"type": "bitmap", "bitmap": mi.Bitmap(edm_rmap), "raw": True, "to_uv": uv_edm_tf},
            },
        }
    )

    bsdf_baseplate = mi.load_dict(
        {
            "type": "roughplastic",
            "distribution": "ggx",
            "alpha": float(board_meta["board_roughness"]),
            "int_ior": 1.49,
            "diffuse_reflectance": {"type": "bitmap", "bitmap": mi.Bitmap(board_tex), "raw": True},
        }
    )
    bsdf_map = {
        "metal_body": bsdf_metal_body,
        "hole_wall": bsdf_hole_wall,
        "rail_bevel_slope": bsdf_bevel,
        "frosted_recess": bsdf_frosted,
    }

    part_len = float(max(part.bbox_max[0] - part.bbox_min[0], part.bbox_max[1] - part.bbox_min[1]))
    part_center = 0.5 * (part.bbox_min + part.bbox_max)
    fov_deg = float(rng.uniform(24.0, 40.0))
    half_fov_rad = math.radians(fov_deg * 0.5)

    if framing_mode == "macro_aligned":
        tilt_deg = float(rng.uniform(0.8, 14.0))
        cam_azim_deg = float(rng.uniform(0.0, 360.0))
        fill_frac = float(rng.uniform(0.68, 0.85))
        cam_dist = (0.5 * part_len / fill_frac) / math.tan(half_fov_rad)
        jitter_xy = part_len * float(rng.uniform(0.0, 0.032))
        j_ang = float(rng.uniform(0.0, 2 * math.pi))
        target = np.array(
            [
                float(part_center[0] + jitter_xy * math.cos(j_ang)),
                float(part_center[1] + jitter_xy * math.sin(j_ang)),
                float(part_center[2] * 0.55),
            ],
            dtype=np.float64,
        )
        tilt_rad, az_rad = math.radians(tilt_deg), math.radians(cam_azim_deg)
        cam_dir = np.array(
            [math.sin(tilt_rad) * math.cos(az_rad), math.sin(tilt_rad) * math.sin(az_rad), math.cos(tilt_rad)],
            dtype=np.float64,
        )
        cam_origin = target + cam_dist * cam_dir
        align_axis = int(rng.choice([0, 1, 2, 3], p=[0.35, 0.35, 0.15, 0.15]))
        u0 = [np.array([1.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, -1.0, 0.0])][align_axis]
        u_ortho = u0 - np.dot(u0, cam_dir) * cam_dir
        u_ortho /= np.linalg.norm(u_ortho) + 1e-8
        r_ortho = np.cross(cam_dir, u_ortho)
        r_ortho /= np.linalg.norm(r_ortho) + 1e-8
        jr = math.radians(float(rng.uniform(-8.5, 8.5)))
        cam_up = math.cos(jr) * u_ortho + math.sin(jr) * r_ortho
    else:
        tilt_deg = float(rng.uniform(20.0, 40.0))
        cam_azim_deg = float(rng.uniform(0.0, 360.0))
        cam_roll_deg = float(rng.uniform(0.0, 360.0))
        fill_frac = float(rng.uniform(0.62, 0.80))
        cam_dist = (0.5 * part_len / fill_frac) / math.tan(half_fov_rad)
        jitter_xy = part_len * float(rng.uniform(0.0, 0.045))
        j_ang = float(rng.uniform(0.0, 2 * math.pi))
        target = np.array(
            [
                float(part_center[0] + jitter_xy * math.cos(j_ang)),
                float(part_center[1] + jitter_xy * math.sin(j_ang)),
                float(part_center[2] * 0.50),
            ],
            dtype=np.float64,
        )
        tilt_rad, az_rad = math.radians(tilt_deg), math.radians(cam_azim_deg)
        cam_dir = np.array(
            [math.sin(tilt_rad) * math.cos(az_rad), math.sin(tilt_rad) * math.sin(az_rad), math.cos(tilt_rad)],
            dtype=np.float64,
        )
        cam_origin = target + cam_dist * cam_dir
        ref_up = np.array([0.0, 1.0, 0.0]) if abs(cam_dir[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        right_v = np.cross(ref_up, cam_dir)
        right_v /= np.linalg.norm(right_v)
        up_v = np.cross(cam_dir, right_v)
        rr = math.radians(cam_roll_deg)
        cam_up = math.cos(rr) * up_v + math.sin(rr) * right_v

    sensor_dict = {
        "type": "perspective",
        "fov": fov_deg,
        "to_world": mi.ScalarTransform4f().look_at(origin=cam_origin.tolist(), target=target.tolist(), up=cam_up.tolist()),
        "film": {"type": "hdrfilm", "width": resolution, "height": resolution, "rfilter": {"type": "gaussian", "stddev": 0.45}},
        "sampler": {"type": "independent", "sample_count": spp},
    }

    key_elev_deg = float(rng.uniform(22.0, 70.0))
    if force_harsh_glare:
        key_azim_deg = (cam_azim_deg + 180.0 + float(rng.uniform(-35.0, 35.0))) % 360.0
        key_elev_deg = float(np.clip(90.0 - tilt_deg + rng.uniform(-18.0, 12.0), 26.0, 76.0))
    else:
        key_azim_deg = float(rng.uniform(0.0, 360.0))

    key_dist = float(rng.uniform(95.0, 160.0))
    if float(rng.random()) < 0.65:
        key_w, key_h = float(rng.uniform(6.0, 14.0)), float(rng.uniform(28.0, 56.0))
    else:
        key_w = key_h = float(rng.uniform(9.0, 24.0))

    ke_r, ka_r = math.radians(key_elev_deg), math.radians(key_azim_deg)
    key_pos = np.array(
        [key_dist * math.cos(ke_r) * math.cos(ka_r), key_dist * math.cos(ke_r) * math.sin(ka_r), key_dist * math.sin(ke_r)],
        dtype=np.float64,
    )
    vec_ct = target - cam_origin
    vec_ck = key_pos - cam_origin
    if np.dot(vec_ck, vec_ct) > 0:
        proj_t = np.dot(vec_ck, vec_ct) / (np.dot(vec_ct, vec_ct) + 1e-8)
        if 0.0 < proj_t < 1.0 and np.linalg.norm(vec_ck - proj_t * vec_ct) < max(key_w, key_h) * 1.1:
            key_pos = key_pos * 1.65

    key_temp = float(rng.uniform(-0.12, 0.12))
    key_flux = float(rng.uniform(10000.0, 26000.0))
    if force_harsh_glare or finish_type == "electroplated":
        key_flux *= float(rng.uniform(1.15, 1.60))
    key_power = key_flux / max(key_w * key_h, 30.0)
    key_rad_rgb = [key_power * (1.0 + key_temp), key_power, key_power * (1.0 - key_temp)]
    key_look = (
        mi.ScalarTransform4f().look_at(
            origin=key_pos.tolist(),
            target=[0.0, 0.0, 0.0],
            up=[0.0, 0.0, 1.0] if key_elev_deg < 82.0 else [1.0, 0.0, 0.0],
        )
        @ mi.ScalarTransform4f().rotate([0, 0, 1], float(rng.uniform(0, 180)))
        @ mi.ScalarTransform4f().scale([key_w * 0.5, key_h * 0.5, 1.0])
    )

    scene_dict: dict[str, Any] = {
        "type": "scene",
        "integrator": {"type": "path", "max_depth": 6, "rr_depth": 4},
        "sensor": sensor_dict,
        "envmap": {
            "type": "envmap",
            "bitmap": mi.Bitmap(env_hdr),
            "scale": float(rng.uniform(0.75, 1.35)),
            "to_world": mi.ScalarTransform4f().rotate([0, 0, 1], float(rng.uniform(0, 360)))
            @ mi.ScalarTransform4f().rotate([1, 0, 0], 90.0),
        },
        "key_light": {
            "type": "rectangle",
            "to_world": key_look,
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": key_rad_rgb}},
        },
        "baseplate": _make_baseplate_mesh(board_size_mm, bsdf_baseplate),
    }

    if float(rng.random()) < 0.65:
        rim_az = (key_azim_deg + float(rng.uniform(85.0, 230.0))) % 360.0
        rim_el = float(rng.uniform(20.0, 56.0))
        rim_dist = float(rng.uniform(105.0, 165.0))
        rim_w, rim_h = float(rng.uniform(8.0, 22.0)), float(rng.uniform(18.0, 44.0))
        ra_r, re_r = math.radians(rim_az), math.radians(rim_el)
        rim_pos = [rim_dist * math.cos(re_r) * math.cos(ra_r), rim_dist * math.cos(re_r) * math.sin(ra_r), rim_dist * math.sin(re_r)]
        rim_pwr = float(rng.uniform(6000.0, 18000.0)) / max(rim_w * rim_h, 40.0)
        rim_tint = -key_temp * 0.5
        scene_dict["rim_light"] = {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().look_at(origin=rim_pos, target=[0.0, 0.0, 0.0], up=[0.0, 0.0, 1.0])
            @ mi.ScalarTransform4f().scale([rim_w * 0.5, rim_h * 0.5, 1.0]),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [rim_pwr * (1.0 + rim_tint), rim_pwr, rim_pwr * (1.0 - rim_tint)]}},
        }

    for sm in part.submeshes:
        scene_dict[f"part_{sm.name}"] = _build_mi_mesh(
            sm.name, sm.vertices, sm.faces, normals=sm.normals, uvs=sm.uvs, bsdf=bsdf_map[sm.material_tag]
        )

    scene_rgb = mi.load_dict(scene_dict)
    hdr_np = np.array(mi.render(scene_rgb, seed=int(seed % 1_000_000)), dtype=np.float32)

    sensor = scene_rgb.sensors()[0]
    W = H = resolution
    xs = (np.arange(W, dtype=np.float32) + 0.5) / W
    ys = (np.arange(H, dtype=np.float32) + 0.5) / H
    gx, gy = np.meshgrid(xs, ys)
    rays, _ = sensor.sample_ray(0.0, 0.0, mi.Point2f(gx.ravel(), gy.ravel()), mi.Point2f(0.5, 0.5))
    depth_np = np.array(scene_rgb.ray_intersect(rays).t, dtype=np.float32).reshape(H, W)

    all_v, all_f, face_sem = [], [], []
    v_off = 0
    for sm in part.submeshes:
        all_v.append(sm.vertices)
        all_f.append(sm.faces + v_off)
        face_sem.append(np.full(len(sm.faces), sm.semantic_id, dtype=np.uint8))
        v_off += len(sm.vertices)
    scene_sem_metal = mi.load_dict({"type": "scene", "m": _build_mi_mesh("sem_metal", np.vstack(all_v), np.vstack(all_f))})
    face_sem_arr = np.concatenate(face_sem)

    si_m = scene_sem_metal.ray_intersect(rays)
    dr.sync_thread()
    hit_m = np.array(si_m.is_valid(), dtype=bool)
    prim_m = np.array(si_m.prim_index, dtype=np.uint32)

    mask_flat = np.full(H * W, SEM_BACKGROUND, dtype=np.uint8)
    mask_flat[hit_m] = face_sem_arr[prim_m[hit_m]]

    if part.hole_top_apertures and part.hole_bot_apertures:
        def _build_ap(disks: list[ApertureDisk], tag: str):
            dv, df, dh = [], [], []
            off = 0
            for d in disks:
                dv.append(d.vertices)
                df.append(d.faces + off)
                dh.append(np.full(len(d.faces), d.hole_id, dtype=np.int32))
                off += len(d.vertices)
            return mi.load_dict({"type": "scene", "d": _build_mi_mesh(tag, np.vstack(dv), np.vstack(df))}), np.concatenate(dh)

        scene_htop, htop_ids = _build_ap(part.hole_top_apertures, "hole_top")
        scene_hbot, hbot_ids = _build_ap(part.hole_bot_apertures, "hole_bot")
        si_top = scene_htop.ray_intersect(rays)
        si_bot = scene_hbot.ray_intersect(rays)
        dr.sync_thread()
        cand = (~hit_m) & np.array(si_top.is_valid(), dtype=bool) & np.array(si_bot.is_valid(), dtype=bool)
        if np.any(cand):
            same = htop_ids[np.array(si_top.prim_index, dtype=np.uint32)[cand]] == hbot_ids[np.array(si_bot.prim_index, dtype=np.uint32)[cand]]
            mask_flat[np.flatnonzero(cand)[same]] = SEM_SEE_THROUGH_HOLE

    mask_u8 = mask_flat.reshape(H, W)
    gpu_elapsed = time.perf_counter() - t0
    class_pcts = {int(c): round(float((mask_u8 == c).mean() * 100.0), 3) for c in range(5)}

    meta_partial = {
        **part.metadata,
        **board_meta,
        **env_meta,
        "alloy": assets["alloy_name"],
        "finish_type": finish_type,
        "framing_mode": framing_mode,
        "force_harsh_glare": force_harsh_glare,
        "cam_tilt_deg": round(tilt_deg, 1),
        "cam_azim_deg": round(cam_azim_deg, 1),
        "cam_fov_deg": round(fov_deg, 1),
        "key_elev_deg": round(key_elev_deg, 1),
        "key_azim_deg": round(key_azim_deg, 1),
        "spp": spp,
        "gpu_time_s": round(gpu_elapsed, 4),
        "class_pixel_pct": class_pcts,
    }
    return hdr_np, depth_np, mask_u8, meta_partial

