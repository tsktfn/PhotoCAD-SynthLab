"""Truth definitions of the hardware_5families blind exam (12 parts).

Pure data: every part is one family / variant with explicit parameters (spec frame of the PhotoCAD-Core family, mm),
the TRUE process values it is cast with (draft / rounds deliberately away from the solver's process priors, so the
exam measures robustness to them instead of reproducing them), material, and where it lies on the light-table stage
for the two capture poses (front up, then flipped about its own x axis).

Nothing here is given to the solver: `make_truth.py` writes it to `truth/truth.json`, and the blind capture folders
carry images plus `capture_manifest.json` (camera metadata only) under an anonymous sample id.
"""
from __future__ import annotations

# Solver-side process priors are NOT defined here (they live in the PhotoCAD-Core recipe). Truth values below differ
# from them on purpose: outer draft 0.8-1.5 deg, hole draft 0.7-1.6 deg, recess draft 2.5-4 deg, rounds +-40 %.

STAGE = {
    "board_spec": "charuco-a4-v3",
    "board": "L",
    "board_film_thickness_mm": 0.10,   # printed film lying on the glass stage; the part sits on the glass in its window
    "window_page_mm": [40.0, 43.0, 50.0, 30.0],
}

MATERIALS = {
    # name: (eta_rgb, k_rgb, alpha, specular tint)
    "nickel_plated": ([2.15, 1.88, 1.60], [4.28, 3.92, 3.52], 0.07, [0.96, 0.94, 0.90]),
    "chrome_plated": ([3.15, 3.15, 2.38], [3.35, 3.35, 3.15], 0.05, [0.98, 0.98, 1.00]),
    "zinc_plated": ([2.12, 2.08, 2.00], [5.35, 5.18, 4.95], 0.10, [0.93, 0.93, 0.94]),
    "satin_zamak": ([1.75, 1.62, 1.50], [6.10, 5.70, 5.20], 0.16, [0.86, 0.86, 0.85]),
    "dark_gunmetal": ([2.40, 2.35, 2.30], [2.45, 2.40, 2.38], 0.09, [0.48, 0.50, 0.55]),
    "antique_brass": ([0.44, 0.53, 1.10], [3.70, 2.85, 2.10], 0.12, [0.92, 0.80, 0.58]),
}


def _proc(od, hd, rd, pd, orr, hr, rr):
    return {"outer_draft_deg": od, "hole_draft_deg": hd, "recess_draft_deg": rd, "pin_draft_deg": pd,
            "outer_round_mm": orr, "hole_round_mm": hr, "recess_round_mm": rr}


def _place(top_deg, top_xy, back_deg, back_xy):
    """Stage placement: rotation about the stage normal (deg) and planform-centre offset from the window centre (mm,
    page axes), for the front-up pose and the flipped pose."""
    return {"top": {"rot_deg": top_deg, "offset_mm": list(top_xy)},
            "back": {"rot_deg": back_deg, "offset_mm": list(back_xy)}}


SAMPLES: list[dict] = [
    {"id": "HW01", "kind": "hardware", "family": "multi_aperture_tab", "variant": "flat", "size": "A",
     "params": {"length_mm": 30.0, "w_body_mm": 7.0, "w_head_mm": 4.6, "l_head_mm": 9.0, "r_tail_mm": 2.0,
                "r_step_out_mm": 0.8, "r_step_in_mm": 0.6, "r_head_mm": 1.2},
     "apertures": [
         {"id": "A1", "kind": "circle", "params": {"cx": 5.0, "cy": 2.4, "r": 1.25}},
         {"id": "A2", "kind": "slot", "params": {"cx": 11.8, "cy": -1.2, "half_span": 2.0, "r": 0.9, "angle": 0.30}},
         {"id": "A3", "kind": "teardrop", "params": {"cx": 17.4, "cy": 2.1, "big_r": 1.4, "small_r": 0.6, "dist": 2.6,
                                                     "angle": -1.20}},
         {"id": "A4", "kind": "trapezoid", "params": {"cx": 25.2, "cy": 0.0, "length": 3.6, "half_w_a": 1.6,
                                                      "half_w_b": 1.0, "r": 0.4, "angle": 0.0}}],
     "thickness_mm": 2.2, "process": _proc(1.3, 1.4, 3.0, 1.0, 0.30, 0.12, 0.08), "material": "nickel_plated",
     "placement": _place(8.0, (0.6, -0.4), -21.0, (-0.8, 0.5))},
    {"id": "HW02", "kind": "hardware", "family": "multi_aperture_tab", "variant": "full_round", "size": "B",
     "params": {"length_mm": 40.0, "w_body_mm": 6.2, "w_head_mm": 4.2, "l_head_mm": 12.0, "r_tail_mm": 2.5,
                "r_step_out_mm": 0.8, "r_step_in_mm": 0.6},
     "apertures": [
         {"id": "A1", "kind": "circle", "params": {"cx": 6.0, "cy": 0.0, "r": 2.0}},
         {"id": "A2", "kind": "slot", "params": {"cx": 16.0, "cy": 0.0, "half_span": 3.4, "r": 1.3, "angle": 0.0}},
         {"id": "A3", "kind": "trapezoid", "params": {"cx": 25.0, "cy": 0.0, "length": 4.2, "half_w_a": 2.3,
                                                      "half_w_b": 1.5, "r": 0.5, "angle": 0.0}},
         {"id": "A4", "kind": "circle", "params": {"cx": 35.6, "cy": 0.0, "r": 1.5}}],
     "thickness_mm": 2.8, "process": _proc(0.9, 0.8, 3.0, 1.0, 0.22, 0.18, 0.08), "material": "antique_brass",
     "placement": _place(-5.0, (-0.5, 0.3), 12.0, (0.4, -0.6))},
    {"id": "HW03", "kind": "hardware", "family": "closed_loop_hardware", "variant": "d_ring_ear", "size": "A",
     "params": {"length_mm": 26.0, "h_span_mm": 11.0, "w_mm": 2.6, "w_bar_mm": 3.2, "r_corner_mm": 1.5,
                "r_inner_mm": 0.8, "ear_len_mm": 6.0, "ear_w_mm": 3.5, "r_blend_mm": 1.0, "r_hole_mm": 1.4},
     "thickness_mm": 2.6, "process": _proc(1.5, 1.2, 3.0, 1.0, 0.35, 0.15, 0.08), "material": "chrome_plated",
     "placement": _place(5.0, (0.0, 0.5), -9.0, (0.6, -0.3))},
    {"id": "HW04", "kind": "hardware", "family": "closed_loop_hardware", "variant": "oval_ring_ear", "size": "B",
     "params": {"a_mm": 14.0, "b_mm": 9.0, "r_end_mm": 5.5, "w_mm": 2.2, "ear_len_mm": 5.5, "ear_w_mm": 2.4,
                "r_blend_mm": 0.9, "r_hole_mm": 1.3},
     "thickness_mm": 2.4, "process": _proc(0.8, 1.6, 3.0, 1.0, 0.25, 0.10, 0.08), "material": "zinc_plated",
     "placement": _place(-11.0, (0.4, 0.2), 16.0, (-0.5, 0.4))},
    {"id": "HW05", "kind": "hardware", "family": "closed_loop_hardware", "variant": "d_ring", "size": "C",
     "params": {"length_mm": 18.0, "h_span_mm": 8.0, "w_mm": 2.0, "w_bar_mm": 2.6, "r_corner_mm": 1.0,
                "r_inner_mm": 0.6},
     "thickness_mm": 2.0, "process": _proc(1.1, 1.0, 3.0, 1.0, 0.20, 0.12, 0.08), "material": "dark_gunmetal",
     "placement": _place(23.0, (-1.0, 0.0), -30.0, (1.2, 0.6))},
    {"id": "HW06", "kind": "hardware", "family": "contoured_badge_plate", "variant": "rounded_rect", "size": "A",
     "params": {"length_mm": 36.0, "w_mm": 10.0, "r_corner_mm": 2.5},
     "recess": {"cx_mm": 18.0, "steps": [{"hl_mm": 14.0, "hw_mm": 7.5, "r_mm": 1.5, "depth_mm": 0.35},
                                         {"hl_mm": 11.0, "hw_mm": 5.0, "r_mm": 1.0, "depth_mm": 0.30}]},
     "back_pins": [{"x_mm": 5.0, "y_mm": -6.5, "d_mm": 1.6, "height_mm": 1.2},
                   {"x_mm": 5.0, "y_mm": 6.5, "d_mm": 1.6, "height_mm": 1.2},
                   {"x_mm": 31.0, "y_mm": -6.5, "d_mm": 1.6, "height_mm": 1.2},
                   {"x_mm": 31.0, "y_mm": 6.5, "d_mm": 1.6, "height_mm": 1.2}],
     "thickness_mm": 2.0, "process": _proc(1.2, 1.0, 3.5, 1.2, 0.28, 0.15, 0.10), "material": "nickel_plated",
     "placement": _place(3.0, (0.3, 0.0), -4.0, (-0.2, 0.3))},
    {"id": "HW07", "kind": "hardware", "family": "contoured_badge_plate", "variant": "shield", "size": "B",
     "params": {"length_mm": 34.0, "l_side_mm": 20.0, "w_mm": 11.0, "r_corner_mm": 2.0, "r_shoulder_mm": 6.0,
                "r_tip_mm": 3.0},
     "recess": {"cx_mm": 14.0, "steps": [{"hl_mm": 10.0, "hw_mm": 8.0, "r_mm": 1.5, "depth_mm": 0.40}]},
     "back_pins": [{"x_mm": 6.0, "y_mm": -6.0, "d_mm": 1.4, "height_mm": 1.0},
                   {"x_mm": 6.0, "y_mm": 6.0, "d_mm": 1.4, "height_mm": 1.0},
                   {"x_mm": 26.0, "y_mm": 0.0, "d_mm": 1.4, "height_mm": 1.0}],
     "thickness_mm": 2.2, "process": _proc(1.0, 1.0, 2.5, 0.8, 0.24, 0.15, 0.06), "material": "antique_brass",
     "placement": _place(-6.0, (-0.6, 0.0), 7.0, (0.5, 0.2))},
    {"id": "HW08", "kind": "hardware", "family": "contoured_badge_plate", "variant": "capsule", "size": "C",
     "params": {"length_mm": 30.0, "w_mm": 7.0},
     "recess": {"cx_mm": 15.0, "steps": [{"hl_mm": 10.0, "hw_mm": 4.5, "r_mm": 1.2, "depth_mm": 0.30}]},
     "back_pins": [{"x_mm": 8.0, "y_mm": -3.6, "d_mm": 1.2, "height_mm": 0.8},
                   {"x_mm": 8.0, "y_mm": 3.6, "d_mm": 1.2, "height_mm": 0.8},
                   {"x_mm": 22.0, "y_mm": 0.0, "d_mm": 1.2, "height_mm": 0.8}],
     "thickness_mm": 1.8, "process": _proc(1.4, 1.0, 4.0, 1.5, 0.20, 0.15, 0.12), "material": "chrome_plated",
     "placement": _place(14.0, (0.5, -0.3), -18.0, (-0.4, 0.2))},
    {"id": "HW09", "kind": "negative", "family": "unknown_six_lobed_star", "variant": "six_lobed_star",
     "params": {"r_tip_mm": 11.0, "r_valley_mm": 6.2, "lobes": 6, "tip_round_mm": 0.9, "valley_round_mm": 0.7,
                "center_hole_r_mm": 2.4},
     "thickness_mm": 2.2, "process": _proc(1.0, 1.0, 3.0, 1.0, 0.25, 0.15, 0.08), "material": "zinc_plated",
     "placement": _place(9.0, (0.0, 0.0), -13.0, (0.3, -0.2))},
    {"id": "HW10", "kind": "negative", "family": "unknown_serrated_plate", "variant": "serrated_plate",
     "params": {"length_mm": 30.0, "half_width_mm": 6.0, "teeth": 8, "tooth_depth_mm": 1.1, "tip_round_mm": 0.3,
                "root_round_mm": 0.3, "hole_r_mm": 1.6, "hole_x_mm": 4.0},
     "thickness_mm": 2.0, "process": _proc(1.0, 1.0, 3.0, 1.0, 0.22, 0.12, 0.08), "material": "satin_zamak",
     "placement": _place(-4.0, (0.4, 0.2), 10.0, (-0.3, 0.3))},
    {"id": "HW11", "kind": "legacy", "family": "waisted_ear_tab", "variant": "two_line_knee",
     "source": {"route": "legacy_reference_spec",
                "spec": r"E:\DWG-2D-3D-cache\photocad_phase1_m4\u50_input\stage2_coldstart.spec.json"},
     "material": "nickel_plated", "placement": _place(17.0, (0.0, 0.0), -8.0, (0.4, 0.0))},
    {"id": "HW12", "kind": "legacy", "family": "straight_rounded_tab", "variant": "single_line",
     "source": {"route": "legacy_coldstart_rectified_mask", "mask_case": "rectangle"},
     "material": "satin_zamak", "placement": _place(-13.0, (-0.3, 0.3), 6.0, (0.2, -0.4))},
]


def by_id(sample_id: str) -> dict:
    for s in SAMPLES:
        if s["id"] == sample_id:
            return s
    raise KeyError(sample_id)
