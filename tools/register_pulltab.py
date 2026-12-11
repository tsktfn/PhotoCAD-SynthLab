"""Register the accepted pulltab_optical v1.0 / v2.0 models into model_registry/ (in place, read-only).

    .venv\\Scripts\\python.exe tools\\register_pulltab.py

The frozen weights stay exactly where other services load them (checkpoints/best_model*.pt/.onnx); this only
READS them to pin bytes + SHA-256 and writes model_card.json + recipe_snapshot.yaml under
model_registry/pulltab_optical/{v1.0,v2.0}/. Metrics are copied from the accepted Gate 2 / Gate 3 / v2 JSONs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(r"E:\PhotoCAD-SynthLab")
sys.path.insert(0, str(ROOT))

from model_registry.registry import SCHEMA_VERSION, weight_entry  # noqa: E402

REG = ROOT / "model_registry" / "pulltab_optical"
CLASSES = [
    {"id": 0, "name": "background", "desc": "everything that is not the part (baseplate, tape, fixtures, tabletop)"},
    {"id": 1, "name": "metal_body", "desc": "visible metal surface of the pull tab"},
    {"id": 2, "name": "see_through_hole", "desc": "through-hole region where the baseplate is visible (hole wall shadow excluded)"},
    {"id": 3, "name": "rail_bevel_slope", "desc": "side rail / inner basin bevel slope"},
    {"id": 4, "name": "frosted_recess", "desc": "frosted / EDM-textured recess (raised glossy lettering stays class 1)"},
]
INPUT = {"name": "image", "dtype": "float32", "shape": ["N", 3, "H", "W"], "layout": "NCHW RGB",
         "normalisation": "x/255, ImageNet mean [0.485,0.456,0.406] std [0.229,0.224,0.225]",
         "constraint": "H, W multiples of 14 for the ONNX graph (traced at 1022, no internal pad); PyTorch pads internally"}
OUTPUT = {"name": "logits", "dtype": "float32", "shape": ["N", 5, "H", "W"], "num_classes": 5, "postprocess": "argmax over dim 1"}
ARCH = {"name": "DINOv2DetailSegNet", "code": "src/seg_model.py", "backbone": "facebook/dinov2-base (ViT-B/14, Apache-2.0)",
        "head": "4-level ViT pyramid (blocks 3/6/9/12) + CNN detail stem s2/s4/s8 + coarse-to-fine fusion, classifier at stride 2",
        "params_millions": 90.54, "build": "DINOv2DetailSegNet(num_classes=5, backbone_name='facebook/dinov2-base', pretrained=False, fpn_dim=192)"}
LICENSE = {"weights": "internal (trained in SynthLab from synthetic data only)",
           "components": ["DINOv2 Apache-2.0", "transformers Apache-2.0", "PyTorch BSD-3", "Mitsuba 3 BSD-3"], "gpl_agpl": False}


def write(ver: str, card: dict, snap: dict) -> None:
    d = REG / ver
    d.mkdir(parents=True, exist_ok=True)
    (d / "model_card.json").write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
    (d / "recipe_snapshot.yaml").write_text(yaml.safe_dump(snap, sort_keys=False, allow_unicode=True, width=120), encoding="utf-8")
    print(f"wrote {d.relative_to(ROOT)}")


def main() -> None:
    g2 = json.loads((ROOT / "outputs/gate2/gate2_val_metrics.json").read_text(encoding="utf-8"))
    g3 = json.loads((ROOT / "outputs/gate3/gate3_blind_stats.json").read_text(encoding="utf-8"))
    v2 = json.loads((ROOT / "outputs/v2/v2_val_metrics.json").read_text(encoding="utf-8"))
    bc = json.loads((ROOT / "outputs/v2/v2_blind_compare_stats.json").read_text(encoding="utf-8"))

    # ------------------------------------------------------------------ v1.0
    va, vh = g2["val_all_metrics"], g2["val_hard_metrics"]
    card1 = {
        "schema_version": SCHEMA_VERSION, "model_id": "pulltab_optical", "version": "v1.0", "status": "accepted_with_caveats",
        "task": "semantic segmentation (5 classes) of zipper pull-tab optical structure",
        "description": "Gate 1-3 accepted v1: zero-annotation DINOv2 + detail FPN trained on 1,800 Mitsuba renders of the U50 pull tab.",
        "classes": CLASSES, "architecture": ARCH, "input": INPUT, "output": OUTPUT,
        "weights": [weight_entry("pytorch", ROOT / "checkpoints/best_model.pt"), weight_entry("onnx", ROOT / "checkpoints/best_model.onnx", "export")],
        "weights_note": "registered in place; frozen and loaded read-only by other services - never move or rewrite",
        "inference": {"resolution": [1022, 1022], "latency_ms": {**g2["inference_latency_1024"], "measured_at": "1x3x1024x1024 on GPU 0 (RTX PRO 6000 Blackwell)"},
                      "real_photo_zero_shot": "global + 2x2 tiles, raw argmax (scripts/run_gate3_blind_test.py)"},
        "metrics": {
            "headline": f"val mIoU_all5 {va['mIoU_all5']} / fg4 {va['mIoU_fg4']} / BF1 {va['boundary_f1_mean_fg4']}; Gate3 conditional GO",
            "gate2_val": {"n": g2["val_samples"], **va}, "gate2_hard_subset": {"n": g2["val_hard_samples"], "rule": g2["hard_subset_rule"], **vh},
            "gate3_blind": {"verdict": "conditional GO", "hole_vs_wall_shadow": "PASS", "frosted_recess": "PASS", "rail_bevel_slope": "PARTIAL",
                            "real_images": [x["filename"] for x in g3["u50"] + g3["v24"]],
                            "background_false_positive_px_on_5_real_photos": bc["total_bg_fp_px"]["v1"],
                            "report": "outputs/gate3/GATE2_GATE3_REPORT.md", "sheets": ["outputs/gate3/gate3_u50_blind_test.jpg", "outputs/gate3/gate3_v24_blind_test.jpg"]},
        },
        "training_data": {"dataset": "data/synth_2000", "train": g2["train_samples"], "val": g2["val_samples"], "real_images_used": 0,
                          "training": {"script": "scripts/train_gate2.py", "best_epoch": g2["best_epoch"], "epochs": g2["total_epochs"],
                                       "duration_min": g2["train_duration_min"], "gpu0_peak_vram_mib": g2["gpu0_peak_vram_mib"]}},
        "caveats": ["background false positives on tape / fixtures in real photos (fixed in v2.0)", "rail_bevel_slope partial on V24"],
        "recipe_snapshot": "recipe_snapshot.yaml", "license": LICENSE, "created": "2026-12-11", "superseded_by": "v2.0",
    }
    snap1 = {"recipe": "pulltab_optical", "recipe_version": "v1", "layer_1_geometry": {"source": "U50 pull-tab CAD (Creo STEP) meshed in src/",
             "code": ["src/render_scene.py", "src/textures.py"]},
             "layer_2_render": {"engine": "Mitsuba 3.9.1 cuda_ad_rgb (OptiX, GPU 0)", "resolution": [1024, 1024], "spp": 128, "max_depth": 6,
                                "truth": "exact GPU primary-ray class masks", "post": "dirty camera (src/render_scene._apply_dirty_camera_postprocess)"},
             "generator": "scripts/generate_dataset_2000.py", "seeds": {"train": "100_000 + 31 i", "val": "900_000 + 37 i"},
             "dataset": {"path": "data/synth_2000", "train": 1800, "val": 200, "hard_rule": g2["hard_subset_rule"]},
             "layer_3_train": {"script": "scripts/train_gate2.py", "loss": "0.55 boundary-weighted focal CE + 0.45 soft Dice (src/metrics.IndustrialMetalSegLoss)",
                               "input": "672 crops / 1022 eval", "epochs": g2["total_epochs"], "best_epoch": g2["best_epoch"]},
             "layer_4_gates": {"gate1": "scripts/run_gate1.py -> outputs/gate1", "gate2": "outputs/gate2/gate2_val_metrics.json",
                               "gate3": "scripts/run_gate3_blind_test.py -> outputs/gate3"}}
    write("v1.0", card1, snap1)

    # ------------------------------------------------------------------ v2.0
    m2 = v2["v2_model"]
    a2 = m2["v2_val"]["all"]
    card2 = {
        "schema_version": SCHEMA_VERSION, "model_id": "pulltab_optical", "version": "v2.0", "status": "accepted_with_caveats",
        "task": "semantic segmentation (5 classes) of zipper pull-tab optical structure, dirty-scene robust",
        "description": "v2: warm-started from v1, retrained on 2,150 dirty-studio renders (tape, fixtures, wood/bench, harsh glare); "
                       "real-photo background false positives 1.71 M px -> 0.",
        "classes": CLASSES, "architecture": ARCH, "input": INPUT, "output": OUTPUT,
        "weights": [weight_entry("pytorch", ROOT / "checkpoints/best_model_v2.pt"), weight_entry("onnx", ROOT / "checkpoints/best_model_v2.onnx", "export")],
        "weights_note": "registered in place; frozen and loaded read-only by other services - never move or rewrite",
        "inference": {"resolution": [1022, 1022], "latency_ms": {**v2["inference_latency_1024"], "measured_at": "1x3x1024x1024 on GPU 0 (RTX PRO 6000 Blackwell)"},
                      "onnx_verification": v2.get("onnx_export")},
        "metrics": {
            "headline": f"v2 val mIoU_all5 {a2['mIoU_all5']} / fg4 {a2['mIoU_fg4']} / BF1 {a2['boundary_f1_mean_fg4']}; real-photo BG FP 0 px",
            "gate2_v2_val": a2, "gate2_v1_val_retention": m2["v1_val"]["all"],
            "hard_negative_fp_rate": m2["v2_val"].get("hard_negative_fp_rate"), "small_slot_recall": m2["v2_val"].get("small_slot"),
            "gate3_blind_compare": {"protocol": bc["protocol"], "background_false_positive_px": {"v1": bc["total_bg_fp_px"]["v1"], "v2": bc["total_bg_fp_px"]["v2"]},
                                    "report": "outputs/v2/V2_UPGRADE_REPORT.md", "sheets": ["outputs/v2/v1_vs_v2_u50_compare.jpg", "outputs/v2/v1_vs_v2_v24_compare.jpg"]},
        },
        "training_data": {"dataset": "datasets/v2", "train": v2["train_samples"], "val": v2["v2_val_samples"], "real_images_used": 0,
                          "training": {"script": "scripts/train_v2.py", "warm_start": "checkpoints/best_model.pt", "best_epoch": v2["best_epoch"],
                                       "epochs": v2["epochs"], "duration_min": v2["train_duration_min"], "gpu0_peak_vram_mib": v2["gpu0_peak_vram_mib"]}},
        "caveats": ["V24 p9 side view coverage only 1.7 %", "U50 oblique: 2 -> 4 hole components (2 pseudo holes)",
                    "fixes deferred to v2.1, must be accepted on unseen real photos"],
        "recipe_snapshot": "recipe_snapshot.yaml", "license": LICENSE, "created": "2026-12-11",
    }
    snap2 = {"recipe": "pulltab_optical", "recipe_version": "v2", "base": "v1 recipe + dirty studio",
             "layer_1_geometry": {"code": ["src/v2_assets.py", "src/render_scene.py"]},
             "layer_2_render": {"engine": "Mitsuba 3.9.1 cuda_ad_rgb (OptiX, GPU 0), volpath", "resolution": [1024, 1024], "spp": 128,
                                "code": ["src/render_v2.py", "src/textures_v2.py"],
                                "studio": ["transparent tape", "fixtures / rings / sliders", "steel bench", "wood", "calibration board", "harsh LED glare"]},
             "generator": "scripts/generate_dataset_v2.py (+ scripts/gen_v2_supervisor.py)",
             "seeds": {"train": "2_100_000 + 29 i", "val": "2_900_000 + 41 i", "preview": "3_500_000 + 53 i"},
             "dataset": {"path": "datasets/v2", "train": v2["train_samples"], "val": v2["v2_val_samples"]},
             "layer_3_train": {"script": "scripts/train_v2.py", "warm_start": "checkpoints/best_model.pt", "loss": v2["loss"], "lr": v2["lr"],
                               "hard_negative_crop_focus_p": v2["hard_negative_crop_focus_p"], "epochs": v2["epochs"], "best_epoch": v2["best_epoch"],
                               "onnx": "scripts/export_v2_onnx.py"},
             "layer_4_gates": {"gate1": "outputs/v2/v2_20_samples_preview.jpg", "gate2": "outputs/v2/v2_val_metrics.json",
                               "gate3": "scripts/run_v2_blind_compare.py -> outputs/v2/v2_blind_compare_stats.json"}}
    write("v2.0", card2, snap2)


if __name__ == "__main__":
    main()
