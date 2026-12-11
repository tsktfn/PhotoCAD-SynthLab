"""Register metal_aoi_defect v1.1 into model_registry/metal_aoi_defect/v1.1/ (CPU only, same checks as v1.0).

    .venv\\Scripts\\python.exe tools\\register_aoi_v11.py

ONNX: production graph checkpoints/aoi_v1_1/metal_aoi_defect_v1_1.onnx -> onnx.checker + shape inference; 220x220 twin
export run by onnx.reference vs PyTorch fp32 (see tools/register_aoi.py). Copies model.onnx, registers the .pt in place,
writes model_card.json + recipe_snapshot.yaml, validates the whole registry with SHA-256 verification.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(r"E:\PhotoCAD-SynthLab")
sys.path.insert(0, str(ROOT))

from tools.register_aoi import CLASS_DESC, parity  # noqa: E402 (sets CUDA_VISIBLE_DEVICES="")

import onnx  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from model_registry.registry import SCHEMA_VERSION, weight_entry  # noqa: E402
from trainers.aoi_model import AOI_CLASSES  # noqa: E402

CK = ROOT / "checkpoints" / "aoi_v1_1"
DST = ROOT / "model_registry" / "metal_aoi_defect" / "v1.1"
O11 = ROOT / "outputs" / "aoi_v1_1"


def _pick(s: dict) -> dict:
    return {"n_images": s["n_images"], "per_class_iou": s["per_class_iou"], "mIoU_defect4": s["mIoU_defect4"],
            "instance_mean_class_recall@20_tol1": s.get("instance", {}).get("mean_class_recall@20_tol1"),
            "instance_all": s.get("instance", {}).get("all"), "good_metal_fp_rate": s["good_metal_fp_rate"],
            "background_fp_rate": s["background_fp_rate"], "image_level": s["image_level"]}


def main() -> None:
    m = json.loads((O11 / "aoi_v1_1_val_metrics.json").read_text(encoding="utf-8"))
    hn = json.loads((O11 / "aoi_v1_1_hardneg_metrics.json").read_text(encoding="utf-8"))
    g3 = json.loads((O11 / "aoi_v1_1_gate3_real_compare.json").read_text(encoding="utf-8"))
    ds1 = json.loads((ROOT / "datasets/aoi_v1/dataset_summary.json").read_text(encoding="utf-8"))
    ds11 = json.loads((ROOT / "datasets/aoi_v1_1/dataset_summary.json").read_text(encoding="utf-8"))
    pt, onx = CK / "metal_aoi_defect_v1_1.pt", CK / "metal_aoi_defect_v1_1.onnx"
    ck = torch.load(pt, map_location="cpu", weights_only=False)
    prod = onnx.load(str(onx))
    onnx.checker.check_model(prod)
    onnx.shape_inference.infer_shapes(prod)
    io = {"inputs": [(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]) for i in prod.graph.input],
          "outputs": [(o.name, [d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim]) for o in prod.graph.output]}
    print(f"production ONNX checker OK: {io}", flush=True)
    par = parity(ck["model_state_dict"])
    print(f"parity: {par}", flush=True)
    DST.mkdir(parents=True, exist_ok=True)
    shutil.copy2(onx, DST / "model.onnx")

    v11, v10 = m["v11_metrics"], m["v10_metrics_same_sets"]
    lat = m["inference_latency"]
    hn_v = hn["results"]["v11_val"]
    hn_g = hn["results"]["v11_val_good"]
    good_n = v11["v1_val_good"]["n_images"] + v11["v11_val_good"]["n_images"]
    good_fp = round(v11["v1_val_good"]["image_level"]["good_part_fpr@25px"] * v11["v1_val_good"]["n_images"] +
                    v11["v11_val_good"]["image_level"]["good_part_fpr@25px"] * v11["v11_val_good"]["n_images"])
    headline = (f"v1 val mIoU_defect4 {v11['v1_val']['mIoU_defect4']} / v1.1 val {v11['v11_val']['mIoU_defect4']} | "
                f"good-part FPR@25px {good_fp}/{good_n} (v1 + v1.1 good sets) | {lat['bf16_1024_ms']} ms bf16")
    desc = dict(CLASS_DESC)
    desc["background"] = (desc["background"] + "; v1.1 adds fingers / gloves, woven fabric and zipper tape, metal or plastic zipper teeth, "
                          "adhesive tape and plastic fixture blocks")
    desc["good_metal"] = desc["good_metal"] + "; v1.1: engraved / embossed lettering, laser marks, frosted zones, ejector-pin marks and tool marks are good_metal"
    card = {
        "schema_version": SCHEMA_VERSION, "model_id": "metal_aoi_defect", "version": "v1.1", "status": "candidate",
        "task": "semantic segmentation (6 classes) of industrial metal-surface AOI defects",
        "description": "v1.0 fine-tuned on v1 data + 700 v1.1 hard-negative renders (fingers / gloves, fabric, zipper chains, tape, "
                       "fixture blocks as background; engravings, laser marks, frosted zones, ejector and tool marks as good metal), "
                       "answering the v1.0 Gate 3 false alarms. Synthetic data only, zero manual annotation.",
        "supersedes": "v1.0 (same classes, same I/O; v1.0 stays registered)",
        "classes": [{"id": i, "name": n, "desc": desc[n]} for i, n in enumerate(AOI_CLASSES)],
        "architecture": {"name": "DINOv2AOINet", "code": "trainers/aoi_model.py", "base": "src/seg_model.DINOv2DetailSegNet (imported read-only)",
                         "backbone": "facebook/dinov2-base (ViT-B/14, Apache-2.0)", "head": "detail FPN s2/s4/s8 + full-res stride-1 refinement, 6-class 1x1 classifier",
                         "params_millions": 90.6, "build": "trainers.aoi_model.build_aoi_model(device, state_dict=ckpt['model_state_dict'])"},
        "input": {"name": "image", "dtype": "float32", "shape": ["N", 3, 1024, 1024], "layout": "NCHW RGB",
                  "normalisation": "x/255, ImageNet mean [0.485,0.456,0.406] std [0.229,0.224,0.225]",
                  "constraint": "ONNX graph is static 1024x1024 (reflect pad to 1036 baked in); PyTorch accepts any H, W"},
        "output": {"name": "logits", "dtype": "float32", "shape": ["N", 6, 1024, 1024], "num_classes": 6, "postprocess": "argmax over dim 1; defect = class >= 2"},
        "weights": [weight_entry("onnx", DST / "model.onnx"), weight_entry("pytorch", pt, "training_checkpoint")],
        "inference": {"resolution": [1024, 1024], "latency_ms": {**lat, "measured_at": "1x3x1024x1024 on GPU 0"},
                      "recommended_pixel_scale_mm": "0.006-0.13 mm/px (training range incl. v1.1 wide hand-held views)",
                      "onnx_verification": {**m.get("onnx_export", {}), "production_graph_io": io, **par}},
        "metrics": {
            "headline": headline,
            "gate1": "outputs/aoi_v1_1/aoi_v1_1_20_samples_preview.jpg",
            "gate2_v11": {k: _pick(s) for k, s in v11.items()},
            "gate2_v10_same_sets": {k: _pick(s) for k, s in v10.items()},
            "hard_negatives_v11_val": {"v1.0": hn_v["v10"], "v1.1": hn_v["v11"]},
            "hard_negatives_v11_val_good": {"v1.0": hn_g["v10"], "v1.1": hn_g["v11"]},
            "gate3_real_compare": {"sheet": "outputs/aoi_v1_1/aoi_v1_1_gate3_real_compare.jpg", "totals": g3["totals"],
                                   "per_photo": [{"label": r["label"], **{k: {"defect_px_pct_of_image": r[k]["defect_px_pct_of_image"],
                                                                                "defect_components_ge25px": r[k]["defect_components_ge25px"]}
                                                                           for k in ("v1.0", "v1.1")}} for r in g3["images"]]},
            "report": "outputs/aoi_v1_1/AOI_V1_1_REPORT.md", "full_json": "outputs/aoi_v1_1/aoi_v1_1_val_metrics.json"},
        "training_data": {"datasets": {"datasets/aoi_v1": {"train": ds1["splits"]["train"]["n_images"], "val": ds1["splits"]["val"]["n_images"],
                                                          "val_good_eval_only": ds1["splits"]["val_good"]["n_images"]},
                                       "datasets/aoi_v1_1": {"train": ds11["splits"]["train"]["n_images"], "val": ds11["splits"]["val"]["n_images"],
                                                            "val_good_eval_only": ds11["splits"]["val_good"]["n_images"]}},
                          "real_images_used": 0, "manual_annotations": 0,
                          "training": {"script": "trainers/finetune_aoi_v11.py", "init": m["init_from"], "epochs": m["epochs"], "best_epoch": m["best_epoch"],
                                       "duration_min": m["train_duration_min"], "gpu0_peak_vram_mib": m["gpu0_peak_vram_mib"], "optimizer": m["optimizer"],
                                       "loss": m["loss"], "selection": m["selection"]}},
        "caveats": ["validated on synthetic data only: no real defect photos with ground truth exist yet (status candidate until a real AOI Gate 3)",
                    "Gate 3 real photos are defect-free pull tabs: they measure false alarms only, not recall",
                    "pixel scale matters: thin scratches are trained at >= ~1.5 px width",
                    "frosted / bead-blasted zones remain the weakest good feature: a matte patch is visually close to stain_blister "
                    "(v1.1 val image false-alarm 5/13 frosted frames, down from 12/13 for v1.0)",
                    "real macro close-ups of a defocused zipper slider body and teeth still fire burr_chip / stain_blister "
                    "(Gate 3 V24 p9/p10/p12); synthetic chains are rendered sharp, no depth-of-field blur yet",
                    "white fabric tape in real close-ups is sometimes labelled good_metal (not a defect alarm, but wrong metal mask)",
                    "instance recall on v1.1 val is unchanged vs v1.0 (0.747): v1.1 removes false alarms, it does not find more defects",
                    "ONNX graph is fixed at 1024x1024 input"],
        "recipe_snapshot": "recipe_snapshot.yaml",
        "license": {"weights": "internal (trained in SynthLab from synthetic data only)",
                    "components": ["DINOv2 Apache-2.0", "transformers Apache-2.0", "PyTorch BSD-3", "Mitsuba 3 BSD-3",
                                   "OCP / OpenCascade LGPL-2.1 (offline STEP meshing only, not linked into the model)",
                                   "Windows system fonts read at render time to draw synthetic lettering (not redistributed)"],
                    "gpl_agpl": False},
        "created": "2026-12-12",
    }
    (DST / "model_card.json").write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
    snap = yaml.safe_load((ROOT / "recipes_geom/step_aoi_defect/recipe.yaml").read_text(encoding="utf-8"))
    snap["snapshot_of"] = "recipes_geom/step_aoi_defect/recipe.yaml (v1 recipe + v1_1 hard-negative section)"
    snap["dataset_summary_v1_1"] = {k: {kk: vv for kk, vv in s.items() if kk in (
        "n_images", "good_images(no visible defect)", "visible_instances_by_class", "camera_modes", "hard_negative_images_visible(>=200px)",
        "images_with_any_distractor_visible", "images_with_any_good_feature_visible", "wide_views")} for k, s in ds11["splits"].items()}
    snap["training"] = {"script": "trainers/finetune_aoi_v11.py", "init": m["init_from"], "train_images": m["train_images"], "optimizer": m["optimizer"],
                        "epochs": m["epochs"], "best_epoch": m["best_epoch"], "selection": m["selection"]}
    (DST / "recipe_snapshot.yaml").write_text(yaml.safe_dump(snap, sort_keys=False, allow_unicode=True, width=140), encoding="utf-8")
    print(f"wrote {DST}", flush=True)
    sys.exit(subprocess.call([sys.executable, str(ROOT / "model_registry" / "registry.py"), "validate", "--verify-hash"], cwd=str(ROOT)))


if __name__ == "__main__":
    main()
