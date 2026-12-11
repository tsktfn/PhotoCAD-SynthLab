"""Register metal_aoi_defect v1.0 into model_registry/metal_aoi_defect/v1.0/ (CPU only).

    .venv\\Scripts\\python.exe tools\\register_aoi.py

1. ONNX verification without onnxruntime (not installed; no new packages):
   * production graph checkpoints/aoi_v1/metal_aoi_defect_v1.onnx (static 1024x1024): onnx.checker + shape inference
   * numerical parity: the same weights exported through the same exporter at 1x3x220x220 (exercises the
     reflect-pad path: 220 -> 224) and run by onnx.reference.ReferenceEvaluator (pure NumPy) vs PyTorch fp32 on CPU.
     (A 1024 reference run is infeasible: the NumPy Conv im2col of the full-res head needs > 3 GB per layer.)
2. copies the production ONNX to model_registry/metal_aoi_defect/v1.0/model.onnx, registers the .pt in place,
   writes model_card.json + recipe_snapshot.yaml, runs the registry validator with SHA-256 verification.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(r"E:\PhotoCAD-SynthLab")
sys.path.insert(0, str(ROOT))
os.environ["HF_HOME"] = str(ROOT / ".hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only: never touches either GPU

import numpy as np
import onnx
import torch

from model_registry.registry import SCHEMA_VERSION, weight_entry
from trainers.aoi_model import AOI_CLASSES, build_aoi_model

CK = ROOT / "checkpoints" / "aoi_v1"
DST = ROOT / "model_registry" / "metal_aoi_defect" / "v1.0"
CLASS_DESC = {
    "background": "not the part: conveyor belt, steel bench, calibration board, wood (incl. their stains / scuffs = hard negatives)",
    "good_metal": "defect-free part surface (machined, plated, die-cast, blasted, brushed; holes / chamfers / knurls are NOT defects)",
    "scratch": "linear groove 0.04-0.26 mm wide, burnished / matte / plating-through, single or clustered strokes",
    "dent_pit": "pin-hole pits (dark craters) and smooth impact dents (real surface geometry)",
    "burr_chip": "edge defects: broken-out chips (exposed substrate) and raised burrs on outer / hole edges (real geometry)",
    "stain_blister": "oxide / rust / oil / heat-tint / water-ring stains and plating blisters (intact or burst)",
}


def parity(state_dict) -> dict:
    from onnx.reference import ReferenceEvaluator

    model, _ = build_aoi_model("cpu", state_dict=state_dict)
    model.eval()
    tmp = CK / "_parity_220.onnx"
    with torch.no_grad():
        torch.onnx.export(model, torch.randn(1, 3, 220, 220), str(tmp), input_names=["image"], output_names=["logits"],
                          opset_version=17, dynamo=False)
    x = np.random.default_rng(0).standard_normal((1, 3, 220, 220)).astype(np.float32)
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()
    t = time.perf_counter()
    got = ReferenceEvaluator(onnx.load(str(tmp))).run(None, {"image": x})[0]
    rep = {"parity_input": "1x3x220x220 N(0,1) (reflect-pad path 220->224)", "parity_max_abs_logit_diff": round(float(np.abs(got - ref).max()), 6),
           "parity_argmax_agreement": round(float((got.argmax(1) == ref.argmax(1)).mean()), 6), "parity_eval_s": round(time.perf_counter() - t, 1)}
    tmp.unlink()
    return rep


def main() -> None:
    m = json.loads((ROOT / "outputs/aoi_v1/aoi_val_metrics.json").read_text(encoding="utf-8"))
    ds = json.loads((ROOT / "datasets/aoi_v1/dataset_summary.json").read_text(encoding="utf-8"))
    pt = CK / "metal_aoi_defect_v1.pt"
    onx = CK / "metal_aoi_defect_v1.onnx"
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
    v = m["val_metrics_best"]
    g = m.get("val_good_metrics_best") or {}
    inst = v["instance"]
    lat = m["inference_latency"]
    headline = (f"val mIoU_defect4 {v['mIoU_defect4']} | inst recall@20 {inst['mean_class_recall@20_tol1']} | "
                f"good-part FPR@25px {(g.get('image_level') or v['image_level'])['good_part_fpr@25px']} | {lat['bf16_1024_ms']} ms bf16")
    card = {
        "schema_version": SCHEMA_VERSION, "model_id": "metal_aoi_defect", "version": "v1.0", "status": "candidate",
        "task": "semantic segmentation (6 classes) of industrial metal-surface AOI defects",
        "description": "Zero-annotation AOI model incubated on the 5-layer SynthLab platform: 4 real STEP parts + 20 procedural CNC / "
                       "die-cast blocks, physically placed scratches / pits / dents / chips / burrs / stains / blisters, Mitsuba 3 "
                       "path tracing in dirty studios, exact primary-ray truth. Trained only on synthetic images.",
        "classes": [{"id": i, "name": n, "desc": CLASS_DESC[n]} for i, n in enumerate(AOI_CLASSES)],
        "architecture": {"name": "DINOv2AOINet", "code": "trainers/aoi_model.py", "base": "src/seg_model.DINOv2DetailSegNet (imported read-only)",
                         "backbone": "facebook/dinov2-base (ViT-B/14, Apache-2.0)", "head": "detail FPN s2/s4/s8 + full-res stride-1 refinement, 6-class 1x1 classifier",
                         "params_millions": m["params_millions"], "build": "trainers.aoi_model.build_aoi_model(device, state_dict=ckpt['model_state_dict'])"},
        "input": {"name": "image", "dtype": "float32", "shape": ["N", 3, 1024, 1024], "layout": "NCHW RGB",
                  "normalisation": "x/255, ImageNet mean [0.485,0.456,0.406] std [0.229,0.224,0.225]",
                  "constraint": "ONNX graph is static 1024x1024 (reflect pad to 1036 baked in); PyTorch accepts any H, W"},
        "output": {"name": "logits", "dtype": "float32", "shape": ["N", 6, 1024, 1024], "num_classes": 6, "postprocess": "argmax over dim 1; defect = class >= 2"},
        "weights": [weight_entry("onnx", DST / "model.onnx"), weight_entry("pytorch", pt, "training_checkpoint")],
        "inference": {"resolution": [1024, 1024], "latency_ms": {**lat, "measured_at": "1x3x1024x1024 on GPU 0"},
                      "recommended_pixel_scale_mm": "0.006-0.07 mm/px (training range; scratches need >= ~1.5 px width)",
                      "onnx_verification": {**m.get("onnx_export", {}), "production_graph_io": io, **par}},
        "metrics": {"headline": headline, "gate1": "outputs/aoi_v1/aoi_20_samples_preview.jpg",
                    "gate2_val": {k: v[k] for k in ("n_images", "per_class_iou", "mIoU_all6", "mIoU_defect4", "per_class_pixel_recall", "per_class_pixel_precision",
                                                     "good_metal_fp_rate", "background_fp_rate", "image_level")},
                    "gate2_val_instance": {"all": inst["all"], "per_class": inst["per_class"], "per_size": inst["per_size"],
                                           "mean_class_recall@20_tol1": inst["mean_class_recall@20_tol1"]},
                    "gate2_val_good_parts": ({"n_images": g["n_images"], "image_level": g["image_level"], "good_metal_fp_rate": g["good_metal_fp_rate"],
                                               "background_fp_rate": g["background_fp_rate"]} if g else None),
                    "gate3": "outputs/aoi_v1/aoi_gate3_real_blind.jpg (qualitative, real pull-tab photos, no GT)",
                    "report": "outputs/aoi_v1/AOI_V1_REPORT.md", "full_json": "outputs/aoi_v1/aoi_val_metrics.json"},
        "training_data": {"dataset": "datasets/aoi_v1", "train": ds["splits"]["train"]["n_images"], "val": ds["splits"]["val"]["n_images"],
                          "val_good_eval_only": ds["splits"].get("val_good", {}).get("n_images"), "real_images_used": 0, "manual_annotations": 0,
                          "summary": "datasets/aoi_v1/dataset_summary.json",
                          "training": {"script": "trainers/train_aoi.py", "warm_start": "checkpoints/best_model_v2.pt (read-only)", "epochs": m["epochs"],
                                       "best_epoch": m["best_epoch"], "duration_min": m["train_duration_min"], "gpu0_peak_vram_mib": m["gpu0_peak_vram_mib"],
                                       "loss": m["loss"], "optimizer": m["optimizer"], "selection": m["selection"]}},
        "caveats": ["validated on synthetic data only: no real defect photos with ground truth exist yet (status candidate until a real AOI Gate 3)",
                    "pixel scale matters: thin scratches are trained at >= ~1.5 px width; whole-part views coarser than ~0.07 mm/px will miss them",
                    "ONNX graph is fixed at 1024x1024 input"],
        "recipe_snapshot": "recipe_snapshot.yaml",
        "license": {"weights": "internal (trained in SynthLab from synthetic data only)",
                    "components": ["DINOv2 Apache-2.0", "transformers Apache-2.0", "PyTorch BSD-3", "Mitsuba 3 BSD-3", "OCP / OpenCascade LGPL-2.1 (offline STEP meshing only, not linked into the model)"],
                    "gpl_agpl": False},
        "created": "2026-12-11",
    }
    (DST / "model_card.json").write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
    snap = yaml.safe_load((ROOT / "recipes_geom/step_aoi_defect/recipe.yaml").read_text(encoding="utf-8"))
    snap["snapshot_of"] = "recipes_geom/step_aoi_defect/recipe.yaml"
    snap["dataset_summary"] = {k: {kk: vv for kk, vv in s.items() if kk in ("n_images", "good_images(no visible defect)", "visible_instances_by_class",
                                                                           "images_with_class", "camera_modes", "base_kinds")} for k, s in ds["splits"].items()}
    snap["training"] = {"script": "trainers/train_aoi.py", "train_input": m["train_input"], "eval_input": m["eval_input"], "loss": m["loss"],
                        "optimizer": m["optimizer"], "epochs": m["epochs"], "best_epoch": m["best_epoch"]}
    (DST / "recipe_snapshot.yaml").write_text(yaml.safe_dump(snap, sort_keys=False, allow_unicode=True, width=140), encoding="utf-8")
    print(f"wrote {DST}", flush=True)
    rc = subprocess.call([sys.executable, str(ROOT / "model_registry" / "registry.py"), "validate", "--verify-hash"], cwd=str(ROOT))
    sys.exit(rc)


if __name__ == "__main__":
    main()
