"""Export frozen checkpoints/best_model_v2.pt to ONNX (opset 17, TorchScript exporter) and verify it.

train_v2.py's in-run export failed because torch 2.11's default dynamo exporter needs `onnxscript` (not installed);
this uses dynamo=False exactly like the v1 export. Verification without onnxruntime: onnx.checker + shape inference,
and a numerical parity check of the exported graph with onnx.reference.ReferenceEvaluator (pure numpy) on a small
synthetic input against the PyTorch fp32 output. Updates outputs/v2/v2_val_metrics.json["checkpoint_onnx"].
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(r"E:\PhotoCAD-SynthLab")
sys.path.insert(0, str(ROOT))
os.environ["HF_HOME"] = str(ROOT / ".hf_cache")

from src.gpu_guard import assert_inside_synthlab, enforce_gpu0

enforce_gpu0()

import numpy as np
import onnx
import torch

from src.seg_model import DINOv2DetailSegNet


def main() -> None:
    device = torch.device("cuda:0")
    ck = torch.load(assert_inside_synthlab(ROOT / "checkpoints" / "best_model_v2.pt"), map_location="cpu", weights_only=False)
    model = DINOv2DetailSegNet(num_classes=5, backbone_name="facebook/dinov2-base", pretrained=False, fpn_dim=192)
    model.load_state_dict(ck["model_state_dict"])
    model.eval().to(device)
    out = assert_inside_synthlab(ROOT / "checkpoints" / "best_model_v2.onnx")
    t = time.perf_counter()
    with torch.no_grad():
        torch.onnx.export(model, torch.randn(1, 3, 1022, 1022, device=device), str(out), input_names=["image"],
                          output_names=["logits"], opset_version=17, dynamo=False,
                          dynamic_axes={"image": {0: "batch", 2: "height", 3: "width"}, "logits": {0: "batch", 2: "height", 3: "width"}})
    print(f"exported {out} ({out.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t:.1f}s (epoch {ck['epoch']})", flush=True)

    m = onnx.load(str(out))
    onnx.checker.check_model(m)
    onnx.shape_inference.infer_shapes(m)
    print("onnx.checker + shape inference: OK", flush=True)

    report = {"onnx_checker": "ok", "opset": 17, "exporter": "torchscript (dynamo=False)", "epoch": int(ck["epoch"])}
    try:
        from onnx.reference import ReferenceEvaluator

        rng = np.random.default_rng(0)
        x = rng.standard_normal((1, 3, 224, 224)).astype(np.float32)
        with torch.no_grad():
            ref = model.float()(torch.from_numpy(x).to(device)).cpu().numpy()
        t = time.perf_counter()
        got = ReferenceEvaluator(m).run(None, {"image": x})[0]
        diff = float(np.abs(got - ref).max())
        agree = float((got.argmax(1) == ref.argmax(1)).mean())
        report.update({"parity_input": "1x3x224x224 N(0,1)", "parity_max_abs_logit_diff": round(diff, 6),
                       "parity_argmax_agreement": round(agree, 6), "parity_eval_s": round(time.perf_counter() - t, 1)})
        print(f"ReferenceEvaluator parity @224: max|dlogit|={diff:.2e}, argmax agreement={agree:.6f}", flush=True)
    except Exception as exc:  # reference evaluator may not support every op
        report["parity_error"] = f"{type(exc).__name__}: {exc}"[:300]
        print(f"parity check skipped: {report['parity_error']}", flush=True)

    mp = assert_inside_synthlab(ROOT / "outputs" / "v2" / "v2_val_metrics.json")
    payload = json.loads(mp.read_text(encoding="utf-8"))
    payload["checkpoint_onnx"] = str(out)
    payload["onnx_export"] = report
    mp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
