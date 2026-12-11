"""Gate 2 -- score a frozen metal_aoi_defect checkpoint on any AOI split (GPU 0 via tools/gpu0_locked.py).

    .venv\\Scripts\\python.exe tools\\gpu0_locked.py -- eval_gates/gate2_eval.py --split-dir datasets/aoi_v1/val \\
        [--ckpt checkpoints/aoi_v1/metal_aoi_defect_v1.pt] [--out outputs/aoi_v1/gate2_val.json]

Full 1024 frames, bf16, raw argmax, metrics from eval_gates/aoi_metrics.py (pixel IoU, instance recall, good-part FPR).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(r"E:\PhotoCAD-SynthLab")
sys.path.insert(0, str(ROOT))

from trainers.train_aoi import CE_W, DICE_W, evaluate  # noqa: E402  (sets HF offline env + enforces GPU 0)

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from src.gpu_guard import assert_inside_synthlab  # noqa: E402
from src.metrics import IndustrialMetalSegLoss  # noqa: E402
from trainers.aoi_data import AOIDataset  # noqa: E402
from trainers.aoi_model import build_aoi_model  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--ckpt", default="checkpoints/aoi_v1/metal_aoi_defect_v1.pt")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    device = torch.device("cuda:0")
    ck = torch.load(ROOT / a.ckpt, map_location="cpu", weights_only=False)
    model, _ = build_aoi_model(device, state_dict=ck["model_state_dict"])
    ds = AOIDataset(ROOT / a.split_dir, train=False)
    crit = IndustrialMetalSegLoss(ce_weights=CE_W, dice_weights=DICE_W, focal_gamma=2.0, boundary_boost=2.5).to(device)
    s, _ = evaluate(model, DataLoader(ds, batch_size=2, num_workers=4), crit, device)
    s = {"checkpoint": a.ckpt, "epoch": ck.get("epoch"), "split": a.split_dir, **s}
    txt = json.dumps(s, indent=2, ensure_ascii=False)
    if a.out:
        assert_inside_synthlab(ROOT / a.out).write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
