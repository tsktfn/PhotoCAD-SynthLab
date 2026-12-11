"""Train metal_aoi_defect v1 (GPU 0 only; launch through tools/gpu0_locked.py).

    .venv\\Scripts\\python.exe tools\\gpu0_locked.py --label synthlab_aoi_v1 -- trainers/train_aoi.py [--epochs 24] [--smoke]

* DINOv2AOINet (trainers/aoi_model.py) warm-started READ-ONLY from checkpoints/best_model_v2.pt (backbone + detail FPN);
  new full-res head + 6-class classifier.
* Loss: src.metrics.IndustrialMetalSegLoss with 6-class weights = 0.55 x boundary-weighted focal CE (gamma 2.0,
  boundary boost 2.5 inside a 5x5 edge band -> a 1-3 px scratch is all boundary) + 0.45 x batch-aggregated soft Dice.
* AdamW (backbone 2e-5, head 3e-4), 1-epoch warm-up + cosine to 4 %, bf16 autocast, grad-clip 1.0.
* Model selection: 0.5 x mIoU_defect4 + 0.5 x mean per-class instance recall@20 (1-px tolerance) on val.
* Outputs: checkpoints/aoi_v1/metal_aoi_defect_v1.pt (+ .onnx, static 1x3x1024x1024, opset 17, dynamo=False),
  outputs/aoi_v1/aoi_val_metrics.json, outputs/aoi_v1/aoi_training_curves.png, logs via stdout.
Nothing under checkpoints/best_model* is written.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(r"E:\PhotoCAD-SynthLab")
sys.path.insert(0, str(ROOT))
os.environ["HF_HOME"] = str(ROOT / ".hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from src.gpu_guard import assert_inside_synthlab, enforce_gpu0, query_gpu0_memory_mib

enforce_gpu0()

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from eval_gates.aoi_metrics import CLASS_NAMES, AOIMetrics
from src.metrics import IndustrialMetalSegLoss
from trainers.aoi_data import AOIDataset
from trainers.aoi_model import build_aoi_model

DATA = ROOT / "datasets" / "aoi_v1"
CKPT_DIR = ROOT / "checkpoints" / "aoi_v1"
OUT_DIR = ROOT / "outputs" / "aoi_v1"
WARM = ROOT / "checkpoints" / "best_model_v2.pt"  # read-only
CE_W = (0.45, 1.0, 6.0, 5.0, 4.5, 3.2)
DICE_W = (0.25, 0.8, 2.6, 2.3, 2.1, 1.7)


@torch.no_grad()
def evaluate(model, loader, criterion, device, keep_preds: bool = False) -> tuple[dict[str, Any], dict[int, np.ndarray]]:
    model.eval()
    met = AOIMetrics()
    losses = []
    preds: dict[int, np.ndarray] = {}
    for x, y, inst, idx in loader:
        x, yd = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model(x)
        losses.append(float(criterion(lg, yd).item()))
        p = lg.argmax(1).to(torch.uint8).cpu().numpy()
        for b in range(len(p)):
            met.update(p[b], y[b].numpy().astype(np.uint8), inst[b].numpy())
            if keep_preds:
                preds[int(idx[b])] = p[b]
    s = met.summary()
    s["loss"] = round(float(np.mean(losses)), 4)
    return s, preds


def select_score(s: dict[str, Any]) -> float:
    return 0.5 * s["mIoU_defect4"] + 0.5 * s.get("instance", {}).get("mean_class_recall@20_tol1", 0.0)


@torch.no_grad()
def benchmark(model, device, size: int = 1024) -> dict[str, float]:
    model.eval()
    x = torch.randn(1, 3, size, size, device=device)
    for _ in range(8):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            model(x)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(40):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            model(x)
    torch.cuda.synchronize()
    bf16 = (time.perf_counter() - t) / 40 * 1000
    for _ in range(4):
        model(x)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(20):
        model(x)
    torch.cuda.synchronize()
    fp32 = (time.perf_counter() - t) / 20 * 1000
    # end-to-end single frame: uint8 HWC on host -> normalise -> forward (bf16) -> argmax -> uint8 mask on host
    img = np.random.default_rng(0).integers(0, 255, (size, size, 3), dtype=np.uint8)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    ts = []
    for i in range(30):
        torch.cuda.synchronize()
        t = time.perf_counter()
        xx = (torch.from_numpy(img).to(device).permute(2, 0, 1)[None].float() / 255.0 - mean) / std
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            m = model(xx).argmax(1).to(torch.uint8).cpu().numpy()
        ts.append((time.perf_counter() - t) * 1000)
    return {"bf16_1024_ms": round(bf16, 2), "fp32_1024_ms": round(fp32, 2), "end_to_end_bf16_1024_ms_median": round(float(np.median(ts[5:])), 2),
            "device": torch.cuda.get_device_name(0)}


def plot_curves(history: list[dict[str, Any]], out_path: Path, title: str | None = None) -> None:
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 3, figsize=(19, 5.6), dpi=150)
    fig.patch.set_facecolor("#14161a")
    for a in ax:
        a.set_facecolor("#1d2026")
        a.tick_params(colors="#d5dde8")
        a.grid(color="#303642", linestyle="--", linewidth=0.7)
        for sp in a.spines.values():
            sp.set_color("#464e5c")
        a.set_xlabel("Epoch", color="#e6edf5")
    col = {"background": "#9aa4b2", "good_metal": "#3b9eff", "scratch": "#ff4d4d", "dent_pit": "#ffd21f", "burr_chip": "#eb3bdc", "stain_blister": "#22e5e5"}
    ax[0].plot(ep, [h["train_loss"] for h in history], color="#4da3ff", lw=2, label="train loss")
    ax[0].plot(ep, [h["val"]["loss"] for h in history], color="#ff7a59", lw=2, label="val loss")
    ax[0].set_title("Focal-CE + Dice loss", color="#f2f5fa", fontweight="bold")
    ax[0].legend(facecolor="#252932", edgecolor="#464e5c", labelcolor="#e6edf5")
    for c in CLASS_NAMES:
        ax[1].plot(ep, [h["val"]["per_class_iou"][c] for h in history], color=col[c], lw=2, label=c)
    ax[1].plot(ep, [h["val"]["mIoU_defect4"] for h in history], color="#ffffff", lw=2.4, ls="--", label="mIoU defect4")
    ax[1].set_ylim(0, 1.02)
    ax[1].set_title("Val pixel IoU (full 1024 frames)", color="#f2f5fa", fontweight="bold")
    ax[1].legend(facecolor="#252932", edgecolor="#464e5c", labelcolor="#e6edf5", fontsize=8, loc="lower right")
    for c in CLASS_NAMES[2:]:
        ax[2].plot(ep, [h["val"]["instance"]["per_class"][c].get("recall@20_tol1", 0) for h in history], color=col[c], lw=2, label=f"{c} inst recall@20")
    ax[2].plot(ep, [h["val"]["image_level"]["good_part_fpr@25px"] for h in history], color="#a0ff70", lw=2, ls=":", label="good-part FPR @25px")
    ax[2].set_ylim(0, 1.02)
    ax[2].set_title("Val instance recall / good-part false-alarm rate", color="#f2f5fa", fontweight="bold")
    ax[2].legend(facecolor="#252932", edgecolor="#464e5c", labelcolor="#e6edf5", fontsize=8, loc="center right")
    fig.suptitle(title or "metal_aoi_defect v1 | DINOv2-ViT-B/14 + detail FPN + full-res head | 1,050 train / 150 val | GPU 0",
                 color="#f5f7fa", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(assert_inside_synthlab(out_path), dpi=150)
    plt.close(fig)


def export_onnx(model, device, out: Path) -> dict[str, Any]:
    import onnx

    model.eval()
    t = time.perf_counter()
    with torch.no_grad():
        torch.onnx.export(model.float(), torch.randn(1, 3, 1024, 1024, device=device), str(out), input_names=["image"],
                          output_names=["logits"], opset_version=17, dynamo=False,
                          dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}})
    rep: dict[str, Any] = {"path": str(out), "bytes": out.stat().st_size, "opset": 17, "exporter": "torchscript (dynamo=False)",
                           "input": "image float32 [N,3,1024,1024] ImageNet-normalised RGB", "output": "logits float32 [N,6,1024,1024]",
                           "export_s": round(time.perf_counter() - t, 1)}
    m = onnx.load(str(out))
    onnx.checker.check_model(m)
    onnx.shape_inference.infer_shapes(m)
    rep["onnx_checker"] = "ok"
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--crop", type=int, default=672)
    ap.add_argument("--smoke", action="store_true", help="2 tiny epochs on 40 train / 8 val images, no export")
    a = ap.parse_args()

    torch.manual_seed(20261211)
    np.random.seed(20261211)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")
    print(f"GPU 0: {torch.cuda.get_device_name(0)}", flush=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    tr = AOIDataset(DATA / "train", train=True, crop=a.crop)
    va = AOIDataset(DATA / "val", train=False)
    if a.smoke:
        tr.recs, va.recs = tr.recs[:40], va.recs[:8]
        a.epochs = 2
    print(f"train={len(tr)} val={len(va)} crop={a.crop} batch={a.batch} epochs={a.epochs}", flush=True)
    tl = DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=10, pin_memory=True, drop_last=True, persistent_workers=True)
    vl = DataLoader(va, batch_size=2, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)

    model, winfo = build_aoi_model(device, warm_start=WARM)
    print(f"warm start: copied {winfo['copied_tensors']} tensors from {WARM.name} (epoch {winfo['warm_start_epoch']}); "
          f"fresh: {winfo['fresh_tensors']}", flush=True)
    criterion = IndustrialMetalSegLoss(ce_weights=CE_W, dice_weights=DICE_W, focal_gamma=2.0, boundary_boost=2.5).to(device)
    bb = list(model.backbone.parameters())
    head = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    opt = torch.optim.AdamW([{"params": bb, "lr": 2e-5, "weight_decay": 1e-2}, {"params": head, "lr": 3e-4, "weight_decay": 1e-2}])
    spe = len(tl)
    total = a.epochs * spe
    warm = spe

    def lr_lambda(step: int) -> float:
        if step < warm:
            return 0.1 + 0.9 * step / warm
        return 0.04 + 0.96 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(total - warm, 1)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    best, best_ep = -1.0, -1
    ck_path = assert_inside_synthlab(CKPT_DIR / ("smoke.pt" if a.smoke else "metal_aoi_defect_v1.pt"))
    history: list[dict[str, Any]] = []
    peak = 0
    t_start = time.perf_counter()
    for epoch in range(1, a.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        trl = []
        for x, y, _, _ in tl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = criterion(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            trl.append(float(loss.item()))
        t_train = time.perf_counter() - t0
        s, _ = evaluate(model, vl, criterion, device)
        used, _ = query_gpu0_memory_mib()
        peak = max(peak, used, int(torch.cuda.max_memory_allocated() / 2 ** 20))
        sc = select_score(s)
        is_best = sc > best
        if is_best:
            best, best_ep = sc, epoch
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "arch": "DINOv2AOINet", "backbone_name": "facebook/dinov2-base",
                        "num_classes": 6, "class_names": CLASS_NAMES, "warm_start_from": "checkpoints/best_model_v2.pt", "val": s,
                        "select_score": sc}, ck_path)
        history.append({"epoch": epoch, "train_loss": round(float(np.mean(trl)), 4), "val": s, "select_score": round(sc, 4),
                        "train_s": round(t_train, 1), "epoch_s": round(time.perf_counter() - t0, 1)})
        iou = s["per_class_iou"]
        ir = s["instance"]["per_class"]
        il = s["image_level"]
        print(f"Ep {epoch:02d}/{a.epochs} ({time.perf_counter() - t0:.0f}s) loss {np.mean(trl):.4f}/{s['loss']:.4f} | IoU sc={iou['scratch']:.3f} "
              f"pit={iou['dent_pit']:.3f} chip={iou['burr_chip']:.3f} stain={iou['stain_blister']:.3f} good={iou['good_metal']:.3f} "
              f"mIoUd4={s['mIoU_defect4']:.3f} | inst@20 " + " ".join(f"{k[:5]}={v.get('recall@20_tol1', 0):.2f}" for k, v in ir.items()) +
              f" | goodFPR@25={il['good_part_fpr@25px']:.2f} falseC/img={il['false_defect_components_per_image(>=8px)']:.2f} | "
              f"score={sc:.4f}{' *BEST*' if is_best else ''} | VRAM {used} MiB", flush=True)
    train_min = (time.perf_counter() - t_start) / 60
    if a.smoke:
        print(f"SMOKE OK ({train_min:.1f} min, peak {peak} MiB)", flush=True)
        return

    print(f"\nReloading best epoch {best_ep} (score {best:.4f}) for final eval + latency + ONNX", flush=True)
    ck = torch.load(ck_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    final, preds = evaluate(model, vl, criterion, device, keep_preds=True)
    np.savez_compressed(assert_inside_synthlab(CKPT_DIR / "val_preds_best.npz"), **{str(k): v for k, v in preds.items()})
    good_final = None
    if (DATA / "val_good" / "metadata.jsonl").exists():  # eval-only defect-free parts, never used for selection
        vg = AOIDataset(DATA / "val_good", train=False)
        good_final, gpreds = evaluate(model, DataLoader(vg, batch_size=2, shuffle=False, num_workers=4), criterion, device, keep_preds=True)
        np.savez_compressed(assert_inside_synthlab(CKPT_DIR / "val_good_preds_best.npz"), **{str(k): v for k, v in gpreds.items()})
        print(f"val_good ({len(vg)} defect-free parts): {good_final['image_level']} good_metal_fp_rate={good_final['good_metal_fp_rate']}", flush=True)
    lat = benchmark(model, device)
    print(f"latency: {lat}", flush=True)
    plot_curves(history, OUT_DIR / "aoi_training_curves.png")
    onnx_rep: dict[str, Any]
    try:
        onnx_rep = export_onnx(model, device, assert_inside_synthlab(CKPT_DIR / "metal_aoi_defect_v1.onnx"))
    except Exception as exc:
        onnx_rep = {"error": f"{type(exc).__name__}: {exc}"[:400]}
    print(f"onnx: {onnx_rep}", flush=True)
    payload = {
        "model_id": "metal_aoi_defect", "version": "v1.0",
        "architecture": "DINOv2AOINet = DINOv2-ViT-B/14 (facebook/dinov2-base) + detail FPN (s2/s4/s8) + full-res stride-1 head, 6 classes",
        "params_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "classes": CLASS_NAMES, "train_images": len(tr), "val_images": len(va), "epochs": a.epochs, "best_epoch": best_ep,
        "selection": "max 0.5 x mIoU_defect4 + 0.5 x mean per-class instance recall@20 (1-px tol) on val",
        "loss": f"IndustrialMetalSegLoss: 0.55 x boundary-weighted focal CE (gamma 2.0, boundary boost 2.5, w={list(CE_W)}) + 0.45 x soft Dice (w={list(DICE_W)})",
        "optimizer": "AdamW backbone 2e-5 / head 3e-4, wd 1e-2, 1-epoch warm-up + cosine to 4 %, bf16 autocast, clip 1.0",
        "train_input": f"{a.crop}x{a.crop} native-res crops (75 % defect-instance focused), batch {a.batch}",
        "eval_input": "full 1024x1024 frames (padded to 1036 inside the network)",
        "warm_start": winfo, "train_duration_min": round(train_min, 2), "gpu0_peak_vram_mib": peak,
        "inference_latency": lat, "onnx_export": onnx_rep, "checkpoint_pt": str(ck_path),
        "val_metrics_best": final, "val_good_metrics_best": good_final, "history": history,
    }
    assert_inside_synthlab(OUT_DIR / "aoi_val_metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== AOI v1 FINAL ===\n" + json.dumps({"best_epoch": best_ep, "per_class_iou": final["per_class_iou"], "mIoU_defect4": final["mIoU_defect4"],
                                                    "instance": final["instance"]["per_class"], "image_level": final["image_level"],
                                                    "good_metal_fp_rate": final["good_metal_fp_rate"], "latency": lat}, indent=2), flush=True)


if __name__ == "__main__":
    main()
