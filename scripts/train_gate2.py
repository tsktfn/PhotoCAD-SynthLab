"""Gate 2 training & evaluation script: DINOv2-ViT-B/14 + High-Res Spatial Detail FPN.

Strictly locked to GPU 0 (CUDA_VISIBLE_DEVICES=0, RTX PRO 6000 Blackwell) and
isolated inside E:\\PhotoCAD-SynthLab. Zero real photos touched!

Outputs:
  - E:\\PhotoCAD-SynthLab\\checkpoints\\best_model.pt
  - E:\\PhotoCAD-SynthLab\\checkpoints\\best_model.onnx
  - E:\\PhotoCAD-SynthLab\\outputs\\gate2\\training_curves.png
  - E:\\PhotoCAD-SynthLab\\outputs\\gate2\\gate2_val_metrics.json
"""

from __future__ import annotations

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

from src.gpu_guard import assert_inside_synthlab, enforce_gpu0, query_gpu0_memory_mib

enforce_gpu0()

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.metrics import CLASS_NAMES, ConfusionMatrixMetrics, IndustrialMetalSegLoss
from src.seg_model import DINOv2DetailSegNet


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class SynthMetalDataset(Dataset):
    """Dataset with sim-to-real geometric & photometric augmentations."""

    def __init__(
        self,
        split_dir: Path,
        train: bool = True,
        crop_size: int = 672,
        val_size: int = 1022,
    ):
        self.split_dir = split_dir
        self.img_dir = split_dir / "images"
        self.msk_dir = split_dir / "masks"
        self.train = train
        self.crop_size = crop_size
        self.val_size = val_size
        self.manifest: list[dict[str, Any]] = json.loads(
            (split_dir / "manifest.json").read_text(encoding="utf-8")
        )

    def __len__(self) -> int:
        return len(self.manifest)

    def _augment_train(self, img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        H, W = mask.shape
        cs = self.crop_size

        # 1. Scale / Crop strategy:
        #    - 48% full-image view resized to crop_size (global silhouette + context)
        #    - 52% zoomed local crop (0.42~0.88x) biased toward small critical classes (2, 3, 4)!
        if np.random.random() < 0.48:
            img = cv2.resize(img, (cs, cs), interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, (cs, cs), interpolation=cv2.INTER_NEAREST)
        else:
            scale = float(np.random.uniform(0.42, 0.88))
            win = int(round(H * scale))
            win = max(256, min(H, win))

            # Bias crop center toward class 2 (hole), 3 (bevel), or 4 (frosted) on 80% of zoomed crops
            focus_pts = None
            if np.random.random() < 0.80:
                target_cls = int(np.random.choice([2, 3, 4], p=[0.44, 0.30, 0.26]))
                ys, xs = np.where(mask == target_cls)
                if len(xs) > 10:
                    k = int(np.random.randint(0, len(xs)))
                    focus_pts = (int(xs[k]), int(ys[k]))
            if focus_pts is not None:
                cx, cy = focus_pts
                cx += int(np.random.uniform(-win * 0.25, win * 0.25))
                cy += int(np.random.uniform(-win * 0.25, win * 0.25))
                x0 = int(np.clip(cx - win // 2, 0, W - win))
                y0 = int(np.clip(cy - win // 2, 0, H - win))
            else:
                x0 = int(np.random.randint(0, W - win + 1))
                y0 = int(np.random.randint(0, H - win + 1))
            img = cv2.resize(img[y0 : y0 + win, x0 : x0 + win], (cs, cs), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask[y0 : y0 + win, x0 : x0 + win], (cs, cs), interpolation=cv2.INTER_NEAREST)

        # 2. Geometric flips + 90-deg rotations + mild continuous rotation
        if np.random.random() < 0.5:
            img = np.ascontiguousarray(img[:, ::-1])
            mask = np.ascontiguousarray(mask[:, ::-1])
        if np.random.random() < 0.5:
            img = np.ascontiguousarray(img[::-1, :])
            mask = np.ascontiguousarray(mask[::-1, :])
        k90 = int(np.random.randint(0, 4))
        if k90 > 0:
            img = np.ascontiguousarray(np.rot90(img, k90))
            mask = np.ascontiguousarray(np.rot90(mask, k90))

        if np.random.random() < 0.45:
            ang = float(np.random.uniform(-22.0, 22.0))
            M = cv2.getRotationMatrix2D((cs * 0.5, cs * 0.5), ang, 1.0)
            img = cv2.warpAffine(img, M, (cs, cs), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            mask = cv2.warpAffine(mask, M, (cs, cs), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        # 3. Sim-to-Real photometric / optical / sensor domain generalization
        f = img.astype(np.float32) / 255.0

        # Brightness, contrast & gamma jitter (simulates phone exposure / ISP curve shifts!)
        if np.random.random() < 0.85:
            alpha = float(np.random.uniform(0.76, 1.26))
            beta = float(np.random.uniform(-0.10, 0.10))
            gamma = float(np.random.uniform(0.76, 1.32))
            f = np.clip(f * alpha + beta, 0.0, 1.0)
            f = np.power(np.maximum(f, 1e-6), gamma)

        # Per-channel white balance / color temperature shift (or occasional desaturation)
        if np.random.random() < 0.70:
            gains = np.random.uniform(0.88, 1.12, size=(1, 1, 3)).astype(np.float32)
            f = np.clip(f * gains, 0.0, 1.0)
        if np.random.random() < 0.12:
            gray = (0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2])[..., None]
            sat = float(np.random.uniform(0.0, 0.45))
            f = np.clip(f * sat + gray * (1.0 - sat), 0.0, 1.0)

        # Subtle synthetic directional illumination gradient (real uneven workshop desk lighting!)
        if np.random.random() < 0.45:
            yy, xx = np.mgrid[0:cs, 0:cs].astype(np.float32) / cs - 0.5
            th = float(np.random.uniform(0, 2 * math.pi))
            grad = (xx * math.cos(th) + yy * math.sin(th)) * float(np.random.uniform(-0.30, 0.30))
            f = np.clip(f * (1.0 + grad[..., None]), 0.0, 1.0)

        # Mild defocus blur or unsharp mask (smartphone lens sharpness variation!)
        r_opt = float(np.random.random())
        if r_opt < 0.25:
            sig = float(np.random.uniform(0.4, 1.4))
            f = cv2.GaussianBlur(f, (0, 0), sigmaX=sig)
        elif r_opt < 0.40:
            blur = cv2.GaussianBlur(f, (0, 0), sigmaX=1.2)
            amt = float(np.random.uniform(0.3, 0.9))
            f = np.clip(f + amt * (f - blur), 0.0, 1.0)

        # Sensor noise & occasional JPEG re-compression
        if np.random.random() < 0.55:
            ns = float(np.random.uniform(0.005, 0.024))
            f = np.clip(f + np.random.randn(*f.shape).astype(np.float32) * ns, 0.0, 1.0)

        if np.random.random() < 0.25:
            u8 = np.clip(np.round(f * 255.0), 0, 255).astype(np.uint8)
            q = int(np.random.randint(62, 92))
            ok, enc = cv2.imencode(".jpg", cv2.cvtColor(u8, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), q])
            if ok:
                f = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        return f, mask

    def __getitem__(self, idx: int):
        rec = self.manifest[idx]
        img = np.array(Image.open(self.img_dir / rec["rgb_file"]).convert("RGB"))
        mask = np.array(Image.open(self.msk_dir / rec["mask_file"]))

        if self.train:
            f, mask = self._augment_train(img, mask)
        else:
            # Validation: feed exact val_size (1022x1022 -> native multiple of 14, near full 1024!)
            # Evaluate predictions upsampled back to original 1024x1024 exact ground truth!
            img_r = cv2.resize(img, (self.val_size, self.val_size), interpolation=cv2.INTER_AREA)
            f = img_r.astype(np.float32) / 255.0

        f = (f - IMAGENET_MEAN) / IMAGENET_STD
        tensor_img = torch.from_numpy(f.transpose(2, 0, 1).copy()).float()
        tensor_mask = torch.from_numpy(mask.astype(np.int64).copy())
        is_hard = bool(rec.get("is_hard", False))
        return tensor_img, tensor_mask, is_hard


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    val_loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    compute_bf1: bool = False,
) -> tuple[float, dict[str, Any], dict[str, Any]]:
    model.eval()
    all_metrics = ConfusionMatrixMetrics(num_classes=5, bf1_tol_px=2)
    hard_metrics = ConfusionMatrixMetrics(num_classes=5, bf1_tol_px=2)
    losses = []

    for imgs, masks_1024, is_hard_batch in val_loader:
        imgs = imgs.to(device, non_blocking=True)
        masks_1024 = masks_1024.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(imgs)
            if logits.shape[-2:] != masks_1024.shape[-2:]:
                logits = F.interpolate(logits, size=masks_1024.shape[-2:], mode="bilinear", align_corners=False)
            loss = criterion(logits, masks_1024)
        losses.append(float(loss.item()))

        preds = logits.argmax(dim=1).cpu().numpy().astype(np.uint8)
        gts = masks_1024.cpu().numpy().astype(np.uint8)
        for p, g, hard in zip(preds, gts, is_hard_batch.tolist()):
            all_metrics.update(p, g, compute_bf1=compute_bf1)
            if hard:
                hard_metrics.update(p, g, compute_bf1=compute_bf1)

    return float(np.mean(losses)), all_metrics.summary(), hard_metrics.summary()


@torch.no_grad()
def benchmark_inference_ms(model: torch.nn.Module, device: torch.device, size: int = 1024) -> dict[str, float]:
    """Measure single-frame 1024x1024 inference latency on GPU 0 (bf16 & fp32)."""
    model.eval()
    x = torch.randn(1, 3, size, size, device=device)

    # Warmup
    for _ in range(10):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(x)
    torch.cuda.synchronize()

    n_runs = 40
    t0 = time.perf_counter()
    for _ in range(n_runs):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(x)
    torch.cuda.synchronize()
    bf16_ms = (time.perf_counter() - t0) / n_runs * 1000.0

    # Also measure fp32 latency
    for _ in range(5):
        _ = model(x)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    for _ in range(20):
        _ = model(x)
    torch.cuda.synchronize()
    fp32_ms = (time.perf_counter() - t1) / 20 * 1000.0

    return {"bf16_1024_ms": round(bf16_ms, 2), "fp32_1024_ms": round(fp32_ms, 2)}


def plot_training_curves(history: list[dict[str, Any]], out_path: Path) -> None:
    epochs = [h["epoch"] for h in history]
    tr_loss = [h["train_loss"] for h in history]
    va_loss = [h["val_loss"] for h in history]
    miou_all = [h["val_all"]["mIoU_all5"] for h in history]
    miou_hard = [h["val_hard"]["mIoU_all5"] for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=160)
    fig.patch.set_facecolor("#14161a")

    for ax in axes:
        ax.set_facecolor("#1d2026")
        ax.tick_params(colors="#d5dde8")
        ax.grid(color="#303642", linestyle="--", linewidth=0.7, alpha=0.8)
        for sp in ax.spines.values():
            sp.set_color("#464e5c")

    # Left: Train / Val Loss + Overall & Hard mIoU
    ax0 = axes[0]
    ax0.plot(epochs, tr_loss, label="Train Loss", color="#4da3ff", linewidth=2.0)
    ax0.plot(epochs, va_loss, label="Val Loss", color="#ff7a59", linewidth=2.0)
    ax0.set_xlabel("Epoch", color="#e6edf5", fontsize=11)
    ax0.set_ylabel("Composite Loss (Focal + Dice)", color="#e6edf5", fontsize=11)
    ax0.set_title("Training & Validation Loss", color="#f2f5fa", fontsize=13, fontweight="bold")
    ax0.legend(facecolor="#252932", edgecolor="#464e5c", labelcolor="#e6edf5", loc="upper right")

    # Right: Per-class IoU & mIoU trajectories
    ax1 = axes[1]
    colors = {
        "background": "#9aa4b2",
        "metal_body": "#3b9eff",
        "see_through_hole": "#2ef26d",
        "rail_bevel_slope": "#ff9e1f",
        "frosted_recess": "#eb3bdc",
    }
    for cname in CLASS_NAMES:
        vals = [h["val_all"]["per_class_iou"][cname] for h in history]
        ax1.plot(epochs, vals, label=f"{cname}", color=colors[cname], linewidth=2.0)
    ax1.plot(epochs, miou_all, label="mIoU (all 5)", color="#ffffff", linewidth=2.4, linestyle="--")
    ax1.plot(epochs, miou_hard, label="mIoU (hard subset)", color="#ffe44d", linewidth=1.8, linestyle=":")
    ax1.set_ylim(0.0, 1.02)
    ax1.set_xlabel("Epoch", color="#e6edf5", fontsize=11)
    ax1.set_ylabel("IoU", color="#e6edf5", fontsize=11)
    ax1.set_title("Validation Per-Class IoU & Hard Subset mIoU", color="#f2f5fa", fontsize=13, fontweight="bold")
    ax1.legend(facecolor="#252932", edgecolor="#464e5c", labelcolor="#e6edf5", loc="lower right", fontsize=9)

    fig.suptitle(
        "PhotoCAD-SynthLab Gate 2 | DINOv2-ViT-B/14 + Detail FPN (1,800 Train / 200 Val, GPU 0)",
        color="#f5f7fa",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    assert_inside_synthlab(out_path)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    torch.manual_seed(202612)
    np.random.seed(202612)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda:0")
    print(f"Training on GPU 0: {torch.cuda.get_device_name(0)} (cap={torch.cuda.get_device_capability(0)})", flush=True)

    data_root = assert_inside_synthlab(ROOT / "data" / "synth_2000")
    ckpt_dir = assert_inside_synthlab(ROOT / "checkpoints")
    out_dir = assert_inside_synthlab(ROOT / "outputs" / "gate2")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = SynthMetalDataset(data_root / "train", train=True, crop_size=672)
    val_ds = SynthMetalDataset(data_root / "val", train=False, val_size=1022)
    print(f"Dataset loaded: train={len(train_ds)}, val={len(val_ds)}", flush=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=12,
        shuffle=True,
        num_workers=6,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=4,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )

    model = DINOv2DetailSegNet(
        num_classes=5,
        backbone_name="facebook/dinov2-base",
        pretrained=True,
        fpn_dim=192,
        dropout=0.15,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model: DINOv2DetailSegNet ({n_params:.2f}M params, Apache-2.0)", flush=True)

    criterion = IndustrialMetalSegLoss().to(device)

    total_epochs = 28
    warmup_freeze_epochs = 2

    # Differential learning rate: protect DINOv2's real-world pretrained visual features!
    backbone_params = list(model.backbone.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 2.5e-5, "weight_decay": 1e-2},
            {"params": head_params, "lr": 3.5e-4, "weight_decay": 1e-2},
        ]
    )

    def lr_lambda(epoch_idx: int) -> float:
        if epoch_idx < warmup_freeze_epochs:
            return 1.0
        progress = (epoch_idx - warmup_freeze_epochs) / max(total_epochs - warmup_freeze_epochs, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    best_miou = -1.0
    best_epoch = -1
    best_ckpt_path = assert_inside_synthlab(ckpt_dir / "best_model.pt")
    history: list[dict[str, Any]] = []
    peak_vram_mib = 0

    t_train_start = time.perf_counter()
    for epoch in range(1, total_epochs + 1):
        t_ep0 = time.perf_counter()
        if epoch <= warmup_freeze_epochs:
            model.freeze_backbone(True)
        else:
            model.freeze_backbone(False)

        model.train()
        tr_losses = []
        for imgs, masks, _ in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(imgs)
                loss = criterion(logits, masks)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            tr_losses.append(float(loss.item()))

        scheduler.step()
        tr_loss = float(np.mean(tr_losses))

        # Full validation every epoch (compute Boundary F1 on last epoch or whenever best improves later)
        va_loss, val_all, val_hard = evaluate(model, val_loader, criterion, device, compute_bf1=False)
        ep_s = time.perf_counter() - t_ep0
        used_mib, tot_mib = query_gpu0_memory_mib()
        peak_vram_mib = max(peak_vram_mib, used_mib)

        miou5 = val_all["mIoU_all5"]
        c_iou = val_all["per_class_iou"]
        is_best = miou5 > best_miou
        if is_best:
            best_miou = miou5
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "backbone_name": "facebook/dinov2-base",
                    "num_classes": 5,
                    "fpn_dim": 192,
                    "val_all": val_all,
                    "val_hard": val_hard,
                    "class_names": CLASS_NAMES,
                },
                best_ckpt_path,
            )

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss, 4),
                "val_loss": round(va_loss, 4),
                "val_all": val_all,
                "val_hard": val_hard,
                "epoch_s": round(ep_s, 1),
            }
        )
        star = " *BEST*" if is_best else ""
        print(
            f"Ep {epoch:02d}/{total_epochs} ({ep_s:4.1f}s) | loss={tr_loss:.4f}/{va_loss:.4f} | "
            f"mIoU={miou5:.4f} (hard={val_hard['mIoU_all5']:.4f}) | "
            f"c1={c_iou['metal_body']:.3f} c2(hole)={c_iou['see_through_hole']:.3f} "
            f"c3(bev)={c_iou['rail_bevel_slope']:.3f} c4(edm)={c_iou['frosted_recess']:.3f} | "
            f"VRAM={used_mib}MiB{star}",
            flush=True,
        )

    total_train_min = (time.perf_counter() - t_train_start) / 60.0

    # Reload best checkpoint for final exact evaluation WITH Boundary F1 + inference latency benchmark
    print(f"\nReloading best checkpoint (epoch {best_epoch}, mIoU={best_miou:.4f}) for final Boundary F1 & latency eval...", flush=True)
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    final_val_loss, final_all, final_hard = evaluate(model, val_loader, criterion, device, compute_bf1=True)
    latency = benchmark_inference_ms(model, device, size=1024)

    # Export ONNX for PhotoCAD-Core downstream deployment
    onnx_path = assert_inside_synthlab(ckpt_dir / "best_model.onnx")
    onnx_exported = False
    try:
        model.eval()
        dummy = torch.randn(1, 3, 1022, 1022, device=device)
        torch.onnx.export(
            model,
            dummy,
            str(onnx_path),
            input_names=["image"],
            output_names=["logits"],
            opset_version=17,
            dynamic_axes={"image": {0: "batch", 2: "height", 3: "width"}, "logits": {0: "batch", 2: "height", 3: "width"}},
        )
        onnx_exported = True
        print(f"ONNX exported cleanly to {onnx_path}", flush=True)
    except Exception as exc:
        print(f"ONNX export skipped/warning: {exc}", flush=True)

    # Plot training curves
    curves_path = assert_inside_synthlab(out_dir / "training_curves.png")
    plot_training_curves(history, curves_path)

    # Count hard subset size
    n_val_hard = sum(1 for r in val_ds.manifest if r.get("is_hard", False))
    metrics_payload = {
        "model": "DINOv2DetailSegNet (facebook/dinov2-base ViT-B/14 + High-Res Spatial Detail FPN)",
        "license": "Apache-2.0 (backbone & transformers) + BSD (PyTorch)",
        "params_millions": round(n_params, 2),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "val_hard_samples": n_val_hard,
        "hard_subset_rule": "metal_clipped_pct >= 5.0 OR cam_tilt_deg >= 25.0",
        "best_epoch": best_epoch,
        "total_epochs": total_epochs,
        "train_duration_min": round(total_train_min, 2),
        "gpu0_peak_vram_mib": peak_vram_mib,
        "inference_latency_1024": latency,
        "checkpoint_pt": str(best_ckpt_path),
        "checkpoint_onnx": str(onnx_path) if onnx_exported else None,
        "val_all_metrics": final_all,
        "val_hard_metrics": final_hard,
        "final_val_loss": round(final_val_loss, 4),
        "history": history,
    }
    metrics_path = assert_inside_synthlab(out_dir / "gate2_val_metrics.json")
    metrics_path.write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== GATE 2 FINAL VALIDATION SUMMARY ===", flush=True)
    print(f"Best Epoch: {best_epoch} | Train time: {total_train_min:.2f} min | Peak GPU0 VRAM: {peak_vram_mib} MiB", flush=True)
    print(f"Inference 1024x1024: bf16={latency['bf16_1024_ms']} ms | fp32={latency['fp32_1024_ms']} ms", flush=True)
    print("ALL VAL (n=200):", json.dumps(final_all, indent=2), flush=True)
    print(f"HARD SUBSET (n={n_val_hard}):", json.dumps(final_hard, indent=2), flush=True)


if __name__ == "__main__":
    main()
