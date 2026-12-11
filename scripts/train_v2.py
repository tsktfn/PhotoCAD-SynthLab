"""SynthLab v2 training: warm-start DINOv2DetailSegNet from v1 best_model.pt on datasets/v2.

GPU 0 only. Zero real photos: reads datasets/v2/{train,val} and (for no-regression check) data/synth_2000/val.

Keeps v1 recipe: 0.55 x boundary-weighted Focal CE + 0.45 x weighted multi-class Soft Dice, differential LR,
bf16 autocast, v1 sim-to-real augmentations, hard-subset tracking. v2 additions:
  - 22% of zoomed crops centred on hard negatives (tape / fixtures / rings / sliders), when present
  - per-epoch hard-negative false-positive rates (tape-bg, fixture, natural tabletop) and small-slot recall
  - v1 baseline (best_model.pt) scored on the same v2 val + v1 val for an apples-to-apples comparison

Outputs:
  checkpoints/best_model_v2.pt, checkpoints/best_model_v2.onnx
  outputs/v2/v2_training_curves.png, outputs/v2/v2_val_metrics.json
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
from torch.utils.data import DataLoader

from scripts.train_gate2 import IMAGENET_MEAN, IMAGENET_STD, SynthMetalDataset, benchmark_inference_ms
from src.metrics import CLASS_NAMES, ConfusionMatrixMetrics, IndustrialMetalSegLoss
from src.seg_model import DINOv2DetailSegNet

AUX_TAPE_BG, AUX_DISTRACTOR, AUX_NATURAL_BG, AUX_TAPE_FG, AUX_SMALL_HOLE = 1, 2, 4, 8, 16
V2_ROOT = ROOT / "datasets" / "v2"
V1_ROOT = ROOT / "data" / "synth_2000"
CKPT_DIR = ROOT / "checkpoints"
OUT_DIR = ROOT / "outputs" / "v2"


class SynthMetalDatasetV2(SynthMetalDataset):
    """v1 dataset + aux hard-negative map (v2 only) + hard-negative crop focusing."""

    def __init__(self, split_dir: Path, train: bool, has_aux: bool, crop_size: int = 672, val_size: int = 1022,
                 p_neg_focus: float = 0.22):
        super().__init__(split_dir, train=train, crop_size=crop_size, val_size=val_size)
        self.has_aux = has_aux
        self.aux_dir = split_dir / "aux"
        self.p_neg_focus = p_neg_focus

    def _neg_focus_crop(self, img: np.ndarray, mask: np.ndarray, aux: np.ndarray):
        H, W = mask.shape
        cand = np.where((aux & (AUX_TAPE_BG | AUX_DISTRACTOR)) > 0)
        if len(cand[0]) < 50:
            return None
        k = int(np.random.randint(0, len(cand[0])))
        cy, cx = int(cand[0][k]), int(cand[1][k])
        win = int(np.clip(round(H * float(np.random.uniform(0.42, 0.88))), 256, H))
        cx += int(np.random.uniform(-win * 0.25, win * 0.25))
        cy += int(np.random.uniform(-win * 0.25, win * 0.25))
        x0 = int(np.clip(cx - win // 2, 0, W - win))
        y0 = int(np.clip(cy - win // 2, 0, H - win))
        return img[y0:y0 + win, x0:x0 + win], mask[y0:y0 + win, x0:x0 + win]

    def __getitem__(self, idx: int):
        rec = self.manifest[idx]
        img = np.array(Image.open(self.img_dir / rec["rgb_file"]).convert("RGB"))
        mask = np.array(Image.open(self.msk_dir / rec["mask_file"]))
        aux = np.array(Image.open(self.aux_dir / rec["aux_file"])) if self.has_aux else np.zeros_like(mask)

        if self.train:
            crop = None
            if self.has_aux and np.random.random() < self.p_neg_focus:
                crop = self._neg_focus_crop(img, mask, aux)
            if crop is not None:
                # resize the hard-negative window to full res, then reuse the v1 augmentation chain
                # (which then either keeps the whole window or zooms further)
                img = cv2.resize(crop[0], (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_LINEAR)
                mask = cv2.resize(crop[1], (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST)
            f, mask = self._augment_train(img, mask)
            aux_t = torch.zeros(1, dtype=torch.uint8)
        else:
            f = cv2.resize(img, (self.val_size, self.val_size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            aux_t = torch.from_numpy(aux.astype(np.uint8))
        f = (f - IMAGENET_MEAN) / IMAGENET_STD
        x = torch.from_numpy(f.transpose(2, 0, 1).copy()).float()
        y = torch.from_numpy(mask.astype(np.int64).copy())
        flags = rec.get("v2_flags", {})
        tags = torch.tensor([
            bool(rec.get("is_hard", False)),
            bool(rec.get("is_v2_distractor", False)),
            bool(flags.get("has_tape", False)),
            bool(flags.get("has_distractor", False)),
            bool(flags.get("natural_bg", False)),
            bool(flags.get("small_hole", False)),
        ], dtype=torch.bool)
        return x, y, tags, aux_t


SUBSETS = ["all", "hard_v1rule", "v2_distractor", "tape", "fixture", "natural_bg", "small_hole"]


@torch.no_grad()
def evaluate_full(model, loader, criterion, device, compute_bf1: bool, has_aux: bool) -> dict[str, Any]:
    model.eval()
    cms = {s: ConfusionMatrixMetrics(num_classes=5, bf1_tol_px=2) for s in SUBSETS}
    neg = {k: [0, 0] for k in ("tape_bg", "fixture", "natural_bg", "all_bg")}  # [fp, total]
    slot_px = [0, 0]
    slot_inst = [0, 0]
    n_img = {s: 0 for s in SUBSETS}
    losses = []
    for imgs, masks, tags, aux in loader:
        imgs = imgs.to(device, non_blocking=True)
        masks_d = masks.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(imgs)
            if logits.shape[-2:] != masks_d.shape[-2:]:
                logits = F.interpolate(logits, size=masks_d.shape[-2:], mode="bilinear", align_corners=False)
            losses.append(float(criterion(logits, masks_d).item()))
        preds = logits.argmax(1).cpu().numpy().astype(np.uint8)
        gts = masks.numpy().astype(np.uint8)
        auxs = aux.numpy()
        for p, g, t, a in zip(preds, gts, tags.numpy(), auxs):
            cms["all"].update(p, g, compute_bf1)
            n_img["all"] += 1
            for name, bit in zip(SUBSETS[1:], t):
                if bit:
                    cms[name].update(p, g, compute_bf1)
                    n_img[name] += 1
            bg = g == 0
            fp = bg & (p != 0)
            neg["all_bg"][0] += int(fp.sum()); neg["all_bg"][1] += int(bg.sum())
            if has_aux and a.ndim == 2:
                for key, bit in (("tape_bg", AUX_TAPE_BG), ("fixture", AUX_DISTRACTOR), ("natural_bg", AUX_NATURAL_BG)):
                    m = ((a & bit) > 0) & bg
                    neg[key][0] += int((m & (p != 0)).sum()); neg[key][1] += int(m.sum())
                sm = (a & AUX_SMALL_HOLE) > 0
                if sm.any():
                    hitpx = int((sm & (p == 2)).sum())
                    slot_px[0] += hitpx; slot_px[1] += int(sm.sum())
                    slot_inst[0] += int(hitpx >= 0.5 * sm.sum()); slot_inst[1] += 1
    out = {s: cms[s].summary() for s in SUBSETS}
    for s in SUBSETS:
        out[s]["n_images"] = int(n_img[s])
    out["loss"] = round(float(np.mean(losses)), 4)
    out["hard_negative_fp_rate"] = {k: (round(v[0] / v[1], 5) if v[1] else None) for k, v in neg.items()}
    out["hard_negative_px"] = {k: v[1] for k, v in neg.items()}
    out["small_slot"] = {
        "pixel_recall_class2": round(slot_px[0] / slot_px[1], 4) if slot_px[1] else None,
        "instance_recall@50%px": round(slot_inst[0] / slot_inst[1], 4) if slot_inst[1] else None,
        "n_slots_visible": slot_inst[1],
    }
    return out


def build_model(device, state_dict=None):
    m = DINOv2DetailSegNet(num_classes=5, backbone_name="facebook/dinov2-base", pretrained=False, fpn_dim=192, dropout=0.15)
    if state_dict is not None:
        m.load_state_dict(state_dict)
    return m.to(device)


def plot_curves(history: list[dict[str, Any]], v1_ref: dict[str, Any], out_path: Path) -> None:
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 3, figsize=(21, 5.8), dpi=150)
    fig.patch.set_facecolor("#14161a")
    for a in ax:
        a.set_facecolor("#1d2026"); a.tick_params(colors="#d5dde8"); a.grid(color="#303642", linestyle="--", linewidth=0.7)
        for sp in a.spines.values():
            sp.set_color("#464e5c")
    a = ax[0]
    a.plot(ep, [h["train_loss"] for h in history], color="#4da3ff", lw=2, label="train loss")
    a.plot(ep, [h["v2_val"]["loss"] for h in history], color="#ff7a59", lw=2, label="v2 val loss")
    a.set_title("Loss (Focal CE + Dice)", color="#f2f5fa", fontweight="bold"); a.set_xlabel("epoch", color="#e6edf5")
    a.legend(facecolor="#252932", edgecolor="#464e5c", labelcolor="#e6edf5")
    a = ax[1]
    cols = {"background": "#9aa4b2", "metal_body": "#3b9eff", "see_through_hole": "#2ef26d", "rail_bevel_slope": "#ff9e1f", "frosted_recess": "#eb3bdc"}
    for c in CLASS_NAMES:
        a.plot(ep, [h["v2_val"]["all"]["per_class_iou"][c] for h in history], color=cols[c], lw=1.8, label=c)
    a.plot(ep, [h["v2_val"]["all"]["mIoU_all5"] for h in history], color="white", lw=2.4, ls="--", label="v2 val mIoU")
    a.plot(ep, [h["v2_val"]["v2_distractor"]["mIoU_all5"] for h in history], color="#ffe44d", lw=1.8, ls=":", label="v2 distractor-subset mIoU")
    a.plot(ep, [h["v1_val"]["all"]["mIoU_all5"] for h in history], color="#7dffb0", lw=1.8, ls="-.", label="v1 val mIoU (no-regression)")
    a.axhline(v1_ref["v2_val"]["all"]["mIoU_all5"], color="#ff5c5c", lw=1.2, ls="--", label="v1 model on v2 val")
    a.set_ylim(0.80, 1.0); a.set_title("Validation IoU", color="#f2f5fa", fontweight="bold"); a.set_xlabel("epoch", color="#e6edf5")
    a.legend(facecolor="#252932", edgecolor="#464e5c", labelcolor="#e6edf5", fontsize=8, loc="lower right")
    a = ax[2]
    for k, c in (("tape_bg", "#ffe44d"), ("fixture", "#ff5c5c"), ("natural_bg", "#b58cff"), ("all_bg", "#9aa4b2")):
        a.plot(ep, [max(100 * (h["v2_val"]["hard_negative_fp_rate"][k] or 0), 1e-3) for h in history], color=c, lw=2, label=f"FP% on {k}")
        ref = v1_ref["v2_val"]["hard_negative_fp_rate"][k]
        if ref is not None:
            a.axhline(100 * ref, color=c, lw=1.2, ls="--", alpha=0.8)
            a.text(ep[-1], 100 * ref * 1.12, f"v1 {100 * ref:.1f}%", color=c, fontsize=8, ha="right")
    a.set_yscale("log"); a.set_ylim(0.03, 150); a.set_ylabel("FP % of GT-background pixels (log)", color="#e6edf5")
    a2 = a.twinx()
    a2.plot(ep, [100 * (h["v2_val"]["small_slot"]["pixel_recall_class2"] or 0) for h in history], color="#2ef26d", lw=2, label="small-slot recall %")
    a2.tick_params(colors="#2ef26d"); a2.set_ylim(0, 100)
    a.set_title("Hard negatives FP% (dashed = v1 model) & small-slot recall", color="#f2f5fa", fontweight="bold")
    a.set_xlabel("epoch", color="#e6edf5")
    h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, facecolor="#252932", edgecolor="#464e5c", labelcolor="#e6edf5", fontsize=8, loc="center right")
    fig.suptitle("PhotoCAD-SynthLab v2 | warm-start DINOv2DetailSegNet on 2,150 v2 synthetic (GPU 0)", color="#f5f7fa", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(assert_inside_synthlab(out_path), dpi=150)
    plt.close(fig)


def main() -> None:
    torch.manual_seed(202612 + 2)
    np.random.seed(202612 + 2)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")
    print(f"GPU 0: {torch.cuda.get_device_name(0)}", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_ds = SynthMetalDatasetV2(V2_ROOT / "train", train=True, has_aux=True)
    v2_val = SynthMetalDatasetV2(V2_ROOT / "val", train=False, has_aux=True)
    v1_val = SynthMetalDatasetV2(V1_ROOT / "val", train=False, has_aux=False)
    print(f"train={len(train_ds)} v2_val={len(v2_val)} v1_val={len(v1_val)}", flush=True)
    tl = DataLoader(train_ds, batch_size=12, shuffle=True, num_workers=8, pin_memory=True, drop_last=True, persistent_workers=True)
    vl2 = DataLoader(v2_val, batch_size=4, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)
    vl1 = DataLoader(v1_val, batch_size=4, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)

    criterion = IndustrialMetalSegLoss().to(device)
    v1_ckpt = torch.load(assert_inside_synthlab(CKPT_DIR / "best_model.pt"), map_location="cpu", weights_only=False)

    # ---- v1 baseline on identical val sets (with Boundary F1) ----
    print("Scoring frozen v1 baseline on v2 val + v1 val ...", flush=True)
    model = build_model(device, v1_ckpt["model_state_dict"])
    v1_ref = {"v2_val": evaluate_full(model, vl2, criterion, device, True, True),
              "v1_val": evaluate_full(model, vl1, criterion, device, True, False)}
    print(f"[v1 baseline] v2 val mIoU={v1_ref['v2_val']['all']['mIoU_all5']} FP={v1_ref['v2_val']['hard_negative_fp_rate']} "
          f"slot={v1_ref['v2_val']['small_slot']} | v1 val mIoU={v1_ref['v1_val']['all']['mIoU_all5']}", flush=True)

    # ---- warm start ----
    total_epochs = 22
    bb = list(model.backbone.parameters())
    head = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    opt = torch.optim.AdamW([{"params": bb, "lr": 1.5e-5, "weight_decay": 1e-2},
                             {"params": head, "lr": 2.0e-4, "weight_decay": 1e-2}])
    steps_per_ep = len(tl)
    total_steps = total_epochs * steps_per_ep
    warm = steps_per_ep  # 1-epoch linear warm-up

    def lr_lambda(step: int) -> float:
        if step < warm:
            return 0.1 + 0.9 * step / warm
        prog = (step - warm) / max(total_steps - warm, 1)
        return 0.04 + 0.96 * 0.5 * (1 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    best, best_ep = -1.0, -1
    best_path = assert_inside_synthlab(CKPT_DIR / "best_model_v2.pt")
    history: list[dict[str, Any]] = []
    peak = 0
    t_start = time.perf_counter()
    for epoch in range(1, total_epochs + 1):
        t0 = time.perf_counter()
        model.train()
        model.freeze_backbone(False)
        trl = []
        for x, y, _, _ in tl:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = criterion(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            trl.append(float(loss.item()))
        r2 = evaluate_full(model, vl2, criterion, device, False, True)
        r1 = evaluate_full(model, vl1, criterion, device, False, False)
        used, _ = query_gpu0_memory_mib()
        peak = max(peak, used)
        score = r2["all"]["mIoU_all5"]
        is_best = score > best
        if is_best:
            best, best_ep = score, epoch
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "backbone_name": "facebook/dinov2-base",
                        "num_classes": 5, "fpn_dim": 192, "class_names": CLASS_NAMES, "warm_start_from": "checkpoints/best_model.pt",
                        "v2_val_all": r2["all"], "v1_val_all": r1["all"]}, best_path)
        history.append({"epoch": epoch, "train_loss": round(float(np.mean(trl)), 4), "v2_val": r2, "v1_val": r1,
                        "epoch_s": round(time.perf_counter() - t0, 1)})
        c = r2["all"]["per_class_iou"]
        fp = r2["hard_negative_fp_rate"]
        print(f"Ep {epoch:02d}/{total_epochs} ({time.perf_counter() - t0:.0f}s) loss={np.mean(trl):.4f}/{r2['loss']:.4f} "
              f"v2 mIoU={score:.4f} (distr={r2['v2_distractor']['mIoU_all5']:.4f}) v1val={r1['all']['mIoU_all5']:.4f} | "
              f"c1={c['metal_body']:.3f} c2={c['see_through_hole']:.3f} c3={c['rail_bevel_slope']:.3f} c4={c['frosted_recess']:.3f} | "
              f"FP tape={fp['tape_bg']} fix={fp['fixture']} nat={fp['natural_bg']} slot={r2['small_slot']['pixel_recall_class2']} | "
              f"VRAM={used}MiB{' *BEST*' if is_best else ''}", flush=True)

    train_min = (time.perf_counter() - t_start) / 60
    print(f"\nReloading best epoch {best_ep} (v2 val mIoU={best:.4f}) for final Boundary-F1 eval + latency + ONNX", flush=True)
    ck = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    v2_final = {"v2_val": evaluate_full(model, vl2, criterion, device, True, True),
                "v1_val": evaluate_full(model, vl1, criterion, device, True, False)}
    latency = benchmark_inference_ms(model, device, size=1024)

    onnx_path = assert_inside_synthlab(CKPT_DIR / "best_model_v2.onnx")
    onnx_ok = False
    try:
        model.eval()
        torch.onnx.export(model, torch.randn(1, 3, 1022, 1022, device=device), str(onnx_path), input_names=["image"],
                          output_names=["logits"], opset_version=17, dynamo=False,  # torch>=2.9 defaults to dynamo (needs onnxscript)
                          dynamic_axes={"image": {0: "batch", 2: "height", 3: "width"}, "logits": {0: "batch", 2: "height", 3: "width"}})
        onnx_ok = True
        print(f"ONNX exported: {onnx_path}", flush=True)
    except Exception as exc:
        print(f"ONNX export failed: {exc}", flush=True)

    plot_curves(history, v1_ref, OUT_DIR / "v2_training_curves.png")
    payload = {
        "model": "DINOv2DetailSegNet (facebook/dinov2-base ViT-B/14 + High-Res Detail FPN), warm-started from v1 best_model.pt",
        "license": "Apache-2.0 (DINOv2, transformers) + BSD (PyTorch) + BSD-3 (Mitsuba 3)",
        "train_samples": len(train_ds), "v2_val_samples": len(v2_val), "v1_val_samples": len(v1_val),
        "epochs": total_epochs, "best_epoch": best_ep, "selection": "max v2 val mIoU_all5",
        "lr": {"backbone": 1.5e-5, "head": 2.0e-4, "schedule": "1-epoch linear warm-up + cosine to 4%"},
        "loss": "0.55 x boundary-weighted Focal CE (gamma 1.5, w=[0.55,1.35,4.5,3.2,2.8]) + 0.45 x weighted Soft Dice",
        "hard_negative_crop_focus_p": 0.22,
        "train_duration_min": round(train_min, 2), "gpu0_peak_vram_mib": peak,
        "inference_latency_1024": latency,
        "checkpoint_pt": str(best_path), "checkpoint_onnx": str(onnx_path) if onnx_ok else None,
        "v1_model": v1_ref, "v2_model": v2_final,
        "subset_definitions": {
            "hard_v1rule": "metal_clipped_pct >= 5 or cam_tilt_deg >= 25 (v1 rule)",
            "v2_distractor": "sample has tape or fixture/ring/slider or natural tabletop or small slot",
            "hard_negative_fp_rate": "fraction of GT-background pixels of that kind predicted as any foreground class",
            "small_slot": "class-2 recall on the 1.2~2.2 mm v2 tail slot pixels; instance counted if >=50% px recalled",
        },
        "history": history,
    }
    assert_inside_synthlab(OUT_DIR / "v2_val_metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== v2 FINAL ===", flush=True)
    print(json.dumps({"best_epoch": best_ep, "latency": latency,
                      "v1_on_v2val": v1_ref["v2_val"]["all"], "v2_on_v2val": v2_final["v2_val"]["all"],
                      "v1_on_v1val": v1_ref["v1_val"]["all"]["mIoU_all5"], "v2_on_v1val": v2_final["v1_val"]["all"]["mIoU_all5"],
                      "fp_v1": v1_ref["v2_val"]["hard_negative_fp_rate"], "fp_v2": v2_final["v2_val"]["hard_negative_fp_rate"],
                      "slot_v1": v1_ref["v2_val"]["small_slot"], "slot_v2": v2_final["v2_val"]["small_slot"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
