"""Fine-tune metal_aoi_defect v1.0 -> v1.1 on v1 + v1.1 hard-negative data (GPU 0 only; via tools/gpu0_locked.py).

    .venv\\Scripts\\python.exe tools\\gpu0_locked.py --label synthlab_aoi_v1_1 -- trainers/finetune_aoi_v11.py [--epochs 12] [--smoke]

* Init: checkpoints/aoi_v1/metal_aoi_defect_v1.pt (v1.0 best, read-only).
* Train: datasets/aoi_v1/train (1,050) + datasets/aoi_v1_1/train (700: distractors + good-surface features).
* Same loss / crops / augmentation as v1 (trainers/train_aoi.py); AdamW backbone 1e-5 / head 1.5e-4,
  0.3-epoch warm-up + cosine to 4 %, bf16, clip 1.0.
* Selection: same score as v1 (0.5 x mIoU_defect4 + 0.5 x mean class instance recall@20) on v1 val + v1.1 val (300 frames).
* Final: best checkpoint scored separately on v1 val / v1 val_good / v1.1 val / v1.1 val_good; v1.0 is scored on the two
  v1.1 sets for the comparison (its v1 numbers are in outputs/aoi_v1/aoi_val_metrics.json). Argmax maps of both models are
  saved for eval_gates/aoi_v11_compare.py. Exports checkpoints/aoi_v1_1/metal_aoi_defect_v1_1.{pt,onnx}.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(r"E:\PhotoCAD-SynthLab")
sys.path.insert(0, str(ROOT))

from trainers.train_aoi import CE_W, DICE_W, benchmark, evaluate, export_onnx, plot_curves, select_score  # noqa: E402 (enforces GPU 0)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import ConcatDataset, DataLoader  # noqa: E402

from eval_gates.aoi_metrics import CLASS_NAMES  # noqa: E402
from src.gpu_guard import assert_inside_synthlab, query_gpu0_memory_mib  # noqa: E402
from src.metrics import IndustrialMetalSegLoss  # noqa: E402
from trainers.aoi_data import AOIDataset  # noqa: E402
from trainers.aoi_model import build_aoi_model  # noqa: E402

D1 = ROOT / "datasets" / "aoi_v1"
D11 = ROOT / "datasets" / "aoi_v1_1"
INIT = ROOT / "checkpoints" / "aoi_v1" / "metal_aoi_defect_v1.pt"
CKPT_DIR = ROOT / "checkpoints" / "aoi_v1_1"
OUT_DIR = ROOT / "outputs" / "aoi_v1_1"
EVAL_SETS = {"v1_val": D1 / "val", "v1_val_good": D1 / "val_good", "v11_val": D11 / "val", "v11_val_good": D11 / "val_good"}


def _loader(ds, bs=2):
    return DataLoader(ds, batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--crop", type=int, default=672)
    ap.add_argument("--lr-bb", type=float, default=1e-5)
    ap.add_argument("--lr-head", type=float, default=1.5e-4)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--eval-only", action="store_true", help="skip training: final evaluation of the saved best checkpoint "
                    "(epoch history re-read from logs/aoi_v1_1/finetune.log)")
    a = ap.parse_args()
    torch.manual_seed(20261212)
    np.random.seed(20261212)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    tr1, tr11 = AOIDataset(D1 / "train", train=True, crop=a.crop), AOIDataset(D11 / "train", train=True, crop=a.crop)
    va1, va11 = AOIDataset(D1 / "val", train=False), AOIDataset(D11 / "val", train=False)
    if a.smoke:
        tr1.recs, tr11.recs, va1.recs, va11.recs = tr1.recs[:20], tr11.recs[:20], va1.recs[:4], va11.recs[:4]
        a.epochs = 1
    tr = ConcatDataset([tr1, tr11])
    va = ConcatDataset([va1, va11])
    print(f"GPU 0: {torch.cuda.get_device_name(0)} | train {len(tr1)}+{len(tr11)} | val {len(va1)}+{len(va11)} | epochs {a.epochs}", flush=True)
    tl = DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=10, pin_memory=True, drop_last=True, persistent_workers=True)
    vl = DataLoader(va, batch_size=2, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)

    init = torch.load(INIT, map_location="cpu", weights_only=False)
    model, info = build_aoi_model(device, state_dict=init["model_state_dict"])
    print(f"init from {INIT.relative_to(ROOT)} (v1.0 best epoch {init['epoch']}): {info}", flush=True)
    criterion = IndustrialMetalSegLoss(ce_weights=CE_W, dice_weights=DICE_W, focal_gamma=2.0, boundary_boost=2.5).to(device)
    bb = list(model.backbone.parameters())
    head = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    opt = torch.optim.AdamW([{"params": bb, "lr": a.lr_bb, "weight_decay": 1e-2}, {"params": head, "lr": a.lr_head, "weight_decay": 1e-2}])
    spe = len(tl)
    total = a.epochs * spe
    warm = max(1, int(0.3 * spe))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: 0.1 + 0.9 * st / warm if st < warm else
                                              0.04 + 0.96 * 0.5 * (1 + math.cos(math.pi * (st - warm) / max(total - warm, 1))))
    if a.eval_only:
        return finalize(a, model, init, criterion, device, len(tr1), len(tr11), len(va), *history_from_log(), 0)
    s0, _ = evaluate(model, vl, criterion, device)
    print(f"Ep 00 (v1.0 init) mIoUd4={s0['mIoU_defect4']:.3f} recall={s0['instance']['mean_class_recall@20_tol1']:.3f} "
          f"goodFPR@25={s0['image_level']['good_part_fpr@25px']:.2f} falseC/img={s0['image_level']['false_defect_components_per_image(>=8px)']:.2f} "
          f"score={select_score(s0):.4f}", flush=True)
    history: list[dict[str, Any]] = [{"epoch": 0, "train_loss": float("nan"), "val": s0, "select_score": round(select_score(s0), 4)}]
    best, best_ep = -1.0, -1
    ck_path = assert_inside_synthlab(CKPT_DIR / ("smoke.pt" if a.smoke else "metal_aoi_defect_v1_1.pt"))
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
        s, _ = evaluate(model, vl, criterion, device)
        used, _ = query_gpu0_memory_mib()
        peak = max(peak, used, int(torch.cuda.max_memory_allocated() / 2 ** 20))
        sc = select_score(s)
        is_best = sc > best
        if is_best:
            best, best_ep = sc, epoch
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "arch": "DINOv2AOINet", "backbone_name": "facebook/dinov2-base",
                        "num_classes": 6, "class_names": CLASS_NAMES, "init_from": str(INIT.relative_to(ROOT)), "val": s, "select_score": sc}, ck_path)
        history.append({"epoch": epoch, "train_loss": round(float(np.mean(trl)), 4), "val": s, "select_score": round(sc, 4),
                        "epoch_s": round(time.perf_counter() - t0, 1)})
        iou, il = s["per_class_iou"], s["image_level"]
        print(f"Ep {epoch:02d}/{a.epochs} ({time.perf_counter() - t0:.0f}s) loss {np.mean(trl):.4f}/{s['loss']:.4f} | IoU sc={iou['scratch']:.3f} "
              f"pit={iou['dent_pit']:.3f} chip={iou['burr_chip']:.3f} stain={iou['stain_blister']:.3f} mIoUd4={s['mIoU_defect4']:.3f} | "
              f"recall={s['instance']['mean_class_recall@20_tol1']:.3f} | goodFPR@25={il['good_part_fpr@25px']:.2f} "
              f"falseC/img={il['false_defect_components_per_image(>=8px)']:.2f} | score={sc:.4f}{' *BEST*' if is_best else ''} | VRAM {used} MiB", flush=True)
    train_min = (time.perf_counter() - t_start) / 60
    if a.smoke:
        print(f"SMOKE OK ({train_min:.1f} min, peak {peak} MiB)", flush=True)
        return

    finalize(a, model, init, criterion, device, len(tr1), len(tr11), len(va), history, train_min, peak)


def history_from_log() -> tuple[list[dict[str, Any]], float]:
    """Compact epoch history parsed from the training log (used by --eval-only)."""
    import re

    hist, secs = [], 0.0
    pat = re.compile(r"^Ep (\d+)/\d+ \((\d+)s\) loss ([\d.]+)/([\d.]+) \| IoU sc=([\d.]+) pit=([\d.]+) chip=([\d.]+) stain=([\d.]+) "
                     r"mIoUd4=([\d.]+) \| recall=([\d.]+) \| goodFPR@25=([\d.]+) falseC/img=([\d.]+) \| score=([\d.]+)")
    pat0 = re.compile(r"^Ep 00 \(v1.0 init\) mIoUd4=([\d.]+) recall=([\d.]+) goodFPR@25=([\d.]+) falseC/img=([\d.]+) score=([\d.]+)")
    for line in (ROOT / "logs" / "aoi_v1_1" / "finetune.log").read_text(encoding="utf-8", errors="replace").splitlines():
        m0 = pat0.match(line)
        if m0:
            g = [float(x) for x in m0.groups()]
            hist.append({"epoch": 0, "mIoU_defect4": g[0], "mean_class_recall@20": g[1], "good_part_fpr@25px": g[2],
                         "false_components_per_image": g[3], "select_score": g[4], "note": "v1.0 init"})
        mm = pat.match(line)
        if mm:
            g = [float(x) for x in mm.groups()]
            secs += g[1]
            hist.append({"epoch": int(g[0]), "epoch_s": g[1], "train_loss": g[2], "val_loss": g[3],
                         "iou": {"scratch": g[4], "dent_pit": g[5], "burr_chip": g[6], "stain_blister": g[7]}, "mIoU_defect4": g[8],
                         "mean_class_recall@20": g[9], "good_part_fpr@25px": g[10], "false_components_per_image": g[11], "select_score": g[12]})
    return hist, secs / 60


def plot_compact(hist: list[dict[str, Any]], out: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    full = [h for h in hist if "iou" in h]
    ep = [h["epoch"] for h in full]
    ep_all = [h["epoch"] for h in hist]
    fig, ax = plt.subplots(1, 3, figsize=(19, 5.6), dpi=150)
    fig.patch.set_facecolor("#14161a")
    for x in ax:
        x.set_facecolor("#1d2026")
        x.tick_params(colors="#d5dde8")
        x.grid(color="#303642", linestyle="--", linewidth=0.7)
        x.set_xlabel("Epoch", color="#e6edf5")
        for sp in x.spines.values():
            sp.set_color("#464e5c")
    ax[0].plot(ep, [h["train_loss"] for h in full], color="#4da3ff", lw=2, label="train loss")
    ax[0].plot(ep, [h["val_loss"] for h in full], color="#ff7a59", lw=2, label="val loss (v1 + v1.1 val)")
    ax[0].set_title("Focal-CE + Dice loss", color="#f2f5fa", fontweight="bold")
    col = {"scratch": "#ff4d4d", "dent_pit": "#ffd21f", "burr_chip": "#eb3bdc", "stain_blister": "#22e5e5"}
    for c, cc in col.items():
        ax[1].plot(ep, [h["iou"][c] for h in full], color=cc, lw=2, label=c)
    ax[1].plot(ep_all, [h["mIoU_defect4"] for h in hist], color="#ffffff", lw=2.4, ls="--", label="mIoU defect4 (epoch 0 = v1.0)")
    ax[1].set_ylim(0.4, 1.0)
    ax[1].set_title("Val pixel IoU (v1 val + v1.1 val, full frames)", color="#f2f5fa", fontweight="bold")
    ax[2].plot(ep_all, [h["mean_class_recall@20"] for h in hist], color="#ffd21f", lw=2, label="mean class instance recall@20")
    ax[2].plot(ep_all, [h["good_part_fpr@25px"] for h in hist], color="#a0ff70", lw=2, ls=":", label="good-part FPR @25px (53 good frames)")
    ax[2].plot(ep_all, [h["false_components_per_image"] for h in hist], color="#ff7a59", lw=2, ls="-.", label="false defect components / frame")
    ax[2].set_ylim(0, 1.0)
    ax[2].set_title("Recall vs false alarms (epoch 0 = v1.0)", color="#f2f5fa", fontweight="bold")
    for x in ax:
        x.legend(facecolor="#252932", edgecolor="#464e5c", labelcolor="#e6edf5", fontsize=8)
    fig.suptitle(title, color="#f5f7fa", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(assert_inside_synthlab(out), dpi=150)
    plt.close(fig)


def finalize(a, model, init, criterion, device, n_tr1, n_tr11, n_va, history, train_min, peak) -> None:
    ck_path = CKPT_DIR / "metal_aoi_defect_v1_1.pt"
    if not peak:
        import re

        peak = max([int(x) for x in re.findall(r"VRAM (\d+) MiB", (ROOT / "logs" / "aoi_v1_1" / "finetune.log").read_text(encoding="utf-8", errors="replace"))] or [0])
    ck = torch.load(ck_path, map_location=device, weights_only=False)
    best_ep, best = int(ck["epoch"]), float(ck["select_score"])
    print(f"\nbest epoch {best_ep} (score {best:.4f}); final per-set evaluation of v1.1 and v1.0", flush=True)
    model.load_state_dict(ck["model_state_dict"])
    final: dict[str, Any] = {}
    for name, d in EVAL_SETS.items():
        sm, pr = evaluate(model, _loader(AOIDataset(d, train=False)), criterion, device, keep_preds=True)
        np.savez_compressed(assert_inside_synthlab(CKPT_DIR / f"preds_v11_{name}.npz"), **{str(k): v for k, v in pr.items()})
        final[name] = sm
        print(f"  v1.1 on {name}: mIoUd4={sm['mIoU_defect4']} recall={sm.get('instance', {}).get('mean_class_recall@20_tol1')} image={sm['image_level']}", flush=True)
    lat = benchmark(model, device)
    print(f"latency v1.1: {lat}", flush=True)
    try:
        onnx_rep = export_onnx(model, device, assert_inside_synthlab(CKPT_DIR / "metal_aoi_defect_v1_1.onnx"))
    except Exception as exc:
        onnx_rep = {"error": f"{type(exc).__name__}: {exc}"[:400]}
    print(f"onnx: {onnx_rep}", flush=True)
    base: dict[str, Any] = {}
    model.float()
    model.load_state_dict(init["model_state_dict"])
    for name in ("v11_val", "v11_val_good", "v1_val", "v1_val_good"):
        sm, pr = evaluate(model, _loader(AOIDataset(EVAL_SETS[name], train=False)), criterion, device, keep_preds=True)
        np.savez_compressed(assert_inside_synthlab(CKPT_DIR / f"preds_v10_{name}.npz"), **{str(k): v for k, v in pr.items()})
        base[name] = sm
        print(f"  v1.0 on {name}: mIoUd4={sm['mIoU_defect4']} recall={sm.get('instance', {}).get('mean_class_recall@20_tol1')} image={sm['image_level']}", flush=True)
    title = f"metal_aoi_defect v1.1 fine-tune from v1.0 | {n_tr1} v1 + {n_tr11} v1.1 train | val = v1 val + v1.1 val ({n_va}) | GPU 0"
    if history and "val" in history[0]:
        plot_curves(history[1:], OUT_DIR / "aoi_v1_1_training_curves.png", title=title)
    else:
        plot_compact(history, OUT_DIR / "aoi_v1_1_training_curves.png", title)
    payload = {
        "model_id": "metal_aoi_defect", "version": "v1.1", "init_from": str(INIT.relative_to(ROOT)),
        "train_images": {"aoi_v1/train": n_tr1, "aoi_v1_1/train": n_tr11}, "selection_val": f"aoi_v1/val + aoi_v1_1/val ({n_va})",
        "epochs": a.epochs, "best_epoch": best_ep, "best_select_score": round(best, 4),
        "selection": "max 0.5 x mIoU_defect4 + 0.5 x mean per-class instance recall@20 (1-px tol) on v1 val + v1.1 val",
        "optimizer": f"AdamW backbone {a.lr_bb} / head {a.lr_head}, wd 1e-2, 0.3-epoch warm-up + cosine to 4 %, bf16, clip 1.0",
        "loss": "same as v1.0 (IndustrialMetalSegLoss, boundary-weighted focal CE + soft Dice)",
        "train_input": f"{a.crop}x{a.crop} native-res crops (75 % defect-instance focused), batch {a.batch}",
        "train_duration_min": round(train_min, 2), "gpu0_peak_vram_mib": peak, "inference_latency": lat, "onnx_export": onnx_rep,
        "checkpoint_pt": str(ck_path), "v11_metrics": final, "v10_metrics_same_sets": base, "history": history,
    }
    assert_inside_synthlab(OUT_DIR / "aoi_v1_1_val_metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
