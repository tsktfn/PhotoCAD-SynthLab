"""Loss functions and segmentation evaluation metrics (5-class IoU, mIoU, Boundary F1)."""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


CLASS_NAMES = [
    "background",
    "metal_body",
    "see_through_hole",
    "rail_bevel_slope",
    "frosted_recess",
]


class IndustrialMetalSegLoss(nn.Module):
    """Weighted Focal CE + Boundary-Aware CE Boost + Multi-Class Soft Dice Loss.

    Specifically engineered to prevent tiny industrial classes (class 2: see_through_hole,
    class 3: rail_bevel_slope, class 4: frosted_recess) from being drowned out by background.
    """

    def __init__(
        self,
        ce_weights: tuple[float, ...] = (0.55, 1.35, 4.50, 3.20, 2.80),
        dice_weights: tuple[float, ...] = (0.35, 1.00, 2.20, 1.85, 1.65),
        focal_gamma: float = 1.5,
        boundary_boost: float = 1.8,
    ):
        super().__init__()
        self.register_buffer("ce_weights", torch.tensor(ce_weights, dtype=torch.float32))
        self.register_buffer("dice_weights", torch.tensor(dice_weights, dtype=torch.float32))
        self.focal_gamma = focal_gamma
        self.boundary_boost = boundary_boost

    def _compute_boundary_weight(self, targets: torch.Tensor) -> torch.Tensor:
        """Fast GPU morphological boundary weight map (highlights class edges within 3 px)."""
        t_f = targets.unsqueeze(1).float()
        dil = F.max_pool2d(t_f, kernel_size=5, stride=1, padding=2)
        ero = -F.max_pool2d(-t_f, kernel_size=5, stride=1, padding=2)
        is_edge = (dil != ero).squeeze(1).float()
        return 1.0 + self.boundary_boost * is_edge

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Compute loss in fp32 for numerical stability under bf16 autocast
        logits_f = logits.float()
        B, C, H, W = logits_f.shape

        # 1. Boundary-boosted Weighted Focal Cross-Entropy
        log_probs = F.log_softmax(logits_f, dim=1)
        probs = torch.exp(log_probs)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(1e-6, 1.0)
        log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)

        cls_w = self.ce_weights[targets]
        bnd_w = self._compute_boundary_weight(targets)
        focal = ((1.0 - pt) ** self.focal_gamma) * (-log_pt) * cls_w * bnd_w
        loss_focal = focal.sum() / (cls_w * bnd_w).sum().clamp(min=1.0)

        # 2. Multi-Class Soft Dice Loss (batch-aggregated per class so tiny classes get stable gradients!)
        one_hot = F.one_hot(targets, num_classes=C).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        inter = (probs * one_hot).sum(dim=dims)
        denom = probs.sum(dim=dims) + one_hot.sum(dim=dims)
        # Only penalize classes present in batch (or predicted strongly)
        dice_per_cls = (2.0 * inter + 1.0) / (denom + 1.0)
        dice_loss = ((1.0 - dice_per_cls) * self.dice_weights).sum() / self.dice_weights.sum()

        return 0.55 * loss_focal + 0.45 * dice_loss


class ConfusionMatrixMetrics:
    """Exact streaming confusion matrix + Boundary F1 accumulator for 5-class segmentation."""

    def __init__(self, num_classes: int = 5, bf1_tol_px: int = 2):
        self.num_classes = num_classes
        self.bf1_tol_px = bf1_tol_px
        self.cm = np.zeros((num_classes, num_classes), dtype=np.int64)
        self.bf1_scores: dict[int, list[float]] = {c: [] for c in range(num_classes)}

    def update(self, pred: np.ndarray, gt: np.ndarray, compute_bf1: bool = False) -> None:
        valid = (gt >= 0) & (gt < self.num_classes)
        hist = np.bincount(
            self.num_classes * gt[valid].astype(np.int64) + pred[valid].astype(np.int64),
            minlength=self.num_classes * self.num_classes,
        ).reshape(self.num_classes, self.num_classes)
        self.cm += hist

        if compute_bf1:
            k = 2 * self.bf1_tol_px + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            k3 = np.ones((3, 3), dtype=np.uint8)
            for c in range(1, self.num_classes):
                gt_m = (gt == c).astype(np.uint8)
                pr_m = (pred == c).astype(np.uint8)
                gt_cnt = int(gt_m.sum())
                pr_cnt = int(pr_m.sum())
                if gt_cnt == 0 and pr_cnt == 0:
                    continue
                if gt_cnt == 0 or pr_cnt == 0:
                    self.bf1_scores[c].append(0.0)
                    continue
                gt_b = gt_m - cv2.erode(gt_m, k3, iterations=1)
                pr_b = pr_m - cv2.erode(pr_m, k3, iterations=1)
                gt_dil = cv2.dilate(gt_b, kernel, iterations=1)
                pr_dil = cv2.dilate(pr_b, kernel, iterations=1)
                prec = float((pr_b & gt_dil).sum()) / max(float(pr_b.sum()), 1.0)
                rec = float((gt_b & pr_dil).sum()) / max(float(gt_b.sum()), 1.0)
                bf1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 1e-8 else 0.0
                self.bf1_scores[c].append(bf1)

    def summary(self) -> dict:
        tp = np.diag(self.cm).astype(np.float64)
        fp = self.cm.sum(axis=0).astype(np.float64) - tp
        fn = self.cm.sum(axis=1).astype(np.float64) - tp
        union = tp + fp + fn
        ious = np.where(union > 0, tp / np.maximum(union, 1.0), np.nan)

        per_class_iou = {
            CLASS_NAMES[c]: round(float(ious[c]), 4) if not np.isnan(ious[c]) else None
            for c in range(self.num_classes)
        }
        valid_ious = [float(x) for x in ious if not np.isnan(x)]
        fg_ious = [float(x) for x in ious[1:] if not np.isnan(x)]

        bf1_per_cls = {}
        bf1_vals = []
        for c in range(1, self.num_classes):
            if self.bf1_scores[c]:
                v = float(np.mean(self.bf1_scores[c]))
                bf1_per_cls[CLASS_NAMES[c]] = round(v, 4)
                bf1_vals.append(v)
            else:
                bf1_per_cls[CLASS_NAMES[c]] = None

        return {
            "mIoU_all5": round(float(np.mean(valid_ious)), 4) if valid_ious else 0.0,
            "mIoU_fg4": round(float(np.mean(fg_ious)), 4) if fg_ious else 0.0,
            "per_class_iou": per_class_iou,
            "boundary_f1_mean_fg4": round(float(np.mean(bf1_vals)), 4) if bf1_vals else None,
            "per_class_boundary_f1": bf1_per_cls,
            "pixel_acc": round(float(tp.sum() / max(self.cm.sum(), 1)), 4),
        }
