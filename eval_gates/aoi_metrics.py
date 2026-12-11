"""Gate 2 metrics for metal_aoi_defect (6 classes) -- pure NumPy / OpenCV, streaming.

Pixel level
    6x6 confusion -> per-class IoU, mIoU_all6, mIoU_defect4 (classes 2-5), pixel precision / recall per class
    good_metal_fp_rate      GT good_metal pixels predicted as any defect class
    background_fp_rate      GT background pixels (belts, benches, boards, stains on wood ...) predicted as a defect
Instance level (GT instances from the instance PNG, class = majority GT class of its pixels)
    recall@20_tol1          >= 20 % of the instance pixels covered by the same-class prediction dilated by 1 px
    recall@50               >= 50 % covered, no tolerance (strict)
    recall_any_defect@20    class-agnostic: covered by any defect class (dilated 1 px)
    reported per class and per size bucket (tiny < 64 px, small 64-400 px, large > 400 px)
Image level
    good-part FPR@A         images without any visible GT defect on which the model predicts >= 1 defect
                            component (8-connected, any defect class) with area >= A px; A in {8, 25, 64}
    defect image recall     images with GT defects on which >= 1 predicted component touches a GT defect (2 px tol)
    false components / img  predicted defect components (>= 8 px) not touching any GT defect (2 px tol)
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

CLASS_NAMES = ["background", "good_metal", "scratch", "dent_pit", "burr_chip", "stain_blister"]
DEFECT_IDS = (2, 3, 4, 5)
AREA_TH = (8, 25, 64)
SIZE_BUCKETS = (("tiny<64px", 0, 64), ("small64-400px", 64, 400), ("large>400px", 400, 1 << 30))
K3 = np.ones((3, 3), np.uint8)
K5 = np.ones((5, 5), np.uint8)


class AOIMetrics:
    def __init__(self, num_classes: int = 6):
        self.C = num_classes
        self.cm = np.zeros((num_classes, num_classes), np.int64)
        self.inst: list[dict[str, Any]] = []
        self.good_imgs = 0
        self.good_fp = {a: 0 for a in AREA_TH}
        self.defect_imgs = 0
        self.defect_hit = 0
        self.false_comps = 0
        self.n_imgs = 0

    def update(self, pred: np.ndarray, gt: np.ndarray, inst: np.ndarray | None = None) -> None:
        pred = pred.astype(np.int64)
        gt_ = gt.astype(np.int64)
        self.cm += np.bincount(gt_.ravel() * self.C + pred.ravel(), minlength=self.C * self.C).reshape(self.C, self.C)
        self.n_imgs += 1
        gt_def = (gt >= 2).astype(np.uint8)
        pd = (pred >= 2).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(pd, connectivity=8)
        areas = st[1:, cv2.CC_STAT_AREA] if n > 1 else np.zeros(0, np.int64)
        gt_tol = cv2.dilate(gt_def, K5) > 0
        touching = np.zeros(n, bool)
        if n > 1:
            hit_labels = np.unique(lab[gt_tol & (lab > 0)])
            touching[hit_labels] = True
        big = np.nonzero(areas >= AREA_TH[0])[0] + 1
        self.false_comps += int((~touching[big]).sum())
        if gt_def.any():
            self.defect_imgs += 1
            self.defect_hit += int(touching[big].any())
        else:
            self.good_imgs += 1
            for a in AREA_TH:
                self.good_fp[a] += int((areas >= a).any())
        if inst is None:
            return
        pred_dil = {c: cv2.dilate((pred == c).astype(np.uint8), K3) > 0 for c in DEFECT_IDS}
        pd_dil = cv2.dilate(pd, K3) > 0
        for k in np.unique(inst):
            if k == 0:
                continue
            pix = inst == k
            g = gt[pix]
            g = g[g >= 2]
            if len(g) == 0:
                continue
            c = int(np.bincount(g, minlength=self.C).argmax())
            npx = int(pix.sum())
            self.inst.append({
                "cls": c, "px": npx,
                "cov_tol1": float(pred_dil[c][pix].mean()),
                "cov_strict": float((pred[pix] == c).mean()),
                "cov_any_tol1": float(pd_dil[pix].mean()),
            })

    @staticmethod
    def _recall(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {"n": 0}
        a = np.array([[r["cov_tol1"], r["cov_strict"], r["cov_any_tol1"]] for r in rows])
        return {"n": len(rows), "recall@20_tol1": round(float((a[:, 0] >= 0.2).mean()), 4),
                "recall@50": round(float((a[:, 1] >= 0.5).mean()), 4),
                "recall_any_defect@20": round(float((a[:, 2] >= 0.2).mean()), 4)}

    def summary(self) -> dict[str, Any]:
        cm = self.cm.astype(np.float64)
        tp = np.diag(cm)
        gt_n = cm.sum(1)
        pr_n = cm.sum(0)
        iou = tp / np.maximum(gt_n + pr_n - tp, 1)
        present = gt_n > 0
        out: dict[str, Any] = {
            "n_images": self.n_imgs,
            "per_class_iou": {CLASS_NAMES[c]: round(float(iou[c]), 4) for c in range(self.C)},
            "per_class_pixel_recall": {CLASS_NAMES[c]: round(float(tp[c] / max(gt_n[c], 1)), 4) for c in range(self.C)},
            "per_class_pixel_precision": {CLASS_NAMES[c]: round(float(tp[c] / max(pr_n[c], 1)), 4) for c in range(self.C)},
            "mIoU_all6": round(float(iou[present].mean()), 4),
            "mIoU_defect4": round(float(np.mean([iou[c] for c in DEFECT_IDS if present[c]])) if any(present[c] for c in DEFECT_IDS) else 0.0, 4),
            "good_metal_fp_rate": round(float(cm[1, 2:].sum() / max(gt_n[1], 1)), 6),
            "background_fp_rate": round(float(cm[0, 2:].sum() / max(gt_n[0], 1)), 6),
            "confusion_matrix_rows_gt_cols_pred": self.cm.tolist(),
            "image_level": {
                "good_images": self.good_imgs,
                **{f"good_part_fpr@{a}px": round(self.good_fp[a] / max(self.good_imgs, 1), 4) for a in AREA_TH},
                "defect_images": self.defect_imgs,
                "defect_image_recall": round(self.defect_hit / max(self.defect_imgs, 1), 4),
                "false_defect_components_per_image(>=8px)": round(self.false_comps / max(self.n_imgs, 1), 4),
            },
        }
        if self.inst:
            per = {CLASS_NAMES[c]: self._recall([r for r in self.inst if r["cls"] == c]) for c in DEFECT_IDS}
            sizes = {name: self._recall([r for r in self.inst if lo <= r["px"] < hi]) for name, lo, hi in SIZE_BUCKETS}
            per_size = {CLASS_NAMES[c]: {name: self._recall([r for r in self.inst if r["cls"] == c and lo <= r["px"] < hi])
                                         for name, lo, hi in SIZE_BUCKETS} for c in DEFECT_IDS}
            rec = [per[CLASS_NAMES[c]].get("recall@20_tol1") for c in DEFECT_IDS if per[CLASS_NAMES[c]]["n"]]
            out["instance"] = {"all": self._recall(self.inst), "per_class": per, "per_size": sizes, "per_class_size": per_size,
                               "mean_class_recall@20_tol1": round(float(np.mean(rec)), 4) if rec else 0.0}
        return out
