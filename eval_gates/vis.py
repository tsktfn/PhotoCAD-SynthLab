"""Shared drawing helpers for gate sheets (CPU only)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import ImageFont

AOI_COL = {1: (60, 120, 255), 2: (255, 40, 40), 3: (255, 220, 0), 4: (235, 60, 235), 5: (0, 235, 235)}
AOI_NAMES = ["background", "good_metal", "scratch", "dent_pit", "burr_chip", "stain_blister"]


def font(sz: int, bold: bool = False):
    for p in ([r"C:\Windows\Fonts\msyhbd.ttc"] if bold else []) + [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\arial.ttf"]:
        if Path(p).exists():
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def overlay(rgb: np.ndarray, mask: np.ndarray, col: dict[int, tuple] = AOI_COL, tint_good: bool = True, thick: int = 2) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    if tint_good and 1 in col:
        g = mask == 1
        out[g] = out[g] * 0.72 + np.array(col[1], np.float32) * 0.28
    for c in col:
        if c < 2:
            continue
        m = mask == c
        out[m] = out[m] * 0.35 + np.array(col[c], np.float32) * 0.65
    out = np.clip(out, 0, 255).astype(np.uint8)
    for c in col:
        if c < 2:
            continue
        m = (mask == c).astype(np.uint8)
        if m.any():
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(out, cs, -1, col[c], thick, cv2.LINE_AA)
    return out


def contours_on(img: np.ndarray, mask: np.ndarray, color: tuple, thick: int = 1) -> np.ndarray:
    out = img.copy()
    m = mask.astype(np.uint8)
    if m.any():
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cs, -1, color, thick, cv2.LINE_8)
    return out


def crop_box(cx: int, cy: int, win: int, H: int, W: int) -> tuple[int, int, int]:
    win = int(min(win, H, W))
    return int(np.clip(cx - win // 2, 0, W - win)), int(np.clip(cy - win // 2, 0, H - win)), win


def focus_box(inst: np.ndarray, mask: np.ndarray, inst_id: int | None = None, min_win: int = 96) -> tuple[int, int, int]:
    ids = [int(i) for i in np.unique(inst) if i > 0]
    if inst_id is None and ids:
        inst_id = max(ids, key=lambda i: int((inst == i).sum()))
    if inst_id is None:
        ys, xs = np.nonzero(mask == 1)
        if len(xs) == 0:
            return 512, 512, 256
        return int(np.median(xs)), int(np.median(ys)), 256
    ys, xs = np.nonzero(inst == inst_id)
    w = max(xs.max() - xs.min(), ys.max() - ys.min())
    return int((xs.min() + xs.max()) // 2), int((ys.min() + ys.max()) // 2), int(np.clip(w * 1.5 + 20, min_win, 512))
