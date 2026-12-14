"""Printed-film texture of the ChArUco board `charuco-a4-v3` / board "L" (16 x 12 squares of 5 mm, 3.75 mm DICT_4X4_1000
markers from id 0, blank window of 10 x 6 squares cut out of the film so the backlight shows through).

Layout follows the printed page exactly (page mm, y down): black squares where (row + col) is even, a marker centred
in every other square, marker ids running row-major over the full grid with the window's ids skipped (the reader's
`board_marker_corners_map` contract). The texture covers page `EXTENT_MM`; its rows run with page y.
"""
from __future__ import annotations

import numpy as np

SQUARE_MM = 5.0
MARKER_MM = 3.75
SQUARES = (16, 12)
HOLE = (3, 3, 10, 6)                 # col, row, width, height in squares
ORIGIN_MM = (25.0, 28.0)             # page position of the board's top-left corner
EXTENT_MM = (15.0, 18.0, 115.0, 98.0)  # page x0, y0, x1, y1 of the film piece
PAPER = 0.86
INK = 0.035


def window_page_mm() -> tuple[float, float, float, float]:
    hc, hr, hw, hh = HOLE
    return (ORIGIN_MM[0] + hc * SQUARE_MM, ORIGIN_MM[1] + hr * SQUARE_MM, hw * SQUARE_MM, hh * SQUARE_MM)


def make_texture(px_per_mm: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """(albedo HxW float32 grey, opacity HxW float32) of the film piece."""
    import cv2

    x0, y0, x1, y1 = EXTENT_MM
    W, H = int(round((x1 - x0) * px_per_mm)), int(round((y1 - y0) * px_per_mm))
    alb = np.full((H, W), PAPER, np.float32)
    opa = np.ones((H, W), np.float32)
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000)
    sx, sy = SQUARES
    hc, hr, hw, hh = HOLE
    ox, oy = ORIGIN_MM

    def px(xmm: float, ymm: float) -> tuple[int, int]:
        return int(round((xmm - x0) * px_per_mm)), int(round((ymm - y0) * px_per_mm))

    sq = int(round(SQUARE_MM * px_per_mm))
    mk = int(round(MARKER_MM * px_per_mm))
    mid = 0
    for r in range(sy):
        for c in range(sx):
            in_hole = hc <= c < hc + hw and hr <= r < hr + hh
            u, v = px(ox + c * SQUARE_MM, oy + r * SQUARE_MM)
            if (r + c) % 2 == 0:
                if not in_hole:
                    alb[v:v + sq, u:u + sq] = INK
            else:
                if not in_hole:
                    img = cv2.aruco.generateImageMarker(d, mid, mk, borderBits=1).astype(np.float32) / 255.0
                    pad = (sq - mk) // 2
                    alb[v + pad:v + pad + mk, u + pad:u + pad + mk] = INK + (PAPER - INK) * img
                mid += 1
    wx, wy, ww, wh = window_page_mm()
    u0, v0 = px(wx, wy)
    u1, v1 = px(wx + ww, wy + wh)
    opa[v0:v1, u0:u1] = 0.0
    alb[v0:v1, u0:u1] = PAPER
    return alb, opa
