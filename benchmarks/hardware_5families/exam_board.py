"""Exam board and metrics of the blind exam, written to the delivery folder.

    <zipper-cad>/python.exe -B benchmarks/hardware_5families/exam_board.py [--out E:\\DWG-2D-3D-cache\\photocad_ykk_5families]

One row per blind sample: the synthetic input photo (top view, front light) -> the read sections and the fitted family
loops on the rectified parting plane (route overlay) -> the OCCT solid (the route's part.step, tessellated by OCCT and
shaded here on the CPU) -> truth against measurement. Writes hardware_5families_exam_board.png and
confusion_and_metrics.json (`score.score`).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BENCH = Path(__file__).resolve().parent
ROOT = Path(r"E:\PhotoCAD-SynthLab")
sys.path.insert(0, str(BENCH))
sys.path.insert(0, str(ROOT))

import score as SC  # noqa: E402

DATA = ROOT / "datasets" / "hardware_5families"
DEFAULT_OUT = Path(r"E:\DWG-2D-3D-cache\photocad_ykk_5families")
FONT = r"C:\Windows\Fonts\msyh.ttc"
FONT_B = r"C:\Windows\Fonts\msyhbd.ttc"
CELL = (560, 373)
TABLE_W = 900
PAD = 14
BG = (247, 247, 245)
INK = (30, 30, 30)
OK = (20, 120, 50)
BAD = (190, 30, 30)
FAMILY_CN = {"waisted_ear_tab": "腰形耳片拉片", "straight_rounded_tab": "直边圆角拉片",
             "multi_aperture_tab": "多孔组合拉片", "closed_loop_hardware": "闭环五金（D 环 / 椭圆环）",
             "contoured_badge_plate": "异形徽章板", SC.MISMATCH: "拒识（未知外形）", "route_error": "运行错误"}


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_B if bold else FONT, size)


def _fit(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(size[0] / w, size[1] / h)
    r = cv2.resize(img, (max(int(w * s), 1), max(int(h * s), 1)), interpolation=cv2.INTER_AREA)
    out = np.full((size[1], size[0], 3), BG[::-1], np.uint8)
    y0, x0 = (size[1] - r.shape[0]) // 2, (size[0] - r.shape[1]) // 2
    out[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    return out


def photo_cell(bid: str) -> np.ndarray:
    im = cv2.imread(str(DATA / "blind" / bid / "top_front.png"))
    h, w = im.shape[:2]
    crop = im[int(0.22 * h):int(0.78 * h), int(0.22 * w):int(0.78 * w)]
    return _fit(crop, CELL)


def overlay_cell(bid: str) -> np.ndarray | None:
    p = DATA / "exam" / bid / "overlay_top.png"
    return _fit(cv2.imread(str(p)), CELL) if p.is_file() else None


def render_solid(step: Path, size: tuple[int, int] = CELL) -> np.ndarray:
    """OCCT tessellation of the STEP (SynthLab's OCP mesher), flat-shaded painter's rendering, orthographic."""
    from recipes_geom.step_aoi_defect.ocp_mesher import mesh_shape, read_step

    V, N, F, _fb, _nb = mesh_shape(read_step(str(step)), 0.01, 0.15)
    V = V - 0.5 * (V.min(axis=0) + V.max(axis=0))
    ext = np.ptp(V, axis=0)
    rz = 0.0 if ext[0] >= ext[1] else -0.5 * math.pi          # long axis across the image
    az, el = math.radians(-28.0), math.radians(52.0)

    def rot_z(a):
        return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])

    R = rot_z(az) @ rot_z(rz)
    # screen basis: right, up, toward the viewer (camera on -y, looking down at elevation el)
    M = np.array([[1.0, 0.0, 0.0], [0.0, math.sin(el), math.cos(el)], [0.0, -math.cos(el), math.sin(el)]])
    P = V @ R.T @ M.T
    Nn = N @ R.T @ M.T
    tri = P[F]
    tn = Nn[F].mean(axis=1)
    tn /= np.linalg.norm(tn, axis=1, keepdims=True) + 1e-12
    W, H = size
    span = np.ptp(P[:, :2], axis=0)
    c = 0.5 * (P[:, :2].min(axis=0) + P[:, :2].max(axis=0))   # centre the projection, not the unrotated box
    s = 0.86 * min(W / span[0], H / span[1])
    uv = np.c_[W / 2 + s * (tri[..., 0].ravel() - c[0]), H / 2 - s * (tri[..., 1].ravel() - c[1])].reshape(-1, 3, 2)
    L1 = np.array([-0.45, 0.55, 0.70]); L1 /= np.linalg.norm(L1)
    L2 = np.array([0.6, -0.2, 0.75]); L2 /= np.linalg.norm(L2)
    view = np.array([0, 0, 1.0])
    hv = (L1 + view) / np.linalg.norm(L1 + view)
    lam = 0.18 + 0.62 * np.abs(tn @ L1) + 0.18 * np.abs(tn @ L2)
    spec = np.abs(tn @ hv) ** 40
    base = np.array([196.0, 188.0, 178.0])                       # BGR, satin plated metal
    col = lam[:, None] * base[None, :] + 230.0 * spec[:, None]
    img = np.full((H, W, 3), BG[::-1], np.uint8)
    order = np.argsort(tri[..., 2].mean(axis=1))                 # far first (z grows toward the viewer)
    q = np.round(uv * 16).astype(np.int32)
    colors = cv2.convertScaleAbs(col.reshape(-1, 1, 3)).reshape(-1, 3)
    for i in order:
        if tn[i, 2] < -0.05:                                     # back faces
            continue
        cv2.fillConvexPoly(img, q[i], tuple(int(c) for c in colors[i]), lineType=cv2.LINE_AA, shift=4)
    return img


def text_cell(draw: ImageDraw.ImageDraw, x: int, y: int, row: dict) -> None:
    f, fb, fs = _font(19), _font(21, True), _font(16)
    exp, pred = row["expected"], row["predicted"]
    mark = "正确" if row["correct"] else "错误"
    draw.text((x, y), f"{row['blind_id']}  真值：{FAMILY_CN.get(exp, exp)}", font=fb, fill=INK)
    y += 32
    draw.text((x, y), f"判定：{FAMILY_CN.get(pred, pred)}  [{mark}]", font=fb, fill=OK if row["correct"] else BAD)
    y += 34
    if row.get("variant"):
        draw.text((x, y), f"变体 {row['variant']}   轮廓拟合 RMS {row['rms_mm']:.4f} mm", font=f, fill=INK)
        y += 28
    k = row.get("key")
    if k:
        ok = k["pass"]
        draw.text((x, y), f"关键尺寸 {k['n_dims']} 项   最大绝对误差 {k['max_abs_err_mm']:.4f} mm  "
                          f"(限 {SC.KEY_TOL_MM} mm) {'达标' if ok else '未达标'}", font=f, fill=OK if ok else BAD)
        y += 28
        gcn = {"outline": "外形", "through_cuts": "开孔", "recess": "沉槽", "pins": "定位销"}
        oh = k["outline_holes"]
        draw.text((x + 12, y), f"外形+孔 {oh['n']} 项 最大 {oh['max_abs_err_mm']:.4f} {'达标' if oh['pass'] else '未达标'}；"
                               + "  ".join(f"{gcn[g]} {v['max_abs_err_mm']:.4f}" for g, v in k["by_group"].items()),
                  font=fs, fill=OK if oh["pass"] else BAD)
        y += 24
        for d in sorted(k["dims"], key=lambda d: -abs(d["err_mm"]))[:5]:
            draw.text((x + 12, y), f"{d['name']}: 真 {d['truth']:.3f} → 测 {d['measured']:.3f}  ({d['err_mm']:+.4f})",
                      font=fs, fill=INK)
            y += 22
        th = k["other"]["thickness_mm"]
        draw.text((x + 12, y), f"厚度（另报）：真 {th['truth']:.3f} → 测 {th['measured']:.3f}  ({th['err_mm']:+.3f})",
                  font=fs, fill=INK)
        y += 22
        if "pin_height_mm" in k["other"]:
            ph = k["other"]["pin_height_mm"][0]
            draw.text((x + 12, y), f"销高（另报）：真 {ph[0]:.3f} → 测 {ph[1]:.3f}   销对称：{k['other'].get('pin_symmetry')}",
                      font=fs, fill=INK)
            y += 22
        for n in k["notes"]:
            draw.text((x + 12, y), n, font=fs, fill=BAD)
            y += 22
    m = row.get("model")
    if m:
        draw.text((x, y + 4), f"OCCT：实体 {m['solids']} · 壳 {m['shells']}（闭合 {m['shells_closed']}）· 自由边 "
                              f"{m['free_edges']} · STEP 往返体积差 {m['step_roundtrip_rel']:.1e}", font=fs,
                  fill=OK if m["watertight"] else BAD)
    elif row["predicted"] == SC.MISMATCH:
        draw.text((x, y), "OUTLINE_FAMILY_MISMATCH：五族均无法解释，未写任何模型", font=f, fill=INK)
    elif row["kind"] == "legacy":
        draw.text((x, y), "旧族：本链只做分类，交回旧冷启动链建模", font=f, fill=INK)


def card(text: str) -> np.ndarray:
    im = Image.new("RGB", CELL, BG)
    d = ImageDraw.Draw(im)
    d.rectangle([20, 20, CELL[0] - 20, CELL[1] - 20], outline=(180, 180, 180), width=2)
    d.multiline_text((40, CELL[1] // 2 - 30), text, font=_font(22), fill=(90, 90, 90), spacing=10)
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def build_board(out_dir: Path) -> dict:
    metrics = SC.score()
    rows = metrics["rows"]
    hdr_h = 250
    W = PAD + 3 * (CELL[0] + PAD) + TABLE_W + PAD
    H = hdr_h + len(rows) * (CELL[1] + PAD) + PAD
    board = np.full((H, W, 3), BG[::-1], np.uint8)
    for i, row in enumerate(rows):
        y = hdr_h + i * (CELL[1] + PAD)
        bid = row["blind_id"]
        cells = [photo_cell(bid), overlay_cell(bid)]
        m = row.get("model")
        step = DATA / "exam" / bid / "part.step"
        if m and step.is_file():
            cells.append(render_solid(step))
        elif row["predicted"] == SC.MISMATCH:
            cells.append(card("拒识：OUTLINE_FAMILY_MISMATCH\n不强行拟合，不出模型"))
        else:
            cells.append(card("旧族：仅分类\n（建模走旧冷启动链）"))
        for j, c in enumerate(cells):
            x = PAD + j * (CELL[0] + PAD)
            if c is None:
                c = card("无输出")
            board[y:y + CELL[1], x:x + CELL[0]] = c
    im = Image.fromarray(cv2.cvtColor(board, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(im)
    s, g = metrics["summary"], metrics["gates"]
    d.text((PAD, 14), "五族小五金：合成真实照片盲考（PBR 渲染 · 标定板 · 冷启动读图 → 五族 BIC → 参数拟合 → 计划编译 → OCCT 水密 STEP）",
           font=_font(30, True), fill=INK)
    d.text((PAD, 66), f"五族交叉分类准确率 {100 * s['five_family_accuracy']:.0f}%（混淆 {s['five_family_confusions']}）   "
                      f"未知外形拒识 {100 * s['unknown_rejected']:.0f}%   新族外形+孔尺寸最大绝对误差 "
                      f"{s['new_family_outline_hole_dims_max_abs_err_mm']:.4f} mm；含沉槽与定位销的全部关键尺寸 "
                      f"{s['new_family_key_dims_max_abs_err_mm']:.4f} mm（限 {SC.KEY_TOL_MM} mm，未达标："
                      f"{'、'.join(s['new_family_key_dims_failing']) or '无'}）   "
                      f"模型 {s['models_built']} 个，全部单实体 / 闭合壳 / 0 自由边：{'是' if s['models_watertight_single_solid_no_free_edges'] else '否'}",
           font=_font(22), fill=INK)
    d.text((PAD, 104), "闸门：" + "   ".join(f"{k} {'通过' if v else '未通过'}" for k, v in g.items()),
           font=_font(22), fill=OK if metrics["all_gates_pass"] else BAD)
    d.text((PAD, 142), "列：① 输入照片（俯视、同轴正面光，截中部）  ② 读出的分模面截面（绿）与拟合的族轮廓（品红），矫正到分模面  "
                       "③ 重建 part.step（OCCT 三角化，CPU 着色）  ④ 真值 vs 实测", font=_font(20), fill=(70, 70, 70))
    d.text((PAD, 176), "关键尺寸（考前登记）= 照片可测的全部毫米参数（外形、通孔 / 开孔、耳孔、沉槽开口、定位销中心与直径），单件达标按全部关键尺寸判定；"
                       "“外形+孔”为任务原文的口径，另列。厚度、销高另报；拔模角、圆角、沉槽深度为工艺先验，不计入。",
           font=_font(20), fill=(70, 70, 70))
    d.text((PAD, 206), "求解器只读盲考文件夹，从不读真值。", font=_font(20), fill=(70, 70, 70))
    for i, row in enumerate(rows):
        y = hdr_h + i * (CELL[1] + PAD)
        text_cell(d, PAD + 3 * (CELL[0] + PAD), y + 8, row)
    out_dir.mkdir(parents=True, exist_ok=True)
    im.save(out_dir / "hardware_5families_exam_board.png")
    (out_dir / "confusion_and_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2),
                                                         encoding="utf-8")
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    m = build_board(args.out)
    print(json.dumps({"summary": m["summary"], "gates": m["gates"], "all_gates_pass": m["all_gates_pass"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
