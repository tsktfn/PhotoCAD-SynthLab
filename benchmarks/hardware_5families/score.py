"""Score the blind exam against truth/truth.json: five-family confusion, rejection of unknown shapes, key dimensions
of the new families, model checks. Pure Python + numpy: reads the route's result.json files and the truth file.

Key dimensions (pre-registered): every millimetre parameter the photos measure -
  outline           every parameter of the family outline
  through cuts      every aperture's centre and size (multi aperture tab); the ring's own parameters already hold
                    its aperture and ear hole (closed loop hardware)
  recess openings   centre x and every step's half sizes and corner radius (badge plate)
  pins              centre and base diameter (badge plate), matched up to the outline's proper symmetry: a plate
                    whose front is symmetric under a half turn is the same part with its pins turned
Reported apart, not key: thickness and pin height (measured), recess depths and every draft / round (process
priors, never read off the photos), aperture angles (degrees).

The pass / fail of a part is on all its key dimensions. Each part also reports the worst error per group, and the
worst over outline and through cuts alone (`outline_holes`): the task's wording, 关键外形/孔尺寸, names those two;
recess and pins were added to the key set here, before the exam, and stay in the pass / fail.
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(r"E:\PhotoCAD-SynthLab")
BENCH = ROOT / "benchmarks" / "hardware_5families"
TRUTH_JSON = BENCH / "truth" / "truth.json"
EXAM = ROOT / "datasets" / "hardware_5families" / "exam"
KEY_TOL_MM = 0.05
STEP_RT_TOL = 1e-6
MISMATCH = "OUTLINE_FAMILY_MISMATCH"
FAMILIES = ("waisted_ear_tab", "straight_rounded_tab", "multi_aperture_tab", "closed_loop_hardware",
            "contoured_badge_plate")
LABELS = FAMILIES + (MISMATCH, "route_error")
NEW = FAMILIES[2:]
AP_MM = ("cx", "cy", "r", "half_span", "big_r", "small_r", "dist", "length", "half_w_a", "half_w_b")
AP_PERIOD = {"slot": math.pi, "teardrop": 2.0 * math.pi, "trapezoid": 2.0 * math.pi}
NON_MM_PARAMS = ("teeth",)
HALF_TURN_SYMMETRIC = ("rounded_rect", "capsule")
GROUPS = (("outline", "outline."), ("through_cuts", "aperture."), ("recess", "recess."), ("pins", "pin"))
OUTLINE_HOLES = ("outline", "through_cuts")


def group_of(name: str) -> str:
    for g, prefix in GROUPS:
        if name.startswith(prefix):
            return g
    raise ValueError(f"key dimension {name!r} is in no group")


def predicted_label(res: dict[str, Any] | None) -> str:
    if res is None:
        return "route_error"
    if res.get("status") == MISMATCH:
        return MISMATCH
    return str(res.get("family") or "route_error")


def _ang_err(a: float, b: float, period: float) -> float:
    d = (a - b) % period
    return min(d, period - d)


def _ap_errors(kind: str, t: dict[str, float], m: dict[str, float]) -> tuple[list[tuple[str, float, float]], float | None]:
    rows = []
    mm = dict(m)
    ang = None
    if "angle" in t:
        per = AP_PERIOD.get(kind, 2.0 * math.pi)
        e0 = _ang_err(m["angle"], t["angle"], per)
        if kind == "trapezoid":
            e1 = _ang_err(m["angle"] + math.pi, t["angle"], per)
            if e1 < e0:                               # read from the other end: swap the end widths
                mm["half_w_a"], mm["half_w_b"] = m["half_w_b"], m["half_w_a"]
                e0 = e1
        ang = math.degrees(e0)
    for k in AP_MM:
        if k in t:
            rows.append((k, float(t[k]), float(mm[k])))
    return rows, ang


def _match(tp: list[np.ndarray], mp: list[np.ndarray]) -> list[tuple[int, int]] | None:
    if len(tp) != len(mp):
        return None
    best = None
    for perm in itertools.permutations(range(len(mp))):
        c = sum(float(np.linalg.norm(tp[i] - mp[j])) for i, j in enumerate(perm))
        if best is None or c < best[0]:
            best = (c, perm)
    return [(i, j) for i, j in enumerate(best[1])] if best else []


def key_dims(truth: dict[str, Any], hf: dict[str, Any]) -> dict[str, Any]:
    fam = truth["family"]
    dims: list[dict[str, Any]] = []
    notes: list[str] = []
    other: dict[str, Any] = {}

    def add(name: str, tv: float, mv: float) -> None:
        dims.append({"name": name, "truth": round(tv, 5), "measured": round(mv, 5), "err_mm": round(mv - tv, 5)})

    if hf["variant"] != truth["variant"]:
        notes.append(f"variant read {hf['variant']!r}, truth {truth['variant']!r}")
    for k, v in truth["params"].items():
        if k in NON_MM_PARAMS:
            continue
        if k not in hf["params"]:
            notes.append(f"outline parameter {k} not read")
            continue
        add(f"outline.{k}", float(v), float(hf["params"][k]))
    if fam == "multi_aperture_tab":
        ta, ma = truth["apertures"], hf.get("apertures") or []
        pairs = _match([np.array([a["params"]["cx"], a["params"]["cy"]]) for a in ta],
                       [np.array([a["params"]["cx"], a["params"]["cy"]]) for a in ma])
        if pairs is None:
            notes.append(f"{len(ma)} apertures read, truth {len(ta)}")
        else:
            angs = {}
            for i, j in pairs:
                t, m = ta[i], ma[j]
                if t["kind"] != m["kind"]:
                    notes.append(f"aperture {t['id']}: kind {m['kind']} read, truth {t['kind']}")
                    continue
                rows, ang = _ap_errors(t["kind"], t["params"], m["params"])
                for k, tv, mv in rows:
                    add(f"aperture.{t['id']}.{t['kind']}.{k}", tv, mv)
                if ang is not None:
                    angs[f"{t['id']}.{t['kind']}"] = round(ang, 4)
            other["aperture_angle_err_deg"] = angs
    if fam == "contoured_badge_plate":
        tr, mr = truth["recess"], hf.get("recess") or {}
        add("recess.cx_mm", float(tr["cx_mm"]), float(mr.get("cx_mm", math.nan)))
        if len(tr["steps"]) != len(mr.get("steps", [])):
            notes.append(f"{len(mr.get('steps', []))} recess steps read, truth {len(tr['steps'])}")
        else:
            for i, (ts, ms) in enumerate(zip(tr["steps"], mr["steps"]), 1):
                for k in ("hl_mm", "hw_mm", "r_mm"):
                    add(f"recess.step{i}.{k}", float(ts[k]), float(ms[k]))
            other["recess_depth_prior_vs_truth_mm"] = [[s["depth_mm"], m["depth_mm"]] for s, m in zip(tr["steps"], mr["steps"])]
        tpins, mpins = truth.get("back_pins") or [], hf.get("back_pins") or []
        if len(tpins) != len(mpins):
            notes.append(f"{len(mpins)} pins read, truth {len(tpins)}")
        elif tpins:
            L = float(truth["params"]["length_mm"])
            syms = [("identity", lambda x, y: (x, y))]
            if truth["variant"] in HALF_TURN_SYMMETRIC:
                syms.append(("half_turn", lambda x, y: (L - x, -y)))
            best = None
            for name, g in syms:
                mp = [np.array(g(p["x_mm"], p["y_mm"])) for p in mpins]
                pairs = _match([np.array([p["x_mm"], p["y_mm"]]) for p in tpins], mp)
                worst = max(float(np.max(np.abs(mp[j] - [tpins[i]["x_mm"], tpins[i]["y_mm"]]))) for i, j in pairs)
                if best is None or worst < best[0]:
                    best = (worst, name, pairs, mp)
            _w, name, pairs, mp = best
            other["pin_symmetry"] = name
            for i, j in pairs:
                tp, m = tpins[i], mpins[j]
                add(f"pin{i + 1}.x_mm", tp["x_mm"], float(mp[j][0]))
                add(f"pin{i + 1}.y_mm", tp["y_mm"], float(mp[j][1]))
                add(f"pin{i + 1}.d_mm", tp["d_mm"], float(m["d_mm"]))
            other["pin_height_mm"] = [[tp["height_mm"], mpins[j]["height_mm"]] for (i, j), tp in zip(pairs, tpins)]
    other["thickness_mm"] = {"truth": truth["thickness_mm"], "measured": hf["thickness_mm"],
                             "err_mm": round(hf["thickness_mm"] - truth["thickness_mm"], 5)}
    other["process_truth_vs_prior"] = {k: [truth["process"][k], hf["process"][k]] for k in truth["process"]}
    worst = max((abs(d["err_mm"]) for d in dims), default=math.nan)
    by_group = {}
    for g, _p in GROUPS:
        errs = [abs(d["err_mm"]) for d in dims if group_of(d["name"]) == g]
        if errs:
            by_group[g] = {"n": len(errs), "max_abs_err_mm": round(max(errs), 5)}
    oh = [abs(d["err_mm"]) for d in dims if group_of(d["name"]) in OUTLINE_HOLES]
    oh_worst = max(oh, default=math.nan)
    return {"dims": dims, "max_abs_err_mm": round(worst, 5), "n_dims": len(dims), "notes": notes, "other": other,
            "by_group": by_group,
            "outline_holes": {"n": len(oh), "max_abs_err_mm": round(oh_worst, 5),
                              "pass": bool(oh) and not notes and oh_worst <= KEY_TOL_MM},
            "pass": bool(dims) and not notes and worst <= KEY_TOL_MM}


def score(truth_path: Path = TRUTH_JSON, exam_dir: Path = EXAM) -> dict[str, Any]:
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    rows = []
    conf = {e: {p: 0 for p in LABELS} for e in LABELS[:-1]}
    for hw, t in sorted(truth["parts"].items(), key=lambda kv: kv[1]["blind_id"]):
        rp = exam_dir / t["blind_id"] / "result.json"
        res = json.loads(rp.read_text(encoding="utf-8")) if rp.is_file() else None
        pred = predicted_label(res)
        conf[t["expected"]][pred] += 1
        row: dict[str, Any] = {"blind_id": t["blind_id"], "hw_id": hw, "expected": t["expected"], "predicted": pred,
                               "correct": pred == t["expected"], "kind": t["kind"],
                               "status": None if res is None else res.get("status"),
                               "variant": None if res is None else res.get("variant"),
                               "rms_mm": None if res is None else res.get("rms_mm"),
                               "seconds": None if res is None else res.get("seconds")}
        if res is not None and res.get("status") == "built":
            row["model"] = res.get("model")
            if t["kind"] == "hardware" and pred == t["expected"]:
                row["key"] = key_dims(t, res["hardware_family"])
        rows.append(row)
    cls = [r for r in rows if r["expected"] != MISMATCH]
    neg = [r for r in rows if r["expected"] == MISMATCH]
    new = [r for r in rows if r["kind"] == "hardware"]
    built = [r for r in rows if r.get("model")]
    key_max = max((r["key"]["max_abs_err_mm"] for r in new if "key" in r), default=math.nan)
    models_ok = all(m["watertight"] and m["solids"] == 1 and m["shells"] == 1 and m["free_edges"] == 0
                    and m["step_roundtrip_rel"] < STEP_RT_TOL for m in (r["model"] for r in built))
    acc = {
        "five_family_accuracy": sum(r["correct"] for r in cls) / len(cls) if cls else math.nan,
        "five_family_confusions": sum(not r["correct"] for r in cls),
        "unknown_rejected": sum(r["correct"] for r in neg) / len(neg) if neg else math.nan,
        "new_family_key_dims_max_abs_err_mm": key_max,
        "new_family_key_dims_all_pass": all(r.get("key", {}).get("pass", False) for r in new),
        "new_family_key_dims_failing": [r["blind_id"] for r in new if not r.get("key", {}).get("pass", False)],
        "new_family_outline_hole_dims_max_abs_err_mm": max(
            (r["key"]["outline_holes"]["max_abs_err_mm"] for r in new if "key" in r), default=math.nan),
        "new_family_outline_hole_dims_all_pass": all(
            r.get("key", {}).get("outline_holes", {}).get("pass", False) for r in new),
        "models_built": len(built),
        "models_watertight_single_solid_no_free_edges": models_ok,
    }
    gates = {"five_family_100pct": acc["five_family_confusions"] == 0 and len(cls) > 0,
             "unknown_rejected_100pct": acc["unknown_rejected"] == 1.0,
             f"key_dims_le_{KEY_TOL_MM}mm": acc["new_family_key_dims_all_pass"] and key_max <= KEY_TOL_MM,
             "models_watertight": models_ok and len(built) == len(new)}
    return {"schema": "hardware_5families_exam/1", "truth": str(truth_path), "exam_dir": str(exam_dir),
            "labels": list(LABELS), "confusion": conf, "summary": acc, "gates": gates, "all_gates_pass": all(gates.values()),
            "key_tol_mm": KEY_TOL_MM, "rows": rows}


if __name__ == "__main__":
    import sys

    out = score()
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    text = json.dumps(out, ensure_ascii=False, indent=2)
    if dest is not None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")
    print(json.dumps({"summary": out["summary"], "gates": out["gates"]}, indent=1))
