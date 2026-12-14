"""Build the truth parts of the hardware_5families blind exam.

Run ONLY with the read-only zipper-cad interpreter, with -B (nothing is written into PhotoCAD-Core or that env):

    <zipper-cad>/python.exe -B benchmarks/hardware_5families/make_truth.py --core E:\\PhotoCAD-Core-ykk-3families

Per part (`samples.SAMPLES`):
  * the truth build plan (`swcad-build-plan/2`) and its OCCT replay with parting drafts and edge rounds, checked
    watertight; PhotoCAD-Core's family construction, plan compiler and `bricks.cad_occt` replay are used as an
    external offline CAD kernel path (the same way SynthLab uses OCP), at the TRUE process values of the part;
  * `truth_part.step` and a fine render mesh (chord 2 um) placed on the stage for the two capture poses;
  * the truth record, collected in `benchmarks/hardware_5families/truth/truth.json` together with the anonymous
    blind id each part is captured under. The blind capture folders never receive any of this.

Negatives (outside the five families) are drawn here directly as plate plans; the two legacy pull tabs come from the
legacy routes (the archived waisted reference spec; the straight tab from the cold-start metric-mask route).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(r"E:\PhotoCAD-SynthLab")
BENCH = ROOT / "benchmarks" / "hardware_5families"
DATA = ROOT / "datasets" / "hardware_5families"
TRUTH_JSON = BENCH / "truth" / "truth.json"
BLIND_SEED = 20261214
LIN_DEFL_MM = 0.002
ANG_DEFL_RAD = 0.10


def _inside(p: Path) -> Path:
    p = Path(p).resolve()
    p.relative_to(ROOT)
    return p


def _write_json(path: Path, obj) -> None:
    path = _inside(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------------------------------------------
# truth plans
# ---------------------------------------------------------------------------------------------------------------

def hardware_plan(s: dict, HS, HFP) -> tuple[dict, dict]:
    spec = HS.build_spec(s["family"], s["variant"], s["params"], thickness_mm=s["thickness_mm"], process=s["process"],
                         part_id=f"truth_{s['id']}", apertures=s.get("apertures"), recess=s.get("recess"),
                         back_pins=s.get("back_pins"), provenance={"all": "truth"}, selection={"truth": True},
                         assumptions=[], material=s["material"])
    return HFP.compile_hardware_plan(spec), spec


def _plate_plan(part_id: str, outer_segs: list, holes: list, t: float, proc: dict, K, HFP) -> dict:
    """A plate (outline + through holes) with the same feature tree as the hardware families (drafts about t / 2,
    rounds on both faces): used for the negatives, which no family of the exam describes."""
    pz = 0.5 * t
    outer = K.to_plan_loop(outer_segs)
    ops = [{"op": "extrude", "mode": "add", "plane": "XY", "extent": {"from": 0.0, "to": t}, "loops": [outer],
            "feature_label": "外形"}]
    hole_ops = []
    for i, h in enumerate(holes, 1):
        hole_ops.append(len(ops))
        ops.append({"op": "extrude", "mode": "cut", "plane": "XY", "extent": {"through_all": True},
                    "loops": [K.to_plan_loop(h)], "feature_label": f"通孔_H{i}"})
    tol = HFP.ROUND_TOL_MM
    ops.append({"op": "edge_treat", "kind": "fillet", "value": proc["outer_round_mm"], "feature_label": "棱边倒圆_外形正面",
                "selector": {"type": "along_loop", "op": 0, "loop": 0, "tol": tol, "above": pz}, "expected_edges": len(outer)})
    ops.append({"op": "edge_treat", "kind": "fillet", "value": proc["outer_round_mm"], "feature_label": "棱边倒圆_外形背面",
                "selector": {"type": "along_loop", "op": 0, "loop": 0, "tol": tol, "above": pz, "mirror_z": pz},
                "expected_edges": len(outer)})
    if hole_ops:
        n_h = sum(len(ops[k]["loops"][0]) for k in hole_ops)
        for face, cond in (("正面", {"above": pz}), ("背面", {"below": pz})):
            sel = {"type": "along_loop", "op": hole_ops[0], "loop": 0, "tol": tol, **cond}
            if len(hole_ops) > 1:
                sel["also"] = [{"op": k, "loop": 0} for k in hole_ops[1:]]
            ops.append({"op": "edge_treat", "kind": "fillet", "value": proc["hole_round_mm"],
                        "feature_label": f"棱边倒圆_通孔{face}", "selector": sel, "expected_edges": n_h})
    groups = [{"name": "DRAFT_OUTER", "angle_deg": proc["outer_draft_deg"], "ops": [0]}]
    if hole_ops:
        groups.append({"name": "DRAFT_HOLES", "angle_deg": proc["hole_draft_deg"], "ops": hole_ops})
    return {"schema": "swcad-build-plan/2", "units": "mm", "part": {"id": part_id, "material": "Zn Alloy"},
            "source": {"family": "negative_truth", "parting_z": pz, "thickness_mm": t}, "ops": ops,
            "drafts": {"parting": {"plane": "XY", "at": "mid"}, "groups": groups}}


def star_segs(p: dict, K) -> tuple[list, list]:
    n = int(p["lobes"])
    verts, radii = [], []
    for k in range(2 * n):
        a = math.pi * k / n
        r = p["r_tip_mm"] if k % 2 == 0 else p["r_valley_mm"]
        verts.append((r * math.cos(a), r * math.sin(a)))
        radii.append(p["tip_round_mm"] if k % 2 == 0 else p["valley_round_mm"])
    return K.rounded_polygon(verts, radii), [K.circle_segs(0.0, 0.0, p["center_hole_r_mm"])]


def serrated_segs(p: dict, K) -> tuple[list, list]:
    L, hw, n, d = p["length_mm"], p["half_width_mm"], int(p["teeth"]), p["tooth_depth_mm"]
    pitch = L / n
    verts, radii = [(0.0, -hw)], [0.6]
    for k in range(n):
        verts.append(((k + 0.5) * pitch, -hw - d))
        radii.append(p["tip_round_mm"])
        if k < n - 1:
            verts.append(((k + 1) * pitch, -hw))
            radii.append(p["root_round_mm"])
    verts += [(L, -hw), (L, hw)]
    radii += [0.6, 0.6]
    for k in range(n - 1, -1, -1):
        verts.append(((k + 0.5) * pitch, hw + d))
        radii.append(p["tip_round_mm"])
        if k > 0:
            verts.append((k * pitch, hw))
            radii.append(p["root_round_mm"])
    verts.append((0.0, hw))
    radii.append(0.6)
    return K.rounded_polygon(verts, radii), [K.circle_segs(p["hole_x_mm"], 0.0, p["hole_r_mm"])]


def negative_plan(s: dict, K, HFP) -> dict:
    outer, holes = (star_segs if s["variant"] == "six_lobed_star" else serrated_segs)(s["params"], K)
    return _plate_plan(f"truth_{s['id']}", outer, holes, s["thickness_mm"], s["process"], K, HFP)


def legacy_plan(s: dict, core: Path, work: Path) -> tuple[dict, dict]:
    from recipes.pulltab_photo_to_creo import plan_compiler as PC
    src = s["source"]
    if src["route"] == "legacy_reference_spec":
        spec = json.loads(Path(src["spec"]).read_text(encoding="utf-8"))
        return PC.compile_stage2_to_creo_plan(spec, material="Zn Alloy", part_id=f"truth_{s['id']}"), spec
    from recipes.pulltab_photo_to_creo import coldstart as CS
    from runtime.eval.evidence_gate import AuditLedger
    from tests.recipes_tests.test_coldstart_v2_e2e import make_mask
    folder = _inside(work / "legacy_coldstart")
    make_mask(folder, src["mask_case"])
    CS.run_coldstart_pipeline(folder / "input.json", folder, folder / "stage2_coldstart.spec.json", core, core)
    spec = json.loads((folder / "stage2_coldstart.spec.json").read_text(encoding="utf-8"))
    ledger = AuditLedger.load_json(folder / "audit_ledger.json")
    return PC.compile_stage2_to_creo_plan(spec, repo_root=core, ledger=ledger, material="Zn Alloy",
                                          part_id=f"truth_{s['id']}"), spec


# ---------------------------------------------------------------------------------------------------------------
# stage placement
# ---------------------------------------------------------------------------------------------------------------

def window_centre_world(stage: dict) -> np.ndarray:
    x0, y0, w, h = stage["window_page_mm"]
    return np.array([x0 + 0.5 * w, -(y0 + 0.5 * h)])      # world = (page x, -page y, up)


def place(V: np.ndarray, N: np.ndarray, pose: dict, stage: dict, flip: bool) -> tuple[np.ndarray, np.ndarray, dict]:
    """CAD frame -> stage world. flip: turned over about the part's own long axis (spec x = plan v)."""
    V = V.astype(np.float64).copy()
    N = N.astype(np.float64).copy()
    if flip:
        V[:, 0] *= -1.0
        V[:, 2] *= -1.0
        N[:, 0] *= -1.0
        N[:, 2] *= -1.0
    lo, hi = V.min(0), V.max(0)
    c = np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), lo[2]])
    a = math.radians(pose["rot_deg"] - 90.0)       # base -90 deg: the part's own x (plan v) runs along page x
    R = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
    t_xy = window_centre_world(stage) + np.array([pose["offset_mm"][0], -pose["offset_mm"][1]])
    T = np.array([t_xy[0], t_xy[1], 0.0])
    Vw = (V - c) @ R.T + T
    Nw = N @ R.T
    F = np.diag([-1.0, 1.0, -1.0]) if flip else np.eye(3)
    # world = R @ (F @ p_cad - c) + T  (p_cad in the plan frame of the CAD model)
    return Vw, Nw, {"flip_about_part_axis": flip, "R_world_from_cad": (R @ F).tolist(),
                    "t_world_mm": (T - R @ c).tolist(), "rest_z_cad_mm": float(lo[2])}


# ---------------------------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------------------------

def blind_ids(ids: list[str]) -> dict[str, str]:
    rng = random.Random(BLIND_SEED)
    order = list(ids)
    rng.shuffle(order)
    return {sid: f"B{k + 1:02d}" for k, sid in enumerate(order)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", required=True, help="PhotoCAD-Core checkout used as the offline CAD kernel path")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    core = Path(args.core).resolve()
    sys.path.insert(0, str(core))
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(BENCH))
    import samples as SM
    from bricks.cad_occt import probe, replay as RP
    from bricks.domain_pulltab.hardware_families import kit as K, spec as HS
    from recipes.pulltab_photo_to_creo.plan_stages import hardware_family as HFP
    from recipes_geom.step_aoi_defect.ocp_mesher import mesh_shape

    only = {x for x in args.only.split(",") if x}
    blind = blind_ids([s["id"] for s in SM.SAMPLES])
    old = json.loads(TRUTH_JSON.read_text(encoding="utf-8")) if TRUTH_JSON.is_file() else {"parts": {}}
    parts = dict(old.get("parts", {}))
    for s in SM.SAMPLES:
        if only and s["id"] not in only:
            continue
        t0 = time.time()
        work = _inside(DATA / "truth_parts" / s["id"])
        work.mkdir(parents=True, exist_ok=True)
        spec = None
        if s["kind"] == "hardware":
            plan, spec = hardware_plan(s, HS, HFP)
        elif s["kind"] == "negative":
            plan = negative_plan(s, K, HFP)
        else:
            plan, spec = legacy_plan(s, core, work)
        res = RP.replay_full(plan)
        wt = res["watertight"]
        if not wt["watertight"]:
            raise SystemExit(f"{s['id']}: truth part is not watertight: {wt}")
        shape = res["shape"]
        probe.write_step(shape, work / "truth_part.step")
        _write_json(work / "truth_plan.json", plan)
        _write_json(work / "truth_replay.json", RP.report_of(res))
        if spec is not None:
            _write_json(work / "truth_spec.json", spec)
        V, N, F, FB, nb = mesh_shape(shape, LIN_DEFL_MM, ANG_DEFL_RAD)
        poses = {}
        arrays = {"faces": F.astype(np.int32)}
        for view, flip in (("top", False), ("back", True)):
            Vw, Nw, info = place(V, N, s["placement"][view], SM.STAGE, flip)
            arrays[f"verts_{view}"] = Vw.astype(np.float32)
            arrays[f"normals_{view}"] = Nw.astype(np.float32)
            poses[view] = {**s["placement"][view], **info}
        # the flip is a half turn about the part axis (det +1): the face winding stays outward, nothing to reorder
        np.savez_compressed(_inside(work / "mesh_world.npz"), **arrays)
        lo, hi = V.min(0), V.max(0)
        rec = {k: copy.deepcopy(s.get(k)) for k in ("kind", "family", "variant", "size", "params", "apertures", "recess",
                                                   "back_pins", "thickness_mm", "process", "material", "source")
               if s.get(k) is not None}
        rec.update({"blind_id": blind[s["id"]], "expected": ("OUTLINE_FAMILY_MISMATCH" if s["kind"] == "negative"
                                                              else s["family"]),
                    "cad_bbox_mm": [[round(float(x), 4) for x in lo], [round(float(x), 4) for x in hi]],
                    "volume_mm3": wt["volume_mm3"], "watertight": wt["watertight"], "free_edges": wt["free_edges"],
                    "solids": wt["solids"], "step_roundtrip_rel": wt["step_roundtrip"]["volume_rel_diff"],
                    "rounds": [(r["label"], r["status"]) for r in res["rounds"]], "poses": poses,
                    "mesh": {"n_verts": int(len(V)), "n_tris": int(len(F)), "chord_mm": LIN_DEFL_MM},
                    "step_sha1": hashlib.sha1((work / "truth_part.step").read_bytes()).hexdigest()})
        parts[s["id"]] = rec
        print(f"[truth] {s['id']} -> {blind[s['id']]} {s['family']}/{s.get('variant')} watertight={wt['watertight']} "
              f"free={wt['free_edges']} vol={wt['volume_mm3']:.3f} tris={len(F)} {time.time() - t0:.1f}s", flush=True)
    _write_json(TRUTH_JSON, {"schema": "hardware_5families_truth/1", "stage": SM.STAGE, "blind_seed": BLIND_SEED,
                             "core_checkout": str(core), "note": "solver never reads this file", "parts": parts})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
