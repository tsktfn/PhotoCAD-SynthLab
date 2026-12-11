"""Layer 5 - model_registry: plain-file + JSON local model asset registry and validator.

Layout:  model_registry/<model_id>/<vX.Y>/{model_card.json, recipe_snapshot.yaml, [weights...]}
Weights may live inside the version folder (e.g. metal_aoi_defect/v1.0/model.onnx) or be *registered
in place* by a repo-relative path (e.g. the frozen ``checkpoints/best_model_v2.pt`` that other
services load read-only) - either way the card pins size + SHA-256.

    python model_registry/registry.py validate [--verify-hash]   # check every card, write registry_index.json
    python model_registry/registry.py list
    python model_registry/registry.py hash <file>                # print sha256 / bytes
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "model_registry"
SCHEMA_VERSION = "1.0"
REQUIRED = ["schema_version", "model_id", "version", "status", "task", "description", "classes", "architecture", "input", "output",
            "weights", "inference", "metrics", "training_data", "recipe_snapshot", "license", "created"]
STATUSES = {"accepted", "accepted_with_caveats", "candidate", "deprecated"}
VERSION_RE = re.compile(r"^v\d+\.\d+$")


def sha256_file(p: Path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def weight_entry(fmt: str, path: Path, role: str = "primary") -> dict[str, Any]:
    path = Path(path).resolve()
    return {"format": fmt, "role": role, "path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def validate_card(card_path: Path, verify_hash: bool) -> tuple[dict[str, Any], list[str]]:
    errs: list[str] = []
    try:
        card = json.loads(card_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {}, [f"unreadable JSON: {exc}"]
    for k in REQUIRED:
        if k not in card:
            errs.append(f"missing key '{k}'")
    if errs:
        return card, errs
    ver_dir, mid_dir = card_path.parent, card_path.parent.parent
    if card["schema_version"] != SCHEMA_VERSION:
        errs.append(f"schema_version {card['schema_version']} != {SCHEMA_VERSION}")
    if card["model_id"] != mid_dir.name:
        errs.append(f"model_id '{card['model_id']}' != folder '{mid_dir.name}'")
    if card["version"] != ver_dir.name or not VERSION_RE.match(card["version"]):
        errs.append(f"version '{card['version']}' must equal folder '{ver_dir.name}' and match vX.Y")
    if card["status"] not in STATUSES:
        errs.append(f"status '{card['status']}' not in {sorted(STATUSES)}")
    ids = [c.get("id") for c in card["classes"]]
    if ids != list(range(len(ids))) or not all(c.get("name") for c in card["classes"]):
        errs.append("classes must be [{id: 0..C-1, name}] in order")
    if card["output"].get("num_classes") not in (None, len(ids)):
        errs.append("output.num_classes != len(classes)")
    if not card["weights"]:
        errs.append("no weights registered")
    for w in card["weights"]:
        p = ROOT / w["path"]
        if not p.exists():
            errs.append(f"weight missing: {w['path']}")
            continue
        if p.stat().st_size != w.get("bytes"):
            errs.append(f"size mismatch: {w['path']} {p.stat().st_size} != {w.get('bytes')}")
        if not re.fullmatch(r"[0-9a-f]{64}", str(w.get("sha256", ""))):
            errs.append(f"bad sha256 field for {w['path']}")
        elif verify_hash and sha256_file(p) != w["sha256"]:
            errs.append(f"SHA-256 mismatch: {w['path']}")
    rs = ver_dir / card["recipe_snapshot"]
    if not rs.exists():
        errs.append(f"recipe snapshot missing: {rs.name}")
    else:
        try:
            snap = yaml.safe_load(rs.read_text(encoding="utf-8"))
            if not isinstance(snap, dict) or "recipe" not in snap:
                errs.append("recipe_snapshot.yaml must be a mapping with a 'recipe' key")
        except Exception as exc:
            errs.append(f"recipe snapshot YAML error: {exc}")
    inf = card["inference"]
    for k in ("resolution", "latency_ms"):
        if k not in inf:
            errs.append(f"inference.{k} missing")
    return card, errs


def validate_all(verify_hash: bool = False) -> int:
    cards = sorted(REG.glob("*/v*/model_card.json"))
    index = {"schema_version": SCHEMA_VERSION, "verified_sha256": verify_hash, "models": {}}
    n_bad = 0
    for cp in cards:
        card, errs = validate_card(cp, verify_hash)
        tag = "OK " if not errs else "ERR"
        print(f"[{tag}] {cp.parent.relative_to(REG).as_posix()}" + ("" if not errs else "\n      - " + "\n      - ".join(errs)))
        n_bad += bool(errs)
        if card:
            index["models"].setdefault(card.get("model_id", cp.parent.parent.name), {})[card.get("version", cp.parent.name)] = {
                "status": card.get("status"), "task": card.get("task"), "num_classes": len(card.get("classes", [])),
                "card": cp.relative_to(ROOT).as_posix(), "weights": [w["path"] for w in card.get("weights", [])],
                "headline": card.get("metrics", {}).get("headline"), "valid": not errs,
            }
    for mid, vers in index["models"].items():
        ok = [v for v, e in vers.items() if e["valid"] and e["status"] in ("accepted", "accepted_with_caveats")]
        index["models"][mid] = {"latest_accepted": max(ok, key=lambda s: tuple(int(x) for x in s[1:].split("."))) if ok else None, "versions": vers}
    (REG / "registry_index.json").write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(cards)} card(s), {n_bad} invalid -> model_registry/registry_index.json")
    return 1 if n_bad else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    v = sp.add_parser("validate")
    v.add_argument("--verify-hash", action="store_true")
    sp.add_parser("list")
    h = sp.add_parser("hash")
    h.add_argument("file")
    a = ap.parse_args()
    if a.cmd == "validate":
        return validate_all(a.verify_hash)
    if a.cmd == "list":
        for cp in sorted(REG.glob("*/v*/model_card.json")):
            c = json.loads(cp.read_text(encoding="utf-8"))
            print(f"{c['model_id']:20s} {c['version']:6s} {c['status']:22s} {c['task']}  {c['metrics'].get('headline', '')}")
        return 0
    p = Path(a.file)
    print(json.dumps({"path": str(p), "bytes": p.stat().st_size, "sha256": sha256_file(p)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
