import sys, json, numpy as np
sys.path.insert(0, r"E:\PhotoCAD-SynthLab")
from src.gen_mesh import generate_random_metal_part
man = json.load(open(r"E:\PhotoCAD-SynthLab\data\synth_2000\train\manifest.json", encoding="utf-8"))
ok = 0
for rec in man[:12]:
    seed = rec["seed"]
    rng_top = np.random.default_rng(seed + 131)
    ff = bool(rng_top.random() < 0.88)
    p = generate_random_metal_part(seed=seed, force_frosted=ff)
    same = (p.metadata["total_faces"] == rec["total_faces"]) and (p.metadata["n_holes"] == rec["n_holes"])
    ok += same
print("v1 reproduced:", ok, "/ 12")
succ, widths, hosts = 0, [], {}
for s in range(500000, 500200, 1):
    p = generate_random_metal_part(seed=s, force_frosted=True, small_tail_hole=True)
    if p.metadata["small_hole_id"] >= 0:
        succ += 1; widths.append(p.metadata["small_hole"]["narrow_width_mm"]); h = p.metadata["small_hole"]["host"]; hosts[h] = hosts.get(h, 0) + 1
print("small hole placed:", succ, "/200", "width range", min(widths), max(widths), hosts)
print("outline pts", p.outline_xy.shape)
