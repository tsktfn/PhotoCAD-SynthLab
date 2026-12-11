import sys; sys.path.insert(0, r"E:\PhotoCAD-SynthLab")
import numpy as np
from src.v2_assets import prepare_sample_assets_v2
a = prepare_sample_assets_v2(2, 3_400_000 + 97*2, overrides=dict(tape=False, distractor=False, small_hole=False, bg_kind="fabric", framing_mode="oblique_free"))
L = a["fabric_layers"][0]; z = L["verts"][:,2]
print("Z range", z.min(), z.max(), "pct>0.5mm", (z>0.5).mean(), "nu,nv", L["nu"], L["nv"])
c = np.abs(L["verts"][:,0])<40; c &= np.abs(L["verts"][:,1])<40
print("near center Z range", z[c].min(), z[c].max(), "mean", z[c].mean())
print("normals z min", L["normals"][:,2].min())
