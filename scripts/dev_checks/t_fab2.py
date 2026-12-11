import sys; sys.path.insert(0, r"E:\PhotoCAD-SynthLab")
from src.gpu_guard import enforce_gpu0; enforce_gpu0()
import numpy as np
from PIL import Image
from src.v2_assets import prepare_sample_assets_v2
from src.render_v2 import render_v2_gpu
from src.render_scene import _apply_dirty_camera_postprocess
import src.render_v2 as R
ov = dict(tape=False, distractor=False, small_hole=False, bg_kind="fabric", framing_mode="wide_context")
seed = 3_400_000 + 97*2
a = prepare_sample_assets_v2(2, seed, overrides=ov)
L = a["fabric_layers"][0]
Z = L["verts"][:,2].reshape(L["nu"], L["nv"])
zz = np.clip(Z/ max(Z.max(),1e-3), 0, 1)
Image.fromarray((zz.T[::-1]*255).astype(np.uint8)).save(r"E:\PhotoCAD-SynthLab\outputs\v2\_smoke\fab_height.png")
hdr, depth, mask, aux, meta = render_v2_gpu(a, resolution=768, spp=64)
rgb, _ = _apply_dirty_camera_postprocess(hdr, depth, mask, np.random.default_rng(1), False)
Image.fromarray(rgb).save(r"E:\PhotoCAD-SynthLab\outputs\v2\_smoke\fab_wide.jpg")
# without bump
orig = R._fabric_bsdf
import mitsuba as mi
R._fabric_bsdf = lambda tile, rng: mi.load_dict({"type":"diffuse","reflectance":{"type":"rgb","value":[0.8,0.8,0.8]}})
hdr, depth, mask, aux, meta = render_v2_gpu(a, resolution=768, spp=64)
rgb2, _ = _apply_dirty_camera_postprocess(hdr, depth, mask, np.random.default_rng(1), False)
Image.fromarray(np.concatenate([rgb, rgb2],1)).resize((1024,512)).save(r"E:\PhotoCAD-SynthLab\outputs\v2\_smoke\fab_cmp.jpg")
