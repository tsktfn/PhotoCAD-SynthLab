import sys, time, json
sys.path.insert(0, r"E:\PhotoCAD-SynthLab")
from src.gpu_guard import enforce_gpu0
enforce_gpu0()
import numpy as np
from PIL import Image
from src.v2_assets import prepare_sample_assets_v2
from src.render_v2 import render_v2_gpu
from src.render_scene import _apply_dirty_camera_postprocess
cfgs = [
 dict(tape=True, distractor=False, small_hole=False, bg_kind="board", framing_mode="oblique_free"),
 dict(tape=True, distractor=True, small_hole=False, bg_kind="wood", framing_mode="wide_context"),
 dict(tape=False, distractor=False, small_hole=False, bg_kind="fabric", framing_mode="oblique_free"),
 dict(tape=True, distractor=True, small_hole=False, bg_kind="bench", framing_mode="macro_aligned"),
 dict(tape=False, distractor=False, small_hole=True, bg_kind="wood", framing_mode="macro_aligned"),
 dict(tape=False, distractor=True, small_hole=True, bg_kind="board_bright", framing_mode="wide_context"),
]
out = r"E:\PhotoCAD-SynthLab\outputs\v2\_smoke"
for i, ov in enumerate(cfgs):
    seed = 3_400_000 + 97 * i
    t0 = time.perf_counter(); a = prepare_sample_assets_v2(i, seed, overrides=ov); t1 = time.perf_counter()
    hdr, depth, mask, aux, meta = render_v2_gpu(a, resolution=1024, spp=128); t2 = time.perf_counter()
    rgb, pm = _apply_dirty_camera_postprocess(hdr, depth, mask, np.random.default_rng(seed + 42197), force_harsh_glare=a["force_harsh_glare"])
    Image.fromarray(rgb).save(f"{out}\\s{i}.jpg", quality=92)
    Image.fromarray(mask * 60).save(f"{out}\\s{i}_mask.png"); Image.fromarray(aux * 12).save(f"{out}\\s{i}_aux.png")
    print(i, ov["bg_kind"], f"cpu={t1-t0:.2f}s gpu={t2-t1:.2f}s render={meta['render_s']}", "cls%", meta["class_pixel_pct"], "aux%", meta["aux_pixel_pct"], "glare", meta["glare_used"], "flags", meta["v2_flags"]["small_hole"], [d["kind"] for d in meta["distractors"]], [t["tape_place"] for t in meta["tapes"]], flush=True)
