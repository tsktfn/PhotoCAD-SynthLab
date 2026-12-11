# PhotoCAD-SynthLab

**Industrial zero-annotation vision incubation platform.** A CAD part goes in. A model that has never seen
a hand-drawn label comes out, with its data recipe, acceptance gates and a registered model card.
Every training pixel is rendered by a physically based path tracer and labelled by exact ray casting.

```
STEP / CAD ──► 1 recipes_geom ──► 2 studio_render ──► 3 trainers ──► 4 eval_gates ──► 5 model_registry
               geometry + defects   Mitsuba 3 OptiX     train + .pt/.onnx   Gate 1 / 2 / 3     model_card.json
               (CPU, per recipe)    exact truth, GPU 0  + latency           (shared)           SHA-256 pinned
```

| # | layer | folder | what lives there |
|---|---|---|---|
| 1 | geometry recipes | `recipes_geom/` | one sub-folder per product line: `pulltab_optical/` (accepted v1/v2, legacy pointers), `step_aoi_defect/` (STEP → AOI defects) |
| 2 | studio rendering | `studio_render/` | renderer (scene spec → Mitsuba 3 → HDR + exact class/instance truth), materials, studios, cameras/lights, dirty-camera post |
| 3 | trainers | `trainers/` | model definitions, data loaders, training loops that end in `.pt` + `.onnx` + a latency benchmark |
| 4 | evaluation gates | `eval_gates/` | Gate 1 sample grids, Gate 2 metrics (`aoi_metrics.py`, `gate2_eval.py`), Gate 3 blind runs on real photos, showcase sheets |
| 5 | model registry | `model_registry/` | `<model_id>/<vX.Y>/{model_card.json, recipe_snapshot.yaml, [weights]}`, validator `registry.py`, `registry_index.json` |

## Registered models

| model_id | version | status | task | headline |
|---|---|---|---|---|
| `pulltab_optical` | v1.0 | accepted_with_caveats | 5-class pull-tab optical structure | val mIoU 0.9792, BF1 0.9852; Gate 3 conditional GO |
| `pulltab_optical` | v2.0 | accepted_with_caveats | same, dirty-scene robust | v2 val mIoU 0.9755; real-photo background FP 1.71 M px → 0 |
| `metal_aoi_defect` | v1.0 | candidate | 6-class metal-surface AOI defects | val defect mIoU 0.816, instance recall@20 82.9%, good-part FPR@25px 5.9% (119 parts), 42.3 ms bf16 @1024 — `outputs/aoi_v1/AOI_V1_REPORT.md` |
| `metal_aoi_defect` | **v1.1** | candidate (recommended) | same classes and I/O, hard-negative robust | v1 val defect mIoU 0.815 (unchanged); hard-negative good parts FPR@25px 49% → 13%; real-photo false components 64 → 17 — `outputs/aoi_v1_1/AOI_V1_1_REPORT.md` |

```powershell
.venv\Scripts\python.exe model_registry\registry.py list
```

```powershell
.venv\Scripts\python.exe model_registry\registry.py validate --verify-hash
```

## Backward compatibility (frozen paths)

The 5-layer layout was added **next to** the original code. Nothing was moved. These paths are loaded
read-only by other services and stay byte-identical. The registry pins them in place by SHA-256:

`src/seg_model.py` · `checkpoints/best_model.pt/.onnx` · `checkpoints/best_model_v2.pt/.onnx` · `data/synth_2000/` ·
`datasets/v2/` · `outputs/gate1-3/` · `outputs/v2/` · and the legacy `src/*.py` and `scripts/*.py` they need.

New models write only to new places: `datasets/<recipe>_vN/`, `checkpoints/<model>_vN/`, `outputs/<model>_vN/` and
`model_registry/<model_id>/`.

## Hardware and safety rules

* **GPU 0 only, always inside the machine-wide lock.** Every render or training job is launched through
  `tools/gpu0_locked.py`. It forces `CUDA_VISIBLE_DEVICES=0` and wraps the command in the read-only PhotoCAD-Core
  heavy lock (`E:\DWG-2D-3D-cache\heavy_locks`, resource `gpu0_train`). GPU 1 is never made visible.
* Writes stay inside `E:\PhotoCAD-SynthLab\`. External CAD and photos are opened read-only. The STEP files are meshed with
  the zipper-cad OCP interpreter using `-B` and `PYTHONDONTWRITEBYTECODE=1`.
* Permissive licences only: DINOv2 / transformers (Apache-2.0), PyTorch and Mitsuba 3 (BSD). No GPL or AGPL code.
  OCP/OpenCascade (LGPL) is used offline for meshing only.
* The Git repo is local only (no remote, no push). Datasets, checkpoints and `*.pt` / `*.onnx` are git-ignored and
  reproducible from the recipes and seeds.

```powershell
.venv\Scripts\python.exe tools\gpu0_locked.py --label my_job -- <script.py> [args]
```

## metal_aoi_defect v1 — reproduce

```powershell
<zipper-cad python> -B recipes_geom\step_aoi_defect\ocp_mesher.py step <in.stp> assets\aoi_base_meshes\<name>.npz --name <name>
```

```powershell
<zipper-cad python> -B recipes_geom\step_aoi_defect\ocp_mesher.py blocks assets\aoi_base_meshes --per_family 5 --seed 7
```

```powershell
.venv\Scripts\python.exe tools\gpu0_locked.py -- recipes_geom/step_aoi_defect/generate.py --preview
```

```powershell
.venv\Scripts\python.exe recipes_geom\step_aoi_defect\render_all.py
```

```powershell
.venv\Scripts\python.exe tools\gpu0_locked.py -- trainers/train_aoi.py --epochs 24
```

```powershell
.venv\Scripts\python.exe eval_gates\aoi_showcase.py
```

```powershell
.venv\Scripts\python.exe tools\gpu0_locked.py -- eval_gates/gate3_blind.py
```

```powershell
.venv\Scripts\python.exe tools\register_aoi.py
```

`render_all.py` renders 1,050 train + 150 val images, plus 100 defect-free eval-only parts. It runs in chunks of up to
400, each a separate locked subprocess, and can be resumed.

## metal_aoi_defect v1.1 — hard negatives, reproduce

v1.1 is the same recipe with `--recipe v1_1`. It adds distractors (fingers and gloves, fabric, zipper chains, tape,
plastic blocks), labelled background. It also adds intended surface features (engravings, laser marks, frosted zones,
ejector marks, tool marks), labelled good_metal. The v1 random streams are untouched. The model is fine-tuned from
v1.0 on v1 + v1.1 train (1,750 images, 12 epochs, about 16 min).

```powershell
.venv\Scripts\python.exe tools\gpu0_locked.py --label synthlab_aoi_v1_1 -- recipes_geom/step_aoi_defect/generate.py --recipe v1_1 --preview
```

```powershell
.venv\Scripts\python.exe recipes_geom\step_aoi_defect\render_all.py --recipe v1_1
```

```powershell
.venv\Scripts\python.exe tools\gpu0_locked.py --label synthlab_aoi_v1_1 -- trainers/finetune_aoi_v11.py --epochs 12
```

```powershell
.venv\Scripts\python.exe eval_gates\aoi_v11_compare.py
```

```powershell
.venv\Scripts\python.exe tools\gpu0_locked.py --label synthlab_aoi_v1_1 -- eval_gates/gate3_compare.py
```

```powershell
.venv\Scripts\python.exe tools\register_aoi_v11.py
```

`render_all.py --recipe v1_1` renders 700 train + 150 val + 100 defect-free images into `datasets/aoi_v1_1/`. It also
writes an `aux/` map per image that marks which hard negative each pixel belongs to. This map is used for analysis only,
never for training.

## Adding the next model

1. `recipes_geom/<new_recipe>/`: geometry + labels → a plain-data scene spec (CPU, NumPy). Reuse `studio_render/` for rendering and truth.
2. Run Gate 1: render a 20-sample preview and check the sheet with `eval_gates/gate1_grid.py`.
3. `trainers/train_<model>.py`: train, select on val, export `.pt` / `.onnx`, benchmark latency.
4. Run Gate 2 metrics and Gate 3 blind on real photos with `eval_gates/`.
5. Register: `model_registry/<model_id>/v1.0/{model_card.json, recipe_snapshot.yaml}`, then `registry.py validate --verify-hash`.
