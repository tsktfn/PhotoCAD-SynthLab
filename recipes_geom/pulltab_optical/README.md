# recipes_geom / pulltab_optical

Slot for the accepted **zipper pull-tab optical-structure** recipe (models `pulltab_optical/v1.0`, `v2.0`).

This slot is a *pointer*, not a copy: the accepted code and data stay at their original paths, because
other services load them read-only (`src/seg_model.py`, `checkpoints/best_model*.pt/.onnx`). Moving
them would break those consumers. `recipe.yaml` maps the five platform layers to the legacy files:

| layer | v1.0 | v2.0 |
|---|---|---|
| 1 recipes_geom | `src/gen_mesh.py`, `src/cpu_assets.py` | `src/v2_assets.py` |
| 2 studio_render | `src/render_scene.py`, `src/textures.py` | `src/render_v2.py`, `src/textures_v2.py` |
| 3 trainers | `scripts/train_gate2.py` | `scripts/train_v2.py`, `scripts/export_v2_onnx.py` |
| 4 eval_gates | `scripts/run_gate1.py`, `scripts/run_gate3_blind_test.py` | `scripts/run_v2_blind_compare.py` |
| 5 model_registry | `model_registry/pulltab_optical/v1.0` | `model_registry/pulltab_optical/v2.0` |

A future v3 should be written as a new module in this folder (reusing `studio_render/` and
`eval_gates/`) and registered as `model_registry/pulltab_optical/v3.0`; the legacy files stay frozen.
