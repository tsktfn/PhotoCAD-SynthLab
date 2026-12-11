"""Layer 3 -- trainers: per-model training scripts that end with an exported .pt / .onnx and a latency benchmark.

    aoi_model.py   DINOv2AOINet (6-class metal surface AOI, full-res head) + warm-start loader
    aoi_data.py    datasets/aoi_v1 loader + defect-focused augmentation
    train_aoi.py   metal_aoi_defect v1 training / selection / latency / ONNX export
Legacy pulltab trainers stay where they were accepted (scripts/train_gate2.py, scripts/train_v2.py) and are
referenced from recipes_geom/pulltab_optical/recipe.yaml.
"""
