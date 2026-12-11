"""Layer 4 -- eval_gates: acceptance gates shared by every model of the platform.

    Gate 1  gate1_grid.py      dataset sample grid: synthetic photo | exact GT overlay | zoom  (visual realism + registration)
    Gate 2  aoi_metrics.py     streaming pixel / instance / image-level metrics (good-part FPR, per-class IoU, recall)
            gate2_eval.py      score a registered checkpoint on a dataset split -> JSON
    Gate 3  gate3_blind.py     blind side-by-side on real photos (no GT), any registered model
            aoi_showcase.py    metal_aoi_defect showcase sheet (synthetic | GT | prediction | 4x zoom)
"""
