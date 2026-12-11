"""Dirty-camera post-process (v1/v2 recipe, re-exported unchanged): exposure, bloom, WB drift, filmic
clip, depth-guided micro defocus, chromatic aberration, vignetting, Poisson-Gaussian noise, JPEG."""

from __future__ import annotations

from src.render_scene import _apply_dirty_camera_postprocess as dirty_camera_postprocess  # noqa: F401
