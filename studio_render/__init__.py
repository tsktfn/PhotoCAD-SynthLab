"""Layer 2 - studio_render: reusable Mitsuba 3 "dirty studio" for every SynthLab recipe.

CPU-only modules (safe inside ProcessPool workers, no Mitsuba/DrJit import):
    textures_aoi      conveyor-belt texture (+ re-exports of the v1/v2 board / wood / bench / env textures)
    materials_cpu     metal alloy table and tiled micro-texture sampling
    backgrounds_cpu   background (conveyor / steel bench / calibration board / wood) recipe
    camera_lights     AOI camera framing + key / rim / bright-field ring / dark-field ring lights
GPU modules (import only in the GPU 0 process):
    renderer          scene spec -> HDR + depth + exact semantic / instance truth
    truth             exact primary-ray label interface (face labels + UV label rasters)
    post              v1 dirty-camera post-process (re-export, unchanged)

The legacy ``src/`` modules are imported read-only and never modified (backward compatibility).
"""
