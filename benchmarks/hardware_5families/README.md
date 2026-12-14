# hardware_5families — synthetic real-photo blind exam

A blind exam of the PhotoCAD-Core hardware photo route (`recipes/pulltab_photo_to_creo/coldstart.py`,
`run_hardware_photo_route`) on path-traced light-table captures. It covers five outline families, at least two sizes of
each new family, and two unknown shapes that the route must refuse. No new photography is needed.

| step | script | interpreter | writes |
| --- | --- | --- | --- |
| 1 truth | `make_truth.py --core <Core checkout>` | zipper-cad, `-B` | `truth/truth.json`, `datasets/hardware_5families/truth_parts/` |
| 2 render | `render_blind.py --spp 256`, inside `tools/gpu0_locked.py` (GPU 0 only) | `.venv` (Mitsuba 3) | `datasets/hardware_5families/blind/<Bxx>/`: six PNG + `capture_manifest.json` |
| 3 solve | `run_exam.py [--core <checkout>]` | zipper-cad, `-B` | `datasets/hardware_5families/exam/<Bxx>/` |
| 4 score + board | `exam_board.py [--out <folder>]` (uses `score.py`) | zipper-cad, `PYTHONPATH` = SynthLab root | `hardware_5families_exam_board.png`, `confusion_and_metrics.json` |

- **Blind isolation.** The solver process gets only one blind folder and an output folder. Truth (family, parameters,
  process values, poses) lives only in `truth/` and `truth_parts/`. Blind ids are shuffled. Manifests carry only camera
  metadata, the board spec and the shot list.
- **Truth process.** Truth parts use draft and round values deliberately away from the solver's process priors.
- **Tests.** Run them with:

  ```
  <python> -m unittest discover -s benchmarks/hardware_5families/tests -t benchmarks/hardware_5families/tests
  ```

  They cover the sample matrix, blind isolation and the scorer arithmetic.
