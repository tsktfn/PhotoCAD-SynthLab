"""Benchmark hygiene of the five-family hardware blind exam: sample design, blind isolation, scorer arithmetic.

    <python> -m unittest discover -s benchmarks/hardware_5families/tests -t .
"""
from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH))

import run_exam as RE  # noqa: E402
import samples as SM  # noqa: E402
import score as SC  # noqa: E402

TRUTH = BENCH / "truth" / "truth.json"
NEW = ("multi_aperture_tab", "closed_loop_hardware", "contoured_badge_plate")


class TestSampleDesign(unittest.TestCase):
    def test_matrix_covers_five_families_sizes_and_negatives(self):
        self.assertGreaterEqual(len(SM.SAMPLES), 9)
        ids = [s["id"] for s in SM.SAMPLES]
        self.assertEqual(len(ids), len(set(ids)))
        fams = {}
        for s in SM.SAMPLES:
            if s["kind"] == "hardware":
                fams.setdefault(s["family"], set()).add(json.dumps(s["params"], sort_keys=True))
        for f in NEW:
            self.assertGreaterEqual(len(fams.get(f, ())), 2, f)              # at least two sizes per new family
        kinds = {s["kind"] for s in SM.SAMPLES}
        self.assertTrue({"hardware", "negative", "legacy"} <= kinds)
        self.assertTrue(any(s.get("family") == "six_lobed_star" or "star" in s.get("variant", "") for s in SM.SAMPLES
                            if s["kind"] == "negative"))

    def test_truth_process_differs_from_the_solver_priors(self):
        priors = {"outer_draft_deg": 1.0, "outer_round_mm": 0.25}
        diff = [s["id"] for s in SM.SAMPLES if s["kind"] == "hardware"
                and any(s["process"][k] != v for k, v in priors.items())]
        self.assertGreaterEqual(len(diff), 6)

    @unittest.skipUnless(TRUTH.is_file(), "truth not generated")
    def test_truth_file_is_complete_and_blind_ids_are_shuffled(self):
        t = json.loads(TRUTH.read_text(encoding="utf-8"))
        self.assertEqual(set(t["parts"]), {s["id"] for s in SM.SAMPLES})
        blind = [p["blind_id"] for p in t["parts"].values()]
        self.assertEqual(len(set(blind)), len(blind))
        self.assertNotEqual(blind, sorted(blind))
        self.assertEqual({p["expected"] for p in t["parts"].values()},
                         set(SC.FAMILIES) | {SC.MISMATCH})
        for hw, p in t["parts"].items():
            self.assertTrue(p["watertight"], hw)
            self.assertEqual(p["free_edges"], 0, hw)
            self.assertLess(p["step_roundtrip_rel"], 1e-6, hw)


class TestBlindIsolation(unittest.TestCase):
    def test_the_solver_driver_gets_only_the_capture_and_an_output_folder(self):
        self.assertNotIn("truth", RE.DRIVER.lower())
        self.assertIn("run_hardware_photo_route(sys.argv[1], sys.argv[2])", RE.DRIVER)

    def test_exam_output_stays_inside_synthlab_even_before_it_exists(self):
        self.assertEqual(RE._inside(RE.EXAM / "B99_not_there"), RE.EXAM / "B99_not_there")
        with self.assertRaises(SystemExit):
            RE._inside(Path(r"E:\somewhere_else\exam\B01"))

    def test_blind_folders_hold_only_photos_and_the_capture_manifest(self):
        blind = RE.BLIND
        if not blind.is_dir():
            self.skipTest("blind set not rendered")
        done = [d for d in blind.iterdir() if (d / "capture_manifest.json").is_file()]   # the manifest is written last
        if not done:
            self.skipTest("no finished blind capture")
        for d in done:
            names = {p.name for p in d.iterdir()}
            self.assertTrue(names <= {"capture_manifest.json", "top_front.png", "top_back.png", "oblique_front.png",
                                      "oblique_back.png", "flipped_front.png", "flipped_back.png"}, d.name)
            man = (d / "capture_manifest.json").read_text(encoding="utf-8")
            for word in ("truth", "family", "HW0", "HW1", "rot_deg", "params"):
                self.assertNotIn(word, man, f"{d.name}: {word}")


class TestScorer(unittest.TestCase):
    truth = {"kind": "hardware", "family": "contoured_badge_plate", "variant": "rounded_rect",
             "params": {"length_mm": 36.0, "w_mm": 10.0, "r_corner_mm": 2.5},
             "recess": {"cx_mm": 18.0, "steps": [{"hl_mm": 14.0, "hw_mm": 7.5, "r_mm": 1.5, "depth_mm": 0.35}]},
             "back_pins": [{"x_mm": 5.0, "y_mm": -6.5, "d_mm": 1.6, "height_mm": 1.2},
                           {"x_mm": 31.0, "y_mm": 4.0, "d_mm": 1.4, "height_mm": 1.2}],
             "thickness_mm": 2.0, "process": {"outer_draft_deg": 1.2}}

    def hf(self, pins):
        return {"variant": "rounded_rect", "params": dict(self.truth["params"]),
                "recess": {"cx_mm": 18.0, "steps": [{"hl_mm": 14.01, "hw_mm": 7.5, "r_mm": 1.5, "depth_mm": 0.35}]},
                "back_pins": pins, "thickness_mm": 1.98, "process": {"outer_draft_deg": 1.0}}

    def test_pins_match_up_to_the_half_turn_of_a_symmetric_plate(self):
        turned = [{"x_mm": 36.0 - p["x_mm"], "y_mm": -p["y_mm"], "d_mm": p["d_mm"], "height_mm": 1.2}
                  for p in self.truth["back_pins"]]
        k = SC.key_dims(self.truth, self.hf(turned[::-1]))
        self.assertEqual(k["other"]["pin_symmetry"], "half_turn")
        self.assertAlmostEqual(k["max_abs_err_mm"], 0.01, places=6)
        self.assertTrue(k["pass"])
        self.assertAlmostEqual(k["other"]["thickness_mm"]["err_mm"], -0.02, places=6)

    def test_a_mirrored_pin_layout_is_not_forgiven(self):
        mirrored = [{"x_mm": p["x_mm"], "y_mm": -p["y_mm"], "d_mm": p["d_mm"], "height_mm": 1.2}
                    for p in self.truth["back_pins"]]
        k = SC.key_dims(self.truth, self.hf(mirrored))
        self.assertFalse(k["pass"])

    def test_a_pin_error_fails_the_part_while_its_outline_holes_pass(self):
        pins = [dict(p) for p in self.truth["back_pins"]]
        pins[0]["d_mm"] += 0.2
        k = SC.key_dims(self.truth, self.hf(pins))
        self.assertFalse(k["pass"])                                    # the pre-registered key set still decides
        self.assertTrue(k["outline_holes"]["pass"])
        self.assertEqual(k["outline_holes"]["n"], 3)
        self.assertAlmostEqual(k["by_group"]["pins"]["max_abs_err_mm"], 0.2, places=6)
        self.assertAlmostEqual(k["by_group"]["recess"]["max_abs_err_mm"], 0.01, places=6)
        self.assertEqual(sorted(k["by_group"]), ["outline", "pins", "recess"])
        with self.assertRaises(ValueError):
            SC.group_of("thickness_mm")

    def test_trapezoid_read_from_the_other_end_and_slot_half_turn(self):
        rows, ang = SC._ap_errors("trapezoid", {"cx": 1.0, "cy": 0.0, "length": 3.0, "half_w_a": 1.6, "half_w_b": 1.0,
                                                "r": 0.4, "angle": 0.1},
                                  {"cx": 1.0, "cy": 0.0, "length": 3.0, "half_w_a": 1.0, "half_w_b": 1.6, "r": 0.4,
                                   "angle": 0.1 + math.pi})
        self.assertAlmostEqual(ang, 0.0, places=9)
        self.assertTrue(all(abs(m - t) < 1e-12 for _k, t, m in rows))
        _rows, ang = SC._ap_errors("slot", {"cx": 0, "cy": 0, "half_span": 1, "r": 0.5, "angle": 0.2},
                                   {"cx": 0, "cy": 0, "half_span": 1, "r": 0.5, "angle": 0.2 - math.pi})
        self.assertAlmostEqual(ang, 0.0, places=9)

    def test_labels(self):
        self.assertEqual(SC.predicted_label(None), "route_error")
        self.assertEqual(SC.predicted_label({"status": SC.MISMATCH, "family": None}), SC.MISMATCH)
        self.assertEqual(SC.predicted_label({"status": "built", "family": "closed_loop_hardware"}),
                         "closed_loop_hardware")


if __name__ == "__main__":
    unittest.main()
