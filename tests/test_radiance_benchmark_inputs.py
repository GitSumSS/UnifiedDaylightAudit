import sys
import unittest
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import radiance_benchmark as rb


class BenchmarkInputTests(unittest.TestCase):
    def test_cal_file_uses_arg_syntax_and_all_twelve_parameters(self):
        self.assertNotIn("A12", rb.CAL)
        for n in range(1, 13):
            self.assertIn(f"arg({n})", rb.CAL)

    def test_sun_block_only_when_the_beam_is_present(self):
        ing = {"sun_dir": [0.2, 0.1, 0.97], "e_ray": 1.0, "e_aer": 1.0, "e_cld": 1.0, "norm": [1.0, 1.0, 1.0], "l_obs": 1.0, "l_gnd": 1.0, "sin_obst": 0.37, "e_beam_tr": 0.0}
        self.assertNotIn("solar source sun", rb.sky_block(ing))
        self.assertIn("solar source sun", rb.sky_block({**ing, "e_beam_tr": 1000.0}))
        self.assertIn("12 ", rb.sky_block(ing))

    def test_case_sets_have_the_documented_sizes(self):
        self.assertEqual(len(list(rb.static_cases())), 144)
        self.assertEqual(len(list(rb.dynamic_cases())), 48)

    def test_blind_case_set_and_fabric_band(self):
        cases = list(rb.static_blind_cases())
        self.assertEqual(len(cases), 24)
        self.assertTrue(all(c[5]["coverage"] == 0.5 for c in cases))
        ing = {"rho_wall": 0.8, "rho_ceiling": 0.8, "rho_floor": 0.3, "coverage": 0.5, "clear_below": 1.75, "t_spec": 0.02, "t_diff": 0.04}
        from shadeparadox.optics import Room
        room = Room(name="t", orientation_deg=270.0, desk_y_m=3.0, window_head_m=2.7, window_sill_m=0.8, window_width_frac=0.85, eye_height_m=1.2, view_heading_deg=270.0)
        self.assertIn("shade_band", rb.room_block(room, ing))
        self.assertNotIn("shade_band", rb.room_block(room, {**ing, "coverage": 0.0}))

    def test_blind_comparison_of_identical_ratios_is_unity(self):
        base = {"set": "static", "view_heading_deg": [0, 90], "hour": [9.0, 9.0], "month": [1, 1], "cloud": [0.5, 0.5],
                "model_lux_vertical": [100.0, 200.0], "radiance_lux_vertical": [120.0, 160.0], "sun_in_beam": [False, False]}
        import pandas as pd
        out, merged = rb.blind_comparison(pd.DataFrame(base), pd.DataFrame(base))
        self.assertAlmostEqual(out["blind_over_open_ratio"]["median"], 1.0)
        self.assertEqual(out["n_paired"], 2)

    def test_summary_of_identical_values_is_unity(self):
        df = pd.DataFrame({"set": ["static"] * 4, "model_lux_vertical": [100.0, 200.0, 300.0, 400.0], "model_lux_vertical_converged": [100.0, 200.0, 300.0, 400.0],
                           "radiance_lux_vertical": [100.0, 200.0, 300.0, 400.0], "model_lux_horizontal": [1.0] * 4, "radiance_lux_horizontal": [1.0] * 4,
                           "model_medi_lx": [100.0, 200.0, 300.0, 400.0], "sun_in_beam": [False, False, True, True],
                           "view_heading_deg": [90, 270, 90, 270], "hour": [9.0] * 4, "month": [1] * 4, "cloud": [0.5] * 4})
        out = rb.summarise(df)
        self.assertAlmostEqual(out["ratio_radiance_over_model_192"]["median"], 1.0)
        self.assertEqual(out["static_decision_link"]["labels_changed"], 0)


class GridAuditTests(unittest.TestCase):
    def test_audit_of_identical_values_changes_no_label(self):
        import itertools
        import radiance_grid_audit as rga
        rows = []
        for h, hr, mo, cl in itertools.product((0, 90), (9.0, 11.0), (1, 7), (0.15, 0.5)):
            v = 100.0 + 50.0 * hr + 40.0 * cl * 100 + (10.0 if mo == 7 else 0.0) + h
            rows.append({"view_heading_deg": h, "hour": hr, "month": mo, "cloud": cl, "model_medi_lx": v, "model_lux_vertical": 1000.0, "radiance_lux_vertical": 1000.0})
        out = rga.audit(pd.DataFrame(rows), thresholds=(250,))
        e = out["by_threshold"]["250"]
        self.assertEqual(e["labels_changed"], 0)
        self.assertAlmostEqual(e["medi_model"]["minority_share"], e["medi_radiance_scaled"]["minority_share"])


if __name__ == "__main__":
    unittest.main()
