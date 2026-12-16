import sys
import unittest
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import report_decision_stability as rds

FACTORS = ["view_heading_deg", "eye_height_m", "hour", "cloud_cover", "month", "blind_coverage", "action_spectrum"]


class ReportTests(unittest.TestCase):
    def grid(self, rule):
        rows = [dict(zip("abc", levels)) for levels in product([0, 1], repeat=3)]
        df = pd.DataFrame(rows); df["v"] = [rule(r) for r in rows]; return df

    def test_headline_definitions(self):
        h = rds.headline([100, 200, 300, 400], 250)
        self.assertAlmostEqual(h["pass_fraction"], 0.5); self.assertAlmostEqual(h["minority_share"], 0.5); self.assertAlmostEqual(h["pairwise_disagreement"], 0.5)
        h = rds.headline([100, 300, 300, 300], 250)
        self.assertAlmostEqual(h["pairwise_disagreement"], 2 * 0.75 * 0.25)

    def test_decisive_factor_has_unit_indices_and_zero_residual(self):
        df = self.grid(lambda r: 300.0 if r["a"] == 1 else 100.0)
        y = rds.label(df["v"], 250)
        idx = rds.variance_indices(df, y, ["a", "b", "c"])
        self.assertAlmostEqual(idx["a"]["first_order"], 1.0); self.assertAlmostEqual(idx["a"]["total_order"], 1.0)
        self.assertAlmostEqual(idx["b"]["first_order"], 0.0); self.assertAlmostEqual(idx["b"]["total_order"], 0.0)
        self.assertAlmostEqual(rds.declaration_summary(df, y, ["a"])["weighted_residual"], 0.0)
        self.assertGreater(rds.declaration_summary(df, y, ["b"])["weighted_residual"], 0.4)

    def test_interaction_is_visible_in_total_order_only(self):
        df = self.grid(lambda r: 300.0 if (r["a"] + r["b"]) % 2 == 1 else 100.0)       # exclusive-or of a and b
        y = rds.label(df["v"], 250)
        idx = rds.variance_indices(df, y, ["a", "b", "c"])
        self.assertAlmostEqual(idx["a"]["first_order"], 0.0); self.assertAlmostEqual(idx["a"]["total_order"], 1.0)
        self.assertEqual(rds.smallest_declaration(df, y, ["a", "b", "c"], 0.01)["size"], 2)

    def test_incomplete_grid_is_detected(self):
        df = self.grid(lambda r: 1.0).iloc[:-1]
        self.assertFalse(rds.is_complete_factorial(df, ["a", "b", "c"]))

    def test_study_grid_reproduces_published_headline(self):
        df = pd.read_csv(ROOT / "examples" / "example_static_grid.csv")
        rep = rds.report(df, "medi_lx", FACTORS, [250], declared=["view_heading_deg", "hour", "cloud_cover", "month", "blind_coverage"])
        e = rep["by_threshold"]["250"]
        self.assertAlmostEqual(e["minority_share"], 140 / 1152, places=6)
        self.assertAlmostEqual(e["pairwise_disagreement"], 0.2135, places=3)
        self.assertAlmostEqual(e["declaration"]["weighted_residual"], 6 / 1152, places=6)
        self.assertEqual(e["smallest_declaration_meeting_tolerance"]["size"], 5)
        self.assertAlmostEqual(e["sum_first_order"], 0.3909, places=3)


if __name__ == "__main__":
    unittest.main()
