import sys
import unittest
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import declaration_diagnostics as dd

def grid(rule):
    rows = []
    for levels in product([0, 1], repeat=len(dd.FACTORS)):
        row = dict(zip(dd.FACTORS, levels)); row["medi_lx"] = rule(row); rows.append(row)
    return pd.DataFrame(rows)

class DeclarationDiagnosticsTests(unittest.TestCase):
    def test_residual_of_a_decisive_factor_is_zero(self):
        df = grid(lambda r: 300.0 if r["hour"] == 1 else 100.0)
        y = (df.medi_lx >= 250).astype(float).to_numpy()
        self.assertAlmostEqual(dd.subset_residual(df, y, ["hour"])[0], 0.0)
        self.assertGreater(dd.subset_residual(df, y, ["month"])[0], 0.4)

    def test_ties_are_counted_when_every_cell_is_majority_pass(self):
        # one failing setting in 128: every single-factor cell keeps a passing majority, so all seven tie
        df = grid(lambda r: 100.0 if all(v == 0 for v in r.values()) else 300.0)
        report = dd.tie_report(df, 250.0, 0.01)
        self.assertEqual(report[1]["n_subsets"], 7)
        self.assertEqual(report[1]["n_tied_at_minimum"], 7)

    def test_failures_in_one_cell_are_detected(self):
        df = grid(lambda r: 100.0 if (r["month"] == 0 and r["blind_coverage"] == 1) else 300.0)
        out = dd.failure_cells(df, [250])
        self.assertTrue(out["250"]["all_failures_in_one_month_blind_cell"])
        self.assertEqual(out["250"]["n_failing"], 32)

    def test_physical_grid_without_calibration_probe(self):
        rows=[]
        for levels in product([0,1],repeat=len(dd.FACTORS)):
            row=dict(zip(dd.FACTORS,levels))
            row["action_spectrum"]="cie_s026" if row["action_spectrum"]==0 else "analytic"
            row["medi_lx"]=300.0 if row["hour"]==1 else 100.0
            rows.append(row)
        df=pd.DataFrame(rows)
        rep=dd.physical_grid_report(df,thresholds=[250],tolerance=0.01)
        t=rep["by_threshold"]["250"]
        self.assertEqual(rep["n_settings"],64)
        self.assertEqual(t["minimum_size_with_zero_residual"],1)
        self.assertEqual(t["calibration_probe_label_flips"],0)

    def test_minimum_max_cell_residual_is_reported(self):
        df=grid(lambda r: 300.0 if r["hour"]==1 else 100.0)
        rep=dd.tie_report(df,250.0,0.01)
        self.assertAlmostEqual(rep[1]["minimum_max_cell_residual"],0.0)
        self.assertGreater(rep[0]["minimum_max_cell_residual"],0.4)

if __name__ == "__main__":
    unittest.main()
