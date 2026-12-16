import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for package in ("streetlux", "shadeparadox", "specdebt"):
    sys.path.insert(0, str(ROOT / "source" / package))
import evalglare_benchmark as eb

# Output of `evalglare -d` (evalglare 3.06, 180-degree fisheye) for one rendered state, shortened to the columns the parser reads.
SAMPLE = """warning: overriding image view by commandline argument
3 No pixels x-pos y-pos L_s Omega_s Posindx L_b L_t E_v Edir Max_Lum Sigma xdir ydir zdir Eglare Lveil_cie teta glare_zone r_contrast r_dgp
1 12595.000000 73.699250 203.418720 2980.896228 1.0887392930 2.893399 831.485739 1816.055054 6594.347529 3982.158001 73211.000000 56.010891 -0.679470 0.559035 -0.475185 1263.327520 4.026901 56.010891 0 0.128034 0.005602
2 1335.000000 161.250879 106.850190 16182.424298 0.1389858667 2.714667 831.485739 1816.055054 6594.347529 3982.158001 73211.000000 26.996666 0.116021 0.891033 0.438862 1924.260154 26.402407 26.996666 0 0.487302 0.021321
3 171.000000 204.787064 108.058308 62428.900384 0.0171377395 3.350177 831.485739 1816.055054 6594.347529 3982.158001 73211.000000 41.101094 0.523019 0.753551 0.398262 794.570327 4.703548 41.101094 0 0.571150 0.024989
dgp,av_lum,E_v,lum_backg,E_v_dir,dgi,ugr,vcp,cgi,lum_sources,omega_sources,Lveil,Lveil_cie,dgr,ugp,ugr_exp,dgi_mod,av_lum_pos,av_lum_pos2,med_lum,med_lum_pos,med_lum_pos2,ugp2: 0.571074 1816.055056 6594.347529 831.485739 3982.158001 23.182669 28.471256 1.796457 36.121578 5273.221136 1.244863 631.202881 35.132856 604.786316 0.925316 26.390362 23.786678 552.756317 35.540785 853.046875 209.441398 43.098681 0.662408
"""


class ParserTests(unittest.TestCase):
    def test_parser_reads_summary_and_source_table(self):
        summ, sources = eb.parse_evalglare(SAMPLE)
        self.assertAlmostEqual(summ["dgp"], 0.571074)
        self.assertAlmostEqual(summ["E_v"], 6594.347529)
        self.assertEqual(len(sources), 3)
        self.assertAlmostEqual(sources[1]["L_s"], 16182.424298)
        self.assertAlmostEqual(sources[2]["Posindx"], 3.350177)

    def test_dgp_formula_from_the_source_table_reproduces_evalglare(self):
        summ, sources = eb.parse_evalglare(SAMPLE)
        self.assertAlmostEqual(eb.dgp_from_sources(summ["E_v"], sources), summ["dgp"], delta=0.002)

    def test_parser_rejects_output_without_a_summary(self):
        with self.assertRaises(ValueError):
            eb.parse_evalglare("error: task position outside picture!! exit...")


class AgreementTests(unittest.TestCase):
    def test_classification_counts_and_kappa(self):
        proxy = [0.30, 0.40, 0.45, 0.20]
        reference = [0.31, 0.39, 0.30, 0.45]
        c = eb.classify(proxy, reference, 0.38)
        self.assertEqual((c["both_exceed"], c["proxy_only"], c["evalglare_only"], c["neither"]), (1, 1, 1, 1))
        self.assertAlmostEqual(c["agreement"], 0.5)
        self.assertAlmostEqual(eb.classify(reference, reference, 0.38)["cohen_kappa"], 1.0)

    def test_inclusive_threshold_counts_the_boundary_value(self):
        self.assertEqual(eb.classify([0.35], [0.35], 0.35, inclusive=True)["both_exceed"], 1)
        self.assertEqual(eb.classify([0.35], [0.35], 0.35, inclusive=False)["neither"], 1)

    def test_continuous_statistics_of_a_constant_offset(self):
        ref = np.linspace(0.2, 0.6, 21)
        out = eb.continuous(ref - 0.05, ref)
        self.assertAlmostEqual(out["median_proxy_minus_evalglare"], -0.05)
        self.assertAlmostEqual(out["pearson_r"], 1.0)
        self.assertAlmostEqual(out["spearman_rho"], 1.0)

    def test_compare_of_identical_runs_shows_no_difference(self):
        df = pd.DataFrame({"scene_id": ["a", "a"], "desk_depth_m": [2.5, 6.5], "view_case": ["w", "w"], "eg_dgp": [0.3, 0.4],
                           "eg_lux_vertical": [1000.0, 2000.0], "eg_dgp_image5": [0.3, 0.4], "eg_dgp_task5": [0.3, 0.4]})
        out = eb.compare_runs(df, df)
        self.assertEqual(out["eg_dgp"]["max_abs_difference"], 0.0)
        self.assertEqual(out["classification_changes"], {"0.35": 0, "0.38": 0})


class DecisionTests(unittest.TestCase):
    def test_smallest_admissible_coverage(self):
        cov = [0.0, 0.25, 0.5, 0.75, 1.0]
        self.assertEqual(eb.smallest_admissible(cov, [0.5, 0.4, 0.3, 0.2, 0.1], [0, 0, 0, 0, 0]), 0.5)
        self.assertEqual(eb.smallest_admissible(cov, [0.3, 0.3, 0.3, 0.3, 0.3], [200, 150, 90, 50, 10]), 0.5)   # the solar limit binds
        self.assertIsNone(eb.smallest_admissible(cov, [0.5] * 5, [0] * 5))
        self.assertEqual(eb.smallest_admissible(cov, [0.38, 0.5, 0.5, 0.5, 0.5], [100, 0, 0, 0, 0]), 0.0)    # limits are inclusive

    def _states(self, proxy_a, eg_a, proxy_b, eg_b):
        rows = []
        for case, proxy, eg in (("a", proxy_a, eg_a), ("b", proxy_b, eg_b)):
            for cov, p, e in zip((0.0, 0.25, 0.5, 0.75, 1.0), proxy, eg):
                rows.append({"orientation_deg": 90, "desk_depth_m": 2.5 if case == "a" else 6.5, "view_case": "window-facing", "month": 1, "hour": 10.0,
                             "cloud": 0.15, "coverage": cov, "model_solar_w_m2": 0.0, "proxy_256": p, "eg_dgp": e})
        return pd.DataFrame(rows)

    def test_replay_counts_cases_where_the_decision_differs(self):
        d = self._states([0.5, 0.4, 0.3, 0.2, 0.1], [0.5, 0.45, 0.4, 0.3, 0.2],      # case a: proxy stops at 50%, evalglare at 75%
                         [0.3, 0.2, 0.2, 0.2, 0.2], [0.3, 0.2, 0.2, 0.2, 0.2])        # case b: both stay open
        rep = eb.decision_replay(d)
        self.assertEqual(len(rep), 2)
        out = eb.summarise_decisions(rep)["all"]
        self.assertEqual((out["n_cases"], out["same_decision"], out["evalglare_closes_more"], out["evalglare_closes_less"]), (2, 1, 1, 0))
        self.assertAlmostEqual(out["mean_abs_coverage_difference"], 0.125)
        self.assertEqual(out["closing_from_open_both"], 1)

    def test_calibration_recovers_a_constant_offset(self):
        rng = np.random.default_rng(3)
        ref = rng.uniform(0.2, 0.6, 400)
        d = pd.DataFrame({"proxy_256": ref - 0.05, "eg_dgp": ref, "orientation_deg": rng.choice([90, 270], 400), "month": rng.choice([1, 7], 400),
                          "hour": rng.choice([10.0, 12.0, 15.0], 400)})
        out = eb.threshold_calibration(d, n_boot=50)
        self.assertAlmostEqual(out["threshold_max_kappa"], 0.33, delta=0.01)
        self.assertAlmostEqual(out["threshold_count_matched"], 0.33, delta=0.01)
        self.assertAlmostEqual(out["kappa_at_max"], 1.0, places=6)
        self.assertLess(out["kappa_at_0.38"], 1.0)

    def test_calibration_by_desk_separates_an_offset_that_exists_at_one_desk_only(self):
        rng = np.random.default_rng(5)
        n = 400
        ref = rng.uniform(0.2, 0.6, n)
        desk = np.where(np.arange(n) % 2 == 0, 2.5, 6.5)
        d = pd.DataFrame({"proxy_256": np.where(desk == 2.5, ref - 0.05, ref), "eg_dgp": ref, "desk_depth_m": desk, "view_case": "window-facing",
                          "orientation_deg": rng.choice([90, 270], n), "month": rng.choice([1, 7], n), "hour": rng.choice([10.0, 12.0, 15.0, 16.0], n)})
        out = eb.calibration_by_desk(d, n_boot=20)
        self.assertAlmostEqual(out["desk_2.5m"]["threshold_max_kappa"], 0.33, delta=0.01)
        self.assertAlmostEqual(out["desk_6.5m"]["threshold_max_kappa"], 0.38, delta=0.01)

    def test_calibration_reports_no_calibration_when_the_reference_never_exceeds(self):
        d = pd.DataFrame({"proxy_256": [0.2, 0.25, 0.3], "eg_dgp": [0.2, 0.25, 0.3], "orientation_deg": [90] * 3, "month": [1] * 3, "hour": [10.0, 12.0, 15.0]})
        self.assertIn("note", eb.threshold_calibration(d, n_boot=5))


class CaseSetTests(unittest.TestCase):
    def test_documented_case_set_sizes(self):
        dyn = eb.make_scenes("dynamic")
        self.assertEqual(len(dyn), 60)
        self.assertTrue(all(len(s["views"]) == 4 for s in dyn))
        self.assertEqual(sum(len(s["views"]) for s in dyn), 240)
        self.assertEqual(len({s["scene_id"] for s in dyn}), 60)

    def test_occupied_steps_follow_the_experiment_schedule(self):
        steps = eb.occupied_step_centres()
        self.assertEqual(len(steps), 15)
        self.assertAlmostEqual(steps[0], 9.25)
        self.assertAlmostEqual(steps[-1], 17.25)
        self.assertNotIn(13.25, [round(s, 2) for s in steps])
        self.assertEqual(len(eb.make_scenes("steps")), 2 * len(eb.STEP_SKY_STATES) * 15)

    def test_reversed_views_change_only_the_order(self):
        a, b = eb.make_scenes("dynamic")[0]["views"], eb.make_scenes("dynamic", reverse_views=True)[0]["views"]
        self.assertEqual([v[1] for v in a], [v[1] for v in b][::-1])

    def test_view_rooms_match_the_dynamic_experiment_geometry(self):
        import unified_experiment as ue
        for orientation in (90, 270):
            for depth in (2.5, 6.5):
                for view in ("window-facing", "back-wall-facing"):
                    room, _, heading = ue.scenario_room_and_days({"orientation_deg": orientation, "desk_depth_m": depth, "view_case": view, "cloud_profile": "seasonal"})
                    rk = eb.room_kwargs(orientation, depth, view)
                    self.assertEqual((rk["orientation_deg"], rk["desk_y_m"], rk["view_heading_deg"]), (float(orientation), float(depth), heading))
                    self.assertEqual((rk["window_head_m"], rk["window_sill_m"], rk["window_width_frac"], rk["eye_height_m"]),
                                     (room.window_head_m, room.window_sill_m, room.window_width_frac, room.eye_height_m))


if __name__ == "__main__":
    unittest.main()
