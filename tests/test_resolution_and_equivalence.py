import sys
import unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import resolution_checks as rc
import equivalence_check as ec


class ResolutionRuleTests(unittest.TestCase):
    def test_converged_rule(self):
        self.assertTrue(rc.converged(100.0, 104.0))          # 4% change
        self.assertFalse(rc.converged(100.0, 110.0))         # 9% change
        self.assertTrue(rc.converged(0.0, 0.0))              # exact ties
        self.assertTrue(rc.converged(0.2, 0.9))              # below the 1 lx floor
        self.assertFalse(rc.converged(0.0, 50.0))
        self.assertFalse(rc.converged(5.0, -5.0))            # category flips

    def test_direction_sets_are_not_nested(self):
        self.assertFalse(rc.nestedness(128, 256)["nested"])
        self.assertTrue(rc.nestedness(128, 128)["nested"])


class EquivalenceSummaryTests(unittest.TestCase):
    def test_monotone_candidates_pass(self):
        steps = [[(0.0, 900.0, 0.2, 10.0), (0.5, 700.0, 0.2, 10.0), (1.0, 500.0, 0.2, 10.0)]]
        out = ec.summarise_candidates(steps, 0.38, 100.0)
        self.assertEqual(out["steps_with_medi_rising_in_coverage"], 0)
        self.assertEqual(out["steps_best_admissible_not_smallest"], 0)

    def test_rising_candidates_are_flagged(self):
        steps = [[(0.0, 200.0, 0.2, 10.0), (0.5, 260.0, 0.2, 10.0), (1.0, 210.0, 0.2, 10.0)]]
        out = ec.summarise_candidates(steps, 0.38, 100.0)
        self.assertEqual(out["steps_with_medi_rising_in_coverage"], 1)
        self.assertAlmostEqual(out["worst_relative_rise"], 0.3)
        self.assertEqual(out["steps_best_admissible_not_smallest"], 1)

    def test_inadmissible_states_are_ignored_for_the_best_state(self):
        steps = [[(0.0, 300.0, 0.5, 10.0), (0.5, 250.0, 0.2, 10.0), (1.0, 200.0, 0.2, 10.0)]]
        out = ec.summarise_candidates(steps, 0.38, 100.0)
        self.assertEqual(out["steps_best_admissible_not_smallest"], 0)


if __name__ == "__main__":
    unittest.main()
