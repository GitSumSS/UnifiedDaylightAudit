"""Lightweight tests for the integrated SpecDebt exact-search engine."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for package in ("streetlux", "shadeparadox", "specdebt"):
    sys.path.insert(0, str(ROOT / "source" / package))

from specdebt import Comparison, Specification, Threshold, run_study
from unified_experiment import categorical_comparison_audit


class UnifiedAuditTests(unittest.TestCase):
    def test_exact_search_resolves_xor_interaction(self):
        spec = Specification(name="xor regression test")
        spec.add("a", (0, 1), "Binary factor A in a known interaction test.")
        spec.add("b", (0, 1), "Binary factor B in a known interaction test.")
        result = run_study(
            lambda s: float(s["a"] != s["b"]),
            spec,
            Threshold(0.5, "ge", "XOR threshold"),
            "XOR test metric",
            "unitless",
        )
        debt = result.debt(0.0)
        self.assertEqual(result.mode, "full_factorial")
        self.assertEqual(debt["n_specifications"], 4)
        self.assertEqual(set(debt["minimum_declaration_set"]["set"]), {"a", "b"})
        self.assertAlmostEqual(debt["minimum_declaration_set"]["residual_flip_rate"], 0.0)


    def test_three_way_audit_preserves_ties(self):
        rows = [
            {"depth": "near", "seed": 0, "delta_medi_circadian_minus_glare_solar_lx": 1.0},
            {"depth": "near", "seed": 1, "delta_medi_circadian_minus_glare_solar_lx": 2.0},
            {"depth": "deep", "seed": 0, "delta_medi_circadian_minus_glare_solar_lx": 0.0},
            {"depth": "deep", "seed": 1, "delta_medi_circadian_minus_glare_solar_lx": 0.0},
        ]
        result = categorical_comparison_audit(["depth", "seed"], rows, tolerance=0.0)
        self.assertEqual(result["category_counts"], {"circadian_aware_higher": 2, "tie": 2})
        self.assertAlmostEqual(result["modal_category_disagreement"], 0.5)
        self.assertEqual(result["minimum_declaration_set"]["set"], ["depth"])
        self.assertEqual(result["minimum_declaration_set"]["residual_disagreement"], 0.0)

    def test_tolerance_validation_is_stable_for_simple_grid(self):
        spec = Specification(name="simple threshold test")
        spec.add("x", (0, 1), "Two simple measurement settings.")
        result = run_study(
            lambda s: float(s["x"]), spec,
            Threshold(0.5, "ge", "threshold"), "x", "unit",
        )
        debt = result.debt(0.0)
        self.assertEqual(debt["n_specifications"], 2)
        self.assertEqual(debt["minimum_declaration_set"]["set"], ["x"])


class PartialBlindGeometryTests(unittest.TestCase):
    def test_internal_partial_blind_geometry_check_passes(self):
        from unified_experiment import partial_blind_model_check
        result = partial_blind_model_check()
        self.assertEqual(result["status"], "passed")
        self.assertEqual(len(result["records"]), 5)
        self.assertEqual(result["physical_validation"], "not_performed")

    def test_seeds_are_not_specification_factors(self):
        from unified_experiment import _control_specification
        spec = _control_specification()
        self.assertEqual(spec.size, 48)
        self.assertNotIn("seed", [factor.name for factor in spec.factors])
        self.assertEqual(spec["n_directions"].domain, "numerical_method")


if __name__ == "__main__":
    unittest.main()
