#!/usr/bin/env python3
"""Run the unified ShadeParadox + SpecDebt daylight study.

Modes
-----
audit       : exact 1,152-setting static melanopic threshold audit only.
core        : static audit + 48-setting paired scenario/resolution grid, with seeds as replicates.
replication : static audit + original E1 and E3 experiments.
full        : core + original E1/E3 + expanded sensitivity suite.

All outputs are written to a new directory. Archived release baselines are not
modified. The synthetic benchmark-scoring case and the original E2 optimiser
ranking are not run as primary experiments.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"
for package in ("streetlux", "shadeparadox", "specdebt"):
    path = SOURCE / package
    if path.exists():
        sys.path.insert(0, str(path))

import numpy as np
from streetlux import photometry, spectra, self_check
from streetlux.reference_data import load_publication_references
from streetlux.jsonio import dumps
from specdebt import (Comparison, MELANOPIC_DECISION, Threshold, melanopic_metric,
                      melanopic_specification, run_study)

VERSION = "0.2.2-unified"


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps(value), encoding="utf-8")


def save_csv(path: Path, rows) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row.keys()))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list, tuple)) else v
                for k, v in row.items()
            })


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_official_references() -> dict:
    ref_dir = SOURCE / "reference_data"
    if not ref_dir.is_dir():
        raise FileNotFoundError(f"Bundled reference data missing: {ref_dir}")
    details = load_publication_references(ref_dir)
    state = spectra.provenance()
    missing = [key for key in ("official_action_spectra", "official_solar_spectrum")
               if not state.get(key, False)]
    if missing:
        raise RuntimeError(
            "Publication-grade spectral inputs did not load: " + ", ".join(missing)
        )
    return {**details, "reference_dir": str(ref_dir.relative_to(ROOT)),
            "spectral_provenance": state}


def run_audit(output: Path, directions: int, tolerance: float) -> dict:
    """Run the exact SpecDebt-style daylight grid on the bundled shared model."""
    print("[1/3] Running static melanopic specification audit ...", flush=True)
    spec = melanopic_specification()
    metric = melanopic_metric(
        orientation=270.0,
        depth=3.0,
        n_directions=directions,
        require_official_baseline=True,
    )
    result = run_study(
        metric,
        spec,
        MELANOPIC_DECISION,
        "melanopic EDI at the eye",
        "lx melanopic EDI",
        max_grid=20000,
        n_sample=4000,
        seed=0,
    )
    if result.mode != "full_factorial" or len(result.values) != spec.size:
        raise RuntimeError(
            f"Expected full-factorial audit ({spec.size}); got {result.mode}, {len(result.values)}"
        )
    if not np.isfinite(result.values).all():
        raise RuntimeError("Audit produced non-finite values")

    debt = result.debt(tolerance)
    out = output / "audit"
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "melanopic_audit_summary.json", debt)
    save_json(out / "specification_definition.json", spec.describe())
    save_csv(out / "melanopic_specifications.csv", (
        {"specification_id": i, **setting,
         "medi_lx": float(value),
         "decision_pass_250lx": bool(decision),
         "decision_label": "pass_250lx" if decision else "below_250lx"}
        for i, (setting, value, decision)
        in enumerate(zip(result.specs, result.values, result.decisions))
    ))
    save_csv(out / "declaration_sufficiency_curve.csv", result.sufficiency_curve(tolerance))

    av = debt.get("attribution_value", {})
    ad = debt.get("attribution_decision", {})
    flips = debt.get("decision_flip_by_factor", {})
    factor_rows = []
    factor_names = list(dict.fromkeys([*av.keys(), *ad.keys(), *flips.keys()]))
    for name in factor_names:
        factor_rows.append({"factor": name,
                            "first_order_value_index": av.get(name),
                            "first_order_decision_index": ad.get(name),
                            "decision_flip_range": flips.get(name)})
    save_csv(out / "factor_attribution.csv", factor_rows)

    print(f"      specifications: {len(result.values)} ({result.mode})", flush=True)
    print(f"      baseline minority share: {debt['flip_rate']:.4f}", flush=True)
    mds = debt["minimum_declaration_set"]
    print(f"      min declaration set at tolerance {tolerance:g}: {mds['set']}", flush=True)
    print(f"      residual disagreement: {mds['residual_flip_rate']:.4f}", flush=True)
    return {"summary": debt, "specification": spec.describe(),
            "n_specifications": int(len(result.values)), "mode": result.mode,
            "tolerance": tolerance, "directions": directions}


def _control_specification():
    """Return scenario and numerical-method factors; stochastic seeds are replicates, not factors."""
    from specdebt import Specification
    spec = Specification(name="Dynamic shading-control scenario and numerical-resolution grid")
    spec.add("orientation_deg", (90, 270),
             "East- and west-facing façade scenarios within the declared office model.",
             domain="physical_scenario")
    spec.add("desk_depth_m", (2.5, 6.5),
             "Near-window and deeper desk positions used as explicit geometry scenarios.",
             domain="physical_scenario")
    spec.add("view_case", ("window-facing", "back-wall-facing"),
             "Two explicit world-heading cases; heading is resolved relative to façade orientation.",
             domain="view_scenario")
    spec.add("cloud_profile", ("seasonal", "uniform_moderate", "uniform_overcast"),
             "Three declared cloud profiles: Jan/Jul seasonal contrast, or equal moderate/overcast fractions on both dates.",
             domain="environment_scenario")
    spec.add("n_directions", (128, 256),
             "Two directional quadrature resolutions; paired as a numerical-method sensitivity comparison.",
             domain="numerical_method")
    return spec


def partial_blind_model_check():
    """Check the internal partial-blind equations; not a physical validation.

    This check validates implementation identities for the declared roller shade:
    the uncovered fraction remains specular, the covered fraction uses the shade's
    declared openness and diffuse-transmission parameters, and the shade edge moves
    linearly from the head to the sill. It cannot prove that these assumptions match
    a real product or that the reduced optical model matches Radiance/measurements.
    """
    from shadeparadox.optics import Room, SHADES
    import math
    import numpy as np

    room = Room(window_sill_m=0.8, window_head_m=2.7)
    shade = SHADES["roller_dark"]
    coverages = (0.0, 0.25, 0.5, 0.75, 1.0)
    records = []
    previous_spec = float("inf")
    previous_diff = -float("inf")
    previous_edge = float("inf")
    for c in coverages:
        f_spec, f_diff, tau = shade.transmission(c, 0.0)
        expected_spec = (1.0 - c) + c * shade.openness
        expected_diff = c * shade.diffuse_transmittance
        expected_edge = room.window_head_m - c * (room.window_head_m - room.window_sill_m)
        actual_edge = shade.covered_band(room, c)
        checks = {
            "specular_fraction_identity": math.isclose(f_spec, expected_spec, rel_tol=0.0, abs_tol=1e-12),
            "diffuse_fraction_identity": math.isclose(f_diff, expected_diff, rel_tol=0.0, abs_tol=1e-12),
            "shade_edge_identity": math.isclose(actual_edge, expected_edge, rel_tol=0.0, abs_tol=1e-12),
            "spectrum_finite": bool(np.isfinite(tau).all()),
            "fractions_nonnegative": bool(f_spec >= 0.0 and f_diff >= 0.0),
            "specular_nonincreasing": bool(f_spec <= previous_spec + 1e-12),
            "diffuse_nondecreasing": bool(f_diff >= previous_diff - 1e-12),
            "edge_moves_downward": bool(actual_edge <= previous_edge + 1e-12),
        }
        records.append({"coverage": c, "specular_fraction": float(f_spec),
                        "diffuse_fraction": float(f_diff), "shade_edge_height_m": float(actual_edge),
                        "checks": checks, "passed": all(checks.values())})
        previous_spec, previous_diff, previous_edge = f_spec, f_diff, actual_edge
    passed = all(r["passed"] for r in records)
    return {
        "status": "passed" if passed else "failed",
        "check_type": "internal_equation_and_geometry_sanity_check",
        "coverage_levels": list(coverages),
        "shade": shade.key,
        "room_window_sill_m": room.window_sill_m,
        "room_window_head_m": room.window_head_m,
        "records": records,
        "physical_validation": "not_performed",
        "interpretation": "Checks the code's declared partial-blind equations and edge geometry only. It is not an independent-renderer comparison or empirical validation.",
    }


def categorical_comparison_audit(factor_names, rows, tolerance=0.01, tie_epsilon_lx=1e-9):
    """Exact three-category declaration audit for controller comparisons.

    Unlike a strict binary A>B decision, this retains A wins, B wins and ties
    as three different outcomes. Residual disagreement in a cell is one minus
    the share of its modal category. This is a categorical extension used for
    interpretation; the existing SpecDebt binary audits are also retained.
    """
    import itertools
    from collections import Counter

    n = len(rows)
    if n == 0:
        raise ValueError("No rows for categorical audit")
    categories = []
    for row in rows:
        delta = float(row["delta_medi_circadian_minus_glare_solar_lx"])
        if delta > tie_epsilon_lx:
            categories.append("circadian_aware_higher")
        elif delta < -tie_epsilon_lx:
            categories.append("glare_or_solar_higher")
        else:
            categories.append("tie")
    overall = Counter(categories)
    proportions = {k: v / n for k, v in sorted(overall.items())}

    def grouped_residual(declared):
        groups = {}
        for row, cat in zip(rows, categories):
            key = tuple(str(row[name]) for name in declared)
            groups.setdefault(key, []).append(cat)
        total = 0.0
        cell_residuals = []
        mixed = 0
        for cats in groups.values():
            counts = Counter(cats)
            residual = 1.0 - max(counts.values()) / len(cats)
            total += len(cats) / n * residual
            cell_residuals.append(residual)
            mixed += int(len(counts) > 1)
        return {"residual_disagreement": float(total),
                "max_cell_residual": float(max(cell_residuals, default=0.0)),
                "mixed_cells": int(mixed), "n_cells": len(groups)}

    base = grouped_residual(())
    names = list(factor_names)
    curve = []
    minimum_set = None
    for k in range(len(names) + 1):
        best_names = None
        best_stats = None
        for combo in itertools.combinations(names, k):
            stats = grouped_residual(combo)
            rank = (round(stats["residual_disagreement"], 14), combo)
            if best_names is None or rank < (round(best_stats["residual_disagreement"], 14), best_names):
                best_names, best_stats = combo, stats
        curve.append({"n_declared": k, "declared_set": list(best_names), **best_stats})
        if minimum_set is None and best_stats["residual_disagreement"] <= tolerance:
            minimum_set = {"set": list(best_names), **best_stats,
                           "search": "exhaustive", "tolerance": tolerance}
    if minimum_set is None:
        raise RuntimeError("Categorical declaration search failed; declaring all factors should resolve all cells")

    factor_summary = []
    for name in names:
        levels = {}
        for row, cat in zip(rows, categories):
            levels.setdefault(str(row[name]), []).append(cat)
        level_summary = {}
        for level, cats in sorted(levels.items()):
            c = Counter(cats)
            level_summary[level] = {"n": len(cats), "proportions": {k: v/len(cats) for k, v in sorted(c.items())},
                                    "modal_disagreement": 1 - max(c.values())/len(cats)}
        factor_summary.append({"factor": name, "by_level": level_summary,
                               "level_modal_disagreement_range": max(v["modal_disagreement"] for v in level_summary.values())
                               - min(v["modal_disagreement"] for v in level_summary.values())})

    entropy = -sum(p * np.log2(p) for p in proportions.values() if p > 0)
    pairwise = 1.0 - sum(p*p for p in proportions.values())
    return {"decision_type": "three_way_categorical_controller_comparison",
            "category_rule": {"positive_delta": "circadian_aware_higher",
                              "negative_delta": "glare_or_solar_higher",
                              "absolute_delta_at_most_tie_epsilon": "tie",
                              "tie_epsilon_lx": tie_epsilon_lx},
            "n_specifications": n,
            "category_counts": dict(sorted(overall.items())),
            "category_proportions": proportions,
            "modal_category_disagreement": base["residual_disagreement"],
            "pairwise_category_disagreement": float(pairwise),
            "category_entropy_bits": float(entropy),
            "minimum_declaration_set": minimum_set,
            "sufficiency_curve": curve,
            "factor_summary": factor_summary,
            "interpretation_note": "This three-way audit retains ties separately; it must not be described as a binary rank-reversal rate."}


CLOUD_PROFILES = {
    "seasonal": {"dry_winter": 0.15, "monsoon": 0.80},
    "uniform_moderate": {"dry_winter": 0.30, "monsoon": 0.30},
    "uniform_overcast": {"dry_winter": 0.80, "monsoon": 0.80},
}


def scenario_room_and_days(setting):
    """Room, two representative days and world view heading for one physical scenario.

    `setting` needs orientation_deg, desk_depth_m, view_case and cloud_profile. The experiment and the
    audit scripts (equivalence_check.py, resolution_checks.py) all build scenarios here, so they cannot drift apart.
    """
    from shadeparadox.optics import Room
    from shadeparadox.sim import REPRESENTATIVE_DAYS
    orientation = float(setting["orientation_deg"])
    heading = (orientation if setting["view_case"] == "window-facing"
               else (orientation + 180.0) % 360.0)
    room = Room(
        name=f"unified_{int(orientation)}deg_{setting['desk_depth_m']}m_{setting['view_case']}",
        orientation_deg=orientation,
        desk_y_m=float(setting["desk_depth_m"]),
        window_head_m=2.7,
        window_sill_m=0.8,
        window_width_frac=0.85,
        eye_height_m=1.2,
        view_heading_deg=heading,
    )
    profile = CLOUD_PROFILES[setting["cloud_profile"]]
    reference_by_key = {d["key"]: d for d in REPRESENTATIVE_DAYS}
    days = [{**reference_by_key[k], "cloud": float(profile[k]), "weight": 1.0} for k in ("dry_winter", "monsoon")]
    return room, days, heading


def run_integrated_control_grid(output: Path, tolerance: float, behavior_replicates: int = 5) -> dict:
    """Run paired scenarios with behaviour seeds treated as within-scenario replicates.

    The specification grid contains physical scenarios and numerical resolution only.
    Each grid point is simulated with multiple matched behaviour seeds. The main
    declaration audit uses the seed-averaged outcome at each grid point; seed-level
    variability is exported separately, so a random seed is never treated as a
    reporting declaration factor.
    """
    from collections import Counter
    from shadeparadox.behaviour import ControllerParams, controller
    from shadeparadox.optics import SHADES
    from shadeparadox.sim import run

    if behavior_replicates < 2:
        raise ValueError("behavior_replicates must be at least 2")
    print(f"[2/3] Running the unified 48-setting paired controller grid with {behavior_replicates} behaviour replicates ...", flush=True)
    outdir = output / "unified_control_grid"
    outdir.mkdir(parents=True, exist_ok=True)
    spec = _control_specification()
    if spec.size != 48:
        raise RuntimeError(f"Expected 48 unified scenario/resolution settings, got {spec.size}")

    controller_keys = ("thermal_and_glare", "circadian_aware")
    names = [f.name for f in spec.factors]
    seed_ids = tuple(range(behavior_replicates))
    cache = {}
    flat_rows = []
    seed_level_rows = []
    started = time.time()

    def key_for(setting):
        return tuple(setting[n] for n in names)

    def decision_category(delta):
        eps = 1e-9
        if delta > eps:
            return "circadian_aware_higher"
        if delta < -eps:
            return "glare_or_solar_higher"
        return "tie"

    def paired_metrics(setting):
        key = key_for(setting)
        if key in cache:
            return cache[key]

        room, days, heading = scenario_room_and_days(setting)

        by_controller = {ck: [] for ck in controller_keys}
        this_seed_rows = []
        try:
            for seed in seed_ids:
                seed_metrics = {}
                for controller_key in controller_keys:
                    sim = run(
                        room,
                        lambda sd, ck=controller_key: controller(ck, ControllerParams(), sd),
                        SHADES["roller_dark"],
                        days=days,
                        n_directions=int(setting["n_directions"]),
                        dt_h=0.5,
                        seed=seed,
                    )
                    agg = sim.aggregates()
                    values = {k: float(agg[k]) for k in (
                        "medi_mean", "frac_medi_above_250", "frac_dgp_above_035",
                        "mean_coverage", "electric_kwh", "mean_workplane_lux",
                    )}
                    by_controller[controller_key].append(values)
                    seed_metrics[controller_key] = values
                a_seed = seed_metrics["circadian_aware"]
                b_seed = seed_metrics["thermal_and_glare"]
                delta_seed = a_seed["medi_mean"] - b_seed["medi_mean"]
                seed_row = {
                    **setting,
                    "seed": seed,
                    "view_heading_world_deg": heading,
                    "date_profile": setting["cloud_profile"],
                    "n_representative_days": 2,
                    "dt_h": 0.5,
                    "medi_circadian_aware_lx": a_seed["medi_mean"],
                    "medi_glare_solar_lx": b_seed["medi_mean"],
                    "delta_medi_circadian_minus_glare_solar_lx": delta_seed,
                    "comparison_category": decision_category(delta_seed),
                }
                for metric_name, value in a_seed.items():
                    seed_row[f"{metric_name}_circadian_aware"] = value
                for metric_name, value in b_seed.items():
                    seed_row[f"{metric_name}_glare_solar"] = value
                seed_level_rows.append(seed_row)
                this_seed_rows.append(seed_row)
        except Exception as exc:
            save_csv(outdir / "scenario_grid_checkpoint.csv", flat_rows)
            save_csv(outdir / "seed_level_checkpoint.csv", seed_level_rows)
            save_json(outdir / "failed_specification.json", {
                "setting": setting, "exception_type": type(exc).__name__, "message": str(exc),
                "completed_specifications": len(cache), "completed_seed_rows": len(seed_level_rows),
            })
            raise RuntimeError(f"Unified simulation failed at setting {setting}") from exc

        aggregated = {}
        for controller_key, seed_values in by_controller.items():
            aggregated[controller_key] = {}
            for metric_name in seed_values[0]:
                vals = np.asarray([x[metric_name] for x in seed_values], dtype=float)
                aggregated[controller_key][metric_name] = float(vals.mean())
                aggregated[controller_key][metric_name + "_sd_across_seeds"] = float(vals.std(ddof=1))
                aggregated[controller_key][metric_name + "_min_across_seeds"] = float(vals.min())
                aggregated[controller_key][metric_name + "_max_across_seeds"] = float(vals.max())

        a = aggregated["circadian_aware"]
        b = aggregated["thermal_and_glare"]
        seed_deltas = np.asarray([r["delta_medi_circadian_minus_glare_solar_lx"] for r in this_seed_rows], dtype=float)
        seed_categories = Counter(r["comparison_category"] for r in this_seed_rows)
        row = {
            **setting,
            "view_heading_world_deg": heading,
            "date_profile": setting["cloud_profile"],
            "n_representative_days": 2,
            "dt_h": 0.5,
            "behavior_replicates": behavior_replicates,
            "seed_ids": list(seed_ids),
            "medi_circadian_aware_lx": a["medi_mean"],
            "medi_glare_solar_lx": b["medi_mean"],
            "delta_medi_circadian_minus_glare_solar_lx": a["medi_mean"] - b["medi_mean"],
            "delta_medi_sd_across_seeds_lx": float(seed_deltas.std(ddof=1)),
            "delta_medi_min_across_seeds_lx": float(seed_deltas.min()),
            "delta_medi_max_across_seeds_lx": float(seed_deltas.max()),
            "seed_level_circadian_wins": int(seed_categories["circadian_aware_higher"]),
            "seed_level_ties": int(seed_categories["tie"]),
            "seed_level_glare_solar_wins": int(seed_categories["glare_or_solar_higher"]),
            "circadian_aware_higher_medi": bool(a["medi_mean"] > b["medi_mean"]),
            "frac_medi_above_250_circadian_aware": a["frac_medi_above_250"],
            "frac_medi_above_250_glare_solar": b["frac_medi_above_250"],
            "frac_dgp_above_035_circadian_aware": a["frac_dgp_above_035"],
            "frac_dgp_above_035_glare_solar": b["frac_dgp_above_035"],
            "mean_coverage_circadian_aware": a["mean_coverage"],
            "mean_coverage_glare_solar": b["mean_coverage"],
            "electric_kwh_circadian_aware": a["electric_kwh"],
            "electric_kwh_glare_solar": b["electric_kwh"],
            "mean_workplane_lux_circadian_aware": a["mean_workplane_lux"],
            "mean_workplane_lux_glare_solar": b["mean_workplane_lux"],
        }
        for metric_name in by_controller["circadian_aware"][0]:
            row[f"{metric_name}_sd_circadian_aware"] = a[metric_name + "_sd_across_seeds"]
            row[f"{metric_name}_sd_glare_solar"] = b[metric_name + "_sd_across_seeds"]
        flat_rows.append(row)
        cache[key] = {"aggregated": aggregated, "seed_rows": this_seed_rows}

        completed = len(cache)
        if completed % 4 == 0 or completed == spec.size:
            save_csv(outdir / "scenario_grid_checkpoint.csv", flat_rows)
            save_csv(outdir / "seed_level_checkpoint.csv", seed_level_rows)
            elapsed = time.time() - started
            print(f"      completed {completed}/{spec.size} specifications; {len(seed_level_rows)} seed rows ({elapsed:.1f} s)", flush=True)
        return cache[key]

    def metric_for(s, controller_key, metric):
        return paired_metrics(s)["aggregated"][controller_key][metric]

    comparison = run_study(
        lambda s: metric_for(s, "circadian_aware", "medi_mean")
                  - metric_for(s, "thermal_and_glare", "medi_mean"),
        spec,
        Comparison("Circadian-aware controller has strictly higher seed-averaged mean mEDI than glare-or-solar controller"),
        "Seed-averaged mEDI difference: circadian-aware minus glare-or-solar",
        "lx melanopic EDI",
        max_grid=1000,
        n_sample=1000,
        seed=0,
    )
    threshold_circadian = run_study(
        lambda s: metric_for(s, "circadian_aware", "frac_medi_above_250"),
        spec,
        Threshold(0.95, "ge", "At least 95% of occupied steps at or above 250 lx (exploratory)"),
        "Circadian-aware seed-averaged occupied-time fraction at or above 250 lx",
        "fraction of occupied half-hour steps",
        max_grid=1000,
        n_sample=1000,
        seed=0,
    )
    threshold_glare = run_study(
        lambda s: metric_for(s, "thermal_and_glare", "frac_medi_above_250"),
        spec,
        Threshold(0.95, "ge", "At least 95% of occupied steps at or above 250 lx (exploratory)"),
        "Glare-or-solar seed-averaged occupied-time fraction at or above 250 lx",
        "fraction of occupied half-hour steps",
        max_grid=1000,
        n_sample=1000,
        seed=0,
    )
    if any(r.mode != "full_factorial" for r in (comparison, threshold_circadian, threshold_glare)):
        raise RuntimeError("Unified control grid unexpectedly sampled rather than enumerated")
    comp_debt = comparison.debt(tolerance)
    circadian_debt = threshold_circadian.debt(tolerance)
    glare_debt = threshold_glare.debt(tolerance)
    categorical_debt = categorical_comparison_audit(
        names, flat_rows, tolerance=tolerance, tie_epsilon_lx=1e-9)

    # Paired angular-resolution contrast within each physical/environmental scenario.
    physical_keys = ["orientation_deg", "desk_depth_m", "view_case", "cloud_profile"]
    groups = {}
    for row in flat_rows:
        key = tuple(row[k] for k in physical_keys)
        groups.setdefault(key, {})[int(row["n_directions"])] = row
    resolution_rows = []
    for key, variants in sorted(groups.items(), key=lambda kv: tuple(map(str, kv[0]))):
        if 128 not in variants or 256 not in variants:
            raise RuntimeError(f"Missing paired 128/256 direction results for scenario {key}")
        lo, hi = variants[128], variants[256]
        cat_lo = decision_category(lo["delta_medi_circadian_minus_glare_solar_lx"])
        cat_hi = decision_category(hi["delta_medi_circadian_minus_glare_solar_lx"])
        resolution_rows.append({
            **dict(zip(physical_keys, key)),
            "n_directions_low": 128, "n_directions_high": 256,
            "delta_medi_128_lx": lo["delta_medi_circadian_minus_glare_solar_lx"],
            "delta_medi_256_lx": hi["delta_medi_circadian_minus_glare_solar_lx"],
            "change_in_controller_delta_256_minus_128_lx": hi["delta_medi_circadian_minus_glare_solar_lx"] - lo["delta_medi_circadian_minus_glare_solar_lx"],
            "abs_change_in_controller_delta_lx": abs(hi["delta_medi_circadian_minus_glare_solar_lx"] - lo["delta_medi_circadian_minus_glare_solar_lx"]),
            "decision_category_128": cat_lo,
            "decision_category_256": cat_hi,
            "decision_category_changed": cat_lo != cat_hi,
        })
    resolution_changes = [r["abs_change_in_controller_delta_lx"] for r in resolution_rows]
    resolution_summary = {
        "n_paired_physical_environmental_scenarios": len(resolution_rows),
        "n_category_changes_between_128_and_256": sum(bool(r["decision_category_changed"]) for r in resolution_rows),
        "category_change_fraction": float(np.mean([r["decision_category_changed"] for r in resolution_rows])) if resolution_rows else 0.0,
        "mean_absolute_change_in_controller_delta_lx": float(np.mean(resolution_changes)) if resolution_changes else 0.0,
        "median_absolute_change_in_controller_delta_lx": float(np.median(resolution_changes)) if resolution_changes else 0.0,
        "maximum_absolute_change_in_controller_delta_lx": float(np.max(resolution_changes)) if resolution_changes else 0.0,
        "interpretation": "Paired quadrature-resolution sensitivity over the declared scenarios; not validation against an independent renderer.",
    }

    expected_seed_rows = spec.size * behavior_replicates
    if (len(flat_rows) != spec.size or len(seed_level_rows) != expected_seed_rows
            or len(resolution_rows) != 24
            or not np.isfinite(comparison.values).all()
            or not np.isfinite(threshold_circadian.values).all()
            or not np.isfinite(threshold_glare.values).all()):
        raise RuntimeError(
            "Unified control grid is incomplete: expected "
            f"{spec.size} specifications, {expected_seed_rows} seed rows, and 24 resolution pairs; "
            f"got {len(flat_rows)}, {len(seed_level_rows)}, and {len(resolution_rows)}"
        )
    for row in seed_level_rows:
        for key in ("medi_circadian_aware_lx", "medi_glare_solar_lx",
                    "delta_medi_circadian_minus_glare_solar_lx"):
            if not np.isfinite(float(row[key])):
                raise RuntimeError(f"Non-finite seed-level value in {key}: {row}")

    seed_category_counts = Counter(r["comparison_category"] for r in seed_level_rows)
    seed_deltas = np.asarray([r["delta_medi_circadian_minus_glare_solar_lx"] for r in seed_level_rows], dtype=float)
    seed_sensitivity = {
        "n_seed_level_paired_comparisons": len(seed_level_rows),
        "behavior_seed_ids": list(seed_ids),
        "category_counts": dict(sorted(seed_category_counts.items())),
        "mean_delta_medi_lx": float(seed_deltas.mean()),
        "sd_delta_medi_lx": float(seed_deltas.std(ddof=1)),
        "min_delta_medi_lx": float(seed_deltas.min()),
        "max_delta_medi_lx": float(seed_deltas.max()),
        "interpretation": "Seed-level matched comparisons are stochastic replicates. They are not independent physical scenarios and are not counted as declaration factors.",
    }

    save_csv(outdir / "unified_scenario_grid.csv", flat_rows)
    save_csv(outdir / "unified_seed_level_results.csv", seed_level_rows)
    save_csv(outdir / "numerical_resolution_sensitivity.csv", resolution_rows)
    save_json(outdir / "numerical_resolution_sensitivity_summary.json", resolution_summary)
    save_json(outdir / "behavior_seed_sensitivity_summary.json", seed_sensitivity)
    save_json(outdir / "controller_comparison_binary_secondary_audit.json", comp_debt)
    save_json(outdir / "controller_comparison_three_way_primary_audit.json", categorical_debt)
    save_json(outdir / "circadian_occupied_time_audit.json", circadian_debt)
    save_json(outdir / "glare_solar_occupied_time_audit.json", glare_debt)
    save_json(outdir / "specification_definition.json", spec.describe())
    save_csv(outdir / "controller_comparison_binary_declaration_curve.csv", comparison.sufficiency_curve(tolerance))
    save_csv(outdir / "controller_comparison_three_way_declaration_curve.csv", categorical_debt["sufficiency_curve"])
    save_csv(outdir / "circadian_occupied_time_declaration_curve.csv", threshold_circadian.sufficiency_curve(tolerance))
    save_csv(outdir / "glare_solar_occupied_time_declaration_curve.csv", threshold_glare.sufficiency_curve(tolerance))

    attr_rows = []
    for tag, debt in (("controller_ranking_binary_secondary", comp_debt),
                      ("circadian_95pct_occupied_time", circadian_debt),
                      ("glare_solar_95pct_occupied_time", glare_debt)):
        av, ad, flips = (debt.get("attribution_value", {}),
                         debt.get("attribution_decision", {}),
                         debt.get("decision_flip_by_factor", {}))
        for factor in names:
            attr_rows.append({"audit": tag, "factor": factor,
                              "domain": spec[factor].domain,
                              "first_order_value_index": av.get(factor),
                              "first_order_decision_index": ad.get(factor),
                              "decision_flip_range": flips.get(factor)})
    save_csv(outdir / "factor_attribution_binary_audits.csv", attr_rows)
    save_csv(outdir / "factor_attribution_three_way_audit.csv", categorical_debt["factor_summary"])

    result = {
        "n_specifications": len(flat_rows),
        "n_physical_environmental_scenarios_per_resolution": 24,
        "n_behavior_replicates_per_specification": behavior_replicates,
        "behavior_seed_ids": list(seed_ids),
        "n_controller_runs": len(flat_rows) * behavior_replicates * 2,
        "n_representative_dates_per_run": 2,
        "time_step_h": 0.5,
        "specification": spec.describe(),
        "controller_comparison_binary_secondary": comp_debt,
        "controller_comparison_three_way_primary": categorical_debt,
        "circadian_occupied_time_audit": circadian_debt,
        "glare_solar_occupied_time_audit": glare_debt,
        "numerical_resolution_sensitivity": resolution_summary,
        "behavior_seed_sensitivity": seed_sensitivity,
        "declaration_set_interpretation": "Minimum sets condition the simulated decision on selected scenario/method factors in this finite grid. Physical scenario factors are not automatically reporting errors or epistemic uncertainty.",
        "wall_clock_s": round(time.time() - started, 2),
    }
    save_json(outdir / "unified_control_grid_summary.json", result)
    print("      unified controller audit complete", flush=True)
    return result


def run_core_experiments(output: Path, sim_directions: int) -> dict:
    """Run ShadeParadox E1 + E3, omitting the unidentifiable default E2 ranking."""
    from shadeparadox.experiment import e1_behaviour, e3_view_direction
    from shadeparadox import tables

    print("[2/3] Running ShadeParadox E1 blind-operation experiment ...", flush=True)
    e1 = e1_behaviour(
        orientations=(0, 90, 180, 270),
        depths=(2.5, 4.5, 6.5),
        n_directions=sim_directions,
        dt_h=0.5,
        seeds=(0, 1, 2, 3, 4),
    )
    save_json(output / "shadeparadox" / "e1_blind_operation.json", e1)
    save_csv(output / "shadeparadox" / "table_blind_operation.csv", tables.table2(e1))
    save_csv(output / "shadeparadox" / "e1_cell_retention.csv", tables.cell_retention(e1))
    save_csv(output / "shadeparadox" / "e1_per_seed.csv", (
        {"orientation_deg": r["orientation_deg"],
         "depth_m": r["depth_m"], "controller": r["controller"], **v}
        for r in e1["rows"] for v in r["per_seed"]
    ))
    print("      E1 complete", flush=True)

    print("[3/3] Running ShadeParadox E3 viewing-direction experiment ...", flush=True)
    e3 = e3_view_direction(
        orientation=270,
        depth=2.5,
        n_headings=12,
        n_directions=sim_directions,
        dt_h=0.5,
        seeds=(0, 1, 2, 3, 4),
    )
    save_json(output / "shadeparadox" / "e3_view_direction.json", e3)
    save_csv(output / "shadeparadox" / "table_view_direction.csv", tables.table3(e3))
    save_csv(output / "shadeparadox" / "e3_headings.csv", (
        {"controller": r["controller"], **v}
        for r in e3["rows"] for v in r["values"]
    ))
    print("      E3 complete", flush=True)
    return {"e1": e1, "e3": e3,
            "sim_directions": sim_directions,
            "e1_run_count": sum(len(r["per_seed"]) for r in e1["rows"]),
            "e3_run_count": sum(len(r["values"]) * len(e3["seeds"]) for r in e3["rows"])}


def run_expanded_sensitivity(output: Path, e1: dict) -> dict:
    """Run the archived sensitivity suite on the integrated ShadeParadox model."""
    from shadeparadox.sensitivity import run_all
    print("Running expanded sensitivity suite (this is the longest mode) ...", flush=True)
    sens = run_all(e1=e1, quick=False)
    save_json(output / "shadeparadox" / "expanded_sensitivity.json", sens)
    return sens


def validate_outputs(output: Path, mode: str, audit: dict, control_grid: dict | None,
                     legacy_core: dict | None, sensitivity: dict | None, refs: dict,
                     tolerance: float, audit_directions: int, sim_directions: int) -> dict:
    audit_summary = audit["summary"]
    assert audit["n_specifications"] == 1152, (
        f"The expected static audit grid has 1152 settings, got {audit['n_specifications']}"
    )
    assert audit_summary["counters"]["evaluation_failures"] == 0
    status = {
        "package_version": VERSION,
        "run_mode": mode,
        "status": "completed",
        "checks": {
            "partial_blind_internal_geometry_check_passed": bool(
                json.loads((output / "model_checks" / "partial_blind_geometry_sanity.json").read_text(encoding="utf-8")).get("status") == "passed"
            ),
            "official_action_spectra_loaded": bool(refs["spectral_provenance"]["official_action_spectra"]),
            "official_solar_spectrum_loaded": bool(refs["spectral_provenance"]["official_solar_spectrum"]),
            "static_audit_is_full_factorial": audit["mode"] == "full_factorial",
            "static_audit_grid_size_is_1152": audit["n_specifications"] == 1152,
            "static_audit_evaluation_failures_zero": True,
            "unified_grid_complete": bool(
                control_grid is None or (
                    control_grid["n_specifications"] == 48
                    and control_grid["n_controller_runs"] == 48 * control_grid["n_behavior_replicates_per_specification"] * 2
                    and control_grid["numerical_resolution_sensitivity"]["n_paired_physical_environmental_scenarios"] == 24
                )
            ),
        },
        "static_audit": {"n_specifications": audit["n_specifications"],
                         "tolerance": tolerance,
                         "directions": audit_directions,
                         "baseline_flip_rate": audit_summary["flip_rate"],
                         "minimum_declaration_set": audit_summary["minimum_declaration_set"]},
        "reference_inputs": refs,
        "model_checks": {
            "partial_blind_internal_geometry": json.loads(
                (output / "model_checks" / "partial_blind_geometry_sanity.json").read_text(encoding="utf-8")
            )
        },
        "spectral_self_check": self_check(),
        "k_mel_calibration": photometry.calibration(),
        "spectral_biases_documented_by_model": spectra.active_biases(),
        "scientific_cautions": [
            "The 250 lx threshold is exploratory and is not a certification result.",
            "Uniform grid weights define the analysis; they are not empirical probabilities.",
            "The static 1,152-setting audit is one eye-level snapshot per specification; the unified grid is a two-date control simulation.",
            "The analytic action-spectrum level is a legacy scalar calibration perturbation, not a second measured action spectrum.",
            "Scenario factors include real physical conditions and should not all be described as reporting errors.",
            "Behaviour seeds are treated as within-specification stochastic replicates, not declaration factors.",
            "The partial-blind check validates implementation equations and geometry only; it is not an independent renderer or physical validation.",
            "Software repeatability does not substitute for physical validation or external-renderer comparison.",
            "The synthetic benchmark-scoring and original E2 optimizer-ranking experiments are not primary analyses.",
        ],
    }
    if control_grid:
        status["unified_control_grid"] = {
            "n_specifications": control_grid["n_specifications"],
            "n_controller_runs": control_grid["n_controller_runs"],
            "wall_clock_s": control_grid["wall_clock_s"],
            "controller_comparison_modal_category_disagreement": control_grid["controller_comparison_three_way_primary"]["modal_category_disagreement"],
            "controller_comparison_three_way_counts": control_grid["controller_comparison_three_way_primary"]["category_counts"],
            "controller_comparison_minimum_declarations": control_grid["controller_comparison_three_way_primary"]["minimum_declaration_set"],
            "circadian_occupied_time_minority_share": control_grid["circadian_occupied_time_audit"]["flip_rate"],
            "circadian_occupied_time_minimum_declarations": control_grid["circadian_occupied_time_audit"]["minimum_declaration_set"],
            "glare_solar_occupied_time_minority_share": control_grid["glare_solar_occupied_time_audit"]["flip_rate"],
        }
    if legacy_core:
        status["legacy_shadeparadox_replication"] = {
            "e1_run_count": legacy_core["e1_run_count"],
            "e3_run_count": legacy_core["e3_run_count"],
            "sim_directions": sim_directions,
            "e1_wall_clock_s": legacy_core["e1"].get("wall_clock_s"),
            "e3_wall_clock_s": legacy_core["e3"].get("wall_clock_s"),
        }
    if sensitivity:
        status["expanded_sensitivity_wall_clock_s"] = sensitivity.get("wall_clock_s")
    save_json(output / "run_summary.json", status)
    return status


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("audit", "core", "replication", "full"), default="core",
                        help="audit=static grid; core=static audit + new unified controller grid; replication=static audit + original E1/E3; full=all experiments + expanded sensitivities")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "run_01",
                        help="new output directory (must not already exist)")
    parser.add_argument("--tol", type=float, default=0.01,
                        help="residual minority-share tolerance for declaration search (default: 0.01)")
    parser.add_argument("--audit-directions", type=int, default=192,
                        help="angular resolution for the static specification audit")
    parser.add_argument("--sim-directions", type=int, default=256,
                        help="angular resolution for the optional full E1/E3 simulations")
    parser.add_argument("--behavior-replicates", type=int, default=5,
                        help="matched stochastic behaviour seeds per unified specification (default: 5)")
    args = parser.parse_args(argv)

    if not (0 <= args.tol <= 0.5):
        parser.error("--tol must be between 0 and 0.5")
    if args.audit_directions < 64 or args.sim_directions < 64:
        parser.error("Direction counts below 64 are not suitable for the study")
    if args.behavior_replicates < 2 or args.behavior_replicates > 100:
        parser.error("--behavior-replicates must be between 2 and 100")

    output = args.out.expanduser().resolve()
    if output.exists():
        parser.error(f"Output directory already exists: {output}. Choose a new --out path.")
    protected = (ROOT / "source", ROOT / "results", ROOT / "figures",
                 ROOT / "verification", ROOT / "fonts", ROOT / "docs")
    if output == ROOT.resolve() or any(
            output == p.resolve() or p.resolve() in output.parents for p in protected):
        parser.error("--out cannot be the repository root or an archived/source directory")

    output.mkdir(parents=True)
    started = time.time()
    print(f"Unified daylight audit {VERSION}; mode={args.mode}", flush=True)
    print(f"Output: {output}", flush=True)
    refs = load_official_references()
    save_json(output / "reference_metadata.json", refs)
    blind_check = partial_blind_model_check()
    save_json(output / "model_checks" / "partial_blind_geometry_sanity.json", blind_check)
    if blind_check["status"] != "passed":
        raise RuntimeError("Partial-blind internal geometry sanity check failed; see model_checks output")

    audit = run_audit(output, args.audit_directions, args.tol)
    control_grid = None
    legacy_core = None
    sensitivity = None
    if args.mode in ("core", "full"):
        control_grid = run_integrated_control_grid(output, args.tol, args.behavior_replicates)
    if args.mode in ("replication", "full"):
        legacy_core = run_core_experiments(output, args.sim_directions)
    if args.mode == "full":
        sensitivity = run_expanded_sensitivity(output, legacy_core["e1"])

    status = validate_outputs(output, args.mode, audit, control_grid, legacy_core,
                              sensitivity, refs, args.tol, args.audit_directions,
                              args.sim_directions)
    metadata = {
        "package_version": VERSION,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "wall_clock_s": round(time.time() - started, 2),
        "mode": args.mode,
        "arguments": {"tol": args.tol,
                      "audit_directions": args.audit_directions,
                      "sim_directions": args.sim_directions,
                      "behavior_replicates": args.behavior_replicates},
        "orchestration_sha256": sha256_file(ROOT / "unified_experiment.py"),
        "source_sha256": {
            str(p.relative_to(ROOT)): sha256_file(p)
            for root in (SOURCE / "shadeparadox", SOURCE / "streetlux", SOURCE / "specdebt")
            for p in sorted(root.rglob("*.py"))
        },
        "reference_sha256": {
            p.name: sha256_file(p)
            for p in sorted((SOURCE / "reference_data").glob("*.csv"))
        },
        "status": status["status"],
    }
    save_json(output / "run_metadata.json", metadata)
    print("\nRUN COMPLETED", flush=True)
    print(f"Wall clock: {metadata['wall_clock_s']} s", flush=True)
    print(f"Main summary: {output / 'run_summary.json'}", flush=True)
    print("Do not report values as empirical measurements; see run_summary.json for interpretation limits.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
