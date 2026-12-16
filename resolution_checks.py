#!/usr/bin/env python3
"""Directional-resolution checks for the dynamic controller contrast and for the static grid.

    python resolution_checks.py dynamic --out-dir analysis/resolution_dynamic [--run-dir runs/reproduction_run_01]
    python resolution_checks.py static  --out-dir analysis/resolution_static

dynamic: the 24 physical scenarios of the dynamic grid are simulated (five matched seeds, both controllers) at 128,
256, 512 and 1,024 sampled directions. The mEDI contrast (mEDI-preferring minus glare/solar-trigger, seed-averaged)
is tabulated per scenario and rung. Declared reporting rule: a contrast is called converged when its change between
the last two rungs is at most 5% of its value or 1 lx, whichever is larger, and its category (higher, tie, lower) is
unchanged; otherwise it is reported as unconverged. With --run-dir the 128 and 256 rungs are cross-checked against the
core run.

static: the 1,152-setting static grid is re-evaluated at 192 (the study value), 384 and 768 directions; pointwise
changes, label changes at each exploratory threshold and the headline distribution statistics are reported.

The sampled directions are a Fibonacci lattice whose points depend on the total number of points, so the sets are not
nested; the script reports this explicitly, so differences between rungs mix quadrature error with set composition.
"""
from __future__ import annotations
import argparse, itertools, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for package in ("streetlux", "shadeparadox", "specdebt"):
    path = ROOT / "source" / package
    if path.exists():
        sys.path.insert(0, str(path))

import numpy as np
import pandas as pd

DYNAMIC_RUNGS = (128, 256, 512, 1024)
STATIC_RUNGS = (192, 384, 768)
THRESHOLDS = (150, 200, 250, 300, 500)
TIE = 1e-9


def category(delta, eps=TIE):
    return "higher" if delta > eps else ("lower" if delta < -eps else "tie")


def converged(previous, last, rel=0.05, floor_lx=1.0):
    """Declared convergence rule for a contrast measured on two successive rungs."""
    return bool(abs(last - previous) <= max(rel * abs(last), floor_lx) and category(previous) == category(last))


def nestedness(n_small, n_large, tol=1e-9):
    """True if every direction of the smaller Fibonacci set also belongs to the larger one."""
    from streetlux.sky import fibonacci_sphere
    small, large = fibonacci_sphere(n_small), fibonacci_sphere(n_large)
    nearest = np.array([np.min(np.linalg.norm(large - p, axis=1)) for p in small])
    return {"n_small": n_small, "n_large": n_large, "max_distance_to_larger_set": float(nearest.max()), "nested": bool(nearest.max() <= tol)}


def dynamic_ladder(seeds=5, progress=True):
    import unified_experiment as ue
    ue.load_official_references()
    from shadeparadox.behaviour import ControllerParams, controller
    from shadeparadox.optics import SHADES
    from shadeparadox.sim import run

    spec = ue._control_specification()
    levels = {f.name: f.levels for f in spec.factors}
    physical = [n for n in levels if n != "n_directions"]
    rows, started = [], time.time()
    for combo in itertools.product(*(levels[n] for n in physical)):
        setting = dict(zip(physical, combo))
        room, days, _ = ue.scenario_room_and_days(setting)
        for nd in DYNAMIC_RUNGS:
            vals = {"circadian_aware": [], "thermal_and_glare": []}
            for seed in range(seeds):
                for key in vals:
                    agg = run(room, lambda s, k=key: controller(k, ControllerParams(), s), SHADES["roller_dark"],
                              days=days, n_directions=nd, dt_h=0.5, seed=seed).aggregates()
                    vals[key].append((agg["medi_mean"], agg["mean_coverage"], agg["frac_dgp_above_035"]))
            a, b = np.mean(vals["circadian_aware"], axis=0), np.mean(vals["thermal_and_glare"], axis=0)
            rows.append({**setting, "n_directions": nd, "medi_circadian_aware_lx": a[0], "medi_glare_solar_lx": b[0],
                         "delta_medi_lx": a[0] - b[0], "category": category(a[0] - b[0]),
                         "mean_coverage_circadian_aware": a[1], "mean_coverage_glare_solar": b[1],
                         "frac_dgp_above_035_circadian_aware": a[2], "frac_dgp_above_035_glare_solar": b[2]})
        if progress:
            print(f"  {len(rows) // len(DYNAMIC_RUNGS):2d}/24 {setting}  ({time.time() - started:.0f} s)", flush=True)
    return pd.DataFrame(rows)


def summarise_ladder(df, run_dir=None):
    keys = ["orientation_deg", "desk_depth_m", "view_case", "cloud_profile"]
    wide = df.pivot_table(index=keys, columns="n_directions", values="delta_medi_lx").reset_index()
    wide.columns = [str(c) for c in wide.columns]
    rungs = [str(r) for r in DYNAMIC_RUNGS]
    out = {"rungs": list(DYNAMIC_RUNGS), "n_scenarios": int(len(wide)),
           "convergence_rule": "change between the last two rungs <= max(5% of the last value, 1 lx) and unchanged category",
           "mean_contrast_lx": {}, "near_window_mean_contrast_lx": {}, "deep_desk_mean_contrast_lx": {}, "categories": {},
           "successive_rung_changes_lx": {}, "converged_scenarios": {}}
    near = wide["desk_depth_m"] == wide["desk_depth_m"].min()
    for r in rungs:
        out["mean_contrast_lx"][r] = float(wide[r].mean())
        out["near_window_mean_contrast_lx"][r] = float(wide.loc[near, r].mean())
        out["deep_desk_mean_contrast_lx"][r] = float(wide.loc[~near, r].mean())
        out["categories"][r] = {c: int(sum(category(v) == c for v in wide[r])) for c in ("higher", "tie", "lower")}
    for a, b in zip(rungs, rungs[1:]):
        d = (wide[b] - wide[a]).abs()
        out["successive_rung_changes_lx"][f"{a}->{b}"] = {"mean": float(d.mean()), "median": float(d.median()), "max": float(d.max())}
        out["converged_scenarios"][f"{a}->{b}"] = int(sum(converged(x, y) for x, y in zip(wide[a], wide[b])))
    first = (wide[rungs[1]] - wide[rungs[0]]).abs()
    worst = wide.loc[first.idxmax()]
    out["largest_change_128_to_256"] = {"scenario": {k: (worst[k].item() if hasattr(worst[k], "item") else worst[k]) for k in keys},
                                        "change_lx": float(first.max()), "trajectory_lx": {r: float(worst[r]) for r in rungs}}
    out["designed_grid_mean_contrast_lx"] = float((wide["128"].mean() + wide["256"].mean()) / 2)
    out["designed_grid_near_window_mean_contrast_lx"] = float((wide.loc[near, "128"].mean() + wide.loc[near, "256"].mean()) / 2)
    out["nestedness"] = [nestedness(a, b) for a, b in zip(DYNAMIC_RUNGS, DYNAMIC_RUNGS[1:])]
    if run_dir is not None:
        grid = pd.read_csv(Path(run_dir) / "unified_control_grid" / "unified_scenario_grid.csv")
        grid["delta"] = grid["medi_circadian_aware_lx"] - grid["medi_glare_solar_lx"]
        merged = grid.merge(df, on=keys + ["n_directions"])
        out["cross_check_against_core_run"] = {"rows": int(len(merged)), "max_abs_difference_lx": float((merged["delta"] - merged["delta_medi_lx"]).abs().max())}
    return out, wide


def static_check():
    import unified_experiment as ue
    ue.load_official_references()
    from specdebt import MELANOPIC_DECISION, melanopic_metric, melanopic_specification, run_study
    spec = melanopic_specification()
    values = {}
    for nd in STATIC_RUNGS:
        metric = melanopic_metric(orientation=270.0, depth=3.0, n_directions=nd, require_official_baseline=True)
        res = run_study(metric, spec, MELANOPIC_DECISION, "melanopic EDI at the eye", "lx melanopic EDI", max_grid=20000, n_sample=4000, seed=0)
        values[nd] = np.array(res.values, dtype=float)
        specs = res.specs
    table = pd.DataFrame([dict(s) for s in specs])
    for nd in STATIC_RUNGS:
        table[f"medi_lx_{nd}"] = values[nd]
    base = values[STATIC_RUNGS[0]]
    out = {"rungs": list(STATIC_RUNGS), "n_settings": int(len(base)), "by_rung": {}, "nestedness": [nestedness(a, b) for a, b in zip(STATIC_RUNGS, STATIC_RUNGS[1:])]}
    for nd in STATIC_RUNGS:
        v = values[nd]
        rel = np.abs(v - base) / base
        entry = {"min_lx": float(v.min()), "max_lx": float(v.max()), "median_lx": float(np.median(v)),
                 "pointwise_relative_change_vs_192": {"median": float(np.median(rel)), "mean": float(rel.mean()),
                                                      "p95": float(np.percentile(rel, 95)), "max": float(rel.max())},
                 "by_threshold": {}}
        for t in THRESHOLDS:
            p = float((v >= t).mean())
            entry["by_threshold"][str(t)] = {"minority_share": min(p, 1 - p), "pairwise_disagreement": 2 * p * (1 - p),
                                             "labels_changed_vs_192": int(((v >= t) != (base >= t)).sum())}
        out["by_rung"][str(nd)] = entry
    return out, table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="part", required=True)
    d = sub.add_parser("dynamic"); d.add_argument("--out-dir", type=Path, required=True); d.add_argument("--run-dir", type=Path)
    s = sub.add_parser("static"); s.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    if a.out_dir.exists() and any(a.out_dir.iterdir()):
        raise FileExistsError(f"Output directory must be new or empty: {a.out_dir}")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if a.part == "dynamic":
        df = dynamic_ladder()
        summary, _ = summarise_ladder(df, a.run_dir)
        df.to_csv(a.out_dir / "resolution_ladder_dynamic.csv", index=False)
        (a.out_dir / "resolution_ladder_dynamic_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
    else:
        summary, table = static_check()
        table.to_csv(a.out_dir / "static_resolution_values.csv", index=False)
        (a.out_dir / "static_resolution_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
    print(f"Wrote outputs to {a.out_dir}")


if __name__ == "__main__":
    main()
