#!/usr/bin/env python3
"""Tie and structure diagnostics for the declaration search and the threshold sweep.

Input : audit/melanopic_specifications.csv from a completed core run.
Output: declaration_diagnostics.json in a new output directory.

The exhaustive declaration search in the core run returns one best subset per declaration size and,
when several subsets give the same residual, the first in its fixed factor order. This script reports,
for every declaration size k, how many subsets exist, how many tie at the minimum weighted residual
disagreement, and how many meet the tolerance, so that a tie-break choice can be seen for what it is.
It also lists, for each threshold, which month x blind-coverage cells contain the failing settings, and repeats the
search on the physical grid (the legacy calibration option held at its baseline level) so that the role of that
one-percent numerical probe can be separated from the role of the physical factors.

Weighted residual disagreement R(D) = sum_c (n_c / N) * min(p_c, 1 - p_c), where c indexes the
declaration cells defined by the declared factors D and p_c is the pass fraction in cell c.
"""
from __future__ import annotations
import argparse, itertools, json
from pathlib import Path
import numpy as np
import pandas as pd

FACTORS = ["view_heading_deg", "eye_height_m", "hour", "cloud_cover", "month", "blind_coverage", "action_spectrum"]
THRESHOLDS = [150, 200, 250, 300, 500]

def subset_residual(df, y, subset):
    """Return (weighted residual, worst-cell minority share, mixed cells, cells) for a declared subset."""
    frame = df[list(subset)].copy() if subset else pd.DataFrame(index=df.index)
    frame["_y"] = y
    grouped = frame.groupby(list(subset))["_y"] if subset else [(None, frame["_y"])]
    shares, sizes = [], []
    for _, values in grouped:
        shares.append(float(values.mean())); sizes.append(len(values))
    shares = np.array(shares); sizes = np.array(sizes)
    minority = np.minimum(shares, 1 - shares)
    return (float(np.sum(sizes / sizes.sum() * minority)), float(minority.max()),
            int(np.sum((shares > 0) & (shares < 1))), int(len(shares)))

def tie_report(df, threshold=250.0, tolerance=0.01, atol=1e-12):
    y = (df["medi_lx"].to_numpy(dtype=float) >= threshold).astype(float)
    rows = []
    for k in range(len(FACTORS) + 1):
        results = [(c, subset_residual(df, y, c)) for c in itertools.combinations(FACTORS, k)]
        best = min(r[0] for _, r in results)
        tied = [c for c, r in results if abs(r[0] - best) <= atol]
        meeting = [c for c, r in results if r[0] <= tolerance]
        rows.append({"n_declared": k, "n_subsets": len(results), "minimum_residual": best,
                     "minimum_max_cell_residual": min(r[1] for _, r in results),
                     "n_tied_at_minimum": len(tied), "n_meeting_tolerance": len(meeting),
                     "tied_subsets": [list(c) for c in tied] if len(tied) <= 10 else None,
                     "subsets_meeting_tolerance": [list(c) for c in meeting] if len(meeting) <= 10 else None})
    return rows

def failure_cells(df, thresholds=THRESHOLDS):
    out = {}
    for t in thresholds:
        failing = df[df["medi_lx"] < t]
        cells = failing.groupby(["month", "blind_coverage"]).size()
        out[str(t)] = {"n_failing": int(len(failing)),
                       "cells": {f"month={m}|blind_coverage={b}": int(n) for (m, b), n in cells.items()},
                       "all_failures_in_one_month_blind_cell": bool(len(cells) == 1)}
    return out

def physical_grid_report(df, thresholds=THRESHOLDS, tolerance=0.01, baseline="cie_s026", probe="action_spectrum"):
    """Repeat the search without the calibration probe: baseline level only, six physical factors."""
    physical = [f for f in FACTORS if f != probe]
    base = df[df[probe] == baseline]
    other = df[df[probe] != baseline]
    keys = physical
    merged = base.set_index(keys)["medi_lx"].to_frame("base").join(other.set_index(keys)["medi_lx"].to_frame("probe"))
    out = {"n_settings": int(len(base)), "baseline_level": baseline, "probe_levels": sorted(map(str, other[probe].unique())), "by_threshold": {}}
    for t in thresholds:
        y = (base["medi_lx"].to_numpy(dtype=float) >= t).astype(float)
        p = float(y.mean())
        residuals = {}
        for k in range(len(physical) + 1):
            res = [(c, subset_residual(base, y, c)) for c in itertools.combinations(physical, k)]
            residuals[k] = [(c, r) for c, r in res]
        k_zero = next(k for k in range(len(physical) + 1) if min(r[0] for _, r in residuals[k]) <= 1e-12)
        k_tol = next(k for k in range(len(physical) + 1) if min(r[0] for _, r in residuals[k]) <= tolerance)
        out["by_threshold"][str(t)] = {
            "pass_fraction": p, "minority_share": min(p, 1 - p), "pairwise_disagreement": 2 * p * (1 - p),
            "minimum_size_with_zero_residual": k_zero,
            "n_subsets_at_that_size": int(sum(1 for _, r in residuals[k_zero] if r[0] <= 1e-12)),
            "minimum_size_meeting_tolerance": k_tol,
            "calibration_probe_label_flips": int(((merged["base"] >= t) != (merged["probe"] >= t)).sum()),
            "n_pairs": int(len(merged)),
        }
    return out

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--threshold", type=float, default=250.0)
    ap.add_argument("--tolerance", type=float, default=0.01)
    a = ap.parse_args()
    src = a.run_dir / "audit" / "melanopic_specifications.csv"
    if not src.exists(): raise FileNotFoundError(src)
    if a.out_dir.exists() and any(a.out_dir.iterdir()): raise FileExistsError(f"Output directory must be new or empty: {a.out_dir}")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(src)
    report = tie_report(df, a.threshold, a.tolerance)
    first = next((r for r in report if r["n_meeting_tolerance"] > 0), None)
    payload = {"input_run_folder": a.run_dir.name, "threshold_lx": a.threshold, "tolerance": a.tolerance,
               "factors": FACTORS, "by_declaration_size": report,
               "minimum_size_meeting_tolerance": None if first is None else first["n_declared"],
               "n_subsets_meeting_tolerance_at_that_size": None if first is None else first["n_meeting_tolerance"],
               "failing_settings_by_month_and_blind_coverage": failure_cells(df),
               "physical_grid_without_calibration_probe": physical_grid_report(df, THRESHOLDS, a.tolerance)}
    curve = a.run_dir / "audit" / "declaration_sufficiency_curve.csv"
    if curve.exists():
        c = pd.read_csv(curve)
        mine = np.array([r["minimum_residual"] for r in report])
        payload["matches_core_run_declaration_curve"] = bool(len(c) == len(mine) and np.allclose(c["residual_flip_rate"].to_numpy(), mine, atol=1e-9))
    (a.out_dir / "declaration_diagnostics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for r in report:
        print(f"k={r['n_declared']}: min residual {100*r['minimum_residual']:.4f}%, tied {r['n_tied_at_minimum']} of {r['n_subsets']}, meeting tolerance {r['n_meeting_tolerance']}")
    print(f"Wrote {a.out_dir / 'declaration_diagnostics.json'}")

if __name__ == "__main__": main()
