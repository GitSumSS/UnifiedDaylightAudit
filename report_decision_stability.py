#!/usr/bin/env python3
"""Decision-stability report for any table of simulation results (no sensitivity engine required).

Input: a CSV with one row per setting, one column per specification factor and one column with the simulated value
(for example mEDI in lx). The script reports, for one or more thresholds, the value range, pass rate, minority share,
pairwise disagreement and, for a declared subset of factors, the weighted residual disagreement and the worst cell. If the
rows form a complete factorial grid it also reports first- and total-order variance indices of the pass/fail label.

    python report_decision_stability.py --csv examples/example_static_grid.csv --value-column medi_lx \\
        --factors view_heading_deg eye_height_m hour cloud_cover month blind_coverage action_spectrum \\
        --thresholds 150 200 250 300 500 --declared view_heading_deg hour cloud_cover month blind_coverage \\
        --out-dir analysis/decision_stability_example

Definitions (p = share of settings with value >= threshold):
  minority share        min(p, 1 - p), the error of reporting the majority label;
  pairwise disagreement 2p(1 - p), the probability that two settings drawn at random differ in label (Gini impurity);
  weighted residual     sum over declaration cells c of (n_c / N) * min(p_c, 1 - p_c);
  worst cell            the largest min(p_c, 1 - p_c) over declaration cells;
  mixed cell            a declaration cell containing both labels.
The pass/fail label is value >= threshold. Rows are equally weighted; this is a property of the grid design, not a probability
of real-world conditions.
"""
from __future__ import annotations
import argparse, itertools, json
from pathlib import Path
import numpy as np
import pandas as pd


def label(values, threshold):
    return (np.asarray(values, dtype=float) >= threshold).astype(float)


def headline(values, threshold):
    p = float(label(values, threshold).mean())
    return {"threshold": float(threshold), "pass_fraction": p, "minority_share": min(p, 1 - p), "pairwise_disagreement": 2 * p * (1 - p)}


def cell_table(df, y, declared):
    """Declaration cells with their sizes, pass fractions and minority shares."""
    frame = df[list(declared)].copy() if declared else pd.DataFrame(index=df.index)
    frame["_y"] = y
    if declared:
        g = frame.groupby(list(declared))["_y"].agg(["size", "mean"]).reset_index()
    else:
        g = pd.DataFrame({"size": [len(frame)], "mean": [frame["_y"].mean()]})
    g = g.rename(columns={"size": "n", "mean": "pass_fraction"})
    g["minority_share"] = np.minimum(g["pass_fraction"], 1 - g["pass_fraction"])
    return g


def declaration_summary(df, y, declared):
    g = cell_table(df, y, declared)
    n = g["n"].to_numpy()
    return {"declared": list(declared), "cells": int(len(g)), "weighted_residual": float(np.sum(n / n.sum() * g["minority_share"])),
            "worst_cell_minority_share": float(g["minority_share"].max()),
            "mixed_cells": int(((g["pass_fraction"] > 0) & (g["pass_fraction"] < 1)).sum())}


def is_complete_factorial(df, factors):
    sizes = [df[f].nunique() for f in factors]
    return len(df) == int(np.prod(sizes)) and not df.duplicated(subset=list(factors)).any()


def variance_indices(df, y, factors):
    """First- and total-order indices of a 0/1 label on a complete, equally weighted factorial grid."""
    var = float(np.var(y))
    out = {}
    d = df[list(factors)].copy(); d["_y"] = y
    for f in factors:
        g = d.groupby(f)["_y"].agg(["mean", "size"])
        first = float((g["size"] / g["size"].sum() * (g["mean"] - y.mean()) ** 2).sum() / var) if var > 0 else 0.0
        rest = [x for x in factors if x != f]
        total = float(d.groupby(rest)["_y"].var(ddof=0).mean() / var) if (var > 0 and rest) else 0.0
        out[f] = {"first_order": first, "total_order": total}
    return out


def smallest_declaration(df, y, factors, tolerance):
    """Smallest declared subset whose weighted residual is at most the tolerance, and how many subsets of that size qualify."""
    for k in range(len(factors) + 1):
        ok = [c for c in itertools.combinations(factors, k) if declaration_summary(df, y, c)["weighted_residual"] <= tolerance + 1e-12]
        if ok:
            return {"size": k, "n_subsets": len(ok), "subsets": [list(c) for c in ok[:10]]}
    return None


def report(df, value_column, factors, thresholds, declared=None, tolerance=0.01, search=True):
    values = df[value_column].to_numpy(dtype=float)
    out = {"n_settings": int(len(df)), "value_column": value_column, "factors": list(factors),
           "value_range": [float(values.min()), float(values.max())], "max_to_min_ratio": float(values.max() / values.min()) if values.min() > 0 else None,
           "complete_factorial": bool(is_complete_factorial(df, factors)), "by_threshold": {}}
    for t in thresholds:
        y = label(values, t)
        entry = headline(values, t)
        if out["complete_factorial"]:
            entry["variance_indices"] = variance_indices(df, y, factors)
            entry["sum_first_order"] = float(sum(v["first_order"] for v in entry["variance_indices"].values()))
        if declared is not None:
            entry["declaration"] = declaration_summary(df, y, declared)
        if search and len(factors) <= 10:
            entry["smallest_declaration_meeting_tolerance"] = {"tolerance": tolerance, **(smallest_declaration(df, y, list(factors), tolerance) or {"size": None})}
        out["by_threshold"][str(t)] = entry
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, required=True); ap.add_argument("--value-column", required=True)
    ap.add_argument("--factors", nargs="+", required=True, help="factor columns that define a setting")
    ap.add_argument("--thresholds", nargs="+", type=float, required=True)
    ap.add_argument("--declared", nargs="*", help="factors a report would state (for the weighted residual and worst cell)")
    ap.add_argument("--tolerance", type=float, default=0.01, help="weighted-residual tolerance for the smallest-declaration search")
    ap.add_argument("--no-search", action="store_true", help="skip the exhaustive search for the smallest declaration")
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    if a.out_dir.exists() and any(a.out_dir.iterdir()):
        raise FileExistsError(f"Output directory must be new or empty: {a.out_dir}")
    df = pd.read_csv(a.csv)
    missing = [c for c in [a.value_column, *a.factors, *(a.declared or [])] if c not in df.columns]
    if missing:
        raise SystemExit(f"Columns not found in {a.csv}: {missing}")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    rep = report(df, a.value_column, a.factors, a.thresholds, a.declared, a.tolerance, not a.no_search)
    rep["input_file"] = a.csv.name
    (a.out_dir / "decision_stability_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    rows = []
    for t, e in rep["by_threshold"].items():
        row = {k: e[k] for k in ("threshold", "pass_fraction", "minority_share", "pairwise_disagreement")}
        if "declaration" in e:
            row.update({"declared_weighted_residual": e["declaration"]["weighted_residual"], "declared_worst_cell": e["declaration"]["worst_cell_minority_share"], "declared_mixed_cells": e["declaration"]["mixed_cells"]})
        if "sum_first_order" in e:
            row["sum_first_order"] = e["sum_first_order"]
        s = e.get("smallest_declaration_meeting_tolerance")
        if s: row["smallest_declaration_size"] = s["size"]
        rows.append(row)
    pd.DataFrame(rows).to_csv(a.out_dir / "decision_stability_summary.csv", index=False)
    if a.declared is not None:
        y = label(df[a.value_column], a.thresholds[0])
        cell_table(df, y, a.declared).to_csv(a.out_dir / f"declaration_cells_threshold_{a.thresholds[0]:g}.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(f"Wrote {a.out_dir}")


if __name__ == "__main__":
    main()
