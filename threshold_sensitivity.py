#!/usr/bin/env python3
"""Multi-threshold decision and exact categorical Sobol sensitivity audit.

Input: audit/melanopic_specifications.csv from a fresh core or audit run.
Outputs: threshold_sensitivity.csv, threshold_sensitivity_factor_indices.csv,
         threshold_sensitivity_summary.json in a new output directory.

Pairwise disagreement 2p(1-p) depends only on the pass fraction p, so it is largest when the
threshold lies near the median. As a descriptive complement the summary also reports the share of
settings whose mEDI lies within +/- each margin (defaults 10%, 20%, 30%) of each threshold. It also reports the
sum of first-order and of total-order indices and the number of labels that change between adjacent thresholds.

Indices are exact grid-based variance decompositions under independent,
equally weighted factor levels; they are not probabilistic claims about real
buildings or occupants. First-order S_i = Var(E[Y|X_i])/Var(Y). Total-order
ST_i = 1 - Var(E[Y|X_-i])/Var(Y), with uniform full-factorial weighting.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

FACTORS = ["view_heading_deg", "eye_height_m", "hour", "cloud_cover", "month", "blind_coverage", "action_spectrum"]
DEFAULT_THRESHOLDS = [150, 200, 250, 300, 500]
DEFAULT_MARGINS = (0.10, 0.20, 0.30)

def variance_of_group_means(y, keys):
    frame = pd.DataFrame({"y": y, "key": keys})
    means = frame.groupby("key", sort=False)["y"].mean().to_numpy()
    counts = frame.groupby("key", sort=False)["y"].size().to_numpy()
    weights = counts / counts.sum()
    return float(np.sum(weights * (means - np.average(y))**2))

def analyse(df, thresholds, margins=DEFAULT_MARGINS):
    # The study design must be a complete, balanced Cartesian product.
    n_expected = int(np.prod([df[f].nunique() for f in FACTORS]))
    if len(df) != n_expected or df[FACTORS].duplicated().any():
        raise ValueError(f"Expected a complete factorial grid ({n_expected} unique rows); got {len(df)}")
    factor_rows, summary_rows = [], []
    for t in thresholds:
        y = (df["medi_lx"].to_numpy(dtype=float) >= t).astype(float)
        p = float(y.mean()); var = float(np.var(y))
        medi = df["medi_lx"].to_numpy(dtype=float)
        near = {f"share_within_{int(round(100*m))}pct": float(np.mean((medi >= (1-m)*t) & (medi <= (1+m)*t))) for m in margins}
        summary_rows.append({
            "threshold_lx": t, "n_settings": len(y), "pass_fraction": p,
            "fail_fraction": 1-p, "minority_share": min(p,1-p),
            "pairwise_disagreement": 2*p*(1-p),
            **near,
            "n_pass": int(y.sum()), "n_fail": int(len(y)-y.sum()),
            "variance_binary_decision": var,
            "interpretation": "Exploratory diagnostic threshold; not a compliance criterion"
        })
        for f in FACTORS:
            other = [x for x in FACTORS if x != f]
            k_i = df[f].astype(str).to_numpy()
            k_minus = df[other].astype(str).agg("|".join, axis=1).to_numpy()
            s1 = variance_of_group_means(y, k_i) / var if var > 1e-15 else 0.0
            st = 1 - variance_of_group_means(y, k_minus) / var if var > 1e-15 else 0.0
            factor_rows.append({"threshold_lx": t, "factor": f,
                                "first_order_index": float(np.clip(s1,0,1)),
                                "total_order_index": float(np.clip(st,0,1)),
                                "total_minus_first": float(np.clip(st,0,1)-np.clip(s1,0,1)),
                                "n_settings": len(y),
                                "weighting": "uniform complete factorial grid"})
    summary, factors = pd.DataFrame(summary_rows), pd.DataFrame(factor_rows)
    # sums of the indices: with an orthogonal factorial design 1 - sum(S1) is the interaction-associated variance share
    sums = factors.groupby("threshold_lx")[["first_order_index", "total_order_index"]].sum()
    summary["sum_first_order"] = summary["threshold_lx"].map(sums["first_order_index"])
    summary["sum_total_order"] = summary["threshold_lx"].map(sums["total_order_index"])
    summary["interaction_share"] = 1 - summary["sum_first_order"]
    # label changes between each threshold and the next larger one in the sweep
    medi_all = df["medi_lx"].to_numpy(dtype=float)
    ordered = sorted(thresholds)
    changes = {a: int(((medi_all >= a) & (medi_all < b)).sum()) for a, b in zip(ordered, ordered[1:])}
    summary["n_label_changes_to_next_threshold"] = summary["threshold_lx"].map(changes)
    summary["share_label_changes_to_next_threshold"] = summary["n_label_changes_to_next_threshold"] / len(df)
    return summary, factors

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True, help="Fresh run folder containing audit/melanopic_specifications.csv")
    ap.add_argument("--out-dir", type=Path, required=True, help="New output directory")
    ap.add_argument("--thresholds", type=float, nargs="+", default=DEFAULT_THRESHOLDS)
    ap.add_argument("--margins", type=float, nargs="+", default=list(DEFAULT_MARGINS), help="Relative margins for the share-near-threshold diagnostic")
    a=ap.parse_args()
    src=a.run_dir/"audit"/"melanopic_specifications.csv"
    if not src.exists(): raise FileNotFoundError(src)
    if a.out_dir.exists() and any(a.out_dir.iterdir()): raise FileExistsError(f"Output directory must be new or empty: {a.out_dir}")
    a.out_dir.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(src)
    summary, factors=analyse(df,a.thresholds,a.margins)
    summary.to_csv(a.out_dir/"threshold_sensitivity.csv",index=False)
    factors.to_csv(a.out_dir/"threshold_sensitivity_factor_indices.csv",index=False)
    payload={"input":f"{a.run_dir.name}/audit/melanopic_specifications.csv","n_settings":len(df),"factors":FACTORS,"thresholds_lx":a.thresholds,
             "weighting":"uniform complete factorial grid; not real-world probabilities",
             "index_definitions":{"first_order":"Var(E[Y|X_i])/Var(Y)","total_order":"1-Var(E[Y|X_-i])/Var(Y)"},
             "summary":summary.to_dict(orient="records")}
    (a.out_dir/"threshold_sensitivity_summary.json").write_text(json.dumps(payload,indent=2),encoding="utf-8")
    print(summary.to_string(index=False))
    print("\nLargest indices by threshold:")
    for t,g in factors.groupby("threshold_lx"):
        print(f"{t:g} lx: " + ", ".join(f"{r.factor} S1={r.first_order_index:.3f}, ST={r.total_order_index:.3f}" for r in g.sort_values("total_order_index",ascending=False).head(3).itertuples()))
    print(f"\nWrote outputs to {a.out_dir}")
if __name__=="__main__": main()
