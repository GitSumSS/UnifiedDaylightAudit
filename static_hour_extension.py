#!/usr/bin/env python3
"""Grid-extension probe: add afternoon hours to the static audit.

The designed static grid uses 09:00, 11:00 and 13:00 for a west-facing reference window. This probe re-runs the
same seven-factor audit with 15:00 and 17:00 added (1,920 settings) and reports the headline statistics next to the
designed grid, which is recovered exactly as the 09:00-13:00 subset.

    python static_hour_extension.py --out-dir analysis/static_hour_extension
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for package in ("streetlux", "shadeparadox", "specdebt"):
    path = ROOT / "source" / package
    if path.exists():
        sys.path.insert(0, str(path))

import numpy as np
import pandas as pd

HOURS = (9.0, 11.0, 13.0, 15.0, 17.0)
DESIGNED_HOURS = (9.0, 11.0, 13.0)


def headline(df, thresholds=(150, 200, 250, 300, 500)):
    m = df["medi_lx"].to_numpy(dtype=float)
    out = {"n_settings": int(len(m)), "min_lx": float(m.min()), "max_lx": float(m.max()), "ratio": float(m.max() / m.min()),
           "median_lx": float(np.median(m)), "mean_lx": float(m.mean()), "by_threshold": {}}
    for t in thresholds:
        p = float((m >= t).mean())
        out["by_threshold"][str(t)] = {"pass_fraction": p, "minority_share": min(p, 1 - p), "pairwise_disagreement": 2 * p * (1 - p)}
    return out


def build_grid(hours=HOURS):
    import unified_experiment as ue
    ue.load_official_references()
    from specdebt import MELANOPIC_DECISION, melanopic_metric, melanopic_specification, run_study
    from specdebt.spec import Specification
    base = melanopic_specification()
    spec = Specification(name="static_hour_extension")
    for f in base.factors:
        spec.add(f.name, tuple(hours) if f.name == "hour" else tuple(f.levels), f.justification, domain=f.domain)
    metric = melanopic_metric(orientation=270.0, depth=3.0, n_directions=192, require_official_baseline=True)
    res = run_study(metric, spec, MELANOPIC_DECISION, "melanopic EDI at the eye", "lx melanopic EDI", max_grid=20000, n_sample=4000, seed=0)
    df = pd.DataFrame([dict(s) for s in res.specs])
    df["medi_lx"] = np.array(res.values, dtype=float)
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    if a.out_dir.exists() and any(a.out_dir.iterdir()):
        raise FileExistsError(f"Output directory must be new or empty: {a.out_dir}")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    import threshold_sensitivity as ts
    import declaration_diagnostics as dd
    df = build_grid()
    designed = df[df["hour"].isin(DESIGNED_HOURS)]
    out = {"hours_extended": list(HOURS), "hours_designed": list(DESIGNED_HOURS),
           "designed_grid": headline(designed), "extended_grid": headline(df)}
    y = df["medi_lx"] >= 250
    out["pass_fraction_by_hour_250lx"] = {str(h): float(v) for h, v in y.groupby(df["hour"]).mean().items()}
    out["pass_fraction_by_hour_and_view_250lx"] = {}
    for (h, v), x in y.groupby([df["hour"], df["view_heading_deg"]]).mean().items():
        out["pass_fraction_by_hour_and_view_250lx"].setdefault(str(h), {})[str(v)] = float(x)
    summary, factors = ts.analyse(df, [150, 200, 250, 300, 500])
    out["indices_250lx"] = {r.factor: {"first_order": r.first_order_index, "total_order": r.total_order_index}
                            for r in factors[factors.threshold_lx == 250].itertuples()}
    out["sum_first_order_250lx"] = float(summary.loc[summary.threshold_lx == 250, "sum_first_order"].iloc[0])
    tie = dd.tie_report(df, 250.0, 0.01)
    first = next(r for r in tie if r["n_meeting_tolerance"] > 0)
    out["minimum_declaration_size_meeting_1pct"] = first["n_declared"]
    out["subsets_meeting_1pct_at_that_size"] = first["n_meeting_tolerance"]
    df.to_csv(a.out_dir / "static_hour_extension.csv", index=False)
    summary.to_csv(a.out_dir / "static_hour_extension_thresholds.csv", index=False)
    (a.out_dir / "static_hour_extension_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("designed_grid", "extended_grid", "pass_fraction_by_hour_250lx", "minimum_declaration_size_meeting_1pct")}, indent=2))
    print(f"Wrote outputs to {a.out_dir}")


if __name__ == "__main__":
    main()
