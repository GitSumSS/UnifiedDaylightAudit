#!/usr/bin/env python3
"""Decision-stability audit on the Radiance benchmark grid itself.

The 144 open-blind static benchmark cases are a complete factorial of view heading x hour x month x cloud fraction. For each case the
reduced model's mEDI is compared with a Radiance-scaled mEDI, model mEDI multiplied by the Radiance/model ratio of photopic vertical
illuminance at the eye (this assumes mEDI scales with photopic vertical illuminance, i.e. spectrally grey interior transport). The script
reports, for each threshold, the minority share, pairwise disagreement, the smallest declaration meeting the tolerance and the number of
labels that change between the two value sets.

    python radiance_grid_audit.py --benchmark-csv analysis/radiance_static/radiance_benchmark.csv --out-dir analysis/radiance_grid_audit
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd
import report_decision_stability as rds

FACTORS = ["view_heading_deg", "hour", "cloud", "month"]
THRESHOLDS = (150, 200, 250, 300, 500)


def audit(df, thresholds=THRESHOLDS, tolerance=0.01):
    d = df.copy()
    d["medi_model"] = d["model_medi_lx"]
    d["medi_radiance_scaled"] = d["model_medi_lx"] * d["radiance_lux_vertical"] / d["model_lux_vertical"]
    if not rds.is_complete_factorial(d, FACTORS):
        raise ValueError("benchmark cases are not a complete factorial of the four factors")
    out = {"n_cases": int(len(d)), "factors": FACTORS, "tolerance": tolerance, "by_threshold": {}}
    for t in thresholds:
        entry = {}
        for name in ("medi_model", "medi_radiance_scaled"):
            y = rds.label(d[name], t)
            h = rds.headline(d[name], t)
            s = rds.smallest_declaration(d, y, FACTORS, tolerance)
            entry[name] = {"minority_share": h["minority_share"], "pairwise_disagreement": h["pairwise_disagreement"],
                           "smallest_declaration_size": s["size"] if s else None, "smallest_declaration": s["subsets"][0] if s else None}
        entry["labels_changed"] = int(((d["medi_model"] >= t) != (d["medi_radiance_scaled"] >= t)).sum())
        out["by_threshold"][str(t)] = entry
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark-csv", type=Path, required=True); ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tolerance", type=float, default=0.01)
    a = ap.parse_args()
    if a.out_dir.exists() and any(a.out_dir.iterdir()):
        raise FileExistsError(f"Output directory must be new or empty: {a.out_dir}")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    res = audit(pd.read_csv(a.benchmark_csv), tolerance=a.tolerance)
    (a.out_dir / "radiance_grid_audit.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    rows = [{"threshold": t, **{f"{n}_{k}": v for n in ("medi_model", "medi_radiance_scaled") for k, v in e[n].items() if k != "smallest_declaration"},
             "labels_changed": e["labels_changed"]} for t, e in res["by_threshold"].items()]
    pd.DataFrame(rows).to_csv(a.out_dir / "radiance_grid_audit.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False)); print(f"Wrote {a.out_dir}")


if __name__ == "__main__":
    main()
