#!/usr/bin/env python3
"""Sensitivity of the dynamic controller contrast to the glare-closing threshold of the reduced model.

Both controllers close (or, for the mEDI-preferring controller, exclude coverage states) at a glare-proxy threshold of 0.38
(`ControllerParams.dgp_close`). The evalglare benchmark (evalglare_benchmark.py) reports how far the proxy sits from evalglare's DGP and which
proxy threshold reproduces evalglare's classification at 0.38. This script re-runs the 24 physical scenarios of the dynamic grid (five matched
behaviour seeds, both controllers) with other values of that threshold and tabulates the mEDI contrast (mEDI-preferring minus glare/solar-trigger,
seed-averaged) at the directional resolutions of the study. Nothing else changes: the proxy, the solar limit (100 W/m2), the blind rules, the
two representative days, the schedule and the seeds are those of the core experiment, and the descriptive 0.35 exceedance threshold is unchanged.

    python glare_threshold_sensitivity.py --thresholds 0.30 0.34 0.38 0.42 0.46 --out-dir analysis/glare_threshold_dynamic --workers 2
        [--rungs 128 256 1024] [--reference-ladder analysis/resolution_dynamic/resolution_ladder_dynamic.csv]

With --reference-ladder the rows at 0.38 are compared with the core run's resolution ladder as a consistency check (they must agree to rounding).
The sweep is a bound on how much the proxy's offset from evalglare could matter for the controller comparison, not a recalibration of the model.
"""
from __future__ import annotations
import argparse, itertools, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for package in ("streetlux", "shadeparadox", "specdebt"):
    path = ROOT / "source" / package
    if path.exists():
        sys.path.insert(0, str(path))
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

KEYS = ["orientation_deg", "desk_depth_m", "view_case", "cloud_profile"]
TIE = 1e-9


def category(delta, eps=TIE):
    return "higher" if delta > eps else ("lower" if delta < -eps else "tie")


def _init():
    import unified_experiment as ue
    ue.load_official_references()


def _scenario(args):
    """All rungs of one scenario at one threshold: five seeds, both controllers."""
    threshold, setting, rungs, seeds = args
    import unified_experiment as ue
    from shadeparadox.behaviour import ControllerParams, controller
    from shadeparadox.optics import SHADES
    from shadeparadox.sim import run
    room, days, _ = ue.scenario_room_and_days(setting)
    rows = []
    for nd in rungs:
        vals = {"circadian_aware": [], "thermal_and_glare": []}
        for seed in range(seeds):
            for key in vals:
                res = run(room, lambda s, k=key: controller(k, ControllerParams(dgp_close=threshold), s), SHADES["roller_dark"],
                          days=days, n_directions=nd, dt_h=0.5, seed=seed)
                agg = res.aggregates()
                vals[key].append((agg["medi_mean"], agg["mean_coverage"], agg["frac_dgp_above_035"], agg["counters"].get("glare_triggers", 0),
                                  agg["counters"].get("thermal_triggers", 0)))
        a, b = np.mean(vals["circadian_aware"], axis=0), np.mean(vals["thermal_and_glare"], axis=0)
        rows.append({"dgp_close": threshold, **setting, "n_directions": nd, "medi_circadian_aware_lx": a[0], "medi_glare_solar_lx": b[0],
                     "delta_medi_lx": a[0] - b[0], "category": category(a[0] - b[0]), "mean_coverage_circadian_aware": a[1],
                     "mean_coverage_glare_solar": b[1], "frac_dgp_above_035_circadian_aware": a[2], "frac_dgp_above_035_glare_solar": b[2],
                     "glare_triggers_glare_solar": b[3], "thermal_triggers_glare_solar": b[4]})
    return rows


def summarise(df, rungs):
    out = {"rungs": list(rungs), "thresholds": sorted(map(float, df["dgp_close"].unique())), "by_threshold": {}}
    designed = [r for r in rungs if r in (128, 256)]
    for t, g in df.groupby("dgp_close"):
        entry = {"n_rows": int(len(g))}
        near = g["desk_depth_m"] == g["desk_depth_m"].min()
        if designed:
            gd = g[g["n_directions"].isin(designed)]
            entry["designed_mean_contrast_lx"] = float(gd["delta_medi_lx"].mean())
            entry["designed_near_window_mean_contrast_lx"] = float(gd.loc[near[gd.index], "delta_medi_lx"].mean())
            entry["designed_deep_desk_mean_contrast_lx"] = float(gd.loc[~near[gd.index], "delta_medi_lx"].mean())
            entry["designed_categories"] = {c: int((gd["category"] == c).sum()) for c in ("higher", "tie", "lower")}
        for nd in rungs:
            gn = g[g["n_directions"] == nd]
            nn = near[gn.index]
            entry[f"mean_contrast_lx_{nd}"] = float(gn["delta_medi_lx"].mean())
            entry[f"near_window_mean_contrast_lx_{nd}"] = float(gn.loc[nn, "delta_medi_lx"].mean())
            entry[f"deep_desk_mean_contrast_lx_{nd}"] = float(gn.loc[~nn, "delta_medi_lx"].mean())
            entry[f"categories_{nd}"] = {c: int((gn["category"] == c).sum()) for c in ("higher", "tie", "lower")}
            entry[f"deep_desk_ties_{nd}"] = int(((gn["category"] == "tie") & ~nn).sum())
            entry[f"deep_desk_scenarios_{nd}"] = int((~nn).sum())
            entry[f"mean_coverage_circadian_aware_{nd}"] = float(gn["mean_coverage_circadian_aware"].mean())
            entry[f"mean_coverage_glare_solar_{nd}"] = float(gn["mean_coverage_glare_solar"].mean())
            entry[f"near_window_mean_coverage_glare_solar_{nd}"] = float(gn.loc[nn, "mean_coverage_glare_solar"].mean())
            entry[f"near_window_mean_coverage_circadian_aware_{nd}"] = float(gn.loc[nn, "mean_coverage_circadian_aware"].mean())
            entry[f"glare_trigger_events_per_run_{nd}"] = float(gn["glare_triggers_glare_solar"].mean())
            entry[f"deep_desk_glare_trigger_events_{nd}"] = float(gn.loc[~nn, "glare_triggers_glare_solar"].sum())
        out["by_threshold"][f"{t:.3f}"] = entry
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--thresholds", nargs="+", type=float, required=True, help="glare-closing thresholds (the study value is 0.38)")
    ap.add_argument("--rungs", nargs="+", type=int, default=[128, 256, 1024])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--reference-ladder", type=Path, help="resolution_ladder_dynamic.csv of the core run, for the check at 0.38")
    ap.add_argument("--resume", action="store_true", help="reuse finished threshold files in an existing output directory")
    a = ap.parse_args()
    if a.out_dir.exists() and any(a.out_dir.iterdir()) and not a.resume:
        raise FileExistsError(f"Output directory must be new or empty: {a.out_dir}")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    import unified_experiment as ue
    ue.load_official_references()
    spec = ue._control_specification()
    levels = {f.name: f.levels for f in spec.factors}
    physical = [n for n in levels if n != "n_directions"]
    settings = [dict(zip(physical, combo)) for combo in itertools.product(*(levels[n] for n in physical))]
    assert len(settings) == 24, len(settings)
    started, frames = time.time(), []
    for t in a.thresholds:
        part = a.out_dir / f"threshold_{t:.3f}.csv"
        if part.exists():
            frames.append(pd.read_csv(part)); print(f"  threshold {t:.3f}: cached", flush=True); continue
        jobs = [(t, s, tuple(a.rungs), a.seeds) for s in settings]
        rows = []
        with ProcessPoolExecutor(max_workers=max(1, a.workers), initializer=_init) as pool:
            for k, r in enumerate(pool.map(_scenario, jobs), 1):
                rows += r
        df_t = pd.DataFrame(rows)
        df_t.to_csv(part, index=False)
        frames.append(df_t)
        print(f"  threshold {t:.3f}: {len(df_t)} rows ({time.time() - started:.0f} s elapsed)", flush=True)
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(a.out_dir / "glare_threshold_ladder.csv", index=False)
    summary = {"seeds": a.seeds, **summarise(df, a.rungs)}
    if a.reference_ladder is not None and (df["dgp_close"].round(3) == 0.38).any():
        ref = pd.read_csv(a.reference_ladder)
        m = df[df["dgp_close"].round(3) == 0.38].merge(ref, on=KEYS + ["n_directions"], suffixes=("", "_ref"))
        summary["check_against_core_ladder_at_0.38"] = {"n_compared": int(len(m)), "max_abs_difference_delta_medi_lx": float((m["delta_medi_lx"] - m["delta_medi_lx_ref"]).abs().max()) if len(m) else None}
    (a.out_dir / "glare_threshold_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
