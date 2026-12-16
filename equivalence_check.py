#!/usr/bin/env python3
"""Audit of the claim that the mEDI-preferring controller is a smallest-admissible-coverage rule.

Two checks are made on the exact 48-setting dynamic grid of the manuscript (orientation x desk depth x view
case x cloud profile x directional resolution, the two representative dates, five behaviour seeds):

1. Run comparison. For every setting and seed the mEDI-preferring controller (`circadian_aware`) is run next to
   an explicit rule that always chooses the smallest admissible blind coverage
   (`minimum_admissible_coverage`); the aggregate outputs are compared.
2. Step audit. At every occupied step the candidate coverage states are evaluated with the blind held open and
   the total simulated mEDI of the candidates is checked for monotonicity in coverage, and the highest-mEDI
   admissible state is compared with the smallest admissible coverage. Candidate states are evaluated from the
   time step alone and do not depend on the blind history or the seed, so one pass per setting covers every
   occupied step of all runs; the script checks this by repeating the pass with a second seed.

    python equivalence_check.py --out-file analysis/equivalence_dynamic_grid.json            # about three minutes
    python equivalence_check.py --out-file analysis/equivalence_model_default.json --grid model_default

`--grid model_default` runs the model's own wider but narrower-view default audit (four orientations and three depths,
window-facing view, four default dates), kept for comparison with earlier releases.
"""
from __future__ import annotations
import argparse, itertools, json, sys, time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for package in ("streetlux", "shadeparadox", "specdebt"):
    path = ROOT / "source" / package
    if path.exists():
        sys.path.insert(0, str(path))

AGGREGATES = ("medi_mean", "frac_medi_above_250", "frac_dgp_above_035", "mean_coverage", "electric_kwh", "mean_workplane_lux")
TOL = 1e-9


def summarise_candidates(steps, dgp_close, solar_close_w_m2, tol=TOL):
    """Summarise candidate sets. `steps` is a list (one entry per occupied step) of lists of
    (coverage, medi, dgp, solar_w_m2) tuples ordered by increasing coverage."""
    rising = best_not_smallest = 0
    worst_rise = 0.0
    for cands in steps:
        medi = [c[1] for c in cands]
        rises = [(b - a) / max(abs(a), tol) for a, b in zip(medi, medi[1:]) if b > a + tol]
        if rises:
            rising += 1
            worst_rise = max(worst_rise, max(rises))
        admissible = [c for c in cands if c[2] <= dgp_close and c[3] <= solar_close_w_m2]
        if admissible:
            best = max(admissible, key=lambda c: c[1])
            smallest = min(admissible, key=lambda c: c[0])
            best_not_smallest += int(abs(best[0] - smallest[0]) > tol)
    return {"steps": len(steps), "steps_with_medi_rising_in_coverage": rising,
            "worst_relative_rise": worst_rise, "steps_best_admissible_not_smallest": best_not_smallest}


def dynamic_grid_audit(seeds=5, progress=True):
    import unified_experiment as ue
    ue.load_official_references()
    from shadeparadox.behaviour import ControllerParams, Controller, controller
    from shadeparadox.optics import SHADES
    from shadeparadox.sim import run

    params = ControllerParams()
    shade = SHADES["roller_dark"]
    spec = ue._control_specification()
    names = [f.name for f in spec.factors]
    levels = [f.levels for f in spec.factors]
    records = []

    class CandidateAudit(Controller):
        key, label = "candidate_audit", "candidate audit (blind held open)"
        def act(self, probe, t, occupied):
            self.arrival(occupied)
            if not occupied:
                return self._settle(probe, 0.0)
            cands = [(c, self._settle(probe, c)) for c in self._allowed()]
            records.append([(c, m.medi, m.dgp, m.solar_on_occupant_w_m2) for c, m in cands])
            self._set(0.0)
            return cands[0][1]

    per_setting, runs, differing, max_medi, max_any = [], 0, 0, 0.0, 0.0
    started = time.time()
    seed_independent = True
    for combo in itertools.product(*levels):
        setting = dict(zip(names, combo))
        room, days, _ = ue.scenario_room_and_days(setting)
        nd = int(setting["n_directions"])
        n_diff, medi_diff = 0, 0.0
        for seed in range(seeds):
            agg = {}
            for key in ("circadian_aware", "minimum_admissible_coverage"):
                sim = run(room, lambda s, k=key: controller(k, params, s), shade, days=days, n_directions=nd, dt_h=0.5, seed=seed)
                agg[key] = sim.aggregates()
            d_any = max(abs(agg["circadian_aware"][k] - agg["minimum_admissible_coverage"][k]) for k in AGGREGATES)
            d_medi = abs(agg["circadian_aware"]["medi_mean"] - agg["minimum_admissible_coverage"]["medi_mean"])
            runs += 1; max_any = max(max_any, d_any); max_medi = max(max_medi, d_medi)
            if d_any > TOL:
                n_diff += 1; differing += 1
            medi_diff = max(medi_diff, d_medi)
        records.clear()
        run(room, lambda s: CandidateAudit(params, s), shade, days=days, n_directions=nd, dt_h=0.5, seed=0)
        first = list(records)
        records.clear()
        run(room, lambda s: CandidateAudit(params, s), shade, days=days, n_directions=nd, dt_h=0.5, seed=1)
        seed_independent = seed_independent and (first == list(records))
        step = summarise_candidates(first, params.dgp_close, params.solar_close_w_m2)
        per_setting.append({**setting, "runs_differing": n_diff, "runs": seeds, "max_abs_difference_medi_mean_lx": medi_diff, **step})
        if progress:
            print(f"  {len(per_setting):2d}/48 {setting}  differing runs {n_diff}/{seeds}, rising steps {step['steps_with_medi_rising_in_coverage']}", flush=True)
    steps_total = sum(r["steps"] for r in per_setting)
    rising_total = sum(r["steps_with_medi_rising_in_coverage"] for r in per_setting)
    summary = {
        "analysis": "dynamic_grid_equivalence", "n_settings": len(per_setting), "seeds": seeds,
        "runs_compared": runs, "runs_differing": differing, "settings_exact": sum(1 for r in per_setting if r["runs_differing"] == 0),
        "settings_not_exact": sum(1 for r in per_setting if r["runs_differing"] > 0),
        "max_abs_difference_medi_mean_lx": max_medi, "max_abs_difference_any_aggregate": max_any,
        "distinct_occupied_steps_audited": steps_total, "steps_with_medi_rising_in_coverage": rising_total,
        "worst_relative_rise": max(r["worst_relative_rise"] for r in per_setting),
        "steps_best_admissible_not_smallest": sum(r["steps_best_admissible_not_smallest"] for r in per_setting),
        "candidate_sets_identical_across_seeds": bool(seed_independent),
        "settings_not_exact_by_view_case": dict(Counter(r["view_case"] for r in per_setting if r["runs_differing"] > 0)),
        "settings_not_exact_by_desk_depth": dict(Counter(str(r["desk_depth_m"]) for r in per_setting if r["runs_differing"] > 0)),
        "elapsed_s": round(time.time() - started),
    }
    return summary, per_setting


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-file", type=Path, required=True, help="New JSON file (existing files are not overwritten)")
    ap.add_argument("--grid", choices=["dynamic", "model_default"], default="dynamic")
    a = ap.parse_args()
    if a.out_file.exists():
        raise FileExistsError(a.out_file)
    a.out_file.parent.mkdir(parents=True, exist_ok=True)
    if a.grid == "dynamic":
        summary, per_setting = dynamic_grid_audit()
        a.out_file.write_text(json.dumps({"summary": summary, "per_setting": per_setting}, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
    else:
        from shadeparadox import sensitivity
        out = {"analysis": "melanopic_equivalence", "grid": "model default (4 orientations x 3 depths, window-facing view, four default dates)",
               "result": sensitivity.melanopic_equivalence()}
        a.out_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out["result"], indent=2))
    print(f"Wrote {a.out_file}")


if __name__ == "__main__":
    main()
