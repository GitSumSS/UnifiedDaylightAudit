#!/usr/bin/env python3
"""Benchmark of the reduced model's glare proxy (equation (1) of the manuscript) against evalglare.

What is compared. For each state the glare proxy of the reduced model, evaluated exactly as the controllers evaluate it (from the model's
sampled directions, `shadeparadox.metrics.dgp`), is compared with the daylight glare probability that evalglare computes from a 180-degree
angular fisheye image of the same scene rendered by Radiance (`rpict`, 1,000 x 1,000 pixels). The scene is the one of radiance_benchmark.py:
the same room, the same V(lambda)-weighted grey reflectances, the reduced model's own exterior field (sky, sun, obstruction and ground
radiance multiplied by the glazing's photopic transmittance, seen through an open aperture) and, for coverages above zero, the dark roller
blind as a translucent band with the model's 2% specular opening and 9% diffuse transmittance descending from the window head. There is no
electric lighting. The eye is at the model's eye point and the view is the occupant's heading, so the image is the field the proxy samples.

Two case sets are available.
  dynamic  the 48 dynamic-geometry cases of the transport benchmark (two orientations, desk depths 2.5 and 6.5 m, window-facing and back-wall
           views, 15 January with cloud fraction 0.15 and 15 July with 0.80, 10:00, 12:00 and 15:00) at five blind coverages (0, 25, 50, 75
           and 100%): 60 scenes x 4 views = 240 states. The four views of a scene (two desk depths, two headings) share one Radiance scene
           and one ambient cache, so only the viewpoint changes.
  steps    the states at which the dynamic experiment evaluates the proxy: for each orientation, the five (date, cloud) sky states of the
           three cloud profiles and the 15 occupied half-hour steps (step centres 09:15 to 17:15 without the lunch hour), 4 views each. The
           default coverage is 0 (the open state at which the closing decision is taken).

evalglare is run in its default configuration (constant glare-source threshold of 2,000 cd/m2, peak extraction and low-illuminance correction on,
search radius 0.2 rad), which is the primary comparison, and, for the dynamic set, with two relative-threshold settings (five times the mean luminance
of a 30-degree task area at the view centre, and five times the mean luminance of the whole image) as sensitivity checks. The proxy is
recorded at 128, 256, 512 and 1,024 sampled directions, the rungs of the manuscript's resolution ladder. The DGP formula is re-evaluated from
evalglare's own source table as a consistency check of the output parser. Radiance and evalglare are not themselves validated here against
measurements, and the benchmark does not test spectra, standard CIE skies, electric lighting or shades other than the roller.

    python evalglare_benchmark.py --cases dynamic --out-dir analysis/evalglare_dynamic --workers 2
    python evalglare_benchmark.py --cases steps --view-cases window-facing --out-dir analysis/evalglare_steps --workers 2
    python evalglare_benchmark.py --cases dynamic --merge DIR... --out-dir OUT [--transport-csv analysis/radiance_dynamic/radiance_benchmark.csv]
"""
from __future__ import annotations
import argparse, itertools, json, math, os, subprocess, sys, tempfile, time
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

import radiance_benchmark as rb

COVERAGES = (0.0, 0.25, 0.5, 0.75, 1.0)
PX = 1000
RUNGS = (128, 256, 512, 1024)
DESIGNED_N = 256                      # directions at which the model-side values and the Radiance ingredients are taken
TASK_ANGLE_RAD = 0.5236               # 30-degree task area, evalglare -t
RPICT_EXTRA = ["-ps", "1", "-pj", "0"]  # one ray per pixel, no jitter: deterministic, sun disc not smoothed
THRESHOLDS = (0.35, 0.38)
STEP_SKY_STATES = (("dry_winter", 1, 15, 0.15), ("dry_winter", 1, 15, 0.30), ("dry_winter", 1, 15, 0.80),
                   ("monsoon", 7, 15, 0.80), ("monsoon", 7, 15, 0.30))
DESK_DEPTHS = (2.5, 6.5)
VIEW_CASES = ("window-facing", "back-wall-facing")


# ----------------------------------------------------------------------------------------------------------------------------------
# Cases
# ----------------------------------------------------------------------------------------------------------------------------------
def room_kwargs(orientation, depth, view_case):
    heading = float(orientation) if view_case == "window-facing" else (float(orientation) + 180.0) % 360.0
    return {"orientation_deg": float(orientation), "desk_y_m": float(depth), "window_head_m": 2.7, "window_sill_m": 0.8,
            "window_width_frac": 0.85, "eye_height_m": 1.2, "view_heading_deg": heading}


def occupied_step_centres():
    """Step centres at which the dynamic experiment evaluates occupied states (09:00-17:30 with the 13:00-14:00 lunch absence, dt = 0.5 h)."""
    from shadeparadox.behaviour import Occupancy
    occ, out, t = Occupancy(), [], 7.0
    while t < 19.0 - 1e-9:
        tm = t + 0.25
        if occ.occupied(tm):
            out.append(tm)
        t += 0.5
    return out


def make_scenes(kind, coverages=None, reverse_views=False, view_cases=VIEW_CASES):
    """List of scenes; a scene is one Radiance scene (orientation, sky state, time, coverage) with its viewpoints (four by default).
    reverse_views renders the viewpoints in the opposite order, which changes only the history of the shared ambient cache (a repeat check)."""
    scenes = []
    def views(orientation):
        vs = [(room_kwargs(orientation, d, v), {"desk_depth_m": d, "view_case": v}) for d in DESK_DEPTHS for v in view_cases]
        return vs[::-1] if reverse_views else vs
    if kind == "dynamic":
        covs = COVERAGES if coverages is None else tuple(coverages)
        for orientation, (month, cloud), hour, cov in itertools.product((90, 270), ((1, 0.15), (7, 0.80)), (10.0, 12.0, 15.0), covs):
            scenes.append({"case_set": "dynamic", "orientation_deg": orientation, "month": month, "day": 15, "hour": hour, "cloud": cloud,
                           "date_key": "dry_winter" if month == 1 else "monsoon", "coverage": float(cov), "views": views(orientation)})
    elif kind == "steps":
        covs = (0.0,) if coverages is None else tuple(coverages)
        for orientation, (date_key, month, day, cloud), tm, cov in itertools.product((90, 270), STEP_SKY_STATES, occupied_step_centres(), covs):
            scenes.append({"case_set": "steps", "orientation_deg": orientation, "month": month, "day": day, "hour": tm, "cloud": cloud,
                           "date_key": date_key, "coverage": float(cov), "views": views(orientation)})
    else:
        raise ValueError(kind)
    for s in scenes:
        s["scene_id"] = f"{s['case_set']}_o{s['orientation_deg']}_m{s['month']}_cl{s['cloud']:.2f}_t{s['hour']:.2f}_c{s['coverage']:.2f}"
    return scenes


# ----------------------------------------------------------------------------------------------------------------------------------
# Model side
# ----------------------------------------------------------------------------------------------------------------------------------
def model_state(rk, month, day, hour, cloud, coverage, n, electric=0.0):
    """The reduced model's solution and its glare proxy exactly as the controllers see it (same call path as shadeparadox.sim)."""
    from shadeparadox.metrics import dgp, solar_on_occupant
    from shadeparadox.optics import SHADES, Room, solve
    from shadeparadox.sim import Site, geometry_for, sky_for
    room = Room(name="benchmark", **rk)
    geo = geometry_for(room, n)
    sky, dome = sky_for(Site(), geo, 2026, month, day, hour, cloud)
    sol = solve(room, geo, dome, sky, SHADES["roller_dark"], coverage, electric)
    view = room.view_normal_local()
    g, n_src = dgp(sol, geo.dirs, geo.w, view)
    v = view / np.linalg.norm(view)
    in_fov = (geo.dirs @ v) > 0.0
    lum = sol.eye_luminance
    l_avg = float(np.mean(lum[in_fov])) if in_fov.any() else 0.0
    thr = max(5.0 * l_avg, 500.0)
    src = in_fov & (lum > thr)
    return {"proxy": float(g), "n_sources": int(n_src), "sun_disc": bool(sol.point_sources), "lux_vertical": float(sol.lux_vertical),
            "mean_luminance_fov": l_avg, "source_threshold": float(thr), "source_omega_sr": float(src.sum() * geo.w),
            "source_luminance_mean": float(np.mean(lum[src])) if src.any() else 0.0,
            "solar_w_m2": float(solar_on_occupant(sol)), "medi_lx": float(sol.medi)}


# ----------------------------------------------------------------------------------------------------------------------------------
# Radiance and evalglare
# ----------------------------------------------------------------------------------------------------------------------------------
def render_view(wd: Path, env, eye, view, px, amb: Path, name, rtrace_args):
    out = wd / f"{name}.hdr"
    args = ["rpict", "-vta", "-vh", "180", "-vv", "180", "-vp", *[f"{v:.6f}" for v in eye], "-vd", *[f"{v:.6f}" for v in view], "-vu", "0", "0", "1",
            "-x", str(px), "-y", str(px), *RPICT_EXTRA, *rtrace_args, "-af", str(amb.resolve()), "scene.oct"]
    with open(out, "wb") as fh:
        res = subprocess.run(args, cwd=wd, env=env, stdout=fh, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"rpict failed ({res.returncode}): {res.stderr.strip()[:400]}")
    return out


def parse_evalglare(text: str):
    """Summary dictionary and glare-source table from the output of `evalglare -d`."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    summary_lines = [ln for ln in lines if ln.startswith("dgp") and ":" in ln]
    if not summary_lines:
        raise ValueError("no evalglare summary line in output: " + text[:300])
    names, values = summary_lines[-1].split(":", 1)
    summary = dict(zip(names.split(","), map(float, values.split())))
    sources, header = [], None
    for ln in lines:
        if "No pixels" in ln:
            header = ln.split()[1:]
        elif header and not ln.startswith(("dgp", "warning", "error")) and len(ln.split()) == len(header):
            try:
                sources.append(dict(zip(header, map(float, ln.split()))))
            except ValueError:
                pass
    return summary, sources


def run_evalglare(env, hdr: Path, extra=()):
    res = subprocess.run(["evalglare", "-d", *extra, str(hdr)], env=env, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"evalglare failed ({res.returncode}): {res.stderr.strip()[:300]}")
    return parse_evalglare(res.stdout)


def dgp_from_sources(ev, sources):
    """DGP formula (Wienold and Christoffersen 2006) evaluated from an illuminance and evalglare's own source table, without any correction."""
    term = sum(s["L_s"] ** 2 * s["Omega_s"] / (ev ** 1.87 * s["Posindx"] ** 2) for s in sources)
    return 5.87e-5 * ev + 0.0918 * math.log10(1.0 + term) + 0.16


def eg_configs(px, which):
    c = px / 2.0
    cfg = {"default": []}
    if "task5" in which:
        cfg["task5"] = ["-t", f"{c:g}", f"{c:g}", f"{TASK_ANGLE_RAD}", "-b", "5"]
    if "image5" in which:
        cfg["image5"] = ["-b", "5"]
    return cfg


def run_scene(scene, env, px, rtrace_args, which=("task5", "image5"), keep=None):
    """Render and evaluate the four viewpoints of one scene; returns (state rows, evalglare source rows)."""
    cov, month, day, hour, cloud = scene["coverage"], scene["month"], scene["day"], scene["hour"], scene["cloud"]
    ing_text = None
    cases = []
    for rk, vtag in scene["views"]:
        room, _, ing = rb.model_case(rk, month, day, hour, cloud, DESIGNED_N, coverage=cov)
        text = rb.sky_block(ing) + "\n" + rb.room_block(room, ing)
        if ing_text is None:
            ing_text = text
        elif text != ing_text:
            raise RuntimeError("the views of one scene must share one Radiance scene description")
        cases.append((rk, vtag, room, ing))
    rows, src_rows = [], []
    with tempfile.TemporaryDirectory() as td:
        wd = Path(td)
        (wd / "skybright.cal").write_text(rb.CAL)
        (wd / "scene.rad").write_text(ing_text)
        with open(wd / "scene.oct", "wb") as fh:
            subprocess.run(["oconv", "scene.rad"], cwd=wd, env=env, stdout=fh, check=True)
        amb = wd / "ambient.af"
        for k, (rk, vtag, room, ing) in enumerate(cases):
            R = room.rotation()
            eye = R @ np.array([room.desk_x_m, room.desk_y_m, room.eye_height_m])
            view = R @ room.view_normal_local()
            t0 = time.time()
            hdr = render_view(wd, env, eye, view, px, amb, f"view{k}", rtrace_args)
            t_render = time.time() - t0
            if keep is not None:
                (Path(keep) / f"{scene['scene_id']}_view{k}.hdr").write_bytes(hdr.read_bytes())
            row = {k2: scene[k2] for k2 in ("case_set", "scene_id", "orientation_deg", "month", "hour", "cloud", "date_key", "coverage")}
            row.update(vtag)
            row.update({"view_heading_deg": rk["view_heading_deg"], "sun_in_beam": bool(ing["e_beam_tr"] > 0 and ing["cos_incidence"] > 0),
                        "sun_altitude_deg": ing["sun_altitude_deg"], "cos_incidence": ing["cos_incidence"], "render_seconds": round(t_render, 2)})
            for n in RUNGS:
                m = model_state(rk, month, day, hour, cloud, cov, n)
                row[f"proxy_{n}"] = m["proxy"]
                if n == DESIGNED_N:
                    row.update({"proxy_n_sources": m["n_sources"], "model_sun_disc": m["sun_disc"], "model_lux_vertical": m["lux_vertical"],
                                "model_mean_luminance_fov": m["mean_luminance_fov"], "model_source_threshold": m["source_threshold"],
                                "model_source_omega_sr": m["source_omega_sr"], "model_source_luminance_mean": m["source_luminance_mean"],
                                "model_solar_w_m2": m["solar_w_m2"], "model_medi_lx": m["medi_lx"]})
            row["proxy_256_full_electric"] = model_state(rk, month, day, hour, cloud, cov, DESIGNED_N, electric=1.0)["proxy"]
            row["model_lux_vertical_1024"] = model_state(rk, month, day, hour, cloud, cov, 1024)["lux_vertical"]
            for name, extra in eg_configs(px, which).items():
                summ, sources = run_evalglare(env, hdr, extra)
                if name == "default":
                    ev = summ["E_v"]
                    row.update({"eg_dgp": summ["dgp"], "eg_lux_vertical": ev, "eg_mean_luminance": summ["av_lum"], "eg_background_luminance": summ["lum_backg"],
                                "eg_lux_direct": summ["E_v_dir"], "eg_n_sources": len(sources), "eg_source_luminance_mean": summ["lum_sources"],
                                "eg_source_omega_sr": summ["omega_sources"], "eg_dgp_formula": dgp_from_sources(ev, sources),
                                "eg_dgp_formula_model_ev": dgp_from_sources(row["model_lux_vertical"], sources),
                                "eg_lowlight_correction_active": bool(ev < 500.0), "eg_dgi": summ["dgi"], "eg_ugr": summ["ugr"]})
                    for s in sources:
                        src_rows.append({"scene_id": scene["scene_id"], "desk_depth_m": vtag["desk_depth_m"], "view_case": vtag["view_case"],
                                         **{key: s[key] for key in ("No", "pixels", "L_s", "Omega_s", "Posindx", "xdir", "ydir", "zdir", "r_dgp") if key in s}})
                else:
                    row[f"eg_dgp_{name}"] = summ["dgp"]
                    row[f"eg_n_sources_{name}"] = len(sources)
            rows.append(row)
    return rows, src_rows


# ----------------------------------------------------------------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------------------------------------------------------------
def classify(proxy, reference, threshold, inclusive=False):
    """2 x 2 agreement of 'proxy exceeds the threshold' with 'reference exceeds the threshold' (positive = exceedance)."""
    p = np.asarray(proxy) >= threshold if inclusive else np.asarray(proxy) > threshold
    r = np.asarray(reference) >= threshold if inclusive else np.asarray(reference) > threshold
    tp, fp, fn, tn = int((p & r).sum()), int((p & ~r).sum()), int((~p & r).sum()), int((~p & ~r).sum())
    n = tp + fp + fn + tn
    po = (tp + tn) / n if n else float("nan")
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n) if n else float("nan")
    kappa = (po - pe) / (1.0 - pe) if n and pe < 1.0 else float("nan")
    return {"n": n, "both_exceed": tp, "proxy_only": fp, "evalglare_only": fn, "neither": tn, "agreement": po, "cohen_kappa": kappa,
            "sensitivity_proxy": tp / (tp + fn) if (tp + fn) else float("nan"), "specificity_proxy": tn / (tn + fp) if (tn + fp) else float("nan")}


def continuous(proxy, reference):
    x, y = np.asarray(proxy, float), np.asarray(reference, float)
    d = x - y
    out = {"n": int(len(x)), "median_proxy_minus_evalglare": float(np.median(d)), "p5": float(np.quantile(d, .05)), "p25": float(np.quantile(d, .25)),
           "p75": float(np.quantile(d, .75)), "p95": float(np.quantile(d, .95)), "mean_abs_difference": float(np.mean(np.abs(d))),
           "max_abs_difference": float(np.max(np.abs(d))), "rmse": float(np.sqrt(np.mean(d ** 2)))}
    if len(x) > 2 and np.ptp(x) > 0 and np.ptp(y) > 0:
        out["pearson_r"] = float(np.corrcoef(x, y)[0, 1])
        out["spearman_rho"] = float(np.corrcoef(pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy())[0, 1])    # average ranks for ties
        slope, intercept = np.polyfit(x, y, 1)
        out["ols_evalglare_on_proxy"] = {"slope": float(slope), "intercept": float(intercept)}
    return out


CASE_KEYS = ["orientation_deg", "desk_depth_m", "view_case", "month", "hour", "cloud"]
DGP_LIMIT, SOLAR_LIMIT = 0.38, 100.0
CLUSTER_KEYS = ["orientation_deg", "month", "hour"]          # states of one sky and time share their light field: resampled together


def smallest_admissible(coverage, glare, solar, dgp_limit=DGP_LIMIT, solar_limit=SOLAR_LIMIT):
    """Smallest coverage that meets both limits: where the glare/solar-trigger controller moves from the open state, and, in most settings,
    the state the mEDI-preferring controller selects (Section 4.4). None if no coverage meets both."""
    ok = [float(c) for c, g, s in zip(coverage, glare, solar) if g <= dgp_limit and s <= solar_limit]
    return min(ok) if ok else None


def decision_replay(d, prox="proxy_256", ref="eg_dgp", dgp_limit=DGP_LIMIT, solar_limit=SOLAR_LIMIT):
    """The blind decision of every geometry-time case taken twice from the open state: with the proxy and with evalglare's DGP.
    The solar limit is the model's own in both (it is not benchmarked here)."""
    rows = []
    for key, g in d.groupby(CASE_KEYS):
        g = g.sort_values("coverage")
        if g["coverage"].iloc[0] > 0 or len(g) < 2:
            continue
        cov, sol = g["coverage"].to_numpy(), g["model_solar_w_m2"].to_numpy()
        gp, ge = g[prox].to_numpy(), g[ref].to_numpy()
        rows.append({**dict(zip(CASE_KEYS, key)), "n_coverages": int(len(g)), "solar_open_w_m2": float(sol[0]), "proxy_open": float(gp[0]), "evalglare_open": float(ge[0]),
                     "closes_proxy": bool(gp[0] > dgp_limit or sol[0] > solar_limit), "closes_evalglare": bool(ge[0] > dgp_limit or sol[0] > solar_limit),
                     "glare_closes_proxy": bool(gp[0] > dgp_limit), "glare_closes_evalglare": bool(ge[0] > dgp_limit),
                     "smallest_admissible_proxy": smallest_admissible(cov, gp, sol, dgp_limit, solar_limit),
                     "smallest_admissible_evalglare": smallest_admissible(cov, ge, sol, dgp_limit, solar_limit)})
    return pd.DataFrame(rows)


def summarise_decisions(rep):
    """Counts of cases in which the blind decision differs; 'none admissible' is counted as full closure (the trigger controller's fallback)."""
    if rep.empty:
        return None
    full = lambda s: s.fillna(1.0).to_numpy(float)
    cp, ce = full(rep["smallest_admissible_proxy"]), full(rep["smallest_admissible_evalglare"])
    diff = ce - cp
    def block(m):
        r = rep[m]
        dd = diff[np.asarray(m)]
        return {"n_cases": int(len(r)), "same_decision": int((np.abs(dd) < 1e-9).sum()), "evalglare_closes_more": int((dd > 1e-9).sum()),
                "evalglare_closes_less": int((dd < -1e-9).sum()), "mean_abs_coverage_difference": float(np.abs(dd).mean()) if len(r) else None,
                "closing_from_open_both": int((r["closes_proxy"] & r["closes_evalglare"]).sum()), "closing_proxy_only": int((r["closes_proxy"] & ~r["closes_evalglare"]).sum()),
                "closing_evalglare_only": int((~r["closes_proxy"] & r["closes_evalglare"]).sum()), "closing_neither": int((~r["closes_proxy"] & ~r["closes_evalglare"]).sum())}
    masks = {"all": rep.index == rep.index, "desk_2.5m": rep["desk_depth_m"] == 2.5, "desk_6.5m": rep["desk_depth_m"] == 6.5,
             "window_facing": rep["view_case"] == "window-facing", "back_wall_facing": rep["view_case"] == "back-wall-facing",
             "east_facing": rep["orientation_deg"] == 90, "west_facing": rep["orientation_deg"] == 270,
             "near_window_window_view": (rep["desk_depth_m"] == 2.5) & (rep["view_case"] == "window-facing")}
    out = {k: block(np.asarray(m)) for k, m in masks.items()}
    out["rule"] = ("per geometry-time case, the smallest of the five coverages at which the glare quantity is at most 0.38 and the model's occupant solar "
                   "irradiance at most 100 W/m2, taken with the proxy and with evalglare's default DGP; no admissible coverage counts as 100%")
    out["none_admissible_proxy"] = int(rep["smallest_admissible_proxy"].isna().sum())
    out["none_admissible_evalglare"] = int(rep["smallest_admissible_evalglare"].isna().sum())
    return out


def _kappa_curve(p, r, grid):
    """Cohen's kappa of (p > T) against the boolean reference r for every T of the grid, with the exceedance count."""
    P = p[:, None] > grid[None, :]
    tp, fp = (P & r[:, None]).sum(0), (P & ~r[:, None]).sum(0)
    fn, tn = (~P & r[:, None]).sum(0), (~P & ~r[:, None]).sum(0)
    n = len(p)
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = np.where(pe < 1.0, (po - pe) / (1.0 - pe), np.nan)
    return kappa, po, P.sum(0)


def threshold_calibration(d, prox="proxy_256", ref="eg_dgp", ref_limit=DGP_LIMIT, n_boot=2000, seed=20261204):
    """Proxy threshold that best reproduces evalglare's classification at the control limit, with a cluster bootstrap over the 12 sky-time clusters.
    T_kappa maximises Cohen's kappa; T_count is the threshold at which the proxy exceeds it in as many states as evalglare exceeds the limit."""
    grid = np.round(np.arange(0.20, 0.6001, 0.005), 3)
    p, r = d[prox].to_numpy(float), d[ref].to_numpy(float) > ref_limit
    if r.sum() == 0 or r.sum() == len(r):
        return {"reference_limit": ref_limit, "note": "evalglare exceeds the limit in none or all states; no calibration possible"}
    def pick(pp, rr):
        kappa, po, cnt = _kappa_curve(pp, rr, grid)
        if np.all(np.isnan(kappa)):
            return None
        top = np.flatnonzero(kappa >= np.nanmax(kappa) - 1e-12)
        gap = np.abs(cnt - rr.sum())
        near = np.flatnonzero(gap == gap.min())
        return float(np.median(grid[top])), float(np.nanmax(kappa)), float(np.median(grid[near]))
    t_k, k_max, t_c = pick(p, r)
    kappa, po, cnt = _kappa_curve(p, r, grid)
    i38 = int(np.argmin(np.abs(grid - ref_limit)))
    clusters = d.groupby(CLUSTER_KEYS).indices
    labels = list(clusters)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        idx = np.concatenate([clusters[labels[j]] for j in rng.integers(0, len(labels), len(labels))])
        res = pick(p[idx], r[idx])
        if res is not None:
            boot.append(res)
    boot = np.array(boot)
    q = lambda x: [float(np.quantile(x, .025)), float(np.quantile(x, .975))]
    curve = {f"{t:.2f}": {"kappa": float(kappa[int(np.argmin(np.abs(grid - t)))]), "agreement": float(po[int(np.argmin(np.abs(grid - t)))]),
                          "proxy_exceedances": int(cnt[int(np.argmin(np.abs(grid - t)))])} for t in np.arange(0.28, 0.4601, 0.02)}
    return {"reference_limit": ref_limit, "n_states": int(len(p)), "evalglare_exceedances": int(r.sum()), "threshold_max_kappa": t_k, "kappa_at_max": k_max,
            "agreement_at_max": float(po[int(np.argmin(np.abs(grid - t_k)))]), "kappa_at_0.38": float(kappa[i38]), "agreement_at_0.38": float(po[i38]),
            "threshold_count_matched": t_c, "n_bootstrap": int(len(boot)), "n_clusters": len(labels),
            "ci95_threshold_max_kappa": q(boot[:, 0]) if len(boot) else None, "ci95_threshold_count_matched": q(boot[:, 2]) if len(boot) else None,
            "ci95_kappa_at_max": q(boot[:, 1]) if len(boot) else None, "curve": curve}


def calibration_by_desk(d, n_boot=2000):
    """The same calibration for the window-facing views of each desk depth separately (the back-wall views never approach the limit). The proxy
    under-reads where the beam reaches the near-window desk and not at the deep desk, so one threshold for both can mislead."""
    out = {}
    for depth in sorted(d["desk_depth_m"].unique()):
        sub = d[(d["desk_depth_m"] == depth) & (d["view_case"] == "window-facing")]
        if len(sub):
            out[f"desk_{depth:g}m"] = threshold_calibration(sub, n_boot=n_boot)
    return out


def compare_runs(a, b, keys=("scene_id", "desk_depth_m", "view_case")):
    """Differences in evalglare DGP and illuminance between two renderings of the same states (repeat or ambient-setting check)."""
    m = a.merge(b, on=list(keys), suffixes=("_a", "_b"))
    out = {"n_states": int(len(m))}
    for col in ("eg_dgp", "eg_lux_vertical", "eg_dgp_image5", "eg_dgp_task5"):
        if f"{col}_a" in m and f"{col}_b" in m:
            diff = (m[f"{col}_b"] - m[f"{col}_a"]).abs()
            out[col] = {"median_abs_difference": float(diff.median()), "max_abs_difference": float(diff.max())}
            if col == "eg_lux_vertical":
                rel = diff / m[f"{col}_a"]
                out[col].update({"median_relative_difference": float(rel.median()), "max_relative_difference": float(rel.max())})
    flip = {}
    for thr in THRESHOLDS:
        flip[f"{thr:.2f}"] = int(((m["eg_dgp_a"] > thr) != (m["eg_dgp_b"] > thr)).sum())
    out["classification_changes"] = flip
    return out


def summarise(df, transport_csv=None, version=None):
    d = df.copy()
    out = {"n_states": int(len(d)), "n_scenes": int(d["scene_id"].nunique()), "coverages": sorted(map(float, d["coverage"].unique())), "evalglare_version": version,
           "primary": {"proxy": "proxy_256", "reference": "eg_dgp", "note": "proxy at the designed 256 directions; evalglare default configuration (constant 2,000 cd/m2 threshold)"}}
    groups = {"all": d.index == d.index,
              "open_blind": d["coverage"] == 0, "blind_lowered": d["coverage"] > 0,
              "window_facing": d["view_case"] == "window-facing", "back_wall_facing": d["view_case"] == "back-wall-facing",
              "desk_2.5m": d["desk_depth_m"] == 2.5, "desk_6.5m": d["desk_depth_m"] == 6.5,
              "beam_enters_facade": d["sun_in_beam"], "no_beam": ~d["sun_in_beam"],
              "east_facing": d["orientation_deg"] == 90, "west_facing": d["orientation_deg"] == 270,
              "evalglare_lux_vertical_ge_500": d["eg_lux_vertical"] >= 500,
              "near_threshold_zone_either_ge_0.30": (d["proxy_256"] >= 0.30) | (d["eg_dgp"] >= 0.30)}
    out["continuous_proxy_256_vs_evalglare"] = {k: continuous(d.loc[m, "proxy_256"], d.loc[m, "eg_dgp"]) for k, m in groups.items() if m.sum() > 2}
    out["classification"] = {}
    for thr in THRESHOLDS:
        incl = thr == 0.35
        out["classification"][f"{thr:.2f}"] = {k: classify(d.loc[m, "proxy_256"], d.loc[m, "eg_dgp"], thr, inclusive=incl) for k, m in groups.items() if m.sum() > 0}
    sens = {}
    for ref in [c for c in ("eg_dgp", "eg_dgp_task5", "eg_dgp_image5", "eg_dgp_formula") if c in d.columns]:
        for prox in ("proxy_128", "proxy_256", "proxy_512", "proxy_1024"):
            for thr in THRESHOLDS:
                c = classify(d[prox], d[ref], thr, inclusive=thr == 0.35)
                sens[f"{prox} vs {ref} at {thr:.2f}"] = {k: c[k] for k in ("both_exceed", "proxy_only", "evalglare_only", "neither", "agreement", "cohen_kappa")}
    out["sensitivity_to_configuration_and_resolution"] = sens
    out["evalglare_exceedance_counts"] = {f"{thr:.2f}": {c: int((d[c] > thr).sum()) for c in ("eg_dgp", "eg_dgp_task5", "eg_dgp_image5", "proxy_256", "proxy_1024") if c in d.columns} for thr in THRESHOLDS}
    ev_ratio = (d["eg_lux_vertical"] / d["model_lux_vertical"])
    out["lux_vertical_evalglare_over_model"] = {"median": float(ev_ratio.median()), "p5": float(ev_ratio.quantile(.05)), "p95": float(ev_ratio.quantile(.95))}
    resid = (d["eg_dgp_formula"] - d["eg_dgp"])
    active = d["eg_lowlight_correction_active"]
    clipped = d["eg_dgp"] >= 0.9999            # evalglare caps DGP at 1; the uncapped formula can exceed it
    ok = ~active & ~clipped
    out["parser_check_dgp_formula_minus_evalglare"] = {"n_active_correction_excluded": int(active.sum()), "n_capped_at_1_excluded": int((clipped & ~active).sum()),
        "max_abs_without_correction": float(resid[ok].abs().max()) if ok.any() else None,
        "median_abs_without_correction": float(resid[ok].abs().median()) if ok.any() else None,
        "median_with_correction_active": float(resid[active].median()) if active.any() else None}
    # how much of the proxy-evalglare difference is the illuminance transport and how much the source term
    both = d["eg_dgp_formula_model_ev"] - d["eg_dgp_formula"]
    out["difference_from_illuminance_alone"] = {"median_dgp_with_model_Ev_minus_dgp_with_radiance_Ev": float(both.median()), "p5": float(both.quantile(.05)), "p95": float(both.quantile(.95))}
    elec = d["proxy_256_full_electric"] - d["proxy_256"]
    out["electric_lighting_effect_on_proxy_at_full_output"] = {"max_abs": float(elec.abs().max()), "median": float(elec.median()), "p95_abs": float(elec.abs().quantile(.95))}
    if "model_sun_disc" in d.columns:
        out["model_sun_disc_in_view_states"] = int(d["model_sun_disc"].sum())
    out["decision_replay"] = summarise_decisions(decision_replay(d))
    out["threshold_calibration"] = threshold_calibration(d)
    out["threshold_calibration_window_facing_by_desk"] = calibration_by_desk(d)
    o = d[d["coverage"] == 0]
    if len(o):
        out["open_state_closing"] = {
            "rule": "the closing trigger of the glare/solar-trigger controller at the open blind: glare quantity above 0.38 or the model's occupant solar irradiance above 100 W/m2 (the solar value is the model's in both columns)",
            "glare_only": classify(o["proxy_256"], o["eg_dgp"], DGP_LIMIT),
            "glare_or_solar": classify(((o["proxy_256"] > DGP_LIMIT) | (o["model_solar_w_m2"] > SOLAR_LIMIT)).astype(float),
                                       ((o["eg_dgp"] > DGP_LIMIT) | (o["model_solar_w_m2"] > SOLAR_LIMIT)).astype(float), 0.5)}
    if transport_csv is not None and Path(transport_csv).exists():
        tr = pd.read_csv(transport_csv)
        keys = ["orientation_deg", "desk_depth_m", "view_case", "month", "hour", "cloud"]
        m = d[d["coverage"] == 0].merge(tr[keys + ["radiance_lux_vertical"]], on=keys, how="inner")
        if len(m):
            r = m["eg_lux_vertical"] / m["radiance_lux_vertical"]
            out["qa_evalglare_lux_vertical_over_rtrace_lux_vertical"] = {"n": int(len(m)), "median": float(r.median()), "min": float(r.min()), "max": float(r.max())}
    return out


def summarise_sets(df, transport_csv=None, version=None):
    """One summary per case set and, when the data hold more than one set, the classification and threshold calibration of the pooled states."""
    sets = sorted(df["case_set"].unique())
    if len(sets) == 1:
        return summarise(df, transport_csv, version)
    out = {"case_sets": {s: summarise(df[df["case_set"] == s], transport_csv if s == "dynamic" else None, version) for s in sets}}
    out["pooled"] = {"n_states": int(len(df)), "sets": {s: int((df["case_set"] == s).sum()) for s in sets},
                     "continuous_proxy_256_vs_evalglare": continuous(df["proxy_256"], df["eg_dgp"]),
                     "classification": {f"{thr:.2f}": classify(df["proxy_256"], df["eg_dgp"], thr, inclusive=thr == 0.35) for thr in THRESHOLDS},
                     "threshold_calibration": threshold_calibration(df),
                     "threshold_calibration_window_facing_by_desk": calibration_by_desk(df)}
    return out


# ----------------------------------------------------------------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------------------------------------------------------------
def _init_worker():
    import unified_experiment as ue
    ue.load_official_references()


def _work(args):
    scene, bin_dir, px, rtrace_args, which, part_dir, keep = args
    part = Path(part_dir) / f"{scene['scene_id']}.json"
    if part.exists():
        data = json.loads(part.read_text())
        return scene["scene_id"], data["rows"], data["sources"], 0.0, True
    t0 = time.time()
    env = rb.radiance_env(bin_dir)
    rows, sources = run_scene(scene, env, px, rtrace_args, which, keep)
    part.write_text(json.dumps({"rows": rows, "sources": sources}))
    return scene["scene_id"], rows, sources, time.time() - t0, False


def evalglare_version(env):
    res = subprocess.run(["evalglare", "-v"], env=env, capture_output=True, text=True)
    return (res.stdout + res.stderr).strip().splitlines()[0] if (res.stdout + res.stderr).strip() else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", choices=["dynamic", "steps"], required=True)
    ap.add_argument("--coverages", nargs="+", type=float, help="blind coverages to render (default: all five for dynamic, 0 for steps)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--px", type=int, default=PX, help="fisheye image size in pixels (evalglare recommends 1,000; minimum 800)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--skip", type=int, default=0, help="skip the first N scenes (batching)")
    ap.add_argument("--limit", type=int, help="run at most N scenes after --skip")
    ap.add_argument("--stride", type=int, default=1, help="take every k-th scene after --skip and --limit (repeat checks on a spread of scenes)")
    ap.add_argument("--view-cases", nargs="+", choices=list(VIEW_CASES), default=list(VIEW_CASES),
                    help="render only these view cases (the steps set is run for the window-facing view, the only one that comes near the glare limit)")
    ap.add_argument("--reverse-views", action="store_true", help="render the four viewpoints of each scene in reverse order (repeat check of the ambient cache history)")
    ap.add_argument("--near-limit-of", type=Path, metavar="DIR", help="render only the scenes of DIR/evalglare_benchmark.csv that contain a state whose proxy or evalglare DGP lies within --band of "
                    "the 0.38 limit (repeat checks where a small change could flip a classification)")
    ap.add_argument("--band", type=float, default=0.06, help="half-width of the band around 0.38 for --near-limit-of")
    ap.add_argument("--compare", nargs=2, type=Path, metavar=("DIR_A", "DIR_B"), help="compare evalglare_benchmark.csv of two runs of the same states and write repeat_check.json")
    ap.add_argument("--no-alt-configs", action="store_true", help="run only the default evalglare configuration")
    ap.add_argument("--keep-images", type=int, default=0, help="keep the HDR images of the first N scenes (inspection only)")
    ap.add_argument("--radiance-bin", type=Path)
    ap.add_argument("--rtrace-args", nargs="*", default=rb.DEFAULT_RTRACE, help="Radiance ambient and sampling options passed to rpict")
    ap.add_argument("--rtrace-set", nargs="+", metavar="OPTION=VALUE", help="change values of the default Radiance options without retyping them, e.g. ad=4096 as=2048 "
                    "(repeat check of the ambient sampling; the option must be in the default list)")
    ap.add_argument("--merge", nargs="+", type=Path, help="merge evalglare_benchmark.csv files from several batch directories and summarise")
    ap.add_argument("--transport-csv", type=Path, help="radiance_benchmark.csv of the dynamic transport benchmark (QA of evalglare's illuminance against rtrace)")
    ap.add_argument("--resume", action="store_true", help="continue in an existing output directory, reusing finished scenes")
    a = ap.parse_args()
    if a.out_dir.exists() and any(a.out_dir.iterdir()) and not a.resume:
        raise FileExistsError(f"Output directory must be new or empty: {a.out_dir}")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if a.rtrace_set:
        args = list(a.rtrace_args)
        for item in a.rtrace_set:
            key, value = item.split("=", 1)
            args[args.index("-" + key.lstrip("-")) + 1] = value          # ValueError if the option is not in the list
        a.rtrace_args = args
    if a.compare:
        res = compare_runs(pd.read_csv(a.compare[0] / "evalglare_benchmark.csv"), pd.read_csv(a.compare[1] / "evalglare_benchmark.csv"))
        (a.out_dir / "repeat_check.json").write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2)); return
    env = rb.radiance_env(a.radiance_bin)
    version = evalglare_version(env)
    if a.merge:
        df = pd.concat([pd.read_csv(p / "evalglare_benchmark.csv") for p in a.merge], ignore_index=True).drop_duplicates(subset=["scene_id", "desk_depth_m", "view_case"])
        df.to_csv(a.out_dir / "evalglare_benchmark.csv", index=False)
        srcs = [pd.read_csv(p / "evalglare_sources.csv") for p in a.merge if (p / "evalglare_sources.csv").exists()]
        if srcs:
            pd.concat(srcs, ignore_index=True).drop_duplicates().to_csv(a.out_dir / "evalglare_sources.csv", index=False)
        summary = summarise_sets(df, a.transport_csv, version)
        rep = decision_replay(df)
        if len(rep):
            rep.to_csv(a.out_dir / "evalglare_decisions.csv", index=False)
        (a.out_dir / "evalglare_benchmark_summary.json").write_text(json.dumps(summary, indent=2)); print(json.dumps(summary.get("classification", summary.get("pooled", {}).get("classification")), indent=1)); return
    scenes = make_scenes(a.cases, a.coverages, a.reverse_views, tuple(a.view_cases))
    if a.near_limit_of:
        first = pd.read_csv(a.near_limit_of / "evalglare_benchmark.csv")
        near = first[((first["eg_dgp"] - DGP_LIMIT).abs() <= a.band) | ((first["proxy_256"] - DGP_LIMIT).abs() <= a.band)]
        scenes = [s for s in scenes if s["scene_id"] in set(near["scene_id"])]
        print(f"  {len(scenes)} scenes with a state within {a.band} of {DGP_LIMIT} in {a.near_limit_of}", flush=True)
    scenes = scenes[a.skip:(a.skip + a.limit) if a.limit else None][::max(1, a.stride)]
    parts = a.out_dir / "parts"; parts.mkdir(exist_ok=True)
    keep_dir = None
    if a.keep_images:
        keep_dir = a.out_dir / "images"; keep_dir.mkdir(exist_ok=True)
    which = () if a.no_alt_configs else ("task5", "image5")
    jobs = [(s, a.radiance_bin, a.px, a.rtrace_args, which, str(parts), str(keep_dir) if (keep_dir and i < a.keep_images) else None) for i, s in enumerate(scenes)]
    rows, srcs, started, done = [], [], time.time(), 0
    with ProcessPoolExecutor(max_workers=max(1, a.workers), initializer=_init_worker) as pool:
        for sid, r, s, dt, cached in pool.map(_work, jobs):
            rows += r; srcs += s; done += 1
            print(f"  {done}/{len(jobs)} {sid} ({'cached' if cached else f'{dt:.0f} s'}; elapsed {time.time() - started:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(a.out_dir / "evalglare_benchmark.csv", index=False)
    pd.DataFrame(srcs).to_csv(a.out_dir / "evalglare_sources.csv", index=False)
    rep = decision_replay(df)
    if len(rep):
        rep.to_csv(a.out_dir / "evalglare_decisions.csv", index=False)
    meta = {"evalglare_version": version, "radiance_version": subprocess.run(["rtrace", "-version"], env=env, capture_output=True, text=True).stdout.strip(),
            "px": a.px, "rpict_options": RPICT_EXTRA + list(a.rtrace_args), "evalglare_configurations": {k: v for k, v in eg_configs(a.px, which).items()},
            "model_directions_designed": DESIGNED_N, "model_directions_recorded": list(RUNGS), "case_set": a.cases, "coverages": sorted({s["coverage"] for s in scenes})}
    summary = {**meta, **summarise(df, a.transport_csv, version)}
    (a.out_dir / "evalglare_benchmark_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["classification"]["0.38"]["all"], indent=1))


if __name__ == "__main__":
    main()
