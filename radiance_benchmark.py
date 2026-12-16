#!/usr/bin/env python3
"""Photopic transport benchmark of the reduced model against Radiance (rtrace).

What is compared. For each case the reduced model's photopic vertical illuminance at the eye (the quantity from which
its melanopic EDI is formed) is compared with Radiance for the same room geometry, the same surface reflectances, the
same sky luminance field, sun and obstruction/ground radiance, with the blind open and no electric light. The exterior
field is not a Radiance sky model: it is the reduced model's own sky (Rayleigh, aerosol and cloud components with the model's
angular shapes, continuous normalisation) written as a Radiance brightness function, so the comparison isolates the
interior light transport (single-patch radiosity, window treated as a diffuse emitter for interior patches, sampled
directions) from the sky model. The window is an open aperture and every exterior radiance is multiplied by the glazing's
photopic transmittance, which equals the reduced model's angle-independent glazing.

A lowered roller blind can be included (--cases static_blind): the covered band descends from the window head and is a
translucent Radiance surface whose specular opening and diffuse transmittance equal the reduced model's (2% and 9% x the fabric's
photopic transmittance for the dark roller), calibrated against known transmittances.

What is not compared: spectra (interior reflectances are V(lambda)-weighted grey values, so melanopic content of the
transported light is not tested), standard CIE skies, the glare proxy, venetian or light shades and electric lighting, and
Radiance is not itself validated here against measurements.

Requires Radiance binaries (oconv, rtrace): `pip install pyradiance` provides them, or pass --radiance-bin.

    python radiance_benchmark.py --cases static --out-dir analysis/radiance_static
    python radiance_benchmark.py --cases dynamic --out-dir analysis/radiance_dynamic
    python radiance_benchmark.py --cases static_blind --out-dir analysis/radiance_static_blind     # blind coverage 0.5
    python radiance_benchmark.py --cases static_blind --merge DIR... --out-dir OUT --open-csv analysis/radiance_static/radiance_benchmark.csv
    python radiance_benchmark.py --selfcheck --out-dir analysis/radiance_selfcheck
    python radiance_benchmark.py --height-check --out-dir analysis/radiance_height_check      # horizontal illuminance at 0.8 m vs the 1.2 m eye point
"""
from __future__ import annotations
import argparse, itertools, json, math, os, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for package in ("streetlux", "shadeparadox", "specdebt"):
    path = ROOT / "source" / package
    if path.exists():
        sys.path.insert(0, str(path))
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

OMEGA_SUN = 6.8e-5
SUN_DISC_DEG = 2.0 * math.degrees(math.acos(1.0 - OMEGA_SUN / (2.0 * math.pi)))
N_NORM = 400_000          # directions for the continuous normalisation of the sky shapes
# Eight ambient bounces and 1,024 ambient divisions gave eye illuminances within about 1% of ab 8 / ad 4,096 and ab 10 in test cases.
DEFAULT_RTRACE = ["-ab", "8", "-ad", "1024", "-as", "512", "-aa", "0.2", "-ar", "64", "-lw", "1e-4", "-ds", "0.2", "-dt", "0.1", "-dc", "0.5", "-dr", "1", "-dp", "256"]

CAL = """{ Reduced-model sky as a Radiance brightness function (radiance in W/m2/sr; luminance = 179 * value).
  arg(1)-arg(3) sun direction (E, N, up); arg(4)-arg(6) transmitted photopic horizontal illuminance of the Rayleigh, aerosol and cloud
  components; arg(7)-arg(9) their continuous normalisation integrals; arg(10) obstruction luminance; arg(11) ground luminance;
  arg(12) sin(obstruction elevation). }
hg(c, g) : (1 - g*g) / (1 + g*g - 2*g*c)^1.5 ;
cg = Dx*arg(1) + Dy*arg(2) + Dz*arg(3) ;
path = (1 - exp(-0.32/max(Dz, 0.001))) / (1 - exp(-0.32)) ;
lsky = arg(4)*(1 + cg*cg)*path/arg(7) + arg(5)*hg(cg, 0.65)*path/arg(8) + arg(6)*(1 + 2*Dz)/3/arg(9) ;
skybr = if(Dz - arg(12), lsky, if(Dz, arg(10), arg(11))) / 179 ;
"""


def radiance_env(bin_dir=None):
    env = dict(os.environ)
    if bin_dir is None:
        try:
            import pyradiance
            bin_dir = Path(pyradiance.__file__).resolve().parent / "bin"
        except ImportError:
            raise SystemExit("Radiance not found: install pyradiance or pass --radiance-bin")
    bin_dir = Path(bin_dir)
    lib = bin_dir.parent / "lib"
    if lib.exists():
        env["RAYPATH"] = os.curdir + os.pathsep + str(lib) + os.pathsep + env.get("RAYPATH", "")   # "." so that rtrace finds skybright.cal
    env["PATH"] = str(bin_dir) + os.pathsep + env["PATH"]
    return env


def photopic_grey(name):
    from streetlux import spectra
    m, v = np.asarray(spectra.material(name), float), np.asarray(spectra.V_LAMBDA, float)
    return float(np.sum(m * v) / np.sum(v))


def photopic_glazing(name):
    from streetlux import spectra
    t, v = np.asarray(spectra.glazing(name), float), np.asarray(spectra.V_LAMBDA, float)
    return float(np.sum(t * v) / np.sum(v))


def sky_shapes(sun_dir, n=N_NORM):
    """Continuous normalisation of the model's three sky shapes (integral of shape*cosZ over the upper hemisphere)."""
    from streetlux.sky import fibonacci_sphere, _hg
    d = fibonacci_sphere(n)
    w = 4.0 * math.pi / n
    up = d[:, 2] > 0
    cg = d @ sun_dir
    cz = np.clip(d[:, 2], 1e-3, None)
    path = (1.0 - np.exp(-0.32 / cz)) / (1.0 - math.exp(-0.32))
    cosz = np.clip(d[:, 2], 0, None)
    shapes = (np.where(up, (1 + cg ** 2) * path, 0.0), np.where(up, _hg(cg, 0.65) * path, 0.0),
              np.where(up, (1 + 2 * cosz) / 3.0, 0.0))
    return [float(np.sum(s * cosz * w)) for s in shapes]


def model_case(room_kwargs, month, day, hour, cloud, n_model=192, n_radiance_norm=N_NORM, ingredients=True, coverage=0.0):
    """Reduced-model solution and the photopic ingredients Radiance needs, for one case."""
    from streetlux import photometry, spectra
    from shadeparadox.optics import SHADES, Room, solve
    from shadeparadox.sim import Site, geometry_for, sky_for
    room = Room(name="benchmark", **room_kwargs)
    geo = geometry_for(room, n_model)
    sky, dome = sky_for(Site(), geo, 2026, month, day, hour, cloud)
    shade = SHADES["roller_dark"]
    sol = solve(room, geo, dome, sky, shade, coverage, 0.0)
    tau = np.asarray(spectra.glazing(room.glazing), float)
    il = lambda s: float(photometry.illuminance(np.asarray(s, float)))
    ghi = np.asarray(sky.global_horizontal, float)
    sun_up = bool(sky.sun.up)
    sun_dir = np.asarray(dome.sun_dir, float)
    if not ingredients:
        return room, sol, None
    n_out = room.rotation() @ np.array([0.0, -1.0, 0.0])      # outward facade normal in world coordinates
    cos_inc = float(sun_dir @ n_out)
    ing = {"sun_up": sun_up, "cos_incidence": cos_inc, "sun_dir": sun_dir.tolist(), "sun_altitude_deg": float(sky.sun.altitude_deg),
           "e_ray": il(sky.diffuse_rayleigh * tau), "e_aer": il(sky.diffuse_aerosol * tau), "e_cld": il(sky.diffuse_cloud * tau),
           "l_obs": il(np.asarray(spectra.material(room.obstruction_material), float) * ghi * 0.5 / math.pi * tau),
           "l_gnd": il(np.asarray(spectra.material(room.ground_material), float) * ghi / math.pi * tau),
           "e_beam_tr": il(np.asarray(sky.beam_normal, float) * tau) if (sun_up and sky.sun.altitude_deg > room.obstruction_deg) else 0.0,
           "rho_wall": photopic_grey(room.wall_material), "rho_ceiling": photopic_grey(room.ceiling_material),
           "rho_floor": photopic_grey(room.floor_material), "sin_obst": math.sin(math.radians(room.obstruction_deg)),
           "coverage": float(coverage), "clear_below": float(shade.covered_band(room, coverage)),
           "t_spec": float(shade.openness), "t_diff": float(shade.diffuse_transmittance * photopic_glazing(shade.fabric))}
    ing["norm"] = sky_shapes(sun_dir, n_radiance_norm) if sun_up else [1.0, 1.0, 1.0]
    return room, sol, ing


def sky_block(ing):
    a = ing
    params = a["sun_dir"] + [a["e_ray"], a["e_aer"], a["e_cld"]] + a["norm"] + [a["l_obs"], a["l_gnd"], a["sin_obst"]]
    text = (f"void brightfunc skyfunc\n2 skybr skybright.cal\n0\n{len(params)} " + " ".join(f"{v:.9g}" for v in params) + "\n\n"
            "skyfunc glow sky_glow\n0\n0\n4 1 1 1 0\n\n"
            "sky_glow source sky\n0\n0\n4 0 0 1 180\n\nsky_glow source ground\n0\n0\n4 0 0 -1 180\n")
    if a["e_beam_tr"] > 0:
        r = a["e_beam_tr"] / OMEGA_SUN / 179.0
        text += (f"\nvoid light solar\n0\n0\n3 {r:.9g} {r:.9g} {r:.9g}\n\nsolar source sun\n0\n0\n4 "
                 + " ".join(f"{v:.9g}" for v in a["sun_dir"]) + f" {SUN_DISC_DEG:.6f}\n")
    return text


def room_block(room, ing):
    R = room.rotation()
    W, D, H = room.width_m, room.depth_m, room.height_m
    cx, hw = W / 2.0, W * room.window_width_frac / 2.0
    sill, head = room.window_sill_m, room.window_head_m
    def poly(name, mod, pts):
        w = [R @ np.asarray(p, float) for p in pts]
        return f"{mod} polygon {name}\n0\n0\n{3 * len(w)}\n" + "\n".join("  " + " ".join(f"{c:.6f}" for c in v) for v in w) + "\n"
    out = [f"void plastic wall_m 0 0 5 {ing['rho_wall']:.6f} {ing['rho_wall']:.6f} {ing['rho_wall']:.6f} 0 0\n",
           f"void plastic ceil_m 0 0 5 {ing['rho_ceiling']:.6f} {ing['rho_ceiling']:.6f} {ing['rho_ceiling']:.6f} 0 0\n",
           f"void plastic floor_m 0 0 5 {ing['rho_floor']:.6f} {ing['rho_floor']:.6f} {ing['rho_floor']:.6f} 0 0\n"]
    out.append(poly("floor", "floor_m", [(0, 0, 0), (W, 0, 0), (W, D, 0), (0, D, 0)]))
    out.append(poly("ceiling", "ceil_m", [(0, 0, H), (0, D, H), (W, D, H), (W, 0, H)]))
    out.append(poly("left", "wall_m", [(0, 0, 0), (0, D, 0), (0, D, H), (0, 0, H)]))
    out.append(poly("right", "wall_m", [(W, 0, 0), (W, 0, H), (W, D, H), (W, D, 0)]))
    out.append(poly("back", "wall_m", [(0, D, 0), (W, D, 0), (W, D, H), (0, D, H)]))
    # facade (y = 0) with the window left open
    out.append(poly("fac_l", "wall_m", [(0, 0, 0), (0, 0, H), (cx - hw, 0, H), (cx - hw, 0, 0)]))
    out.append(poly("fac_r", "wall_m", [(cx + hw, 0, 0), (cx + hw, 0, H), (W, 0, H), (W, 0, 0)]))
    out.append(poly("fac_b", "wall_m", [(cx - hw, 0, 0), (cx - hw, 0, sill), (cx + hw, 0, sill), (cx + hw, 0, 0)]))
    out.append(poly("fac_t", "wall_m", [(cx - hw, 0, head), (cx - hw, 0, H), (cx + hw, 0, H), (cx + hw, 0, head)]))
    if ing.get("coverage", 0.0) > 1e-9:
        t_tot = ing["t_spec"] + ing["t_diff"]
        out.append(f"void trans fabric 0 0 7 {t_tot:.6f} {t_tot:.6f} {t_tot:.6f} 0 0 1 {ing['t_spec'] / t_tot:.6f}\n")
        out.append(poly("shade_band", "fabric", [(cx - hw, 0, ing["clear_below"]), (cx + hw, 0, ing["clear_below"]), (cx + hw, 0, head), (cx - hw, 0, head)]))
    return "\n".join(out)


def rtrace_value(workdir, env, points, rtrace_args):
    """Run oconv and rtrace; returns photopic illuminance (lx) for each 'x y z dx dy dz' point."""
    with open(workdir / "scene.oct", "wb") as fh:
        subprocess.run(["oconv", "scene.rad"], cwd=workdir, env=env, stdout=fh, check=True)
    res = subprocess.run(["rtrace", "-h", "-I+", *rtrace_args, "scene.oct"], cwd=workdir, env=env, input="\n".join(points) + "\n",
                         capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"rtrace failed ({res.returncode}): {res.stderr.strip()[:500]}")
    rows = [list(map(float, ln.split()[:3])) for ln in res.stdout.strip().splitlines()]
    return [179.0 * (0.265 * r + 0.670 * g + 0.065 * b) for r, g, b in rows]


def run_case(room_kwargs, month, day, hour, cloud, env, rtrace_args, n_model=192, n_model_converged=2048, keep=None, coverage=0.0):
    room, sol, ing = model_case(room_kwargs, month, day, hour, cloud, n_model, coverage=coverage)
    _, sol_c, _ = model_case(room_kwargs, month, day, hour, cloud, n_model_converged, ingredients=False, coverage=coverage)
    R = room.rotation()
    eye = R @ np.array([room.desk_x_m, room.desk_y_m, room.eye_height_m])
    nv = R @ room.view_normal_local()
    pts = [" ".join(f"{v:.6f}" for v in (*eye, *nv)), " ".join(f"{v:.6f}" for v in (*eye, 0, 0, 1))]
    with tempfile.TemporaryDirectory() as td:
        wd = Path(td)
        (wd / "skybright.cal").write_text(CAL)
        (wd / "scene.rad").write_text(sky_block(ing) + "\n" + room_block(room, ing))
        t = time.time(); vals = rtrace_value(wd, env, pts, rtrace_args); dt = time.time() - t
        if keep: (Path(keep) / "scene.rad").write_text((wd / "scene.rad").read_text()); (Path(keep) / "skybright.cal").write_text(CAL)
    beam_enters = bool(ing["e_beam_tr"] > 0 and ing["cos_incidence"] > 0)
    return {"model_lux_vertical": sol.lux_vertical, "model_lux_vertical_converged": sol_c.lux_vertical, "radiance_lux_vertical": vals[0],
            "model_lux_horizontal": sol.lux_workplane, "radiance_lux_horizontal": vals[1], "model_medi_lx": sol.medi,
            "coverage": coverage, "sun_in_beam": beam_enters, "sun_altitude_deg": ing["sun_altitude_deg"], "cos_incidence": ing["cos_incidence"], "rtrace_seconds": dt}


def selfcheck(env, rtrace_args):
    """Radiance reads the sky correctly: horizontal illuminance without any room equals the same field integrated in Python."""
    room, sol, ing = model_case(dict(orientation_deg=270.0, desk_y_m=3.0, window_head_m=2.7, window_sill_m=0.8, window_width_frac=0.85, eye_height_m=1.2, view_heading_deg=270.0), 7, 15, 11.0, 0.5)
    from streetlux.sky import fibonacci_sphere, _hg
    d = fibonacci_sphere(N_NORM); w = 4 * math.pi / N_NORM; sv = np.array(ing["sun_dir"])
    cg = d @ sv; cz = np.clip(d[:, 2], 1e-3, None); path = (1 - np.exp(-0.32 / cz)) / (1 - math.exp(-0.32))
    lsky = (ing["e_ray"] * (1 + cg ** 2) * path / ing["norm"][0] + ing["e_aer"] * _hg(cg, 0.65) * path / ing["norm"][1]
            + ing["e_cld"] * (1 + 2 * d[:, 2]) / 3 / ing["norm"][2])
    L = np.where(d[:, 2] > ing["sin_obst"], lsky, np.where(d[:, 2] > 0, ing["l_obs"], ing["l_gnd"]))
    target_h = float(np.sum(np.clip(d[:, 2], 0, None) * L * w)) + ing["e_beam_tr"] * max(sv[2], 0.0)
    target_down = float(np.sum(np.clip(-d[:, 2], 0, None) * L * w))
    target_sky = target_h - ing["e_beam_tr"] * max(sv[2], 0.0)
    with tempfile.TemporaryDirectory() as td:
        wd = Path(td); (wd / "skybright.cal").write_text(CAL); (wd / "scene.rad").write_text(sky_block(ing))
        up, down = rtrace_value(wd, env, ["0 0 0 0 0 1", "0 0 0 0 0 -1"], rtrace_args)
        sky_only = dict(ing, e_beam_tr=0.0); (wd / "scene.rad").write_text(sky_block(sky_only))
        up_sky, = rtrace_value(wd, env, ["0 0 0 0 0 1"], rtrace_args)
    return {"horizontal_up_radiance": up, "horizontal_up_python": target_h, "ratio_up": up / target_h,
            "sky_only_up_radiance": up_sky, "sky_only_up_python": target_sky, "ratio_sky_only_up": up_sky / target_sky,
            "sun_only_up_radiance": up - up_sky, "sun_only_up_python": ing["e_beam_tr"] * max(sv[2], 0.0),
            "horizontal_down_radiance": down, "horizontal_down_python": target_down, "ratio_down": down / target_down,
            "sun_in_beam": ing["e_beam_tr"] > 0}


def height_check(env, rtrace_args, heights=(1.2, 0.8)):
    """Radiance horizontal illuminance at a desk-plane height (0.8 m) relative to the 1.2 m eye point, for 24 dynamic-geometry cases.
    The reduced model dims electric light to 500 lx at the eye point only; this shows whether that is a conservative proxy for a desk plane."""
    rows = []
    for o, dp, (mo, cl), hr in itertools.product((90, 270), (2.5, 6.5), ((1, 0.15), (7, 0.80)), (10.0, 12.0, 15.0)):
        rk = {"orientation_deg": float(o), "desk_y_m": float(dp), "window_head_m": 2.7, "window_sill_m": 0.8, "window_width_frac": 0.85,
              "eye_height_m": 1.2, "view_heading_deg": float(o)}
        room, sol, ing = model_case(rk, mo, 15, hr, cl, 192)
        R = room.rotation()
        pts = [" ".join(f"{v:.6f}" for v in (*(R @ np.array([room.desk_x_m, room.desk_y_m, z])), 0, 0, 1)) for z in heights]
        with tempfile.TemporaryDirectory() as td:
            wd = Path(td); (wd / "skybright.cal").write_text(CAL); (wd / "scene.rad").write_text(sky_block(ing) + "\n" + room_block(room, ing))
            v = rtrace_value(wd, env, pts, rtrace_args)
        rows.append({"orientation_deg": o, "desk_depth_m": dp, "month": mo, "hour": hr, "cloud": cl, "eh_eye_lx": v[0], "eh_desk_lx": v[1],
                     "ratio_desk_over_eye": v[1] / v[0], "sun_in_beam": bool(ing["e_beam_tr"] > 0 and ing["cos_incidence"] > 0)})
    return pd.DataFrame(rows)


def static_cases(headings=(0, 45, 90, 135, 180, 225, 270, 315), hours=(9.0, 11.0, 13.0), months=(1, 7), clouds=(0.15, 0.50, 0.85)):
    for h, hr, mo, cl in itertools.product(headings, hours, months, clouds):
        yield ({"orientation_deg": 270.0, "desk_y_m": 3.0, "window_head_m": 2.7, "window_sill_m": 0.8, "window_width_frac": 0.85,
                "eye_height_m": 1.2, "view_heading_deg": float(h)}, mo, 15, hr, cl,
               {"set": "static", "view_heading_deg": h, "hour": hr, "month": mo, "cloud": cl, "orientation_deg": 270.0, "desk_depth_m": 3.0})


def static_blind_cases(headings=(0, 90, 180, 270), hours=(9.0, 11.0, 13.0), months=(1, 7), clouds=(0.50,), coverage=0.5):
    """Static cases with a half-lowered dark roller blind (a subset of the open-blind design, same factor levels)."""
    for rk, mo, day, hr, cl, tag in static_cases(headings, hours, months, clouds):
        yield rk, mo, day, hr, cl, {**tag, "set": "static_blind", "coverage": coverage}


def dynamic_cases(hours=(10.0, 12.0, 15.0)):
    import unified_experiment as ue
    for o, dp, vc, (mo, cl) in itertools.product((90, 270), (2.5, 6.5), ("window-facing", "back-wall-facing"), ((1, 0.15), (7, 0.80))):
        for hr in hours:
            heading = o if vc == "window-facing" else (o + 180) % 360
            yield ({"orientation_deg": float(o), "desk_y_m": float(dp), "window_head_m": 2.7, "window_sill_m": 0.8,
                    "window_width_frac": 0.85, "eye_height_m": 1.2, "view_heading_deg": float(heading)}, mo, 15, hr, cl,
                   {"set": "dynamic", "orientation_deg": o, "desk_depth_m": dp, "view_case": vc, "month": mo, "hour": hr, "cloud": cl})


def summarise(df, study=None, threshold=250.0, run_dir=None, blind_df=None, open_df=None):
    """Summary of Radiance/model ratios; for the static set also the effect on the 250-lx decision statistics."""
    def dist(r):
        return {"median": float(r.median()), "p5": float(r.quantile(.05)), "p25": float(r.quantile(.25)), "p75": float(r.quantile(.75)),
                "p95": float(r.quantile(.95)), "min": float(r.min()), "max": float(r.max())}
    r = df["radiance_lux_vertical"] / df["model_lux_vertical"]
    rc = df["radiance_lux_vertical"] / df["model_lux_vertical_converged"]
    out = {"n_cases": int(len(df)), "ratio_radiance_over_model_192": dist(r), "ratio_radiance_over_model_converged": dist(rc),
           "median_abs_relative_difference_192": float(((df["radiance_lux_vertical"] - df["model_lux_vertical"]).abs() / df["radiance_lux_vertical"]).median()),
           "share_within_20pct_192": float(((r > 0.8) & (r < 1.25)).mean()), "ratio_horizontal_median": float((df["radiance_lux_horizontal"] / df["model_lux_horizontal"]).median())}
    for name, mask in (("beam_enters_window", df["sun_in_beam"]), ("no_beam", ~df["sun_in_beam"])):
        if mask.any():
            out[f"ratio_{name}"] = {"n": int(mask.sum()), **dist(r[mask])}
    if "view_case" in df.columns:
        for name, g in df.groupby("desk_depth_m"):
            out[f"ratio_desk_depth_{name}"] = {"n": int(len(g)), **dist(g["radiance_lux_vertical"] / g["model_lux_vertical"])}
    if (df["set"] == "static").all():
        piv = lambda c: df.groupby(["month", "hour", "cloud", "view_heading_deg"])[c].first().unstack("view_heading_deg")
        out["view_contrast_E270_over_E90"] = {"model_median": float((piv("model_lux_vertical")[270] / piv("model_lux_vertical")[90]).median()),
                                              "radiance_median": float((piv("radiance_lux_vertical")[270] / piv("radiance_lux_vertical")[90]).median())}
        if run_dir is not None:
            out["full_grid_propagation"] = propagate_full_grid(df, run_dir)                      # assumes the open-blind ratios carry over
            if blind_df is not None:
                out["full_grid_propagation_blind_specific"] = propagate_full_grid(df, run_dir, blind_df=blind_df)
                out["blind_comparison"] = blind_comparison(df, blind_df)[0]
        model = df["model_medi_lx"].to_numpy(); scaled = model * r.to_numpy()
        ym, ys = model >= threshold, scaled >= threshold
        pm, ps = ym.mean(), ys.mean()
        out["static_decision_link"] = {"threshold_lx": threshold, "assumption": "mEDI scales with photopic vertical illuminance (spectrally grey interior transport)",
            "model_minority_share": float(min(pm, 1 - pm)), "model_pairwise_disagreement": float(2 * pm * (1 - pm)),
            "radiance_scaled_minority_share": float(min(ps, 1 - ps)), "radiance_scaled_pairwise_disagreement": float(2 * ps * (1 - ps)),
            "labels_changed": int((ym != ys).sum()), "n": int(len(df)),
            "labels_changed_model_pass_to_fail": int((ym & ~ys).sum()), "labels_changed_fail_to_pass": int((~ym & ys).sum())}
        if study is not None:
            mrg = df.merge(study, on=["view_heading_deg", "hour", "month", "cloud"], how="left")
            out["benchmark_model_matches_study_medi_max_abs_lx"] = float((mrg["model_medi_lx"] - mrg["study_medi_lx"]).abs().max())
    if (df["set"] == "static_blind").all():
        if open_df is not None:
            out["blind_comparison"] = blind_comparison(open_df, df)[0]
        if study is not None:
            mrg = df.merge(study, on=["view_heading_deg", "hour", "month", "cloud"], how="left")
            out["benchmark_model_matches_study_medi_max_abs_lx"] = float((mrg["model_medi_lx"] - mrg["study_medi_lx"]).abs().max())
    return out


def blind_comparison(open_df, blind_df):
    """Paired comparison of the Radiance/model ratio with and without the half-lowered blind for the same settings."""
    keys = ["view_heading_deg", "hour", "month", "cloud"]
    o = open_df.assign(r_open=open_df["radiance_lux_vertical"] / open_df["model_lux_vertical"])[keys + ["r_open", "sun_in_beam"]]
    b = blind_df.assign(r_blind=blind_df["radiance_lux_vertical"] / blind_df["model_lux_vertical"])[keys + ["r_blind", "sun_in_beam"]]
    m = b.merge(o, on=keys, suffixes=("_blind", "_open"))
    m["k"] = m["r_blind"] / m["r_open"]
    q = lambda x: {"median": float(x.median()), "p5": float(x.quantile(.05)), "p95": float(x.quantile(.95)), "min": float(x.min()), "max": float(x.max())}
    return {"n_paired": int(len(m)), "ratio_open_blind": q(m["r_open"]), "ratio_half_lowered_blind": q(m["r_blind"]), "blind_over_open_ratio": q(m["k"]),
            "correlation_of_ratios": float(m[["r_open", "r_blind"]].corr().iloc[0, 1]),
            "median_ratio_by_view_heading": {"open": {str(int(h)): float(g["r_open"].median()) for h, g in m.groupby("view_heading_deg")},
                                              "half_lowered": {str(int(h)): float(g["r_blind"].median()) for h, g in m.groupby("view_heading_deg")}}}, m


def propagate_full_grid(df, run_dir, thresholds=(150, 200, 250, 300, 500), blind_df=None):
    """Indicative propagation: scale every setting of the full static grid by the Radiance/model ratio measured for the open-blind,
    1.2 m setting with the same view heading, hour, month and cloud fraction (the ratio is not measured for the other eye height,
    the half-closed blind or the calibration option, so it is assumed to carry over)."""
    full = pd.read_csv(Path(run_dir) / "audit" / "melanopic_specifications.csv")
    r = (df["radiance_lux_vertical"] / df["model_lux_vertical"]).groupby([df["view_heading_deg"], df["hour"], df["month"], df["cloud"].round(2)]).first()
    key = list(zip(full["view_heading_deg"], full["hour"], full["month"], full["cloud_cover"].round(2)))
    ratio = np.array([r.get(k, np.nan) for k in key])
    assert not np.isnan(ratio).any(), "benchmark cases do not cover the full static grid"
    if blind_df is not None:
        # half-lowered-blind settings: measured ratio where available, otherwise the open-blind ratio times the median blind/open ratio
        _, m = blind_comparison(df, blind_df)
        k_med = float(m["k"].median())
        rb = (blind_df["radiance_lux_vertical"] / blind_df["model_lux_vertical"]).groupby([blind_df["view_heading_deg"], blind_df["hour"], blind_df["month"], blind_df["cloud"].round(2)]).first()
        blind = full["blind_coverage"].to_numpy() > 0
        ratio_b = np.array([rb.get(k, np.nan) for k in key])
        ratio = np.where(blind, np.where(np.isnan(ratio_b), ratio * k_med, ratio_b), ratio)
    m, sc = full["medi_lx"].to_numpy(), full["medi_lx"].to_numpy() * ratio
    out = {"blind_specific_ratios": blind_df is not None, "n_settings": int(len(full)), "model_range_lx": [float(m.min()), float(m.max())], "scaled_range_lx": [float(sc.min()), float(sc.max())], "by_threshold": {}}
    for t in thresholds:
        pm, ps = float((m >= t).mean()), float((sc >= t).mean())
        out["by_threshold"][str(t)] = {"model_minority_share": min(pm, 1 - pm), "scaled_minority_share": min(ps, 1 - ps),
                                       "model_pairwise_disagreement": 2 * pm * (1 - pm), "scaled_pairwise_disagreement": 2 * ps * (1 - ps),
                                       "labels_changed": int(((m >= t) != (sc >= t)).sum())}
    return out


def load_study(run_dir, coverage=0.0):
    s = pd.read_csv(Path(run_dir) / "audit" / "melanopic_specifications.csv")
    s = s[(s["action_spectrum"] == "cie_s026") & (s["eye_height_m"] == 1.2) & (s["blind_coverage"] == coverage)]
    return s.rename(columns={"medi_lx": "study_medi_lx", "cloud_cover": "cloud"})[["view_heading_deg", "hour", "month", "cloud", "study_medi_lx"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", choices=["static", "dynamic", "static_blind"]); ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--height-check", action="store_true", help="horizontal illuminance at 0.8 m relative to the 1.2 m eye point (24 dynamic-geometry cases)")
    ap.add_argument("--out-dir", type=Path, required=True); ap.add_argument("--radiance-bin", type=Path)
    ap.add_argument("--skip", type=int, default=0, help="skip the first N cases (batching)"); ap.add_argument("--limit", type=int, help="run at most N cases after --skip")
    ap.add_argument("--n-model", type=int, default=192)
    ap.add_argument("--merge", nargs="+", type=Path, help="merge radiance_benchmark.csv files from several batch directories and summarise")
    ap.add_argument("--run-dir", type=Path, help="core run (for checking that the benchmark's model side reproduces the study values)")
    ap.add_argument("--open-csv", type=Path, help="open-blind radiance_benchmark.csv, for the paired blind comparison (static_blind)")
    ap.add_argument("--blind-csv", type=Path, help="merged static_blind radiance_benchmark.csv, for blind-specific propagation (static --merge)")
    ap.add_argument("--rtrace-args", nargs="*", default=DEFAULT_RTRACE)
    a = ap.parse_args()
    if a.out_dir.exists() and any(a.out_dir.iterdir()): raise FileExistsError(f"Output directory must be new or empty: {a.out_dir}")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if a.merge:
        df = pd.concat([pd.read_csv(d / "radiance_benchmark.csv") for d in a.merge], ignore_index=True).drop_duplicates()
        df.to_csv(a.out_dir / "radiance_benchmark.csv", index=False)
        cov = 0.5 if (df["set"] == "static_blind").all() else 0.0
        study = load_study(a.run_dir, cov) if a.run_dir and df["set"].isin(["static", "static_blind"]).all() else None
        blind_df = pd.read_csv(a.blind_csv) if a.blind_csv else None
        open_df = pd.read_csv(a.open_csv) if a.open_csv else None
        summary = summarise(df, study, run_dir=a.run_dir if (study is not None and (df["set"] == "static").all()) else None, blind_df=blind_df, open_df=open_df); (a.out_dir / "radiance_benchmark_summary.json").write_text(json.dumps(summary, indent=2)); print(json.dumps(summary, indent=2)); return
    import unified_experiment as ue; ue.load_official_references()
    env = radiance_env(a.radiance_bin)
    version = subprocess.run(["rtrace", "-version"], env=env, capture_output=True, text=True).stdout.strip()
    meta = {"radiance_version": version, "rtrace_args": a.rtrace_args, "n_model_directions": a.n_model}
    if a.selfcheck:
        res = selfcheck(env, a.rtrace_args); (a.out_dir / "selfcheck.json").write_text(json.dumps({**meta, **res}, indent=2)); print(json.dumps(res, indent=2)); return
    if a.height_check:
        df = height_check(env, a.rtrace_args); df.to_csv(a.out_dir / "height_check.csv", index=False)
        r = df["ratio_desk_over_eye"]
        summary = {**meta, "n_cases": int(len(df)), "ratio_desk_over_eye": {"median": float(r.median()), "p5": float(r.quantile(.05)), "p95": float(r.quantile(.95)), "min": float(r.min()), "max": float(r.max())},
                   "by_desk_depth": {str(d): {"median": float(g.median()), "min": float(g.min()), "max": float(g.max())} for d, g in r.groupby(df["desk_depth_m"])}}
        (a.out_dir / "height_check_summary.json").write_text(json.dumps(summary, indent=2)); print(json.dumps(summary, indent=2)); return
    gen = {"static": static_cases, "dynamic": dynamic_cases, "static_blind": static_blind_cases}[a.cases]()
    rows, started = [], time.time()
    for k, (rk, mo, day, hr, cl, tag) in enumerate(gen):
        if k < a.skip: continue
        if a.limit and k >= a.skip + a.limit: break
        rows.append({**tag, **run_case(rk, mo, day, hr, cl, env, a.rtrace_args, a.n_model, coverage=tag.get("coverage", 0.0))})
        if len(rows) % 5 == 0: print(f"  {len(rows)} cases, {time.time() - started:.0f} s", flush=True)
    df = pd.DataFrame(rows); df.to_csv(a.out_dir / "radiance_benchmark.csv", index=False)
    study = load_study(a.run_dir, 0.5 if a.cases == "static_blind" else 0.0) if a.run_dir and a.cases in ("static", "static_blind") else None
    open_df = pd.read_csv(a.open_csv) if a.open_csv else None
    summary = {**meta, **summarise(df, study, run_dir=a.run_dir if a.cases == "static" else None, open_df=open_df)}; (a.out_dir / "radiance_benchmark_summary.json").write_text(json.dumps(summary, indent=2)); print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
