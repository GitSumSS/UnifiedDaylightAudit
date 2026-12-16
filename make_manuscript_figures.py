#!/usr/bin/env python3
"""Recreate the five figures in the unified daylight manuscript from a run folder.

Example:
  python make_manuscript_figures.py \
      --run-dir runs/reproduction_run_01 \
      --out-dir figures/reproduction_run_01

Required inputs are the audit and unified_control_grid CSV exports from a completed
UnifiedDaylightAudit v0.2.1 core run. The script writes PNG (300 dpi) and SVG files.
This script produces an additional data-driven figure set; the seven numbered manuscript
figures are produced by make_architecture_figures.py.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE = "#4C78A8"
ORANGE = "#F28E2B"
RED = "#D9534F"
NAVY = "#24476B"
GREEN = "#2A9D79"
GREY = "#777777"


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required figure input is missing: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Required CSV has no data rows: {path}")
    return rows


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required figure input is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figure_1_static_audit(run_dir: Path, out_dir: Path) -> None:
    audit_dir = run_dir / "audit"
    rows = read_csv(audit_dir / "melanopic_specifications.csv")
    summary = read_json(audit_dir / "melanopic_audit_summary.json")
    values = np.asarray([float(r["medi_lx"]) for r in rows], dtype=float)
    values = values[np.isfinite(values)]
    if len(values) != int(summary["n_specifications"]):
        raise ValueError("The static audit CSV row count does not match the audit summary.")
    threshold = float(summary["decision"]["value"])
    median = float(np.median(values))
    fig, ax = plt.subplots(figsize=(8.6, 4.25))
    ax.hist(values, bins=35, color=BLUE, edgecolor="white", linewidth=0.45)
    ax.axvline(threshold, color=RED, linestyle="--", linewidth=1.6,
               label=f"Exploratory threshold: {threshold:.0f} lx")
    ax.axvline(median, color=ORANGE, linestyle="-", linewidth=1.7,
               label=f"Median: {median:.1f} lx")
    ax.set_title(f"Static full-factorial audit: {len(values):,} specification settings")
    ax.set_xlabel("Eye-level melanopic equivalent daylight illuminance (lx)")
    ax.set_ylabel("Number of specifications")
    ax.legend(frameon=False, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_figure(fig, out_dir, "figure_1_static_audit")


def figure_2_factor_attribution(run_dir: Path, out_dir: Path) -> None:
    rows = read_csv(run_dir / "audit" / "factor_attribution.csv")
    label_map = {
        "view_heading_deg": "View heading",
        "hour": "Hour",
        "blind_coverage": "Blind coverage",
        "month": "Month",
        "cloud_cover": "Cloud cover",
        "eye_height_m": "Eye height",
        "action_spectrum": "Legacy calibration option",
    }
    rows.sort(key=lambda r: list(label_map).index(r["factor"]) if r["factor"] in label_map else 999)
    labels = [label_map.get(r["factor"], r["factor"]) for r in rows]
    value = np.asarray([float(r["first_order_value_index"]) for r in rows])
    decision = np.asarray([float(r["first_order_decision_index"]) for r in rows])
    y = np.arange(len(rows))
    height = 0.36
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.barh(y - height/2, value, height=height, color=BLUE, label="Scalar mEDI")
    ax.barh(y + height/2, decision, height=height, color=ORANGE, label="Binary threshold decision")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("First-order sensitivity index (fraction of total variance)")
    ax.set_title("Different factors influence values and threshold decisions")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", color="#dddddd", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_figure(fig, out_dir, "figure_2_factor_attribution")


def figure_3_declaration_search(run_dir: Path, out_dir: Path) -> None:
    rows = read_csv(run_dir / "audit" / "declaration_sufficiency_curve.csv")
    rows.sort(key=lambda r: int(r["n"]))
    n = np.asarray([int(r["n"]) for r in rows])
    residual = 100.0 * np.asarray([float(r["residual_flip_rate"]) for r in rows])
    worst = 100.0 * np.asarray([float(r["max_cell_residual"]) for r in rows])
    summary = read_json(run_dir / "audit" / "melanopic_audit_summary.json")
    tol = 100.0 * float(summary["minimum_declaration_set"]["tolerance"])
    min_set = int(len(summary["minimum_declaration_set"]["set"]))
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.plot(n, residual, marker="o", linewidth=2.0, color=NAVY)
    ax.axhline(tol, color=RED, linestyle="--", linewidth=1.4,
               label=f"{tol:g}% weighted tolerance")
    ax.annotate(
        f"{min_set} factors: {residual[min_set]:.2f}% weighted residual\nWorst cell still {worst[min_set]:.0f}%",
        xy=(min_set, residual[min_set]), xytext=(min_set - 1.55, max(residual) * 0.58),
        arrowprops={"arrowstyle": "->", "color": GREY, "lw": 1.0}, fontsize=8.5,
        ha="left", va="center")
    ax.set_xticks(n)
    ax.set_xlabel("Number of declared factors")
    ax.set_ylabel("Best weighted residual disagreement (%)")
    ax.set_title("Exhaustive declaration search for the 250-lx decision")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", color="#dddddd", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_figure(fig, out_dir, "figure_3_declaration_search")


def figure_4_controller_comparison(run_dir: Path, out_dir: Path) -> None:
    rows = read_csv(run_dir / "unified_control_grid" / "unified_scenario_grid.csv")
    expected = 48
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} controller scenario/resolution rows, found {len(rows)}.")
    # Assign fixed horizontal positions to matched physical scenarios; offset resolution
    # markers a small amount so paired estimates remain visible.
    depths = [2.5, 6.5]
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    markers = {128: ("o", BLUE, -0.012), 256: ("s", ORANGE, 0.012)}
    for group, depth in enumerate(depths):
        subset = [r for r in rows if abs(float(r["desk_depth_m"]) - depth) < 1e-9]
        scenario_keys = sorted({(int(float(r["orientation_deg"])), r["view_case"], r["cloud_profile"])
                                for r in subset})
        offsets = np.linspace(-0.27, 0.27, len(scenario_keys))
        x_by_key = {key: group + offsets[i] for i, key in enumerate(scenario_keys)}
        for row in subset:
            key = (int(float(row["orientation_deg"])), row["view_case"], row["cloud_profile"])
            nd = int(float(row["n_directions"]))
            marker, color, xoffset = markers[nd]
            x = x_by_key[key] + xoffset
            y = float(row["delta_medi_circadian_minus_glare_solar_lx"])
            ax.scatter(x, y, marker=marker, s=31, color=color, alpha=0.88,
                       edgecolors="white", linewidths=0.35,
                       label=f"{nd} directions" if (group == 0 and key == scenario_keys[0]) else None)
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_xlim(-0.42, 1.42)
    ax.set_xticks([0, 1], ["Near desk: 2.5 m", "Deep desk: 6.5 m"])
    ax.set_ylabel("Circadian-aware minus glare-or-solar mEDI (lx)")
    ax.set_title("Controller difference depends on desk depth in the tested grid")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", color="#dddddd", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_figure(fig, out_dir, "figure_4_controller_comparison")


def figure_5_resolution_sensitivity(run_dir: Path, out_dir: Path) -> None:
    rows = read_csv(run_dir / "unified_control_grid" / "numerical_resolution_sensitivity.csv")
    values = np.asarray([float(r["abs_change_in_controller_delta_lx"]) for r in rows], dtype=float)
    values = np.sort(values[np.isfinite(values)])
    if len(values) != 24:
        raise ValueError(f"Expected 24 paired resolution comparisons, found {len(values)}.")
    x = np.arange(1, len(values) + 1)
    median, mean, maximum = float(np.median(values)), float(np.mean(values)), float(np.max(values))
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.plot(x, values, color=GREEN, marker="o", markersize=4.0, linewidth=1.8)
    ax.axhline(median, color=BLUE, linestyle="--", linewidth=1.3,
               label=f"Median: {median:.3f} lx")
    ax.axhline(mean, color=ORANGE, linestyle=":", linewidth=1.7,
               label=f"Mean: {mean:.2f} lx")
    ax.annotate(f"Maximum: {maximum:.1f} lx", xy=(len(values), maximum),
                xytext=(len(values)-7.3, maximum*0.80),
                arrowprops={"arrowstyle": "->", "color": GREY, "lw": 1.0}, fontsize=8.5)
    ax.set_xlabel("Matched environmental scenario (ranked by absolute change)")
    ax.set_ylabel("Absolute change in controller mEDI difference (lx)")
    ax.set_title("128-to-256 direction sampling: magnitude changes without category flips")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", color="#dddddd", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_figure(fig, out_dir, "figure_5_resolution_sensitivity")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("results/manuscript_core_02"),
                        help="Completed run output folder containing audit/ and unified_control_grid/.")
    parser.add_argument("--out-dir", type=Path, default=Path("figures/reproduced"),
                        help="Output folder for regenerated PNG and SVG figures.")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    out_dir = args.out_dir.resolve()
    if not run_dir.is_dir():
        parser.error(f"Run directory does not exist: {run_dir}")
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "svg.fonttype": "none",
    })
    for fn in (figure_1_static_audit, figure_2_factor_attribution, figure_3_declaration_search,
               figure_4_controller_comparison, figure_5_resolution_sensitivity):
        fn(run_dir, out_dir)
        print(f"Wrote figure assets from {fn.__name__}")
    print(f"Generated PNG and SVG figures in: {out_dir}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
