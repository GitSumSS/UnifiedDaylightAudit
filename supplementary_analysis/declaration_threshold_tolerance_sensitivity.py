#!/usr/bin/env python3
"""Exhaustive threshold-by-tolerance declaration search for the static mEDI grid.

Input: audit/melanopic_specifications.csv from a completed UnifiedDaylightAudit run.
Output: a CSV and JSON summary suitable for documenting the threshold/tolerance
sensitivity of the minimum declaration set. The script searches all 2^7 subsets
of the seven factors and uses the factor order defined below to break exact ties.

The grid is equally weighted by design. The results are not probabilities for
real buildings, occupants, weather, or design practice.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

FACTORS = [
    "view_heading_deg",
    "eye_height_m",
    "hour",
    "cloud_cover",
    "month",
    "blind_coverage",
    "action_spectrum",
]
DEFAULT_THRESHOLDS = [150.0, 200.0, 250.0, 300.0, 500.0]
DEFAULT_TOLERANCES = [0.005, 0.01, 0.02, 0.05]
DISPLAY_NAMES = {
    "view_heading_deg": "view heading",
    "eye_height_m": "eye height",
    "hour": "hour",
    "cloud_cover": "cloud fraction",
    "month": "month",
    "blind_coverage": "blind coverage",
    "action_spectrum": "melanopic calibration probe",
}


def validate_grid(df: pd.DataFrame) -> None:
    required = set(FACTORS + ["medi_lx"])
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    expected = int(np.prod([df[f].nunique() for f in FACTORS]))
    if len(df) != expected or df[FACTORS].duplicated().any():
        raise ValueError(
            f"Expected a complete balanced seven-factor grid ({expected} unique rows); "
            f"found {len(df)} rows."
        )


def subset_diagnostics(df: pd.DataFrame, y: np.ndarray, subset: tuple[str, ...]) -> dict[str, Any]:
    """Return weighted residual, mixed cells, and representative worst-cell details."""
    if subset:
        work = df.loc[:, list(subset)].copy()
        work["_pass"] = y
        grouped = work.groupby(list(subset), sort=True, dropna=False)["_pass"]
    else:
        work = pd.DataFrame({"_pass": y})
        grouped = [((), work["_pass"])]

    weighted_residual = 0.0
    mixed_cells = 0
    max_cell_residual = 0.0
    worst_cells: list[dict[str, Any]] = []
    n_total = len(df)

    for key, values in grouped:
        vals = values.to_numpy(dtype=int)
        n = len(vals)
        n_pass = int(vals.sum())
        n_fail = int(n - n_pass)
        minority = min(n_pass, n_fail) / n
        weighted_residual += (n / n_total) * minority
        if 0 < n_pass < n:
            mixed_cells += 1
        if minority > max_cell_residual + 1e-12:
            max_cell_residual = minority
            worst_cells = []
        if abs(minority - max_cell_residual) <= 1e-12 and minority > 0:
            key_values = key if isinstance(key, tuple) else (key,)
            worst_cells.append({
                "key": [str(v) for v in key_values],
                "n": n,
                "pass": n_pass,
                "fail": n_fail,
                "minority_share": minority,
            })

    # When more than one cell has the same worst share, select the smallest
    # cell for display; this exposes the local size associated with the maximum.
    representative = None
    if worst_cells:
        representative = sorted(
            worst_cells,
            key=lambda cell: (cell["n"], cell["key"], cell["pass"], cell["fail"]),
        )[0]

    return {
        "weighted_residual": float(weighted_residual),
        "mixed_cells": int(mixed_cells),
        "max_cell_residual": float(max_cell_residual),
        "representative_worst_cell": representative,
    }


def analyze(
    df: pd.DataFrame,
    thresholds: list[float] = DEFAULT_THRESHOLDS,
    tolerances: list[float] = DEFAULT_TOLERANCES,
) -> pd.DataFrame:
    validate_grid(df)
    rows: list[dict[str, Any]] = []
    all_subsets = [
        subset
        for k in range(len(FACTORS) + 1)
        for subset in itertools.combinations(FACTORS, k)
    ]

    for threshold in thresholds:
        y = (df["medi_lx"].to_numpy(dtype=float) >= float(threshold)).astype(int)
        results = [(subset, subset_diagnostics(df, y, subset)) for subset in all_subsets]
        for tolerance in tolerances:
            selected: tuple[str, ...] | None = None
            selected_stats: dict[str, Any] | None = None
            # Minimum cardinality first; within that cardinality, minimum
            # weighted residual. Combination order gives deterministic ties.
            for k in range(len(FACTORS) + 1):
                candidates = [
                    (subset, stats)
                    for subset, stats in results
                    if len(subset) == k and stats["weighted_residual"] <= float(tolerance) + 1e-12
                ]
                if candidates:
                    selected, selected_stats = min(
                        candidates,
                        key=lambda item: item[1]["weighted_residual"],
                    )
                    break
            if selected is None or selected_stats is None:
                raise RuntimeError(
                    f"No declaration subset met threshold={threshold}, tolerance={tolerance}."
                )

            worst = selected_stats["representative_worst_cell"]
            if worst is None:
                worst_display = "None (no mixed cells)"
            else:
                worst_display = (
                    f"{100 * worst['minority_share']:.1f}% "
                    f"({worst['pass']}/{worst['fail']}; n={worst['n']})"
                )
            rows.append({
                "threshold_lx": float(threshold),
                "tolerance_pct": 100.0 * float(tolerance),
                "minimum_declaration_size": len(selected),
                "selected_factors": "; ".join(DISPLAY_NAMES[f] for f in selected) if selected else "None",
                "weighted_residual_pct": 100.0 * selected_stats["weighted_residual"],
                "mixed_cells": selected_stats["mixed_cells"],
                "worst_cell": worst_display,
                "max_cell_residual_pct": 100.0 * selected_stats["max_cell_residual"],
                "selected_factor_codes": list(selected),
                "representative_worst_cell_detail": worst,
            })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--specifications-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--thresholds", type=float, nargs="+", default=DEFAULT_THRESHOLDS)
    parser.add_argument("--tolerances", type=float, nargs="+", default=DEFAULT_TOLERANCES,
                        help="Residual tolerances as percentages, e.g. 0.5 1 2 5")
    args = parser.parse_args()
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f"Output directory must be new or empty: {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.specifications_csv)
    tolerances = [float(x) / 100.0 for x in args.tolerances]
    result = analyze(df, args.thresholds, tolerances)
    csv_path = args.out_dir / "declaration_threshold_tolerance_sensitivity.csv"
    json_path = args.out_dir / "declaration_threshold_tolerance_sensitivity.json"
    result.to_csv(csv_path, index=False)
    payload = {
        "input": str(args.specifications_csv),
        "n_settings": int(len(df)),
        "factor_order": FACTORS,
        "thresholds_lx": args.thresholds,
        "residual_tolerances_pct": args.tolerances,
        "search": "exhaustive all 127 non-empty subsets plus the zero-factor subset",
        "selection_rule": "minimum declaration size meeting tolerance; minimum weighted residual within that size; fixed factor order resolves exact ties",
        "weighting": "uniform complete seven-factor factorial; not real-world probabilities",
        "residual_definition": "sum over declaration cells of (cell size / total size) times the within-cell minority share",
        "rows": result.to_dict(orient="records"),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(result[[
        "threshold_lx", "tolerance_pct", "minimum_declaration_size", "selected_factors",
        "weighted_residual_pct", "mixed_cells", "worst_cell"
    ]].to_string(index=False))
    print(f"\nWrote {csv_path}\nWrote {json_path}")


if __name__ == "__main__":
    main()
