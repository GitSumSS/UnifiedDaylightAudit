# Package notes — archive revision 0.2.9

Archive package revision 0.2.9 (model/run release `0.2.2-unified`, unchanged since 0.2.5; no model, controller or core-experiment code was changed, and the 0.2.8 reference outputs remain valid). Revisions 0.2.8, 0.2.7, 0.2.6, 0.2.5 and 0.2.4 are summarised below.

## What changed in 0.2.9

- `evalglare_benchmark.py` (new, optional; `requirements-benchmark.txt`): compares the glare proxy of the controllers (manuscript equation (1)) with the DGP that evalglare 3.06 computes from 180-degree fisheye renderings (`rpict`, 1,000 x 1,000 pixels) of the Radiance scene of the transport benchmark. Case sets `dynamic` (48 dynamic-geometry cases x five blind coverages, 240 states) and `steps` (the open-blind state at every occupied half-hour step of the dynamic experiment, window-facing views, 300 states). Reports continuous agreement, classification at 0.35 and 0.38, a replay of the blind decision with the proxy and with evalglare, the proxy threshold that reproduces evalglare's classification at 0.38 (also per desk depth, with a cluster bootstrap), a parser check against the DGP formula, an evalglare-to-`rtrace` illuminance check, and repeat-render comparisons (`--near-limit-of`, `--reverse-views`, `--compare`). Per-scene results are written as they finish and `--resume` continues an interrupted run.
- `glare_threshold_sensitivity.py` (new): re-runs the 24 physical scenarios of the dynamic grid (five seeds, both controllers, 128/256/1,024 directions) with other glare-closing thresholds `dgp_close` and tabulates the mEDI contrast. Its rows at 0.38 reproduce the 0.2.8 resolution ladder to within 5 x 10^-13 lx.
- `make_architecture_figures.py`: Figure 9 (optional `--evalglare-csv`, `--evalglare-decisions`): proxy against evalglare DGP and the blind decision of the two.
- Tests: 46 unit tests (30 in 0.2.8); the 16 new ones need no rendering.
- `CITATION.cff`, `README.md` and `docs/FIGURE_*.md` updated. New reference outputs: `analysis/evalglare_dynamic`, `analysis/evalglare_steps`, `analysis/evalglare_benchmark` (pooled summary), `analysis/evalglare_repeat`, `analysis/evalglare_ad4096`, `analysis/glare_threshold_dynamic` (HDR images are not shipped).
- Not changed: the blind rules, the proxy, the solar trigger, the seeds and every output of the 0.2.8 core run. A fresh core run from this archive (Python 3.13.18, NumPy 2.5.3, pandas 3.0.5) reproduced all 14 CSV tables of the 0.2.8 reference run to within 1 x 10^-12.

## What changed in 0.2.8

- `radiance_grid_audit.py` (new): decision-stability audit on the 144-case Radiance grid itself (minority share, pairwise disagreement, smallest declaration and label changes for model mEDI against Radiance-scaled mEDI, under a spectrally grey assumption).
- `radiance_benchmark.py --height-check` (new): horizontal illuminance at a 0.8 m desk plane relative to the 1.2 m eye point in Radiance, to document the eye-point dimming proxy of the reduced model.
- `CITATION.cff` (new). A DOI-bearing deposit has not been made; add the DOI when it exists.
- Tests: 30 unit tests (29 in 0.2.7).

## What changed in 0.2.7

- `radiance_benchmark.py`: `--cases static_blind` runs 24 static cases with the dark roller half lowered (translucent band with the model's 2% specular opening and 9% diffuse transmittance, calibrated against known transmittances); the paired comparison with the open-blind cases (`--open-csv`) and blind-specific propagation of the ratios to the full static grid (`--blind-csv`) are new.
- `make_architecture_figures.py`: Figure 8 optionally shows the half-lowered-blind cases (`--radiance-static-blind`).
- Tests: 29 unit tests (27 in 0.2.6).

## What changed in 0.2.6

- **`radiance_benchmark.py`** (new, optional; `requirements-benchmark.txt`): photopic transport benchmark of the reduced model against Radiance (`rtrace`) for 144 static and 48 dynamic-geometry cases (open blind), with a sky self-check. Figure 8 is built from its output.
- **`report_decision_stability.py`** (new) and `examples/example_static_grid.csv`: a stand-alone decision-stability report for any CSV of settings and results, so the reporting protocol can be applied without this model.
- `make_architecture_figures.py`: Figure 8 (optional `--radiance-static`/`--radiance-dynamic`) and an updated interpretation-boundary line in Figure 2.
- Tests: 27 unit tests in 0.2.6 (18 in 0.2.5).

## What changed in 0.2.5

- **Glazing ratio corrected.** `glazing_solar_to_visible` in `source/shadeparadox/shadeparadox/optics.py` is now 0.88
  (clear float glass, about 0.78 / 0.89) instead of 1.28, which is not physical for clear glazing. The ratio converts
  visible-band flux to whole-spectrum solar flux and enters only the solar-on-occupant trigger input and the cooling and
  energy proxy. A full core run with the corrected value reproduces every mEDI, blind-coverage, glare and category output
  of the 0.2.1 run; only the three electricity-proxy fields change. The model release identifier is therefore
  `0.2.2-unified`.
- **Shared scenario builder.** `unified_experiment.scenario_room_and_days()` builds the room and days of one dynamic
  scenario; the experiment and the audit scripts all use it. Core outputs are unchanged by this refactoring.
- **`equivalence_check.py`** now audits the exact 48-setting dynamic grid (run comparison against an explicit
  smallest-admissible-coverage rule plus a monotonicity audit of all 1,440 distinct occupied steps). The rules coincide
  in 36 of 48 settings and differ in the 12 near-window back-wall-view settings, where total mEDI can rise with blind
  coverage. The earlier narrow audit is available as `--grid model_default`.
- **`resolution_checks.py`** (new): the 128/256/512/1,024-direction ladder with a declared convergence rule, and the
  192/384/768-direction check of the static grid. The Fibonacci direction sets are not nested.
- **`static_hour_extension.py`** (new): the static audit with 15:00 and 17:00 added.
- **`threshold_sensitivity.py`**: adds sums of first- and total-order indices, the interaction-associated variance
  share, label changes between adjacent thresholds and the share of settings within 10%, 20% and 30% of each threshold.
  The single `--margin` option and its `share_within_margin` column of revision 0.2.4 are replaced by `--margins`.
- **`declaration_diagnostics.py`**: adds the smallest achievable worst-cell residual per declaration size and a repeated
  search on the 576-setting physical grid.
- **`make_architecture_figures.py`**: Figure 5 overlays the worst-cell minority share; Figure 6 is faceted by desk depth
  with orientation and view case on the axis; Figure 7 shows the resolution ladder. It now needs `--ladder-csv`.
- Tests: 18 unit tests in 0.2.5 (10 in revision 0.2.4).

## Interpretation and limits

No physical measurement validation is included. The external comparisons are the photopic transport benchmark against Radiance (`radiance_benchmark.py`) and, since 0.2.9, the comparison of the glare proxy with evalglare's DGP (`evalglare_benchmark.py`: one metric, one room, no electric lighting); spectra, shading devices other than the dark roller, electric lighting and the solar-on-occupant trigger have not been compared with an independent tool. The 250 lx threshold and
the other thresholds are exploratory, grid weights are not real-world probabilities, the glare quantity is a proxy, and
energy outputs are modelled proxies. The designed static hours (09:00, 11:00, 13:00) do not sample the afternoon of the
west-facing reference window; `static_hour_extension.py` shows that this matters for the headline numbers.

## Before public release

`MANIFEST_SHA256.json` covers the files in this archive; check it with `python make_manifest.py --check`. A persistent,
DOI-bearing deposit of this exact archive (and its commit identifier) has not been made here; add the resulting identifier
to the manuscript's availability statement when it exists.

## Revision 0.2.4 (summary)

Figure files renumbered in manuscript order; the declaration-search annotation fixed and read from data; the
Earlier ShadeParadox 0.3.2 tooling is not included in this focused package; obsolete notes were replaced; pandas was added to the requirements;
`declaration_diagnostics.py` and a first `equivalence_check.py` added; the export index no longer records an absolute
local path; run outputs, `__pycache__` folders and a nested run archive removed from the archive.

## Figure review corrections (2026-12-16)

- Regenerated all nine grayscale source panels from `make_architecture_figures.py`.
- Updated Figures 1–6 upload assets in `figures/asce_upload_black_white/`; Figures 3 and 4 are panel-labelled composites.
- Changed Figure 2 to “five seed IDs” and clarified the deterministic total-mEDI trajectory, nonshared controller random draws, and separate Radiance/evalglare benchmarks.
- Removed the word “converged” from the Figure 4A 1,024-direction legend. Supplementary Table S9 supports 21/24 cases meeting the previous-rung rule.
- Put the Figure 5 0.80–1.25 ratio band behind the markers and labelled the left-panel ±20% guides. The band includes 45% of 144 static open-blind cases (Supplementary Table S12).
- Explicitly identified the Figure 6 dotted 0.35 reporting cut-point and dashed 0.38 proxy-control/DGP classification threshold.
- Added `figures/assemble_asce_upload_figures.py` to reproduce the six journal-upload PNGs from the nine source panels.
