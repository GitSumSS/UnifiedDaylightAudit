# UnifiedDaylightAudit — reproducible research package

This repository contains the UnifiedDaylightAudit source code, reference inputs and final publication figure assets. It excludes previous simulation run folders and intermediate scratch outputs. The reproducibility workflow generates fresh experiment outputs from the included source code; the included figures are presentation copies that can be regenerated from the documented workflow.

## Requirements

- Python 3.12 recommended. Revision 0.2.8 was tested with Python 3.12.3 on Linux using the pinned `requirements.txt` (NumPy 2.3.5, pandas 3.1.1, Matplotlib 3.10.8). The additions of revision 0.2.9 (evalglare benchmark, threshold sweep, Figure 9) were run and tested with Python 3.13.18 on Linux (NumPy 2.5.3, pandas 3.0.5, Matplotlib 3.11.2, PyRadiance 1.3.1 with Radiance 6.0a and evalglare 3.06); under those versions the 0.38 rows of the threshold sweep reproduce the 0.2.8 reference resolution ladder to within 5 x 10^-13 lx, and a fresh `unified_experiment.py --mode core` run (45 s) reproduces every numeric field of the 0.2.8 reference run to within 1 x 10^-12 (all 14 CSV tables). The author's original archived run (model release 0.2.1) used Python 3.11.0 and NumPy 2.3.5 on Windows 10.
- Windows PowerShell or a Unix-like shell.
- Internet is not required after dependencies are installed; the reference input files used by the model are included.

## Windows PowerShell: full core experiment

Run these commands from the repository root (`UnifiedDaylightAudit/`). Use a new output folder each time; the program refuses to overwrite an existing run.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe unified_experiment.py --mode core --out runs\reproduction_run_01
```

The `core` experiment includes the 1,152-setting static daylight-only mEDI audit and the 48-setting dynamic scenario/resolution grid, with five matched behaviour seeds per setting (240 paired seed rows; 480 controller simulations). The run writes a new `runs/reproduction_run_01/` folder containing CSV/JSON outputs and run metadata. Allow about a minute on a modern desktop; runtime depends on hardware.

## Linux/macOS

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python unified_experiment.py --mode core --out runs/reproduction_run_01
```

## Regenerate figures, tables and additional analyses from the fresh run

From the repository root, after the core run completes:

```bash
.\.venv\Scripts\python.exe make_architecture_figures.py --run-dir runs\reproduction_run_01 --ladder-csv analysis\resolution_dynamic\resolution_ladder_dynamic.csv --radiance-static analysis\radiance_static\radiance_benchmark.csv --radiance-dynamic analysis\radiance_dynamic\radiance_benchmark.csv --radiance-static-blind analysis\radiance_static_blind\radiance_benchmark.csv
.\.venv\Scripts\python.exe make_manuscript_figures.py --run-dir runs\reproduction_run_01 --out-dir figures\reproduction_run_01
.\.venv\Scripts\python.exe export_core_tables.py --run-dir runs\reproduction_run_01 --out-dir manuscript_tables\reproduction_run_01
```

- `make_architecture_figures.py` creates nine source PNG/SVG panels in `figures/final_figures/` from the selected run and the dynamic resolution ladder (`--ladder-csv`, produced by `resolution_checks.py dynamic`; run that first). Optional Radiance inputs add source panel 8, and optional evalglare inputs add source panel 9. For the current ASCE submission, source panels 3–5 are assembled as manuscript Figure 3 (A–C), and source panels 6–7 as manuscript Figure 4 (A–B); source panels 1, 2, 8 and 9 map directly to manuscript Figures 1, 2, 5 and 6. See `docs/FIGURE_MAP.md` for the full mapping. The resolution-sensitivity panel uses unconnected points because the Fibonacci direction sets are nonnested.
- `make_manuscript_figures.py` creates an additional five-figure data-driven set in the specified fresh output directory. On Windows, use the `.venv` Python command shown above so the installed dependencies are used.
- `export_core_tables.py` copies the manuscript-facing CSV tables and JSON audit summaries from the selected run into a new folder. The destination must be new or empty. The original run folder remains the complete provenance record.

The following scripts produce the additional results reported in the manuscript. Each writes to a new location and refuses to overwrite an existing one. Run them from the repository root after the core run; `resolution_checks.py dynamic` and `equivalence_check.py` each take about three minutes.

```bash
.venv/bin/python threshold_sensitivity.py --run-dir runs/reproduction_run_01 --out-dir analysis/thresholds_run_01
.venv/bin/python declaration_diagnostics.py --run-dir runs/reproduction_run_01 --out-dir analysis/declaration_diagnostics_run_01
.venv/bin/python equivalence_check.py --out-file analysis/equivalence_dynamic_grid.json
.venv/bin/python resolution_checks.py dynamic --out-dir analysis/resolution_dynamic --run-dir runs/reproduction_run_01
.venv/bin/python resolution_checks.py static --out-dir analysis/resolution_static
.venv/bin/python static_hour_extension.py --out-dir analysis/static_hour_extension
```

On Windows PowerShell replace `.venv/bin/python` with `.\.venv\Scripts\python.exe` and use backslashes in paths.

- `threshold_sensitivity.py`: the five-threshold sweep, sums of first- and total-order indices, label changes between adjacent thresholds and the share of settings within 10%, 20% and 30% of each threshold.
- `declaration_diagnostics.py`: tied and tolerance-meeting declaration subsets at every size, the smallest achievable worst-cell residual, where the failing settings sit, and the repeated search on the 576-setting physical grid.
- `equivalence_check.py`: compares the mEDI-preferring controller with an explicit smallest-admissible-coverage rule on the exact 48-setting dynamic grid and audits every occupied step for monotonicity of total mEDI in coverage (`--grid model_default` runs the model's own narrower default audit).
- `resolution_checks.py`: the 128/256/512/1,024-direction ladder for the 24 dynamic scenarios with a declared convergence rule, and the 192/384/768-direction re-evaluation of the static grid.
- `static_hour_extension.py`: the static audit with 15:00 and 17:00 added to the hour factor.
- `report_decision_stability.py`: a stand-alone decision-stability report for any CSV of settings and results (see below).
- `radiance_benchmark.py`: the optional Radiance transport benchmark (see below).

### Decision-stability report for your own results

`report_decision_stability.py` needs only a CSV with one row per setting, one column per factor and one results column, so the reporting protocol does not depend on this model. It reports the value range, pass rate, minority share and pairwise disagreement at each threshold, the weighted residual and worst cell for the factors you declare, the smallest declaration that meets a tolerance, and (for a complete factorial grid) first- and total-order variance indices.

```bash
.venv/bin/python report_decision_stability.py --csv examples/example_static_grid.csv --value-column medi_lx \
    --factors view_heading_deg eye_height_m hour cloud_cover month blind_coverage action_spectrum \
    --thresholds 150 200 250 300 500 --declared view_heading_deg hour cloud_cover month blind_coverage \
    --out-dir analysis/decision_stability_example
```

`examples/example_static_grid.csv` is the study's 1,152-setting static result; the report reproduces its published headline (12.15% minority share, 21.35% pairwise disagreement at 250 lx; five declared factors give 0.52% weighted residual with a 50% worst cell).

### Radiance transport benchmark (optional)

`radiance_benchmark.py` compares the model's photopic vertical illuminance at the eye with Radiance (`rtrace`) for the same geometry, reflectances, sky luminance field, sun and obstruction/ground radiance, with the blind open (or, for `--cases static_blind`, the dark roller half lowered, represented by a translucent band with the model's 2% specular opening and 9% diffuse transmittance) and no electric light. The exterior field is the reduced model's own sky written as a Radiance brightness function (a built-in self-check shows Radiance reproduces its horizontal illuminance to within 0.1%), so the comparison isolates interior light transport from the sky model. Spectra, standard CIE skies, shades and electric lighting are not compared. Install the binaries with `pip install -r requirements-benchmark.txt` (PyRadiance 1.3.1 provides Radiance 6.0a) or pass `--radiance-bin`.

```bash
.venv/bin/python radiance_benchmark.py --selfcheck --out-dir analysis/radiance_selfcheck
.venv/bin/python radiance_benchmark.py --cases static  --out-dir analysis/rb_parts/static_1  --skip 0   --limit 40 --run-dir runs/reproduction_run_01
# ... repeat with --skip 40, 80, 120 for the 144 static cases, then merge:
.venv/bin/python radiance_benchmark.py --cases static  --merge analysis/rb_parts/static_1 analysis/rb_parts/static_2 analysis/rb_parts/static_3 analysis/rb_parts/static_4 --out-dir analysis/radiance_static --run-dir runs/reproduction_run_01
.venv/bin/python radiance_benchmark.py --cases dynamic --out-dir analysis/radiance_dynamic
# 24 static cases with the dark roller half lowered (coverage 0.5), compared with the open-blind cases of the same settings:
.venv/bin/python radiance_benchmark.py --cases static_blind --out-dir analysis/rb_parts/static_blind_1 --run-dir runs/reproduction_run_01 --open-csv analysis/radiance_static/radiance_benchmark.csv
.venv/bin/python radiance_benchmark.py --cases static_blind --merge analysis/rb_parts/static_blind_1 --out-dir analysis/radiance_static_blind --run-dir runs/reproduction_run_01 --open-csv analysis/radiance_static/radiance_benchmark.csv
# decision-stability audit on the Radiance grid itself (model against Radiance-scaled mEDI):
.venv/bin/python radiance_grid_audit.py --benchmark-csv analysis/radiance_static/radiance_benchmark.csv --out-dir analysis/radiance_grid_audit
# horizontal illuminance at a 0.8 m desk plane relative to the 1.2 m eye point (24 dynamic-geometry cases, about 2.5 minutes):
.venv/bin/python radiance_benchmark.py --height-check --out-dir analysis/radiance_height_check
# re-merge the static summary with blind-specific propagation to the full grid:
.venv/bin/python radiance_benchmark.py --cases static --merge analysis/rb_parts/static_1 analysis/rb_parts/static_2 analysis/rb_parts/static_3 analysis/rb_parts/static_4 --out-dir analysis/radiance_static --run-dir runs/reproduction_run_01 --blind-csv analysis/radiance_static_blind/radiance_benchmark.csv
```

A case takes about six seconds on one CPU core (about 14 minutes for the 144 static cases, 5 minutes for the 48 dynamic-geometry cases and 2.5 minutes for the 24 half-lowered-blind cases); the batch options exist only to keep individual commands short.

### evalglare benchmark of the glare proxy (optional)

`evalglare_benchmark.py` compares the glare proxy that the controllers use (equation (1) of the manuscript, evaluated exactly as the controllers evaluate it) with the daylight glare probability (DGP) that evalglare 3.06 computes from a 180-degree angular fisheye image (`rpict`, 1,000 x 1,000 pixels) of the same Radiance scene as the transport benchmark: the model's own exterior field, the same reflectances, the dark roller as a translucent band when the blind is lowered, no electric lighting, the eye at the model's eye point looking along the occupant's heading. evalglare runs in its default configuration (constant 2,000 cd/m2 source threshold, peak extraction, low-illuminance correction), which is the primary comparison; for the dynamic set two relative-threshold configurations (`-b 5` with and without a 30-degree task area) are sensitivity checks. The proxy is recorded at 128, 256, 512 and 1,024 sampled directions. The same `requirements-benchmark.txt` installs everything needed (PyRadiance 1.3.1 ships `rpict`, `oconv`, `rtrace` and `evalglare`); `--radiance-bin` points to another Radiance installation that includes evalglare.

Two case sets: `dynamic` (the 48 dynamic-geometry cases of the transport benchmark at five blind coverages: 60 scenes, 240 states) and `steps` (the open-blind state at every occupied half-hour step that the dynamic experiment evaluates, for the five sky states of its three cloud profiles, both orientations and both desk depths, window-facing views: 150 scenes, 300 states). The summary reports continuous agreement, the 2 x 2 classification of exceedances at 0.35 and 0.38 (Cohen's kappa, sensitivity, specificity), a replay of the blind decision taken once with the proxy and once with evalglare (the smallest coverage at which the glare quantity is at most 0.38 and the model's occupant solar irradiance at most 100 W/m2), the proxy threshold that best reproduces evalglare's classification at 0.38 (kappa maximum and count-matched, with a cluster bootstrap over sky and time, also per desk depth), a check of the output parser against the DGP formula and the ratio of evalglare's illuminance to `rtrace`.

```bash
.venv/bin/python evalglare_benchmark.py --cases dynamic --out-dir analysis/evalglare_dynamic --workers 2           # about 15 minutes on two cores
.venv/bin/python evalglare_benchmark.py --cases steps --view-cases window-facing --out-dir analysis/evalglare_steps --workers 2   # about 45 minutes on two cores
# add --resume to continue an interrupted run (finished scenes are reused); --skip, --limit and --stride select scenes
# pooled summary of both sets, with the evalglare-to-rtrace illuminance check:
.venv/bin/python evalglare_benchmark.py --cases dynamic --merge analysis/evalglare_dynamic analysis/evalglare_steps --out-dir analysis/evalglare_benchmark --transport-csv analysis/radiance_dynamic/radiance_benchmark.csv
# repeat check: the scenes with a state within 0.06 of the 0.38 limit, viewpoints rendered in reverse order (different ambient-cache history), then compared with the first run
.venv/bin/python evalglare_benchmark.py --cases dynamic --near-limit-of analysis/evalglare_dynamic --band 0.06 --reverse-views --out-dir analysis/evalglare_repeat --workers 2
.venv/bin/python evalglare_benchmark.py --cases dynamic --compare analysis/evalglare_dynamic analysis/evalglare_repeat --out-dir analysis/evalglare_repeat --resume
# second repeat check: the scenes with a state within 0.02 of the limit rendered with a larger ambient sample (-ad 4096 -as 2048 instead of 1,024 and 512)
.venv/bin/python evalglare_benchmark.py --cases dynamic --near-limit-of analysis/evalglare_dynamic --band 0.02 --rtrace-set ad=4096 as=2048 --out-dir analysis/evalglare_ad4096 --workers 2
.venv/bin/python evalglare_benchmark.py --cases dynamic --compare analysis/evalglare_dynamic analysis/evalglare_ad4096 --out-dir analysis/evalglare_ad4096 --resume
# Figure 9 (optional inputs of make_architecture_figures.py): --evalglare-csv analysis/evalglare_dynamic/evalglare_benchmark.csv analysis/evalglare_steps/evalglare_benchmark.csv --evalglare-decisions analysis/evalglare_dynamic/evalglare_decisions.csv
```

`glare_threshold_sensitivity.py` re-runs the 24 physical scenarios of the dynamic grid (five matched seeds, both controllers, 128, 256 and 1,024 directions) with other values of the glare-closing threshold `dgp_close` of both controllers (the study value is 0.38) and tabulates the mEDI contrast, so that the offset between the proxy and evalglare can be translated into its possible effect on the controller comparison. With `--reference-ladder` the rows at 0.38 are checked against the core run's resolution ladder. It is a bound on that effect, not a recalibration of the model.

```bash
.venv/bin/python glare_threshold_sensitivity.py --thresholds 0.30 0.32 0.34 0.36 0.38 0.42 0.46 --out-dir analysis/glare_threshold_dynamic --workers 1 \
    --reference-ladder analysis/resolution_dynamic/resolution_ladder_dynamic.csv     # about 1.5 minutes per threshold on one core
```

The benchmark compares one glare metric of one tool in one room (the reference office, two orientations, two desk depths, two view directions, no electric light); it is not a validation against occupant responses or measurements, and it does not test the solar-on-occupant trigger.


## Outputs to retain as reproducibility provenance

Keep the entire fresh run folder, especially `run_summary.json`, `run_metadata.json`, `reference_metadata.json`, `audit/`, `model_checks/`, and `unified_control_grid/`. These contain the parameters, input hashes, static specification rows, controller scenario rows, seed-level data, numerical-resolution comparisons, and audit tables.

## Interpretation and limits

This is a reduced computational model. The 250 lx threshold is exploratory, grid weights are not real-world probabilities, the glare quantity is a proxy rather than validated DGP, and energy outputs are modelled proxies. Passing software tests and reproducing calculations do not establish agreement with physical measurements. The only external comparisons are the photopic transport benchmark against Radiance (`radiance_benchmark.py`) and, since revision 0.2.9, the comparison of the glare proxy with evalglare's DGP for one room (`evalglare_benchmark.py`); spectra, shading devices other than the dark roller, electric lighting, the solar-on-occupant trigger and measured data have not been compared with an independent tool.

## Versioning

Archive package revision: `0.2.9`. Model/run release identifier: `0.2.2-unified` (the glazing solar-to-visible ratio was corrected from 1.28 to 0.88; this changes only the solar-on-occupant trigger input and the energy proxy, and changed no mEDI, blind-coverage, glare or category result). Keep these distinct when reporting the software version. `docs/PACKAGE_NOTES.md` lists what changed in revision 0.2.9. Cite the software with `CITATION.cff`. Legacy tooling from earlier releases is intentionally excluded from this focused reproducibility package; it is not required for the experiments described here.

### Supplementary Table S17: threshold-by-tolerance declaration sensitivity

The post-processing helper in `supplementary_analysis/declaration_threshold_tolerance_sensitivity.py` exhaustively searches the zero-factor case plus all 127 non-empty subsets of the seven factors for each mEDI threshold and residual tolerance. It reads the static grid generated by the core run and does not re-run the daylight simulations.

The consolidated archive includes the frozen input grid and the corresponding reference results under `reference_outputs/`. To regenerate the Table S17 CSV and JSON from the included grid, run:

```bash
python supplementary_analysis/declaration_threshold_tolerance_sensitivity.py \
  --specifications-csv reference_outputs/runs/reproduction_run_01/audit/melanopic_specifications.csv \
  --out-dir analysis/recreated_declaration_threshold_tolerance_sensitivity \
  --thresholds 150 200 250 300 500 --tolerances 0.5 1 2 5
```

The resulting table is conditional on the complete, equally weighted 1,152-setting factorial. Its thresholds and residual tolerances are exploratory diagnostics, not code-compliance or health criteria. The full manuscript is intentionally not included in this repository archive. The ASCE supplementary document is supplied separately for journal submission.

### Consolidated archive contents

- Source code, model inputs, automated tests, benchmark scripts and reference data.
- Frozen reference outputs, run metadata, numerical tables, logs and figure files in `reference_outputs/`.
- A supplementary post-processing helper and its generated Table S17 results.
- No main manuscript file.


## Black-and-white ASCE figure assets

The journal-facing source panels are regenerated in monochrome. The final six separately uploadable PNG composites are stored under `figures/asce_upload_black_white/`. All figure files are grayscale; paired information is differentiated with line patterns, marker shapes/fills, and bar/region hatching rather than colour. Figure 4B retains independent, unconnected samples because the Fibonacci direction sets are nonnested.
