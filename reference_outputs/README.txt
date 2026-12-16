UnifiedDaylightAudit v0.2.9 - reference outputs: the 0.2.8 verification run plus the evalglare benchmark of the glare proxy

Everything of the v0.2.8 reference outputs is unchanged (runs/, the existing analysis folders, figures 1-9). Revision 0.2.9 changed no model,
controller or core-experiment code, so the core run is not repeated. New in this version:

  analysis/evalglare_dynamic       evalglare benchmark, dynamic case set: 48 dynamic-geometry cases x 5 blind coverages = 240 states (60 scenes x 4 views)
  analysis/evalglare_steps         evalglare benchmark, steps case set: the open-blind state at every occupied half-hour step of the dynamic experiment,
                                   5 sky states x 2 orientations x 15 steps x 2 desk depths, window-facing views = 300 states (150 scenes)
  analysis/evalglare_benchmark     pooled summary and merged tables of the two sets (540 states) with the evalglare-to-rtrace illuminance check;
                                   evalglare_benchmark_summary.json holds the per-set and pooled agreement, the blind-decision replay, the threshold calibration
                                   (also per desk depth), and the parser and illuminance checks; evalglare_sources.csv lists evalglare's glare sources
  analysis/evalglare_repeat        repeat render of the 18 scenes with a state within 0.06 of the 0.38 limit, viewpoints rendered in reverse order
                                   (different ambient-cache history); repeat_check.json compares it with analysis/evalglare_dynamic
  analysis/evalglare_ad4096        repeat render of the 5 scenes with a state within 0.02 of the limit with -ad 4096 -as 2048 (instead of 1024 and 512);
                                   repeat_check.json compares it with analysis/evalglare_dynamic
  analysis/glare_threshold_dynamic the 24 physical scenarios of the dynamic grid re-run with glare-closing thresholds 0.30-0.46 (five seeds, both
                                   controllers, 128/256/1,024 directions); the rows at 0.38 reproduce the 0.2.8 resolution ladder to within 5e-13 lx
  analysis/logs_0.2.9              run logs (the renders were interrupted and resumed several times; finished scenes are reused, so the results do not
                                   depend on the interruptions)
  figures/final_figures/figure_9_evalglare_benchmark.(png|svg)

A fresh core run from the 0.2.9 reproducibility package (unified_experiment.py --mode core, 45 s, Python 3.13.18, NumPy 2.5.3) reproduced all 14 CSV tables of runs/reproduction_run_01
to within 1e-12 (largest difference 9.1e-13); the run folder is therefore not duplicated here.

Software of the new runs: Python 3.13.18 on Linux, two CPU cores, NumPy 2.5.3, pandas 3.0.5, Matplotlib 3.11.2, PyRadiance 1.3.1 (Radiance 6.0a,
evalglare 3.06 release 01.10.2025). Renders: 180-degree angular fisheye, 1,000 x 1,000 pixels, rpict -ps 1 -pj 0 with the ambient options of
radiance_benchmark.py (-ab 8 -ad 1024 -as 512); no electric lighting. evalglare default configuration is the primary comparison. The per-scene
batch folders (parts/) and the HDR images are omitted; their rows are in the merged CSV files. The Radiance and evalglare results are reproducible
to within the sampling noise measured in analysis/evalglare_repeat and analysis/evalglare_ad4096 (illuminance up to about 2%, DGP up to 0.0014); the
proxy columns are deterministic. The benchmark compares one glare metric of one tool in one room; it is not a validation against measurements or
occupant responses.

Commands are listed in README.md of the code archive ("evalglare benchmark of the glare proxy"). These outputs are the provenance record for the
numbers in the revised manuscript text of the evalglare benchmark. They are not part of the code archive.


Supplementary Table S17 sensitivity output is stored in analysis/declaration_threshold_tolerance_sensitivity/. It was calculated from runs/reproduction_run_01/audit/melanopic_specifications.csv using the helper supplementary_analysis/declaration_threshold_tolerance_sensitivity.py in the repository root. This post-processing step does not rerun the lighting simulations.

Figure-file correction for the journal-ready manuscript: Figure 7 now uses unconnected points (rather than connecting lines) because the Fibonacci direction sets at 128, 256, 512 and 1,024 samples are nonnested. The highlighted marker identifies the largest 128-to-256 change. The plotting script make_architecture_figures.py was updated accordingly.
