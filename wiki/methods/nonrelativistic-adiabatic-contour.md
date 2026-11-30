---
summary: The 540-point scan plus 209 numerical extensions supplies both notebooks and the manuscript contour; All_Plots_new compares it with full analytical xi=0 (+0.07 until 2026-11-03) through 5000 m/s using colored difference bands.
status: current
updated: 2026-10-26
tags: [adiabatic, contour, cluster, slow-front, continuation]
---

# Nonrelativistic adiabatic contour at fixed interface temperature

`new_paper_calculations/26-10-24/` copies the numerical radial-shell/angular-wavefront workflow from `26-08-21`, replaces the moving-flux solve with `solve_front_adiabatic_slow`, and fixes $T(0^+)=0.1$ MeV.
It uses the full neutral EOS, constant pressure and enthalpy per baryon, and conserves baryon and enthalpy flux; see [[slow-front-solvers]].
The nuclear EOS is massive QMC-RMF3 PNM, the quark branch is massless, and the bag parameter is `B_one_forth=189.1565957288247` MeV from the original cold $3n_0$ calibration.
The module supplies the revised weak rate, strong coupling 0.4, and exact diffusion coefficient constant.
No analytical velocity calculation or analytical initial guess is used.

## Reference and grid

The immutable reference is `26-08-24/T0plus0p1-uNmax-state-of-art-complete-5km.npy`, copied into `inputs/relativistic-state-of-art.npy`.
Its complete 30-angle by 18-column display grid supplies exact upstream coordinates and a saved numerical baryon-flux guess at every target.
The original 600-cell August 21 grid is different; its unresolved outer points were replaced by an adaptive outer column in the consolidated reference.
September's later scans use a different $4n_0$ calibration and are not interchangeable.

The bundled preparation script performs no EOS solves: it copies coordinates and fluxes and uses `inputs/legacy-domain.npy` only for historical geometry metadata.
Source hashes and source-grid indices remain in the prepared manifest and result payload.
The old boundary is a sampling choice, not a newly established admissibility boundary.
Its outer radial fraction varies with angle; the physical density/temperature grids and per-point fractions are authoritative, while the inherited one-dimensional fraction axis represents the first angle only.

⚠ Old successful velocities never count as new solutions, and old profiles cannot seed the new integrated-density BVP.
Historical and current transport prescriptions can differ, so their speed differences cannot be attributed solely to relativity.
The inherited 5000 m/s coverage must also be checked afresh.

## Continuation and recovered initialization failures

First-shell targets use saved same-state relativistic numerical fluxes.
Later shells extrapolate new slow-front profiles along the same angle; direct/perturbed angular waves, scalar historical fallbacks, and midpoint bridges provide recovery.
When a radial predecessor is unavailable, a newly accepted immediate-angle profile supplies the shape.
The old 1 MeV bootstrap is removed.

Each saved physical profile contains a separate `continuation_state` with the `slow_front_v1` normalized fields.
The wrapper copies this state and replaces its internal `jB` for each proposed flux, because that internal value overrides the standalone solver guess.
Hidden midpoint bridges use new numerical continuation without requiring a nonexistent same-point historical seed.

The public defaults remain mesh 300, maximum nodes 50000, BVP tolerance `1e-4`, tail truncation `1e-8`, and table tolerance `1e-6`.
Every disposable solver child has a 300-second deadline; the target budget is 1200 seconds, with at most two midpoint bridge levels.

Two initialization issues appeared in the first full scan and were resolved in the wrapper without changing solver source or physical acceptance criteria:

- The thermodynamic table can exhaust its 14 refinement rounds while a spline error moves through successive intervals. Only that exact failure triggers stricter table tolerances, by factors 0.5, 0.2, and 0.1 within the same trial deadline. Source-grid point `(15,8)` agrees across tighter settings to better than `2e-10` relative flux.
- At cold upstream source-grid point `(0,14)`, only one standard RMF starting guess reaches the physical state. Conditional additional starts `(35,25,-3)` and `(40,30,-3)` independently corroborate it using the unchanged two-start agreement, RMF residual, and forward-density tests. The original module seed tuple is restored in `finally`. Neighboring-angle slow profiles also recover `(0,15)` through `(0,17)` after the missing radial predecessor.

Effective table tolerances, added RMF starts, attempts, conservation errors, and BVP residuals are saved explicitly.
No physical input density or temperature is perturbed.

## Running and interpreting output

Run `run_T0plus0p1_numerical.py --workers N` from the repository layout, followed by `plot_T0plus0p1_numerical.py`.
The README contains portable cluster commands and the isolated local SciPy command.
The standard output is `T0plus0p1-adiabatic-slow.npy`; exports are PNG and PDF.
`--smoke` runs six points into a separate output; `--restart` creates a new suffixed output.

Atomic per-cell checkpoints retain all attempts and successful profiles.
Resume verifies the model, exact prepared-domain bytes, authoritative nested states, physical parameters, solver/helper source hashes, and numerical controls before accepting even a completed checkpoint.
Completed matching checkpoints remain byte-identical.
`run_complete` means scheduling finished; `all_targets_successful` distinguishes a fully accepted grid.
Nonzero exit status and explicit masks preserve failures; plotting requires an explicit `--allow-partial` for incomplete data.
The independent `complete_5000_contour_bracket` flag requires new speeds to straddle 5000 m/s at every angle.

## Verified 2026-10-24 result

The clean delivered run has 540/540 accepted cells, 540 outer BVP trial records, and no timeouts.
Table-tolerance refinement was used at 145 cells; extra nuclear starts were used at one cell.
Ten migration tests and six end-to-end smoke points pass; completed-checkpoint resume leaves the file unchanged.
Maximum pressure, enthalpy-flux, and EOS closure errors are respectively `5.805e-9`, `1.806e-10`, and `1.306e-9`.
The largest BVP RMS residual is `1.533e-5`, below the requested `1e-4`.
All saved rates reproduce the revised formula within `4.45e-16` relative; sampled diffusion agrees with direct evaluations within `1.12e-16`.
Six reruns at source points `(0,0)`, `(15,8)`, and `(29,0)` combine mesh 600, BVP tolerance `5e-5`, tail `1e-9`, table tolerance `2e-7`, and two flux guesses; the largest speed change is `4.134e-7` relative.
The payload, PNG/PDF exports, and `verification.json` are in the calculation folder.

⚠ Speeds on the inherited grid span 30.20–4023.32 m/s: all targets are solved, but **no angle brackets the new 5000 m/s level**.
The original plot therefore does not claim complete 5000 m/s coverage; the separate October 26 extension below supplies it without overwriting this historical result.

## Executed October 26 notebook and extended coverage

`26-10-26.ipynb` contains two executed figures styled after `All_Plots_new.ipynb` cell 14: colored labeled contour lines, a white physical region, gray excluded regions, and the same axes and typography.
The gray-region labels in both notebooks now read "Quark matter not favored" and "udd quark matter favored"; the boundary geometry is unchanged.
The first shows the new nonrelativistic result; the second overlays solid nonrelativistic and dashed historical relativistic curves with matching colors for the seven levels 50, 100, 200, 500, 1000, 2000, and 5000 m/s.
Both have PNG/PDF exports in `local_analysis_results/26-10-26/`, and every plot cell has its own tuning block.
The notebook only loads saved calculations.

`new_paper_calculations/26-10-26/extend_nonrel_contour.py` added **209 accepted BVP solutions** using the same solver/EOS hashes and numerical continuation states as the base run.
A new inner shell at radial fraction 0.005 connects the 50 m/s curve to the axis; adaptive outer continuation and bisection produce 5000 m/s brackets on **30/30 rays**, at maximum radial-fraction width 0.0025.
The separate extension payload retains all successful profiles and trial provenance; the original 540-point payload and historical relativistic input are unchanged.
The plotting code draws the high-speed contour from its resolved two-column bracket strip, without extrapolating missing velocities.
The largest additional pressure and enthalpy-flux errors are `6.238e-9` and `1.665e-10`; rates agree with the prescribed formula within `4.45e-16` relatively.

The shared gray regions retain the reference figure's saved boundaries, rather than acting as a new numerical acceptance mask.
Direct full-EOS checks at their 12 stored nodes give maximum relative specific-enthalpy mismatches `3.331e-10` on the fixed-interface inner boundary and `9.225e-6` on the cold unit-composition outer boundary; interpolation between nodes retains the original plotting prescription.
The notebook explicitly identifies the overlay as historical versus current: transport/rate changes are included, so visible differences cannot be attributed to relativity alone.

See [[fixed-interface-analytical-contours]] for the older analytical comparison grid and [[steady-front-bvp]] for the moving-flux formulation.

## Publication notebook exports (2026-10-26)

`All_Plots_new.ipynb` cell 14 now loads this nonrelativistic scan and extension, replacing the historical moving-flux numerical figure.
The read-only loader `new_paper_calculations/26-10-26/shared/nonrel_plot.py` checks model, closure, temperature, calibration, successes and extension/base hash; its plotting arrays match the dated notebook's independent loader exactly.
The manuscript export is `Latex_writting/Hydrodynamical combustion/Plots/Numerical-contour.pdf`, reached through `Main.tex`'s `graphicspath`; do not create a competing `Latex_writting/Plots/` copy.

Cell 16 shows only full analytical and full numerical contours at 50, 100, 200, 500, 1000, 2000 and 5000 m/s.
The initial 2000 m/s comparison limit was extended to 5000 m/s on request; the added purple numerical curve and band use the separately solved outer bracket strip, not extrapolation of the main grid.
It uses the directly validated `xi_fit/cached-anchor-200.npy` with xi=+0.07 from [[reusable-adiabatic-xi-cache]], checking the cache hash and bag calibration.
Superseded 2026-11-03 (user): every manuscript comparison uses xi=0, so the cell reads `xi_fit/cached-xi-plus0.npy`, a cached estimate (direct checks at +0.07/+0.74 differ by at most 1.15e-4); see [[manuscript-figure-standard]].
Analytical T(0+)=0 and numerical T(0+)=0.1 MeV remain distinct and are stated in the legend and caption.
Bands follow the actual contour polylines, clipped to common angular coverage, and represent model differences rather than statistical errors.
Existing exports `Contour-diff-meth-0.1.pdf` and `Contour-diff-meth-0.1-band.pdf` are overwritten; the legacy local stem `T0plus0p1-three-method-comparison` now contains this two-method figure.
The dated notebook retains its separate semi-analytical studies.
The historical ncrit=2 panel and isothermal panels retain their original data; only region labels and necessary layout settings were refreshed.

Eleven affected visualization cells were executed with embedded outputs and PDF/PNG exports; no EOS or BVP solves were run.
The contour-band/data tests and existing boundary/trajectory regressions pass (21 tests total).
`latexmk` rebuilds the 17-page manuscript with the new figures; three unrelated undefined references and one duplicate label remain.

Paper-facing contour titles in both notebooks now lead with the regime and method: "Adiabatic numerical", "Adiabatic analytical", "Adiabatic comparison", or "Isothermal numerical", followed by the speed observable and units.
Interface temperatures are omitted from titles and remain in captions and comparison legends; calibration details stay in the notebook prose, legends or panel labels.
This title-only follow-up refreshed 14 plot cells and the same PDF filenames, without changing plotting logic or data; 22 regression tests pass.
The subsequent 5000 m/s band update passes 23 tests, including exact agreement of its numerical vertices with an independent contour extraction from the outer strip.

## October 26 meeting report

The root [26-10-26.md](../../26-10-26.md) collects the numerical contour, historical/current overlay, and corrected full-analytical/semi-analytical/numerical comparison from notebook cells 3, 5 and 14.
A read-only comparison of the 540 identical upstream states gives speed reductions of 21.1729--44.0476%, with median 28.7558%, relative to the historical reference; `local_analysis_results/26-10-26/report-verification.json` records the input hashes and checks.
This difference includes microphysics changes and is not an isolated relativistic correction.
The initial three-method figure used xi=-0.85 for both analytical methods; this was superseded on request by full analytical xi=+0.07 from the directly validated `cached-anchor-200.npy`, retaining semi-analytical xi=-0.85 and exact-cold analytical interfaces against the 0.1 MeV numerical reference.
The report's three-method figure and the publication two-method figure now use the same full-analytical curve; both xi values are explicit in the meeting figure legend.
The shared live rate/coupling defaults also apply to new isothermal calls, but the saved isothermal production contours have not been recomputed with `solve_front_isothermal_slow`.

The dated notebook's three-method comparison now shades the semi-analytical full-EOS cold exclusion regions and adds pairwise colored bands from each analytical contour to the numerical contour, through 5000 m/s and only over shared ray coverage.
Its outer gray dotted boundary is the quadratic full-analytical $A_{\rm ad}=1$ limit; the outer dashed boundary is the full-EOS $a(0^+)=1$ limit, while both inner gray curves mark the zero-conversion/coexistence boundary.
The caption explains that darker overlap is two method-difference bands, not statistical uncertainty.
Only cells 13 and 14 and the existing comparison PNG/PDF were refreshed; all saved physics input hashes remain unchanged and 27 plotting/data tests pass.
The subsequent full-analytical xi=+0.07 substitution also preserves gray boundaries (independent of xi), the semi-analytical/numerical curves and all other notebook cells; 28 tests pass, including exact agreement of every plotted analytical vertex with its intended saved dataset.
