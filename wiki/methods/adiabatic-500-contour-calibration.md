---
summary: Choosing xi=-0.40 anchors the full-analytical 500 m/s contour to the displayed numerical reference and gives opposite-signed errors at lower and intermediate higher levels.
status: current
updated: 2026-10-26
tags: [adiabatic, analytic, calibration, contour, xi]
---

# Analytical calibration at 500 m/s

Use `xi=-0.40` when the priority is overlap at 500 m/s, rather than the seven-level average optimized by the earlier `xi=-0.46` fit.
Increasing xi reduces the analytical speed; a fixed-speed contour moves outward.
The original dotted reference at `xi=-0.85` is a separate baseline and should not be mistaken for either fitted result.
See [[adiabatic-analytic-error-budget]] for the physical approximation errors and the earlier global calibration.
For subsequent tuning without repeated EOS calculations, see [[reusable-adiabatic-xi-cache]]; it adds separately fitted 100 and 200 m/s comparisons while retaining this 500 m/s result.

The target is the numerical contour **as plotted**, using piecewise-linear interpolation of speed in the numerical grid, including its inner extension and the separate 5000 m/s bracket strip.
An initial interpolated fit to 500 m/s gives approximately `xi=-0.401`; the selected rounded value is `-0.40`.
All final analytical crossings were then solved directly with `analytic_velocity_adiabatic_slow`, using the previous `xi=-0.46` coordinates only as starting brackets.
The thermodynamic boundaries are independent of xi and retain their source provenance.
No solver, manuscript, temperature floor, or analytical formula was changed.

## Checked result

The complete result has 61 rays and all seven levels, with no failed or unresolved crossings.
The maximum relative speed residual is `6.94e-9`, verified root bracket width is `2e-8`, and maximum normalized angular midpoint error is `0.001179`, below `0.0025`.
The run took 356.9 seconds using four workers.

Signed radial offsets below are analytical minus numerical, normalized with the existing ray scales (density ratio scale 4.5 and temperature scale 120 MeV).
Positive offsets indicate an analytical contour outside the numerical contour, corresponding to an underestimated speed at a fixed numerical contour state.

| Speed [m/s] | Mean signed offset | Interpretation |
|---:|---:|---|
| 50 | -0.00582 | Analytical speed overestimated |
| 100 | -0.01173 | Overestimated |
| 200 | -0.01705 | Overestimated |
| 500 | -0.00037 | Nearly aligned, with both signs along the curve |
| 1000 | +0.01769 | Underestimated |
| 2000 | +0.01200 | Underestimated |
| 5000 | -0.01645 | Overestimated again near the composition ceiling |

For 500 m/s the normalized RMS offset is `0.004725`; across the 30 numerical rays the largest density-ratio difference is `0.00940` and the largest temperature difference is 1.717 MeV, at the low-density edge.
A single constant does not remove all shape differences.
Analytical `T_0plus=0` and numerical `T_0plus=0.1` MeV remain unchanged, so this is an effective calibration to that display, not a matched-temperature measurement of the profile shape factor.

## Files and notebook

All calculation files are under `new_paper_calculations/26-10-26/xi_fit/`:

- `anchor_500.py`: direct crossing solves and angular checks.
- `adiabatic-T0plus0-xi-minus0p40-500-anchor.npy`: completed data with endpoint results embedded at every crossing.
- `anchor_500_verification.json`: numerical target definition and all signed offsets.
- `show_anchor_500.py`: validation and the appended notebook comparison.
- `README.md`: reproduction commands.

Cells 20–22 of `26-10-26.ipynb` contain the new executed section; previous cells and saved calculations remain unchanged.
In that figure, dotted means the recalibrated full analytical `xi=-0.40`, and solid means the numerical reference.
PNG/PDF exports use `local_analysis_results/26-10-26/adiabatic-cold-analytical-xi-minus0p40-500-anchor-vs-numerical`.
