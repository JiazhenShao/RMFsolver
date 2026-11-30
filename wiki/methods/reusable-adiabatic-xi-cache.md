---
summary: A 1.40 MB EOS cache reduces full-analytical xi retuning to under a second; xi=+0.74 targets 100 m/s and xi=+0.07 targets 200 m/s, with directly checked contour errors below 0.012%.
status: current
updated: 2026-10-26
tags: [adiabatic, analytic, cache, calibration, contour, xi]
---

# Reusable analytical xi tuning

Use the saved xi-independent EOS quantities to retune full-analytical adiabatic contours, instead of rerunning the thermodynamics.
The fast two-target fit takes 0.63 seconds including imports and calls no EOS or front solver.
The earlier direct 500-anchor scan took 356.9 seconds with four workers; the broad production scan took 1,074.6 seconds with eight workers.
An already-loaded cache produces each complete seven-level contour set in 0.02–0.03 seconds; plotting adds a few seconds.

## What is reused

At a fixed saved upstream state, the current analytical formula is

$$
u(0^-;\xi)=\frac{\sqrt{2I_2}}{\lambda_n\sqrt{[1-a(0^+)][1+\xi a(0^+)]}}.
$$

The cached implementation multiplies by the speed of light to obtain m/s.
The EOS endpoints, integral, density ratio and composition are independent of xi, so the xi rescaling is exact at saved states.
Increasing xi reduces the speed and moves a fixed-speed contour outward.
This is an effective calibration of the full-analytical approximation, not a profile-based measurement of xi; see [[adiabatic-xi-diagnostics]] and [[adiabatic-analytic-error-budget]].

Between saved upstream coordinates, interpolate composition and the logarithm of the smooth factor `c*sqrt(2*I2)/lambda_n` using PCHIP.
Keep the singular composition denominator explicit.
⚠ Interpolating the full speed near `a_0plus=1` produced large errors during development; the final factorized cache avoids that problem and was checked against direct evaluations.
Invalid/excluded samples split interpolation segments; no extrapolation or bridging of recorded failures is allowed.

The 1.40 MB cache contains 61 rays and 7,930 distinct upstream samples: 7,143 accepted states and 787 invalid/excluded barriers.
It retains integral, composition, density ratio, downstream temperature, physical settings, source hashes and provenance.
Completed direct checks are separately saved and reusable, including checks generated while refining the cache.
Changing solver/EOS source hashes invalidates the cache. Warm-interface or otherwise different physical settings require compatible data.

## Lower-speed calibrations

The target is the actual displayed piecewise-linear numerical contour on its 30 rays, including the inner and outer extensions.
The objective minimizes RMS radial displacement, using the existing density-ratio scale 4.5 and temperature scale 120 MeV.

| Target [m/s] | Fitted xi | Rounded plotted xi | Normalized RMS displacement |
|---:|---:|---:|---:|
| 100 | +0.737783 | +0.74 | 0.001557 |
| 200 | +0.074912 | +0.07 | 0.003129 |

The 200 m/s choice has a smaller high-speed mismatch than the 100 m/s choice.
Both have overestimated analytical speeds at lower levels and underestimated speeds at intermediate higher levels; the error reverses again near 5000 m/s and the composition ceiling.
A single xi cannot remove all contour-shape differences.
The earlier [[adiabatic-500-contour-calibration]] remains the appropriate result when prioritizing 500 m/s.

These comparisons preserve analytical `T_0plus=0` and numerical `T_0plus=0.1` MeV.
All thermodynamic formulas, transport constants, solver sources and manuscript files are unchanged by this cache work.

## Validation and scope

All 854 analytical crossings (61 rays, seven levels, two rounded xi values) were checked with the direct analytical API.
Maximum relative speed discrepancy is `1.1474e-4`; the 95th percentile is `3.1836e-5`, below the `1e-3` contour criterion.
The final validation took 42.8 seconds with four workers, reusing 427 exact evaluations and computing 427 new ones.
This certifies the listed xi values and exact cache hash, not arbitrary previews or a later rebuilt cache.
The 61 angular rays are inherited from the prior refined scan; this cache check validates radial crossings and does not claim a fresh independent angular convergence test at every xi.

Eight unit tests pass for exact rescaling, fitting, interpolation gaps, denominator behavior, source/physical incompatibility and solver-free imports.
Notebook cells 0–22 remain unchanged; cells 23–25 add an executed side-by-side comparison with all plotting parameters exposed.

## Files and reproduction

All cache code and data live under `new_paper_calculations/26-10-26/xi_fit/`:

- `reusable_xi_cache.npy`: reusable thermodynamics and interpolation table.
- `xi_cache.py`: loading, interpolation, xi scaling and fitting; no solver imports.
- `tune_xi_cached.py`: fit a target or evaluate arbitrary xi, with atomic derived outputs.
- `cached-anchor-100.npy`, `cached-anchor-200.npy`: complete current comparison curves.
- `last_cached_tuning.json`: fitted values, timing and signed offsets.
- `xi_cache_validation.json`: direct residuals and certified cache hash.
- `refine_xi_cache.py`, `cache_refinements/`: optional direct checks and persistent exact results.
- `build_xi_cache.py`: explicit rebuild from saved validated results; unnecessary for ordinary xi changes.
- `README.md`: runtime setup and full commands.

With the isolated SciPy runtime configured as in the README:

```sh
./bin/python3 -B new_paper_calculations/26-10-26/xi_fit/tune_xi_cached.py --anchor 100 200
./bin/python3 -B new_paper_calculations/26-10-26/xi_fit/tune_xi_cached.py --xi 0.25
```

The final plotting cell in `26-10-26.ipynb` can be rerun after changing `XI_VALUES`.
Its PNG/PDF exports are `local_analysis_results/26-10-26/adiabatic-cached-xi-100-200-comparison`.
See [[cold-adiabatic-analytical-contours]] for the underlying full-analytical and semi-analytical calculations.
