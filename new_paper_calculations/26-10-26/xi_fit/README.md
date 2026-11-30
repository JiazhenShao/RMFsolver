# Effective $\xi$ for the full-analytical adiabatic contours

The sharpness factor $\xi$ is fitted so the full-analytical contours at $T(0^+)=0$ best match the numerical contours at $T(0^+)=0.1$ MeV.
The original seven-level fit gives $\xi=-0.46$, and the full-analytical contour scan was then rerun at that value.
For fast subsequent tuning and lower-speed overlap, use the reusable cache described below.

| File | Content |
|---|---|
| `sample_analytic.py` | Samples `analytic_velocity_adiabatic_slow` at $\xi=-0.85$ on 90 points along each of the 30 numerical rays, for $T(0^+)=0$ and $0.1$ MeV, and writes `analytic_ray_samples.npz` |
| `fit_xi.py` | Rescales those samples by $\sqrt{(1-0.85a)/(1+\xi a)}$ and fits $\xi$ to the contour radial offsets over 30 rays and 7 levels; output in `fit_xi.log` and `xi_fit_results.npz` |
| `plot_xi_fit.py` | Quick-check figure `xi_fit_contours.png` |
| `contour-run-xi-minus0p46.log` | Log of the full rerun, `local/adiabatic-T0plus0-xi-minus0p46-second-order.npy` (61 rays, no failures, all 7 levels) |
| `add_xi_fit_cells.py` | Appends and runs the tagged cells 16–19 in `26-10-26.ipynb`; reruns replace only those cells |
| `26-10-26.before-xi-fit.ipynb` | Copy of the notebook before the cells were appended |

Rerun the scan from the repository root:

```bash
export PYTHONPATH="$PWD/local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64:$PWD"
./bin/python3 -B new_paper_calculations/26-10-26/local/run_adiabatic_contours.py --method analytic --xi -0.46 --workers 8 \
  --output new_paper_calculations/26-10-26/local/adiabatic-T0plus0-xi-minus0p46-second-order.npy
```

At the 1133 coordinates shared with the $\xi=-0.85$ second-order scan, the rerun speeds equal the rescaled $\xi=-0.85$ speeds to $3\times10^{-16}$.
The figures are written to `local_analysis_results/26-10-26/adiabatic-full-analytical-cold-xi-minus0p46.{png,pdf}` and `adiabatic-cold-analytical-xi-minus0p46-vs-numerical.{png,pdf}`.

## Calibration anchored at 500 m/s

The subsequent request prioritizes overlap at 500 m/s and allows opposite-signed errors at other levels.
Fitting that level to the actual piecewise-linear numerical contour gives an interpolated optimum near `xi=-0.401`; the selected value is `xi=-0.40`.
The older global fit at `xi=-0.46` minimizes a different objective: all seven levels together.

`anchor_500.py` uses the previous crossings as brackets for fresh direct analytical solves at `xi=-0.40`, on the same 61 rays and all seven levels.
It preserves exact zero interface temperature, validates the endpoint residuals, verifies narrow root brackets and independently rechecks the angular interpolation error.
The thermodynamic boundaries are independent of xi and retain their prior provenance.
The saved dataset is `adiabatic-T0plus0-xi-minus0p40-500-anchor.npy`; it is separate from the original scan checkpoints.
`show_anchor_500.py` compares every level with the numerical contours as plotted, records signed offsets in `anchor_500_verification.json`, and appends a clearly labeled dotted-versus-solid comparison to the notebook.
The preceding cells, source data, manuscript and solvers remain unchanged.

```sh
PYTHONPATH=local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64:. \
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/private/tmp/nsm-rate-mpl \
./bin/python3 -B new_paper_calculations/26-10-26/xi_fit/anchor_500.py
PYTHONPATH=local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64:. \
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/private/tmp/nsm-rate-mpl \
./bin/python3 -B new_paper_calculations/26-10-26/xi_fit/show_anchor_500.py
```

## Reusable cache: overlap near 100 or 200 m/s

Use `tune_xi_cached.py` for subsequent tuning. No EOS or front solver is imported or called by the fast workflow.
The cache is `reusable_xi_cache.npy` (1.40 MB): 61 rays, 7,930 distinct saved upstream states, including 7,143 valid states and 787 exclusion/failure barriers.
It stores composition, the integral, density ratio, downstream temperature, source hashes and provenance.
At each saved state the rescaling is exact:

```text
u_m_s(xi) = 299792458*sqrt(2*I2) / (lambda_n*sqrt((1-a_0plus)*(1+xi*a_0plus)))
```

All factors except `xi` are unchanged between evaluations.
Between saved upstream states, PCHIP interpolates `a_0plus` and the logarithm of `299792458*sqrt(2*I2)/lambda_n`.
The singular composition denominator stays explicit. Excluded/failed states break interpolation segments; the code never extrapolates.
The cache supports `-0.99 <= xi <= 0.99` for the seven requested levels in the existing plotting window.
Source changes invalidate the cache. Changing physical settings requires compatible new source data, not reuse of this exact-cold cache.

| Numerical contour targeted | Fitted xi | Rounded value plotted | Normalized RMS radial offset |
|---|---:|---:|---:|
| 100 m/s | +0.737783 | +0.74 | 0.001557 |
| 200 m/s | +0.074912 | +0.07 | 0.003129 |

The objective fits the numerical contour as actually plotted on its 30 rays, with the existing radial scales 4.5 in density ratio and 120 MeV in temperature.
The 61-ray analytical output retains all seven levels.
Increasing xi lowers the speed at fixed upstream state and moves a constant-speed contour outward.
The 100 m/s calibration gives a larger high-speed mismatch than the 200 m/s calibration. Neither is a universal best fit or a direct measurement of the profile shape factor.
The analytical interface remains exactly zero temperature, and the numerical reference remains 0.1 MeV.

From the repository root:

```sh
export PYTHONPATH="$PWD/local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR=/private/tmp/nsm-rate-mpl

# Fit both overlap targets; outputs cached-anchor-100.npy and cached-anchor-200.npy.
./bin/python3 -B new_paper_calculations/26-10-26/xi_fit/tune_xi_cached.py --anchor 100 200

# Arbitrary xi, without EOS calculations; save separately.
./bin/python3 -B new_paper_calculations/26-10-26/xi_fit/tune_xi_cached.py --xi 0.25 --output-directory /private/tmp/adiabatic-xi-preview

# Optional direct checking; each completed exact evaluation is persisted and reused.
./bin/python3 -B new_paper_calculations/26-10-26/xi_fit/refine_xi_cache.py --xi 0.25
```

Ordinary tuning does not need `build_xi_cache.py` or `refine_xi_cache.py`.
Rebuilding incorporates saved exact evaluations from `cache_refinements/`, which changes the cache hash and requires new direct checks before a derived output can carry `directly_validated=True`.
The validation certificate records exactly which xi values and cache hash were checked; arbitrary previews remain interpolation estimates.

### Cost and verification

- Earlier direct 500-anchor scan: 356.9 seconds with four workers. Broad analytical production scan: 1,074.6 seconds with eight workers.
- Cached fit of both targets plus two complete contour sets: 0.63 seconds including imports, zero EOS calls.
- Already-loaded cache: 0.02–0.03 seconds per seven-level contour set. Cache loading takes about 0.01 seconds; rendering/export adds a few seconds.
- Final direct validation: 854 crossings at xi=+0.07 and +0.74, maximum relative speed discrepancy `1.1474e-4` (0.0115%), below the `1e-3` contour criterion. The run took 42.8 seconds, reusing 427 saved checks and evaluating 427 new states with four workers.
- `xi_cache_validation.json` certifies the checked cache SHA; `last_cached_tuning.json` records fitted values, signed per-level offsets and timings. Direct EOS results persist in `cache_refinements/`.
- Eight `unittest` checks cover exact rescaling, fitted roots, the explicit singular factor, failure gaps, no extrapolation, source/temperature incompatibility, and absence of solver imports in the fast module.

Notebook cells 23–25 add the executed side-by-side comparison. Edit `XI_VALUES` in the final plotting cell and rerun it; earlier figures are preserved.
The exports are `local_analysis_results/26-10-26/adiabatic-cached-xi-100-200-comparison.{png,pdf}`.
`show_cached_tuning.py` recreates only this tagged section, with a pre-edit backup at `26-10-26.before-reusable-xi-cache.ipynb`.
