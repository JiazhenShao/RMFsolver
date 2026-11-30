# Independent review of the cold isothermal fix

Reviewed 2026-10-27 against solver SHA-256
`adef8292049314b6ec7241a6e2fc009f3c0fddaa278249ad48b3f870d6253641`.
No solver or original diagnostic artifact was changed by this review.

The conversion-layer fix works on the original 35-state map, but production
must use `initial_guess_mode="auto"` explicitly and distinguish collocation
from the validated shooting fallback. The unchanged `"default"` mode still
fails in the known cold regime.

## Fresh evidence

- All 35 mapped states return solver success. Independent conservation errors
  are at most `9.94e-10`; existing successful default speeds agree within
  `8.10e-7` relative. Four workers complete the map in 31.8 s, with individual
  calls ranging from 0.60 to 16.76 s (median 2.44 s).
- **Strict collocation diagnostics pass for 34/35 immediately.** At `T=0.1`,
  `nB_0minus/n0=4.8`, SciPy reports success but its maximum RMS residual is NaN.
  The direct physical residuals pass, and both `n_mesh=600` and independently
  validated shooting recover the same speed, 74585.626 m/s. Do not accept a
  nonfinite collocation RMS merely because the public result says success.
- Five forced shooting fallbacks pass the physical acceptance gates and match
  baseline speeds within `1.70e-8`. Shooting's NaN BVP RMS is intentional:
  there is no collocation RMS for that method. Validate its physical residuals,
  interface mismatch and shooting-tolerance check instead.
- Five independent mesh/tolerance/tail/table/compactification refinements at
  `T=0.01`, `nB_0minus/n0=4.8` change speed by at most `1.41e-7`.
- Same-state and nearby-state continuation pass. Near-state continuation and
  a fresh solve agree within `2.3e-11` relative.
- Five dense-rate experiments replace only a copied path's rate spline in
  memory with 610 direct isobar/EOS samples and a constrained equilibrium
  slope. This removes the 0.5–99% small-imbalance rate error and changes speed
  by at most `1.90e-9`. One fresh dense-rate shot failed; starting the identical
  dense-rate problem from the accepted original profile converged. This is
  evidence of negligible speed sensitivity at these states, not a guarantee
  of pointwise far-tail accuracy or universal initializer robustness.
- Extra cold states at density ratios 5.0 and 5.1 give 804342.687 and
  1076682.381 m/s with finite collocation diagnostics. These bracket the
  planned 1,000,000 m/s level on the 0.01 MeV slice; no contour root was solved.
- **The 5.2 state remains unresolved.** At `T=0.01`, `a_0plus=0.9850034`, the
  initial flux root is found, but the tighter `rtol=1e-12`, `z_start=1e-12`
  LSODA integration fails in SciPy's event-root calculation. Nearby
  continuation and tighter path tolerance also fail. It is an admissible EOS
  state with unresolved numerics, not a composition or stability exclusion.
- Eleven targeted unit tests pass (eight cold tests and three isothermal
  analytical tests). Five pre-change default-mode baselines, including two
  adiabatic cases, remain bit-identical. The earlier complete 38-test run was
  inspected but was not rerun in this review.

`summary.json` summarizes acceptance and limits. `map.json`, `checks.json`,
`dense_rate_continued.json`, and `outer_checks.json` preserve individual
outcomes, including failures; the map/check artifacts hash all nine solver
source files. `outer_ivp_trace.json` identifies the event-root exception.
Original pre-fix maps and the author's verification files stay one directory
above and are unchanged.

## Reproduction

From the repository root:

```sh
export PYTHONPATH="$PWD/local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64:$PWD:$PWD/tests"
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR=/private/tmp/nsm-rate-mpl

./bin/python3 -B new_paper_calculations/26-10-27/isothermal_cold_diagnosis/independent_review/audit_fix.py --group map
./bin/python3 -B new_paper_calculations/26-10-27/isothermal_cold_diagnosis/independent_review/audit_fix.py --group checks
./bin/python3 -B -m unittest test_phase_velocity_slow.ColdIsothermalSlowTests \
  test_phase_velocity_analytic_slow.AnalyticSlowTests.test_isothermal_manuscript_integral_and_scaling \
  test_phase_velocity_analytic_slow.AnalyticSlowTests.test_isothermal_exact_ceiling_and_explicit_equivalence \
  test_phase_velocity_analytic_slow.AnalyticSlowTests.test_isothermal_zero_composition_and_saturated_ceiling -v
```

Each audit worker has a 120-second deadline. The map deliberately retains the
one nonfinite-RMS audit rejection; the independent outcome is stricter than
the solver's success flag. `checks` deliberately retains the unresolved outer
state and the first dense-rate initialization failure.
