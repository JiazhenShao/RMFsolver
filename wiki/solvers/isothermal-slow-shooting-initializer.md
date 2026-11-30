---
summary: Auto shooting resolves the original 35-state cold map; independent review confirms speeds but finds one NaN collocation RMS and an unresolved tighter-IVP event failure at 5.2n0, requiring method-aware contour validation.
status: current
updated: 2026-10-27
tags: [solver, isothermal, numerical, low-temperature, slow-front, api]
---

# Shooting initializer for the cold slow isothermal BVP

Implemented 2026-10-27 in `RMFsolver/phase_velocity.py` from [[isothermal-slow-cold-fix-plan]]; the failure mechanism is in [[isothermal-slow-cold-failure]].
Use `initial_guess_mode="auto"` for any new isothermal slow-front work below about 10 MeV; the default still fails there.
Pre-change state: local git tag `pre-cold-isothermal-fix` (commit `6b02b74d`).
This is the canonical implementation and validation page; the superseded fix plan is historical.
The new calculation design is [[nonrelativistic-isothermal-contours]].

## API

```python
solve_front_isothermal_slow(T, nB_0minus, B_one_forth, ..., initial_guess_mode="auto")
```

- `"default"`: the old tail-shaped guess and tabulated tail slope. Outputs are bit-identical to the pre-change code at five reference states (three isothermal, two adiabatic, including one adiabatic failure).
- `"shooting"`: shoot from the equilibrium tail. A supplied `continuation_guess` is tried first, with its own nodes merged into the mesh; shooting follows if that collocation fails.
- `"auto"`: shoot when the advection-free layer half-point is predicted within 10 first-mesh intervals, or when the default attempt fails.
- Both non-default modes put the direct equilibrium slope `_SlowFrontPath.equilibrium_rate_slope()` into the tail condition (`tail_rate_slope="direct"`). `solve_front_adiabatic_slow` is unchanged, and non-default modes raise for other closures.
- New result fields: `initial_guess_mode`, `initial_guess_used` (`default`, `continuation`, `shooting`), `solution_method` (`collocation`, `shooting`) and `tail_rate_slope`. Shooting runs add `shooting_flux_change`, `shooting_mismatch`, `shooting_time_s`, `shooting_layer_s_half`, and `collocation_message` on fallback.

## How it works

1. `_slow_front_shoot` starts at $r=10^{-10}r_{\rm scale}$ on the decaying eigenvector and integrates $dr/dx=j_Ba-J_K$, $dJ_K/dx=-\Gamma_K$ toward the interface with LSODA (`rtol=1e-10`) on the existing path splines. Off-solution components decay in this direction.
2. `_slow_front_shooting_flux` brackets $\ln j_B$ within 0.2–3 (then 0.01–100) times the advection-free flux $\sqrt{2r_{\rm scale}\int\Gamma_K\,dz}/(a(0^-)-a(0^+))$, then refines with `brentq`. A second root at `rtol=1e-12` and start depth $10^{-12}$ gives `shooting_flux_change`.
3. The mesh is the existing compact mesh plus 40 logarithmic nodes per decade from $10^{-3}s_{1/2}$ to $\max(30s_{1/2},10^{-2})$. The guess is the shot profile.
4. Collocation uses the unchanged equations and acceptance.
5. If collocation fails, the shot trajectory itself is checked. It is sampled at four points per LSODA step with nodes at least $10^{-4}$ layer half-widths apart, and interpolated by a cubic Hermite spline in $s$. It must pass the same acceptance (direct-EOS closure and conservation at most $10^{-8}$, residual norms at most $\max(5\,\mathrm{tol_{bvp}},10^{-7})$, boundary residuals at most $10^{-7}$) and also `shooting_flux_change` at most $10^{-6}$.

⚠ Without the $10^{-4}$ node-spacing floor, dense-output roundoff dominated the Hermite derivative near the interface, and fallback residuals reached $10^{-2}$–$10^{-1}$.

## Verification

- **Coverage:** on the 35-state map ($T=10,3,1,0.3,0.1,0.03,0.01$ MeV × $n_B/n_0=3.05,3.2,3.5,4.0,4.8$) with `"auto"`, all 35 converge. 34 converge by collocation and one ($4.8n_0$, 0.03 MeV) by validated shooting. Each solve takes 0.5–15 s; the longest is $4.8n_0$ at 0.1 MeV, with 36,590 nodes.
- **Agreement:** on the 19 states the default already solved, speeds differ by at most $8.1\times10^{-7}$ relative.
- **Independence:** at four cold states, `n_mesh=600`, `tol_bvp=2e-5`, `tail_eps=1e-9`, `path_rtol=2e-7` and `kappa_factor=2` each change the flux by at most $1.8\times10^{-9}$.
- **Forced fallback:** with collocation patched to fail at six cold states, all fallbacks are accepted with residuals $10^{-7}$–$2\times10^{-4}$ and the collocation speeds.
- **Speeds at 0.01 MeV:** 3249.93, 14990.1, 46578.8, 133356 and 520113 m/s at $3.05$, $3.2$, $3.5$, $4.0$, $4.8n_0$. Before the fix, brute force gave 3249.94 m/s at $3.05n_0$ on 201,775 nodes.
- **Tests:** `ColdIsothermalSlowTests` (8 tests) in `tests/test_phase_velocity_slow.py`. The slow and analytic-slow suites pass 38/38 (30/30 before the change); both runs take 15 min.
- **Legacy:** the bare-function `tests/test_phase_velocity.py` (pytest-style; run with `run_plain_tests.py` because the venv has no pytest) gives the same 11 pre-existing failures before and after, among 87 tests. These include the known strict-retry pair; see [[known-issues]].
- **Massive quarks:** at $m_s=100$ MeV (10 MeV, $a(0^+)=0.6$), `"shooting"` matches the default flux to $4\times10^{-9}$.

Logs, maps and scripts: `new_paper_calculations/26-10-27/isothermal_cold_diagnosis/` (`verify_fix.py`, `verify_fix.log`, `default_baseline_*.json`).

## Independent review and remaining limits

A fresh review on 2026-10-27 reran the 35-state map, physical-profile checks, five forced fallbacks, five independent refinements and eleven targeted unit tests.
All 35 states report solver success, with conservation errors at most `9.94e-10` and agreement with the 19 prior default successes within `8.10e-7` relative.
The four-worker map took 31.8 seconds; individual solves took 0.60–16.76 seconds, median 2.44 seconds.
Five pre-change default baselines, including two adiabatic cases, remain bit-identical.
The original full 38-test result above is historical evidence; this review did not rerun that full suite.

⚠ **One success flag is insufficient for production acceptance.** At 0.1 MeV and `nB_0minus/n0=4.8`, collocation returns `success=True` with `bvp_max_rms_residual=NaN` and a SciPy invalid-division warning.
Its direct physical residuals pass. A 600-node initial mesh gives finite collocation diagnostics at the same speed; a forced, validated shooting fallback differs by only `3.55e-10` relatively.
Contour code must require finite collocation RMS and allow one bounded 600-node retry for this case.
The shooting fallback intentionally has NaN BVP RMS, so it requires a separate acceptance branch using physical ODE/conservation/boundary residuals, finite shooting mismatch and `shooting_flux_change<=1e-6`.
Do not manufacture a zero RMS for shooting or reject every NaN without checking `solution_method`.

The five forced fallbacks agree with baseline speeds within `1.70e-8`.
Independent mesh, `tol_bvp`, tail, `path_rtol=1e-8` and compactification changes at 0.01 MeV, `4.8n0`, move speed by at most `1.41e-7`.
Nearby continuation agrees with a fresh solve within `2.3e-11`.

**The old rate-spline error is not a contour-speed blocker at the checked states.** Five experiments replaced the rate spline on a copied path with 610 direct EOS/rate samples and a constrained equilibrium slope.
This removes the large small-imbalance rate error while changing speed by at most `1.90e-9`.
One dense-rate problem required continuation after fresh shooting failed.
The experiment supports retaining the existing table for this speed calculation; it does not certify relative accuracy of the entire far-tail profile or every untested state.

At 0.01 MeV, additional states at density ratios 5.0 and 5.1 pass strict validation with speeds 804342.687 and 1076682.381 m/s, bracketing the planned million-m/s level on this slice.
⚠ The farther `5.2n0` state (`a_0plus=0.9850034`) remains unresolved: the initial flux root is found, but the tighter LSODA shot fails inside SciPy's event-root calculation at `rtol=1e-12`, `z_start=1e-12`.
Nearby continuation and a tighter EOS table do not recover it.
It must remain a numerical failure, not a physical exclusion or an accepted unverified coarse shot.
The 35-state map therefore does not prove completion of the planned near-ceiling high-speed contour scan.

Reproducer, source hashes, all outcomes and traces: `new_paper_calculations/26-10-27/isothermal_cold_diagnosis/independent_review/` (`README.md`, `audit_fix.py`, `summary.json`).
No solver source changed during this independent review.
