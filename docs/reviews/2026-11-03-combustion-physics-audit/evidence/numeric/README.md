# Read-only numerical referee audit, 2026-11-03

Only this temporary directory was written. Production solver, payloads, sidecars, notebooks and manuscript were not modified. Runtime: NumPy 2.2.3, isolated SciPy 1.18.1. Current hashes of all RMFsolver Python modules are in `live-provenance.json`.

## Verdict

The sampled isothermal speed calculations are reproducible, use the intended live isobaric slow solver, and pass method-specific numerical acceptance. The low-temperature fix is effective for the tested core problem. The data do not support blanket claims that every tightened solve converges, that full relative far-tail accuracy is established, or that the saved low-temperature 256-point sidecars preserve the conversion layer.

## Payload census and provenance

`inventory.json` audits both production numerical payloads and every accepted sidecar.

* High T: 2282 accepted, 9 unresolved, 58 outside panel, shape 81 by 29. All accepted use collocation.
* Low T: 1314 accepted, 50 unresolved, 36 timeout, shape 40 by 35. 1154 collocation and 160 shooting. The wiki's 156 shooting count is stale after four repairs.
* All 3596 accepted sidecars exist, have finite arrays, strictly increasing x, and nonincreasing a.
* All stored closure/conservation metrics and applicable method-specific metrics are finite and meet their limits. High-T worst conservation is 8.8043e-9; low-T worst closure/conservation is 9.9404e-10. Maximum collocation RMS is 9.9961e-5; shooting flux change 9.7371e-7 and mismatch 1.8986e-9.
* Both payloads' phase_velocity.py SHA256 matches live code exactly: `6595d333af5734ecc87e77ebd54557d1494d5cc53e1a2050c6de4396daf767f5`. Their boundary module matches; common/evaluation wrapper hashes differ after documented workflow changes. Original payloads omit hashes for other EOS modules and library versions, so their complete historical environment is not attested by the payload identity alone.
* Every accepted record omits constitutive_residual_norm, reaction_residual_norm, diffusion_integral_residual_norm and boundary_residuals. Therefore full per-point physical acceptance cannot be rechecked from the saved scalar record. `_iso_evaluate.py:22-25` selects stored fields; `:59-82` checks the fuller result in memory.

## Fresh solves and tests

`fresh.py`, `fresh.json` and `fresh.log` reproduce 10 saved states: highT (13,5), (19,19), (66,27); lowT (0,8), (0,14), (0,26), (1,20), (5,26), (26,24), (39,23). All ten speeds are bit-for-bit identical using their recorded settings. All pass current strict method-aware acceptance, including the two shooting cases and the targeted repaired (5,26).

Three joint refinements use n_mesh=600, tol_bvp=2e-5, path_rtol=1e-8, tail_eps=1e-9. Warm (19,19) passes with relative speed shift -8.48e-10. Repaired cold (5,26) passes with -1.23e-8. Cold (0,26) fails; see below.

For the 18 accepted original/refinement runs, direct EOS pressure error sampled at 75 points is at most 1.3142e-9. The independent polynomial rate calculation agrees to 3.33e-16, and an independently written HP93 diffusion expression with alpha_s=0.4 agrees to 6.66e-16. Max solver closure, constitutive, reaction, integral, boundary metrics are respectively 7.84e-10, 3.404e-4, 3.402e-4, 1.917e-4, and 1.005e-8, all within the relevant run tolerances. Baryon and temperature conservation pass.

10/10 `ColdIsothermalSlowTests` pass in 25.945 s (`cold-tests.log`). 13/13 selected contour evaluation and failed-point interpolation tests pass in 2.472 s (`acceptance-tests.log`). This is not a rerun of the entire repository suite.

## Important qualifications

### Saved cold sidecars omit the conversion layer

`_iso_evaluate.py:101-104` samples 256 points uniformly in compact s. Among 1314 low-T sidecars, 691 lose over half the interface composition in the first interval, and 127 lose over 99%, leaving only one point above 1% of interface a. High-T sidecars retain at least 242 points above that threshold.

At lowT (0,26), T=0.01 MeV, density=5.068136 n0, the fresh composition half-width is 0.13144 mm, but the first saved interval is 7.4917 m; a has already fallen to 0.002313 of its interface value. The full profile has 511 points above 1% interface a versus one saved point. This prevents reliable gradient or layer-integral reconstruction from that cold sidecar, but does not invalidate the computed speed or the original integrals, which are taken before downsampling.

### Extremely tight path setting can reject a correct-looking speed

At lowT (0,26), default v=971944.010853 m/s passes. `path_rtol=1e-8` alone or in the joint refinement returns `profile_rejected`; the trial speed shifts only 4.43e-8 relative. `monotone-probe.json` shows the fallback actually remains monotone (largest increase 1.09e-15) but its interface r/r_scale=1+1.4388e-9 exceeds the strict 1e-9 physical-domain bound. Its tight-shot convergence diagnostic is also NaN, so it must remain rejected.

`refine.json`: mesh, BVP tolerance, tail depth and compactification changes separately all pass; the joint setting with path_rtol=2e-7 passes with relative speed shift 3.39e-10. This supports the production speed while documenting a remaining robustness limit; the rejected trial is not a valid convergence certificate.

### Global residuals do not establish relative far-tail accuracy

`dense_rate.py` patches only an in-memory copied EOS path at T=0.01 MeV, density=3.5 n0, replacing the rate spline with 610 direct samples and the correct equilibrium derivative. The original small-imbalance relative rate interpolation error reaches 55.38%; the replacement reduces it to 5.35e-12. The accepted speed changes only 3.74e-10 relative. Thus this defect does not perturb the tested speed appreciably, but relative tail accuracy is not certified by a reaction residual normalized to the maximum interface rate. Evidence: `dense-rate.json`.

### Slow speed does not imply negligible tail advection

Fresh note reproduction at T=0.01 MeV and density=3.5 n0 gives speed 46578.8338 m/s, tail compact scale 144.5854 m, composition half-width 0.105139 mm, and u_inf/sqrt(D_inf*dGamma/dnK)=1198.21. The diffusion-only tail estimate is 0.120668 m, smaller than the actual tail by about 1198.

Across saved data, maximum compact scale is 4128.16 m at lowT (1,28), T=0.0119378 MeV, density=5.274950 n0, speed 3.19246e6 m/s. High-T maximum is 0.129504 mm. Maximum accepted upstream speed is 5.98929e6 m/s = 0.0199781 c in lowT and 179786 m/s = 0.000599703 c in highT. The nonrelativistic velocity condition remains numerically small, while the cold tail can be kilometer-scale and advection dominated.

## Scope limits

All payload records and sidecars were inventoried, but only a representative subset was freshly re-solved; not every production state or full far-tail profile has been independently certified. The audit checks the implemented isothermal model, not the physical validity of its interface closure. Contour geometry and manuscript consistency are handled by the other audit workstreams.

## Adiabatic read-only extension

`adiabatic-extension.json` and `adiabatic_extension.py` audit `26-10-24/T0plus0p1-adiabatic-slow.npy` and `26-10-26/nonrel-contour-extension.npy` directly, without relying on historical verification JSON files.

All 540 base and 209 extension solutions have success and BVP status zero. Every stored acceptance metric is present, finite and within its limit. Maximum values across all 749 are: closure 1.439e-9; BVP RMS 3.879e-5; constitutive residual 2.732e-5; reaction residual 3.367e-7; diffusion-integral residual 1.074e-6; baryon conservation 2.220e-16; pressure conservation 6.237e-9; enthalpy conservation 1.805e-10; boundary residual 9.940e-9. Extension/base SHA256 linkage matches, and all 30 rays bracket 5000 m/s.

The manual modified Madsen and HP93 alpha_s=0.4 formulas were evaluated at all 585545 stored profile nodes, not just selected profiles. Maximum rate and diffusion relative discrepancies are 4.441e-16 and 6.661e-16. No profile contains nonfinite checked fields or incorrect microphysics metadata. Maximum fractional nB span is 6.630e-10; the massless adiabatic density is constant to numerical precision. Direct current constitutive error, normalized by max(abs(J_K)), is at most 5.603e-6. Direct EOS evaluation at 31 points on each of six profiles reproduces stored nB, nK, P and h exactly.

A fresh solve at base source index (15,0), with the same upstream input and original scalar flux guess (and no continuation), gives a bit-identical jB=0.31783391292270624. Inputs: T(0-)=42.4766330323 MeV, nB(0-)/n0=2.50885015172, T(0+)=0.1 MeV, jB_guess=0.40336545280007313. The solve passes and takes 0.76 s.

The production solver SHA256 `8bfdd9c23538e432e43f6b9898375a0c51b1f29c814eb8e945994ec56136c9d1` differs from live code but exactly matches the preserved `local_analysis_results/26-10-26-second-order/phase_velocity.py.before` snapshot. All four recorded EOS/constants modules match live hashes. AST comparison shows the rate, diffusion, quark-state, isobar, path constructor and public adiabatic function are unchanged, as are all pre-existing `_SlowFrontPath` methods. The added method is the isothermal equilibrium rate slope. Shared solver orchestration was refactored for isothermal shooting; the same adiabatic behavior is supported by the fresh matched solve. Separate analytical adiabatic formulas were also corrected after production, so a blanket claim that the entire source file changed only in isothermal code would be inaccurate. The exact diff is saved as `adiabatic-source-vs-live.diff`.
