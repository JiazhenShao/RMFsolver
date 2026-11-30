# Independent physical-ODE residual audit, 2026-11-03

**Verdict:** the seven stratified accepted production low-temperature states and the T=0.01 MeV, nB(0-)/n0=3.5 note example reproduce their saved speeds exactly. Independently differentiated conversion-core profiles satisfy both physical equations within the production global residual tolerance of 5e-4. Uniform relative accuracy in the weak tail fails in several cold states. The small global residual alone must not be presented as proof of local tail accuracy.

This audit is read-only with respect to solver source, manuscript, notebooks and production results. All new files are in this evidence directory. It covers 8 profiles and 63,561 off-node sample points, including 2 shooting and 6 collocation solutions. It is not an exhaustive ODE certification of the 1,314 accepted production low-temperature states.

## Direct physical check

The residuals evaluated are:

```text
R_n = independently differentiated nK(x) - invD(muB,T)*(jB*nK/nB - JK)
R_J = independently differentiated JK(x) + Gamma(muB,muK,T)
```

`audit_residuals.py` intercepts the returned collocation polynomial or final accepted shooting Hermite polynomial without changing solver equations or settings. It reconstructs the same state curve using the stored thermodynamic mapping, independently solves quark charge neutrality, and evaluates the massless bag EOS, HP93 diffusion coefficient with alpha_s=0.4 and the implemented modified Madsen rate directly. The independent EOS uses an expanded expression for nK to avoid subtracting nearly equal flavor densities in the tail.

Neither reported `dnK_dx`, solver physical residuals, nor an RHS-generated derivative is used as the audit derivative. Three genuinely off-node fractions are checked in every interval: 0.2113248654, 0.5 and 0.7886751346. Seven-point centered finite differences of nK and JK are compared with a half-step seven-point stencil and a five-point stencil. Local polynomial evaluation avoids subtracting nearly equal compact-coordinate values near its endpoint. Derivatives are transformed to physical distance after differentiation. Plots use meters on the horizontal axes and physical per-meter derivatives on equation panels.

The thermodynamic integral is inverted to floating-point precision in the audit; the production early-exit tolerance is not used to construct noisy numerical differences. Reconstructed values agree with all collocation returned nK values to 1.3e-14 of interface nK. After matching production's roundoff clipping, the first shooting case agrees to 8.7e-16. The repaired second shooting case differs only at the first point: production explicitly overwrites its chemical fields with the exact interface state; its unmodified polynomial begins at r/r(0+)=0.999999997916. That difference is 2.30e-9 of interface nK, while all other points agree within 1.59e-15. This isolated endpoint overwrite is not used for off-node derivatives.

## Normalization and regions

Global residuals divide by the maximum magnitude of the corresponding direct physical RHS over the entire sampled profile. Local residuals divide by the larger magnitude of the local independent derivative and local direct RHS, with a floor of 1e-14 times the global RHS maximum. This symmetric local definition is bounded by 2 for opposite-sign terms; a value above 1 means a sign mismatch. The floor prevents vanishing-rate roundoff from receiving unbounded weight; a declining plotted local error below that floor is not evidence of improved relative tail accuracy.

The active core is a/a(0+) >= 0.01. The weak-rate tail is muK <= 2*pi*T. These definitions can overlap at warm temperature; the intermediate region is outside both. JSON files include counts and local 50th, 95th and 99th percentiles for each region; quantiles are sample-weighted, not physical-distance-weighted. A second constitutive normalization by the sum of the advective/current magnitudes is plotted to expose cancellation conditioning. It does not replace the net-gradient residual.

## All sampled results

All saved-speed relative differences are exactly zero. Values below are maxima, not RMS errors.

| State | T [MeV] | nB(0-)/n0 | Method | Off-node points | Global R_n | Global R_J | Core local R_n | Core local R_J | Weak-tail local R_n | Weak-tail local R_J |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| lowT-0-8 | 0.01 | 3.04596 | collocation | 1962 | 1.271e-06 | 1.430e-06 | 3.069e-05 | 4.874e-05 | 8.600e-03 | 3.896e-03 |
| lowT-0-14 | 0.01 | 3.57448 | collocation | 1764 | 1.217e-06 | 1.329e-06 | 2.470e-05 | 2.838e-04 | 1.283e+00 | 4.302e-01 |
| lowT-0-26 | 0.01 | 5.06814 | collocation | 1863 | 1.070e-06 | 1.059e-06 | 6.779e-05 | 4.009e-05 | 1.053e+00 | 6.458e-01 |
| lowT-1-20 | 0.0119378 | 4.26386 | shooting | 25524 | 3.406e-04 | 3.403e-04 | 3.409e-04 | 3.407e-04 | 1.933e+00 | 1.709e-01 |
| lowT-5-26 | 0.0242446 | 5.06814 | shooting | 26880 | 5.734e-05 | 5.721e-05 | 1.958e-04 | 5.737e-05 | 1.990e+00 | 2.376e-01 |
| lowT-26-24 | 1 | 4.79209 | collocation | 1824 | 1.090e-06 | 1.127e-06 | 3.001e-05 | 1.966e-05 | 4.461e-03 | 9.935e-05 |
| lowT-39-23 | 10 | 4.62426 | collocation | 1377 | 6.917e-07 | 1.396e-07 | 6.917e-07 | 7.720e-07 | 1.046e-06 | 7.720e-07 |
| note-cold-3p5 | 0.01 | 3.5 | collocation | 2367 | 1.228e-06 | 1.345e-06 | 2.470e-05 | 2.371e-04 | 1.962e+00 | 3.564e-01 |

The worst core local residual is 3.410e-4, and the worst global residual is 3.406e-4, both in the first shooting case. The largest global differentiation uncertainties are 2.43e-9 for density and 1.50e-10 for current; the largest local uncertainty in the active core is 2.64e-8. These discrepancies are resolved by the differentiation crosscheck. The independently differentiated current agrees with the captured polynomial's analytic derivative within 2.19e-10 on the global scale. Production's applicable acceptance threshold is max(5*tol_bvp,1e-7)=5e-4 for these runs; it is not tol_bvp itself.

## Weak-tail findings and their size

The reaction error follows the tabulated rate's relative interpolation error. For the note example at T=0.01 MeV and nB(0-)/n0=3.5, Gamma_table/Gamma_direct approaches 1.5538, while the symmetric local reaction residual approaches 0.3564. For lowT (0,26), the ratio approaches 2.8231 and the local residual reaches 0.6458. Thus a 55% direct-rate error in the note example corresponds to 35.6% in this deliberately symmetric residual normalization; these numbers are consistent, not conflicting.

Large relative constitutive errors also occur where the advective and diffusive-current terms almost cancel. Replacing direct a with the solver's fraction spline barely changes the worst errors, so a tiny EOS/fraction interpolation mismatch alone does not explain them. In the note example, the worst local constitutive mismatch is at x=711.9 m and a/a(0+)=2.72e-7: the density derivative is negative but the physical RHS is positive. Its net-gradient local residual is 1.962 while its normalization by the sum of current terms is only 1.10e-6. This distinction matters: the dominant current balance is accurate, but the residual gradient is not locally accurate.

The exact worst-point coordinates, interval widths, a/a(0+), muK/(2*pi*T), signed derivatives/RHS and interpolation ratios are stored in `summary.json` under `worst_points`. Some examples:

| State | Position of max local R_n [m] | a/a(0+) there | Local R_n | Position of max local R_J [m] | a/a(0+) there | Local R_J |
|---|---:|---:|---:|---:|---:|---:|
| lowT-0-26 | 7245.5 | 7.806e-09 | 1.0530 | 5561.9 | 9.441e-08 | 0.6458 |
| lowT-1-20 | 689.42 | 2.595e-05 | 1.9326 | 2214.3 | 7.667e-08 | 0.1709 |
| lowT-5-26 | 1168.2 | 2.779e-08 | 1.9905 | 1003.9 | 1.125e-07 | 0.2376 |
| note-cold-3p5 | 711.87 | 2.719e-07 | 1.9624 | 906.71 | 3.350e-08 | 0.3564 |

These are weak-imbalance profile-accuracy limitations, not a reinterpretation of the compactification parameter as a physical conversion-layer width. The previously independent dense-rate replacement changed the note-example speed by only 3.74e-10 relatively (`../numeric/dense-rate.json`); the present audit adds direct spatial residual evidence and does not reclassify every saved production speed as verified.

## Shooting resampling attribution

`check_lsoda.py` differentiates the original captured LSODA dense polynomials before the final Hermite reconstruction. It uses the same independent EOS and a seven-point finite difference with a half-step crosscheck. This is a separate check, not a substitution for the accepted returned profile.

| State | Raw LSODA global R_n | Raw LSODA global R_J | Raw LSODA weak-tail local R_n | Raw LSODA weak-tail local R_J |
|---|---:|---:|---:|---:|
| lowT-1-20 | 1.528e-5 | 8.641e-6 | 0.1426 | 0.1709 |
| lowT-5-26 | 3.178e-6 | 4.717e-7 | 0.4152 | 0.2374 |

The final Hermite reconstruction increases the largest core/global residual and the worst local tail density residual; the rate-tail discrepancy persists before that reconstruction. The raw LSODA finite-difference uncertainty is below 3.23e-8 globally in the first case and 3.10e-7 in the second. These controls support the attribution, while the second case's finest raw-shot intervals are less well conditioned numerically than the final Hermite curve.

## Positivity and monotonicity

The raw collocation polynomial for lowT (0,26) becomes slightly negative at 26 sampled points, with minimum r/r(0+)=-6.01e-22. Production clips such roundoff excursions to zero before reconstructing fields, and the primary audit does the same. The resulting tiny off-node density wiggles are confined to a/a(0+) <=4.55e-20. Shooting density wiggles occur only at a/a(0+) <=9.18e-11; their maximum sampled increases are 1.32e-16 and 4.27e-17 of interface density. These are much smaller than the compositions at the worst local residuals above and do not explain those earlier tail errors. All audited currents decrease at the sampled points. RHS sign reversals are explicitly marked in the equation plots, rather than concealed by logarithmic magnitude axes.

## Independent EOS, microphysics and conserved quantities

At every returned profile node, independent massless EOS formulas agree with production nB, nK, pressure and enthalpy within 2.58e-15 using global field scales. The direct rate agrees within 2.22e-16 relatively, and inverse diffusion within 6.67e-16. The cancellation-free audit nK and production flavor-density subtraction differ by up to 1.96e-7 relative when normalized with a 1e-8 interface-density floor; this is a floating-point tail subtraction effect, not the much larger ODE discrepancy.

Across all off-node points, direct pressure conservation is within 7.90e-10; temperature is constant exactly; independent nB times the returned velocity reproduces jB within 7.78e-16; charge neutrality is within 1.85e-15 of nB. Baryon conservation is algebraic in this solver because velocity is reconstructed from jB/nB; pressure conservation is a substantive independent EOS/path check. Enthalpy is not claimed conserved in the isothermal model.

Wolfram checked the cancellation-free nK expansion and seven-point stencil moments. The exact input and returned result were:

```text
FullSimplify[(((c+k/2)^3-(c-k/2)^3)/Pi^2+k*t^2)/2
 -((3*c^2*k+k^3/4)/(2*Pi^2)+k*t^2/2)] -> 0
weights = {-1,9,-45,0,45,-9,1}/60
zeroth moment -> 0
first through sixth moments -> {1,0,0,0,0,0}
```

## Figures and reproduction

- [Core equations, PNG](core-equations-comparison.png) and [PDF](core-equations-comparison.pdf): direct ODE terms and independently evaluated global residuals in the active core, comparing the cold note example with the worst shooting case.
- [Residual overview, PNG](residual-overview.png) and [PDF](residual-overview.pdf): global and local residuals for all eight states against physical distance.
- `<state>-equations.png` and `.pdf`: each profile, both physical equation terms, global residuals, local residuals and rate-table discrepancy. Shading identifies a/a(0+) >=0.01; a vertical dotted line marks muK=2*pi*T.
- `summary.json`: all sample counts, worst-point details, local quantiles, differentiation checks, microphysics and conservation.
- `<state>-curve.npz`: captured polynomial coefficients, stored thermodynamic splines, raw shooting coefficients where applicable, and full returned fields. It excludes returned dnK_dx and solver residuals.
- `<state>-residuals.npz`: independent profile values, signed equation terms and residual arrays.
- `raw-lsoda-summary.json` and raw LSODA NPZs: pre-Hermite attribution check.

Individual equation/residual figures:

| State | PNG | PDF |
|---|---|---|
| lowT (0,8) | [PNG](lowT-0-8-equations.png) | [PDF](lowT-0-8-equations.pdf) |
| lowT (0,14) | [PNG](lowT-0-14-equations.png) | [PDF](lowT-0-14-equations.pdf) |
| lowT (0,26) | [PNG](lowT-0-26-equations.png) | [PDF](lowT-0-26-equations.pdf) |
| lowT (1,20) | [PNG](lowT-1-20-equations.png) | [PDF](lowT-1-20-equations.pdf) |
| lowT (5,26) | [PNG](lowT-5-26-equations.png) | [PDF](lowT-5-26-equations.pdf) |
| lowT (26,24) | [PNG](lowT-26-24-equations.png) | [PDF](lowT-26-24-equations.pdf) |
| lowT (39,23) | [PNG](lowT-39-23-equations.png) | [PDF](lowT-39-23-equations.pdf) |
| T=0.01 MeV, nB(0-)/n0=3.5 | [PNG](note-cold-3p5-equations.png) | [PDF](note-cold-3p5-equations.pdf) |

Run from the repository root:

```bash
export PYTHONPATH=local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64:.:tests
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR=/private/tmp/nsm-audit-mpl
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
./bin/python3 -B docs/reviews/2026-11-03-combustion-physics-audit/evidence/response-residual/audit_residuals.py
./bin/python3 -B docs/reviews/2026-11-03-combustion-physics-audit/evidence/response-residual/check_lsoda.py
./bin/python3 -B docs/reviews/2026-11-03-combustion-physics-audit/evidence/response-residual/plot_residuals.py
```

Use `audit_residuals.py --reuse-captures` to repeat independent differentiation without rerunning the physical solver. `provenance.json` records the live solver hash, constants and sample configuration. No production file needs to be modified to reproduce these checks.
