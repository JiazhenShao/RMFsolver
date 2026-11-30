# Response-focused recipe and diagnostic clarification

Read-only audit, 2026-11-03. No solver, manuscript, notebook, main report, or wiki changes. PDF page numbers below are the printed page numbers in `Latex_writting/Main.pdf`; they equal the PDF page numbers. Formulas are ASCII because this evidence is intended for reuse by the parent agent.

## 1. Answer to the analytical-intermediate versus numerical-diagnostic question

The fields `I1_num`, `I2_num`, `xi_profile`, and `xi_profile_inf` are **postprocessing diagnostics of accepted full numerical isothermal solutions**. They are not the analytical-cache `I2`, and they do not determine the numerical front speed, numerical contours, analytical retuning, or fitted-xi optimization. The constant-density approximation is legitimate within Appendix D's analytical model. The identified issue is calling these particular varying-density numerical diagnostics the literal Appendix D integrals without qualification.

The source trace is unambiguous:

| Stage | Exact source | What happens |
|---|---|---|
| Analytical evaluation | `_iso_evaluate.py:39-55` | Calls `analytic_velocity_isothermal_slow`; copies returned `I2`, `lambda_n`, `a_0plus` and analytical speed. It never calls `_profile_integrals`. |
| Full numerical solve | `_iso_evaluate.py:107-144` | Calls `solve_front_isothermal_slow(..., return_profile=True)`; performs numerical acceptance; assigns `speed_m_s = u_0minus*c`. |
| Numerical diagnostic calculation | `_iso_evaluate.py:86-98`, called at `145` | Computes `I1_num`, `I2_num`, and the two profile xi values after the accepted speed has already been assigned. |
| Saving numerical speed grid | `_iso_engine.py:201-204` | Copies `record['speed_m_s']` to the payload speed grid. |
| Contour drawing | `_iso_plot.py:282-295` | Reads payload `speed_m_s`, with acceptance/finite/positive masks. |
| Analytical xi cache | `_iso_xi.py:18-29,38-43` | Reads `I2`, `lambda_n`, `a_0plus` from **analytical** records and evaluates the reduced speed formula. |
| Pointwise fitted xi | `_iso_xi.py:54-59` | Inverts the analytical speed formula using analytical cache and numerical `speed_m_s`; does not read numerical diagnostic fields. |
| Panel/strip fitted xi | `xi_fit/fit_xi.py:35-59`; `xi_fit/fit_xi_strips.py:35-43`; `_iso_xi.py:85-91` | Compares analytical-retuned and numerical speed grids or contour crossings. |
| November 1 literal profile xi | `xi_fit/xi_gt1_profiles.py:61-79` | Recomputes `a'` with `np.gradient(a,x)` on saved profiles, forms `g=-D_K*a'`, and normalizes with its actual interface value. It does not use the record's `xi_profile`. |

All source paths in this table are relative to `new_paper_calculations/26-10-27/isothermal/`.

A new read-only dependency probe replaced all four numerical diagnostic fields by NaN in in-memory copies of all 2282 accepted high-temperature records and all 1314 accepted low-temperature records. Numerical speed arrays, pointwise fitted-xi arrays, and selected contour-offset arrays were bitwise identical, including NaNs. See `dependency-trace.json` and `trace_diagnostics.py`. This is a dependency check, not a new numerical convergence test or a new EOS validation. Static source also shows the same independence for the manuscript's current xi=0 curves.

## 2. Precisely what the diagnostic mismatch is

For the local composition used throughout the solver,

```text
a = nK/nB
a' = nK'/nB - a*nB'/nB
(jB*a - jK)/nB = D_K*nK'/nB = D_K*(a' + a*nB'/nB).
```

`_profile_integrals` names its last expression `flux`, then stores

```text
I1_num = integral[ D_K*(a' + a*nB'/nB)^2 dx ]
I2_num = -integral[ D_K*Gamma_K*(a' + a*nB'/nB) dx ] / nB(0+).
```

These are well-defined diagnostics of the physical diffusive current per baryon. They coincide with the literal manuscript expressions only in the constant-density limit. The function's docstring, `_iso_evaluate.py:87`, incorrectly identifies `a'` with `nK'/nB` without stating that approximation. Its implementation has access to the actual varying `nB` array; this is not a constant-density analytical solution being mis-audited.

The literal expressions, with the same chosen reference density, would be

```text
I1 = integral[ D_K*(a')^2 dx ]
I2 = -integral[ D_K*Gamma_K*a' dx ] / nB(0+)
   = integral[ D_K*Gamma_K da, a=0..a(0+) ] / nB(0+).
```

The reference density must still be declared when applying this diagnostic outside the reduced model; Appendix D has one constant quark density, so it never has to choose between the two numerical endpoint densities. Moreover, replacing the derivative in a diagnostic does not make the constant-density speed identity (D9) exact for a varying-density solution: its derivation also uses constant density/velocity and the corresponding fraction-gradient jump. Thus this is a limitation on quantitative profile-shape/error-budget interpretation, not evidence that the full numerical speed calculation omitted density gradients.

Fresh full-profile comparisons already in `evidence/root/claims.json` show the size in two hot, near-unit-composition examples:

| Upstream temperature [MeV] | nB(inf)/nB(0+) | stored I1 / literal I1 | stored I2 / literal I2 | literal interface g / current-jump flux |
|---:|---:|---:|---:|---:|
| 91.457705 | 1.125464 | 0.810744 | 0.895931 | 1.543393 |
| 94.673426 | 1.131897 | 0.805424 | 0.892705 | 1.544083 |

The literal integrals in that evidence were checked on fresh full solver grids, rather than inferred solely from the 256-point saved profiles (`evidence/root/audit_claims.py:50-79`). The rows establish a material effect in these examples, not a universal correction factor.

The November 1 text already recognizes the distinction at `26-11-01.md:216`. Its literal profile-shape plots are consequently a separate, improved diagnostic. However, `26-11-01.md:190` still describes the numerical I2 as the literal composition integral, while the saved `I2_num` does not equal that expression. The numerical-speed fit and its fitted xi values remain unaffected; the precise attribution of their discrepancy to I2 versus density/profile approximations should remain qualified. “Full local rate” here means the locally evaluated modified Madsen polynomial, not an exact collision-integral calculation.

Manuscript locators: Appendix D constant-density assumption (D1), p.12; fraction-gradient jump and definitions (D4), (D6), (D7), speed identity (D9), p.13; Appendix F interpretation of xi and the claimed range, p.15. Numerical contour figures are Figs.6-7; analytical comparisons are Figs.9-10, p.14. No change to those contour datasets follows from this diagnostic finding alone.

## 3. Isothermal recipe: scope of the suggested comment after (D13)

The current code uses full neutral EOS endpoints and the exact automatic composition ceiling, then a reduced analytical transport integral. It does **not** integrate the full local EOS/rate along the layer for its analytical curves.

Exact source: `RMFsolver/phase_velocity.py:10639-10653` documents this contract; `10680-10703` constructs the exact ceiling/interface; `10609` uses the equilibrium density in `lambda_n`; `10708-10713` freezes leading Landau diffusion and the cubic-plus-linear source coefficients at the interface chemical potential and evaluates the closed I2.

Suggested JScom content immediately after (D13), Appendix D, p.14:

> For the plotted analytical curves, we determine the interface composition ceiling from the full neutral equation of state on the fixed-pressure, fixed-temperature isobar; Eq. (D13) is its Taylor estimate. We then retain the reduced closed integral (D10), evaluating its diffusion and weak-rate coefficients at the interface baryon chemical potential, while using the equilibrium quark density in the density ratio. Thus the EOS ceiling is evaluated without the Taylor approximation, but the transport integral remains the analytical approximation described above.

If the comment needs the exact selection condition, append the following in established manuscript notation during editing:

```text
muB(0-) = muB(0+) + a(0+)*muK(0+)
lambda_n = nB(0-)/nB(inf).
```

This is a reproducibility qualification of the numerical recipe used to draw the analytical curves, not a proposal to change that recipe or to substitute the full EOS into the closed analytical integral. The body also uses the Taylor ceiling in Sec. III C, Eq. (23), p.6, so the same clarification should be visible from that discussion. The existing evidence reports Taylor-ceiling discrepancies up to 8.534% over the sampled analytical states; there is no need to rerun contours merely to explain which ceiling generated them.

## 4. Adiabatic reproducibility gap: the missing endpoint prescription

Appendix E, pp.14-15, gives an ellipse (E1), its zero-temperature intercept (E2), the closed integral (E3), general speed (E4), and cold limiting speed (E5). Those formulas still require values of the constant baryon chemical potential and density. Readers must be told how they are obtained from the upstream state, and at what expansion order. The live code's convention is to first determine the **downstream chemical-equilibrium endpoint**, where `muK(inf)=0`, then use its `muB(inf)` as the constant chemical potential in the analytical ellipse and integral.

The two matching equations retained by the implementation are

```text
P(0-) + U_bag = muB(inf)^4/(108*pi^2) + muB(inf)^2*T(inf)^2/6
h(0-)/nB(0-) = muB(inf) + 9*pi^2*T(inf)^2/muB(inf).
```

The second equation is the enthalpy-per-baryon ratio expanded consistently through second order in temperature, evaluated at chemical equilibrium. It is not the unexpanded quotient of the quadratic enthalpy and derivative density. The constant conserved density used in the speed normalization is

```text
nB(0+) = nB(inf) = 4*(P(0-) + U_bag)/(h(0-)/nB(0-)).
```

The derivative of the truncated pressure at the equilibrium endpoint instead gives

```text
nB_from_quadratic_derivative = muB(inf)^3/(27*pi^2) + muB(inf)*T(inf)^2/3.
```

Those two density prescriptions agree to the retained order but differ at higher order after the endpoint is fixed. Code deliberately reports their difference as a diagnostic; it does not silently replace the conserved density with the derivative density. Once the downstream endpoint is selected, (E1) fixes the interface fraction at the chosen interface temperature; at zero interface temperature it is the intercept (E2). The cold analytical ceiling remains a quadratic-model ceiling, not a full-EOS ceiling.

Why explicitly stating this matters: forming the quadratic ratio and then solving it **without expanding the ratio** retains an uncontrolled infinite subset of higher-order terms. It gives a different endpoint. In `evidence/analytic/results.json`, at upstream temperature 97.761521936 MeV and density n0, the implemented second-order cold ceiling is 0.890526732; using the unexpanded ratio gives 1.124490526 on the branch continuous with the cold equilibrium endpoint. This changes whether the cold fraction lies below unity. At milder sampled states the corresponding pairs are 0.155353244 versus 0.156193242 and 0.501293341 versus 0.532033323. These are illustrations of a reproduction ambiguity, not proposed replacements for the current code.

Source: `RMFsolver/phase_velocity.py:10724-10732` states the convention; `10743-10760` solves it; `10768-10772` reports the density/unexpanded-ratio diagnostics; `10779-10818` constructs the ellipse endpoints and closed integral. The appropriate manuscript insertion is in the opening of Appendix E or immediately after (E2), p.14, before evaluating (E3)-(E5). It should specify the downstream endpoint and the order of heat matching, rather than simply saying “use the quadratic EOS.” The matching equations plus conserved density are enough for reproduction; the code's quartic root is an optional implementation detail.

Wolfram check performed during this response audit (generic symbols used only in the verifier):

```wolfram
ratio = 4 (mu^4/(108 Pi^2) + mu^2 temp^2/6)/
  (mu^3/(27 Pi^2)+mu temp^2/3);
{
 FullSimplify[ratio],
 Normal[Series[ratio,{temp,0,4}]],
 FullSimplify[(mu^4 + 18 Pi^2 mu^2 temp^2 - 108 Pi^2 (P+bag)) /.
   temp^2 -> mu (H-mu)/(9 Pi^2)]
}
```

Returned:

```text
{2*mu - mu^3/(mu^2 + 9*pi^2*temp^2),
 mu + 9*pi^2*temp^2/mu - 81*pi^4*temp^4/mu^3,
 2*H*mu^3 - mu^4 - 108*(bag+P)*pi^2}
```

Thus the retained heat relation is exactly the second-order series, and substituting it into pressure gives the implemented quartic up to an overall sign. `H` in this verifier is the code's upstream enthalpy per baryon; it need not be introduced as new manuscript notation. The Wolfram context service returned an internal error, but the language evaluator succeeded; its undefined-symbol warnings for `P` and `H` are expected for this symbolic calculation.

## 5. Figure calibration scope

Figure 3, p.6, already uses the intended calibration to the shown precision: direct inspection of `local_analysis_results/All_Plots_new/isothermal_mu_plane_plot_data.npz` gives `B_one_forth=189.1566`, `T_0minus=10`, and `nB_0minus_over_n0=3`. It stores the rounded bag parameter, whereas the contour production constant is `189.1565957288247`; do not claim the Fig.3 cache stores that longer exact constant. The cache reader is in the extracted notebook source `evidence/figure/cell_14.py:86-102`. Figure 3's graphical description may be stale, but recalibration is not its remaining issue.

For the planned recalibration of Figs.4-5 (pp.7-8), one cannot change only the bag parameter while keeping the historical adiabatic interface fraction 0.538 at upstream 10 MeV and 3*n0. Existing accepted full-EOS cold-limit evidence at the intended calibration gives maximum fraction 0.11523741145; an interface at 0.1 MeV gives 0.11522522533 (`evidence/analytic/cold_limit.json`). A regenerated representative trajectory therefore needs its interface chosen by a stated temperature, such as the established 0.1 MeV numerical convention, or by a valid fraction below the new cold ceiling. This is still a limited representative-profile/figure regeneration; it does not require rerunning the contour grids. This note does not settle the separate question of which interface temperature the paper should ultimately describe as the cold limit.

The user deferred the xi narrative/captions and entropy interpretation to collaborators. No additional fix to those areas was attempted here.
