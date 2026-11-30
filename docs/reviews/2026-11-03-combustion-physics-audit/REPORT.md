# Referee-style audit of the current combustion calculations and figures

**2026-11-03 — revised after the author's response; positive-temperature limit checked on 2026-11-05.** This report concerns the current working-tree manuscript and figures, not just the last commit. Manuscript locations below refer to [the compiled PDF](/Users/janshao/NSM_related/Latex_writting/Main.pdf).

The numerical speed calculations have substantial supporting evidence. The remaining issues must be separated into **accuracy of the solved equations**, **reproducibility of the analytical recipe**, and **deliberate modeling or presentation choices**. The earlier report overstated what convergence of the exactly cold adiabatic solve establishes. The revised cold analysis below distinguishes its selected solution class from the larger non-Lipschitz problem.

The author retains the numerical adiabatic contour at $T(0^+)=0.1\,\mathrm{MeV}$, defers the xi narrative/captions to collaborators, and treats interface entropy admissibility as a deferred model question. **This report does not request a contour rerun or a different interface prescription.** The independent checks find core ODE errors below **0.0341%** in eight tested low-temperature profiles, but substantial local errors in several extremely weak tails. The plots and limits of that result are in finding 7.

No manuscript, existing calculation result, plotting notebook, solver, or production calculation script was edited. New checks and figures live only in this audit directory. The final comparison detected concurrent changes to the manuscript and its build outputs: the refreshed PDF adds the author's xi comments on pp. 14–15, while the referenced page/equation locations remain unchanged. These changes are recorded separately in the verification manifest and were not made by the audit. The previous report is retained as [historical audit evidence](evidence/root/REPORT-before-author-response.md); the conclusions and action priorities here supersede it.

## 1. Exactly cold adiabatic fronts: the non-Lipschitz objection is valid

**Correction to the earlier report:** convergence to one speed, even from several initial guesses, does not prove that the degenerate density equation has a unique speed. The author's objection is correct for that equation considered alone.

At exactly zero interface temperature, the prescribed diffusion coefficient diverges and its inverse vanishes. The density equation therefore permits a constant cold segment while the current continues to change under the finite weak rate. Such a waiting segment can produce the old family of solutions. The current solver instead evolves the integrated density already defined in the numerical method:

$$
r(n_K)=\int_{n_K(\infty)}^{n_K}D_K\,d\widetilde n_K,
\qquad r'=j_Ba-J_K,\qquad J_K'=-\Gamma_K.
$$

For the massless adiabatic branch, the cold integral is finite: locally, the decrease of K density from its cold endpoint is proportional to T squared, whereas diffusion is proportional to T to the power minus five thirds. Consequently, the decrease of r from its cold endpoint is proportional to the cube root of T. Its inverse has a regular departure from the cold state. In particular,

$$
r'(0^+)=j_B\,[a(0^+)-1]<0.
$$

This condition excludes a waiting plateau. **At the singular endpoint this is an admissibility condition on the finite diffusive current, not merely an innocuous coordinate change in the inverse-diffusion equation.** Precisely, it requires r composed with the density profile to be absolutely continuous and to obey the displayed current relation almost everywhere; merely requiring a finite current is not enough. It selects the no-waiting continuation associated with the positive-temperature limit. It does not make every weak interpretation of the original degenerate equation unique.

The new evidence below tests the selected branch through a phase-plane current mismatch, rather than relying only on spatial BVP convergence. The comparison argument applies to the positive-imbalance, monotone **massless** path with constant baryon density, positive rate, and interface fraction strictly below one; it is not a proof for every massive branch or a proof of microscopic transport validity at zero temperature.

### What establishes uniqueness within the selected class?

Use the manuscript's diffusive-flux profile, with constant baryon density on this massless path:

$$
g=-D_Ka'=\frac{J_K-j_Ba}{n_B}>0,
\qquad
\frac{dg}{dr}=\frac{\Gamma_K}{n_B^2g}
 -\frac{j_B}{n_B}\frac{da}{dr}.
$$

Here the equilibrium condition is g = 0 at r = 0. Increasing the trial baryon flux lowers the positive equilibrium-tail solution for g, because the composition derivative with respect to r is nonnegative. Meanwhile, the required interface value, baryon flux times one minus the interface fraction divided by baryon density, increases. At zero trial flux the integrated reaction gives a positive interface excess current; sufficiently large flux makes the interface mismatch negative. The scalar comparison argument therefore gives **one positive speed within this finite-current, monotone solution class**. The full assumptions and comparison proof are in [the cold analysis](evidence/response-cold/findings.md).

Independent scalar shooting, without the production shooting routines, gives **23.830239453** and **250.418686429 m/s** for the two upstream states below. These agree with the spatial BVP to **3.56e-8** and **5.60e-9** relative. The current mismatch decreases throughout a six-decade trial-flux scan, and four initial flux guesses spanning factors 0.1–10 converge to the same selected root. Direct local transport coefficients give the same root within **1.8e-10** relative, so the tiny endpoint spline derivative overshoots do not explain the selection.

Conversely, the inverse-diffusion-only formulation really does have a larger family. At **twice** the selected speed, prepend a constant cold segment while the K current decreases linearly under the finite reaction rate, then join the corresponding interior orbit. The required waiting lengths are **2.73654 micrometers** and **0.220626 micrometers** in the two examples. They satisfy the inverse-diffusion density equation and reaction equation on the plateau, but violate the integrated finite-current law there. This explicitly demonstrates the ambiguity the author raised, rather than assuming it away.

![Exactly cold adiabatic interface-current mismatch and the waiting-plateau family](evidence/response-cold/cold-uniqueness.png)

Top: the finite-current problem has one zero of the interface mismatch. Bottom: the inverse-diffusion-only equations allow an added cold waiting length at higher trial speeds. The logarithmic flux range tests mathematical behavior; it is not an additional plotted production contour. [PDF figure](evidence/response-cold/cold-uniqueness.pdf), [numerical checks](evidence/response-cold/cold-uniqueness.json), [reproduction script](evidence/response-cold/check_cold_uniqueness.py).

The positive-temperature continuation supports this interpretation: at interface temperatures **0.001** and **0.00001 MeV**, the first state gives **23.145709** and **23.683216 m/s**, and the second gives **244.563568** and **249.156968 m/s**. The latter values lie **0.617%** and **0.504%** below the selected cold roots. This is evidence for the limiting branch, not a microscopic validation of exactly zero-temperature diffusion.

### November 5: the positive-temperature limit is unique on this branch

**The author's proposed distinction is confirmed:** setting the interface temperature to zero in the inverse-diffusion equations leaves the waiting-family ambiguity, while approaching zero through positive interface temperatures selects one limiting speed. Calling exact zero undefined should therefore mean “underdetermined without a selection condition”; the positive-temperature limit itself supplies that condition.

The new scan reaches $T(0^+)=10^{-12}$ MeV without a floor. Speeds increase monotonically to **23.830240** and **250.418687 m/s**. At the smallest positive temperature they are **23.829557** and **250.412829 m/s**, only **0.002862%** and **0.002339%** below those limits. Six clean, tighter BVP solves with flux guesses spanning a factor of 100 agree within **4.7e-10 relative**, and match independent scalar integration within **4.2e-9**.

This conclusion has an equation-level basis as well as numerical evidence: all interfaces truncate the same constrained massless EOS path; its interface mismatch has a strictly negative flux derivative and a positive derivative along $r$. Its single root therefore moves continuously to the finite cold endpoint. The speed deficit scales as $[T(0^+)]^{1/3}$, explaining slow convergence despite a unique limit. Measured exponents are **0.333345** and **0.333323**.

![Positive-temperature continuation approaches one selected cold speed](evidence/cold-limit-2026-11-05/positive-temperature-limit.png)

Top: normalized speeds approach the selected cold value. Bottom: calculated fractional deficits and the independently predicted cube-root law nearly overlap. [Detailed argument, numerical table, and reproduction commands](evidence/cold-limit-2026-11-05/findings.md), [PDF](evidence/cold-limit-2026-11-05/positive-temperature-limit.pdf), [verification](evidence/cold-limit-2026-11-05/verification.json).

**Diagnostic qualification:** six additional trials combining a very tight tolerance with a more extreme tail truncation returned `success=True` but NaN collocation RMS residuals. They were excluded from clean convergence evidence and replaced by tight solves using the standard tail, all with finite RMS and conservation diagnostics. This exposes a nonfinite-diagnostic acceptance gap worth fixing separately; it does not undermine the independently integrated limiting speeds. No solver, manuscript, production result, or notebook was edited.

### What this means for the existing 0.1 MeV contour

| Upstream temperature [MeV] | Upstream density / n0 | Speed at interface 0.1 MeV [m/s] | At 0.01 MeV | Selected no-waiting result at exactly 0 |
|---:|---:|---:|---:|---:|
| 10 | 3 | 20.593462 | 22.347925 | 23.830239 |
| 70.673594 | 1.434488 | 223.212203 | 237.804607 | 250.418688 |

The finite-temperature speeds are well-defined results. Relative to this selected zero-temperature continuation, the 0.1 MeV deficits are **13.58% and 10.86%**. These examples support the author's judgment that a roughly ten-percent modeling difference is acceptable here; they do **not** establish a uniform less-than-20-percent bound across the entire contour window. No full cold contour was computed by this audit.

**Proposed wording change only:** in Section V.A, “Typical boundary profile” (PDF p. 7), and Section V.C, “Adiabatic case” (PDF p. 9), describe 0.1 MeV as the adopted small, finite interface temperature. Avoid saying the result has become numerically independent of that choice. Keep the existing contour and the legend distinguishing numerical 0.1 MeV from analytical zero. Neither the difference between those temperatures nor an approximation error needs to be assigned entirely to xi.

Earlier numerical evidence: [cold-limit evaluations](evidence/analytic/cold_limit.json) and [spatial refinements](evidence/analytic/cold_limit_refinement.json). Rejected table-refinement trials remain recorded, rather than being counted as convergence successes.

## 2. Calibration of the example figures: agreed, limited future fix

The author's requested calibration is the existing cold nuclear transition at **3 n0**, giving a bag fourth root of **189.1565957288247 MeV**. Apply it when regenerating **Fig. 4 (PDF p. 7)** and **Fig. 5 (PDF p. 8)**. This is an example-figure update, not a reason to recalculate any contour.

The displayed Fig. 5 currently uses bag fourth root **180 MeV**, upstream temperature **10 MeV**, upstream density **3 n0**, and prescribed interface fraction **0.538**. Its resulting interface temperature is **6.990575 MeV**, downstream temperature **31.824030 MeV**, and speed **104.140816 m/s**. These inputs do not describe the 0.1 MeV example discussed in Section V.A.

A small but necessary implementation detail for the later fix: do not simply replace the bag value while retaining the historical adiabatic fraction 0.538. At the recalibrated 10 MeV, 3 n0 state, the cold endpoint fraction is only about **0.115237**; prescribing interface temperature 0.1 MeV gives **0.115225**. Regenerate a valid profile with the intended interface selection, then align the caption and discussion with that choice.

**Fig. 3 (PDF p. 6) already uses the requested calibration to its stored precision:** its cache records 189.1566 MeV. No substantive bag recalibration is needed there. Its superseded arrow description and legacy generating API remain presentation/provenance housekeeping, as retained in finding 8.

Evidence: [matched-profile provenance](/Users/janshao/NSM_related/local_analysis_results/All_Plots_new/matched_boundary_profiles.json), [figure map](evidence/figure/figure-audit.md), and [updated recipe/provenance check](evidence/response-recipe/findings.md).

## 3. Analytical reproducibility: specify endpoints, not a replacement speed formula

### Isothermal: the proposed comment after Eq. (D13) addresses the right issue

The current code uses the **exact neutral EOS for the endpoint calculation and the interface ceiling**:

$$
\mu_B(0^-)=\mu_B(0^+)+a(0^+)\mu_K(0^+).
$$

It still uses the **frozen-background analytical approximation**, leading diffusion term, cubic approximate source, and closed integral for the speed. Thus “the code uses the exact EOS instead of the analytical approximation” would be too broad. The precise distinction for a later JScom after **Eq. (D13), Appendix D (PDF p. 14)** is:

- Compute the ceiling from the full neutral EOS, rather than substituting the displayed Taylor estimate.
- Evaluate frozen transport coefficients at the interface baryon chemical potential.
- Evaluate the density ratio using the equilibrium quark baryon density.
- Retain the closed analytical speed prescription and leading diffusion used in **Eq. (D12), PDF p. 13**.

These endpoint assignments also clarify the substitutions into **Eqs. (22)–(23), Section III.C (PDF pp. 5–6)**. They do not require changing the plotted analytical data. The independently reconstructed arithmetic of all 3691 saved isothermal analytical values agrees to floating precision.

The Taylor ceiling and exact ceiling differ by as much as **7.10%** on the low-temperature mesh and **8.53%** on the warm mesh, so the distinction matters for reproduction. A secondary derivation qualification remains: the finite-temperature numerator in Eq. (D13) requires the mixed chemical-imbalance/temperature pressure term or full susceptibility; it does not follow from the displayed jointly quadratic pressure alone.

### Adiabatic: Eq. (E2) needs a specified equilibrium input

This is **not** a request to replace the full-analytical branch with the full EOS. The quadratic EOS, quadratic ceiling, and closed integral are retained as the author requested.

The missing step is how to determine the frozen baryon chemical potential and equilibrium temperature supplied to **Eqs. (E1)–(E2), Appendix E (PDF p. 14)**. The implemented recipe sets the equilibrium K chemical potential to zero and matches quadratic pressure together with the enthalpy per baryon expanded to the same retained order:

$$
P(0^-)+B_{\mathrm{one\_forth}}^4
=\frac{\mu_B(\infty)^4}{108\pi^2}
 +\frac{\mu_B(\infty)^2T(\infty)^2}{6},
$$

$$
\frac{h(0^-)}{n_B(0^-)}
=\mu_B(\infty)+\frac{9\pi^2T(\infty)^2}{\mu_B(\infty)}.
$$

The equilibrium chemical potential then becomes the frozen chemical potential in the analytical ellipse. The constant density is set by conserved enthalpy:

$$
n_B(\infty)=n_B(0^+)
=\frac{4[P(0^-)+B_{\mathrm{one\_forth}}^4]}{h(0^-)/n_B(0^-)}.
$$

Why state the expansion convention? Dividing the quadratic enthalpy by the quadratic derivative-density **without re-expanding their ratio** retains fourth- and higher-order terms that the calculation did not choose to retain. It therefore supplies a different equilibrium chemical potential to Eq. (E2), even though the displayed ellipse formula is unchanged. At the audited upstream state 97.761522 MeV and 1 n0, the implemented second-order recipe gives a ceiling **0.890527**, while the unexpanded-ratio procedure gives **1.124491**. One is admissible; the other is outside the finite-speed composition domain.

The proposed addition belongs near **Eqs. (E1)–(E2)** and specifies this equilibrium matching, the physical root, and the conserved density. **Eqs. (E3)–(E5), PDF p. 15, need no algebraic correction on the evidence checked here.** The difference is a missing input recipe, not a discovered error in their closed integral.

Evidence: [clarified endpoint recipe and symbolic verification](evidence/response-recipe/findings.md), [independent analytical checks](evidence/analytic/results.json).

## 4. Xi captions and interpretation: deferred to collaborators

The actual comparison plots use **xi = 0**. The captions of **Fig. 9 (PDF p. 14)** and **Fig. 11 (PDF p. 15)** still contain older values, whereas Fig. 10 correctly says zero. The author knows this and has already inserted a collaborator comment. Caption cleanup and removal of the elaborate fitted-xi narrative are therefore **deferred editorial work**, not a request for new calculations.

The earlier audit's numerical evidence about the universal profile-shape bound is retained, but it is not a blocker for presenting curves explicitly evaluated at zero xi. The November 1 analysis gives 59 of 2282 warm profiles with literal profile xi above one, and a fresh full-profile example reproduces that behavior. If the universal claim in **Appendix F, around Eq. (F1) (PDF p. 15)** is removed with the xi discussion, no further response to that claim is needed. Fitted xi and literal profile xi remain different quantities.

## 5. Which integrals are analytical, and which are numerical?

**The author's distinction is correct; the questioned fields belong to the full numerical postprocessing.**

| Quantity | Origin | Role |
|---|---|---|
| Analytical record `I2` | `analytic_velocity_isothermal_slow`, closed frozen-background formula | Used to compute/rescale the analytical speed |
| Numerical record `I1_num`, `I2_num` | `_profile_integrals` applied after a full numerical solution is accepted | Diagnostics of that full numerical profile; not inputs to its speed |
| Numerical record `xi_profile`, `xi_profile_inf` | Computed from the same postprocessed numerical integrals | Approximate profile-shape diagnostics |
| Fitted xi in the November 1 contour comparison | Analytical cache compared with numerical speeds | Does not use the three disputed diagnostic fields |

The constant-density assumption in **Appendix D, Eq. (D1), PDF p. 12**, is appropriate within that analytical approximation. No density-gradient correction should be inserted into its declared constant-density derivation merely because the full numerical solution varies in density.

The problem is identifying the stored **full-numerical** diagnostics with the literal manuscript integrals in **Eqs. (D6)–(D7), PDF p. 13**. On that numerical isothermal path,

$$
a'=\frac{n_K'}{n_B}-\frac{a\,n_B'}{n_B}.
$$

The export instead uses the K-density derivative divided by baryon density as a substitute for the fraction derivative. At the freshly checked 91.457705 MeV example, baryon density changes by **12.55%**; the stored-definition I2 is **10.41% smaller**, and I1 **18.93% smaller**, than integrals using the actual fraction derivative. This is not an analytical-density-assumption error and does not invalidate the numerical speed.

**Limited future action:** either label these stored quantities explicitly as diagnostics projected onto the constant-density approximation, or recompute them with the actual fraction derivative if they are meant to be literal profile integrals. Revisit any error decomposition that calls the stored I2 the exact numerical counterpart of Eq. (D7). No recomputation is needed if those quantities cease to be used in that interpretation. An in-memory dependency test removed these diagnostics from all **3596 accepted numerical records** and recovered identical numerical speeds, fitted-xi arrays, and tested contour offsets. No change to the analytical cache, numerical solver, or contour data follows from this finding.

Evidence: [definition and dependency trace](evidence/response-recipe/findings.md), [fresh numerical integral checks](evidence/root/claims.json), [production diagnostic code](/Users/janshao/NSM_related/new_paper_calculations/26-10-27/isothermal/_iso_evaluate.py:79).

## 6. Interface entropy: deferred model question, no requested recalculation

The author intends the ceiling as a deliberately optimistic speed prescription and does not authorize replacing it or rerunning contours. **This issue is therefore deferred, not an outstanding numerical fix.** The relevant manuscript location is the interface prescription in **Section III.B, around Eqs. (20)–(21) and the following ceiling discussion (PDF p. 5)**, with its adiabatic counterpart in Section IV.A (PDF p. 6).

One technical distinction is retained for accuracy: an open system can lose entropy through its boundaries, so a drop in the entropy of a material element alone is not a second-law violation. The earlier calculation concerned a *steady entropy-current balance*, including heat and species diffusion, conditional on no omitted interface energy/entropy exchange. An additional reservoir, a different microscopic interface closure, or failure of local equilibrium changes the applicability of that balance. Equality of bulk Gibbs energies by itself does not specify those exchanges.

Accordingly, the prior sign calculation is not withdrawn as algebra, but it is not presented here as a demonstrated failure of the bulk solver or a requirement to redo the plotted model. Whether an entropy-admissible replacement would lower the speed everywhere has not been established by this audit. That question is outside the requested residual validation. The earlier assumptions and algebra remain in [symbolic-checks.md](evidence/root/symbolic-checks.md) and [the interface note](/Users/janshao/NSM_related/wiki/physics/interface-second-law.md).

## 7. Independent low-temperature isothermal ODE checks

**The active conversion layer passes the tested residual scale; uniform relative accuracy deep in the cold tail does not.** This is a direct check of the physical equations in **Section III.A, Eqs. (17a)–(17b), PDF p. 4**, not a claim based on the compactification scale or the solver's success flag.

The earlier request to discuss numerical tail-coordinate scales in the manuscript is removed from the proposed-fix list. Those scales are not being identified with the active weak-conversion layer's thickness. The issue here is whether a returned physical profile satisfies the equations at its sampled positions.

### Independent check and normalization

Seven previously accepted production states were rerun with their saved settings, including **two shooting fallbacks**, and all seven reproduced their saved speeds bit-for-bit. The 0.01 MeV, 3.5 n0 example from the November 1 discussion was also checked, for **eight profiles and 63561 off-node samples** in total. This is a stratified test, not a rerun of all 1314 accepted low-temperature points.

The audit captured the accepted continuous collocation or shooting-interpolation curve in memory, without changing its equations or settings. It differentiated the K density and K current with independent seven-point differences at three interior positions in every interpolation interval. Five-point differences and half steps measured differentiation sensitivity. It did **not** use the returned `dnK_dx` or the solver's reported residuals. The neutral massless EOS, charge neutrality, rate, and diffusion were independently evaluated from explicit formulas at each state.

The tested residuals are

$$
R_n=\frac{dn_K}{dx}-D_K^{-1}\left(j_B\frac{n_K}{n_B}-J_K\right),
\qquad
R_J=\frac{dJ_K}{dx}+\Gamma_K.
$$

For each equation, “global” means the absolute residual divided by the maximum absolute physical right-hand side on that profile. “Local” means division by the larger of the absolute derivative and absolute right-hand side at that point, with a floor of 1e-14 times the global scale. The core column below covers composition at least 1% of its interface value. This local normalization tests the small net density gradient, not merely the much larger, nearly cancelling advective and total currents; the individual-profile figures also show normalization to the sum of those terms.

| T [MeV] | Upstream density / n0 | Accepted method | Maximum global density residual | Maximum global reaction residual | Largest local residual of either equation in the core |
|---:|---:|---|---:|---:|---:|
| 0.01 | 3.045959 | Collocation | 1.27e-6 | 1.43e-6 | 4.87e-5 |
| 0.01 | 3.574482 | Collocation | 1.22e-6 | 1.33e-6 | 2.84e-4 |
| 0.01 | 5.068136 | Collocation | 1.07e-6 | 1.06e-6 | 6.78e-5 |
| 0.011938 | 4.263861 | Shooting | 3.41e-4 | 3.40e-4 | 3.41e-4 |
| 0.024245 | 5.068136 | Shooting | 5.73e-5 | 5.72e-5 | 1.96e-4 |
| 1 | 4.792092 | Collocation | 1.09e-6 | 1.13e-6 | 3.00e-5 |
| 10 | 4.624261 | Collocation | 6.92e-7 | 1.40e-7 | 7.72e-7 |
| 0.01 | 3.5 | Collocation, November 1 example | 1.23e-6 | 1.35e-6 | 2.37e-4 |

The largest core discrepancy is about **0.0341%**. These values are below the existing physical-residual gate of **5e-4** for the recorded BVP tolerance of 1e-4. Differencing-method spread is at most **2.43e-9** on the global density scale and **1.50e-10** on the global reaction scale, much smaller than the reported errors. Independently evaluated pressure conservation is within **7.90e-10**, temperature is constant, baryon flux agrees within **7.78e-16**, and charge neutrality within **1.85e-15**. Direct rate and inverse diffusion match the returned physical fields within **6.7e-16** relative.

![Independent equation terms and residuals across the active conversion layer](evidence/response-residual/core-equations-comparison.png)

Core comparison: the first three panels show the November 1 example; the next three show the shooting case with the largest tested core residual. Each group shows the constitutive equation, reaction equation, and residuals. The independently differentiated curves and direct physical right-hand sides overlap; the residual panels resolve their small difference against the differentiation uncertainty. Equation panels display magnitudes of the decreasing derivatives. [Core comparison PDF](evidence/response-residual/core-equations-comparison.pdf).

![Independent physical ODE residuals for all eight low-temperature test profiles](evidence/response-residual/residual-overview.png)

Solid curves show local residuals; dashed curves use the global scale. Blue shading marks the specified core. The dotted vertical line marks chemical imbalance equal to twice pi times temperature, beyond which the rate becomes predominantly linear in imbalance. Distances are physical meters. The drop at the extreme right can reflect the denominator floor; it must not be read as recovered relative accuracy. [Overview PDF](evidence/response-residual/residual-overview.pdf).

### What remains inaccurate in the tail

At several cold states, **local** reaction residuals reach **17–65%**, while density residuals relative to the tiny net gradient reach order one. These are not differentiation noise. For the 0.01 MeV, 3.5 n0 example, the rate spline overestimates the direct local rate by **55.4%**, and the resulting reaction residual is **35.6%** when normalized to the larger of the two equation terms. At 0.01 MeV and 5.068136 n0, the corresponding rate factor is **2.823**, yielding a **64.6%** local reaction residual. The largest reaction discrepancies in these examples occur when composition is around 1e-8–1e-7 of its interface value; the discrepancy grows gradually below the 1%-composition core.

The density equation is especially sensitive because its advective and total-current terms nearly cancel. Some interpolated profiles have the wrong sign for that tiny difference, even while their global residuals remain small. There are also very small off-node density wiggles: positive derivatives in the shooting reconstructions occur only below **9.2e-11** of the interface composition. Thus neither the exact monotonicity of the continuous interpolant nor high relative accuracy of its final tail can be inferred from the accepted mesh-point profile alone.

A separate check of the **raw LSODA interpolation before the final Hermite reconstruction** identifies part of the cause. For the first shooting case, global density/reaction residuals are **1.53e-5 / 8.64e-6** before reconstruction, versus **3.41e-4 / 3.40e-4** afterward. The tail reaction discrepancy persists before reconstruction, so it cannot be attributed entirely to profile resampling. This distinguishes a rate-table limitation from additional interpolation error in the exported continuous trajectory.

The [detailed 0.01 MeV, 3.5 n0 equation figure](evidence/response-residual/note-cold-3p5-equations.png) and [PDF](evidence/response-residual/note-cold-3p5-equations.pdf) show the full profile, both ODEs, signed-term disagreements, differentiation uncertainty, and the rate-table comparison. The [shooting-case figure](evidence/response-residual/lowT-1-20-equations.png) and [PDF](evidence/response-residual/lowT-1-20-equations.pdf) provide the same checks for the worst core case. Equivalent figures for every tested state are linked in [the detailed residual report](evidence/response-residual/findings.md).

**Interpretation:** the November 1 low-temperature fix is supported for these saved speeds and their resolved active layers. It is not a certification of uniformly accurate relative gradients throughout the entire cold tail. The earlier controlled rate-table refinement changed the 3.5 n0 speed by only **3.7e-10** relative, which supports insensitivity of that particular speed; it is not proof for every failed or untested state. No contour rerun is proposed from these tail checks alone.

If accurate tail profiles are later needed, the targeted improvements are local rate-table refinement near equilibrium, off-node physical-residual checks, and preservation of the adaptive profile rather than only its 256-point compact-coordinate downsampling. Those are future numerical-quality tasks. They are not requests to add a discussion of the coordinate scale to the manuscript. The production sidecars were too sparse to differentiate reliably in many cold cores, which is why this audit recovered the accepted full curves rather than treating export-grid artifacts as solver failures.

Coverage remains **2282 accepted warm states** and **1314 accepted cold states**, with **160 cold shooting fallbacks**. Unresolved solves remain masked; they are not physical exclusions. Evidence: [residual method and limitations](evidence/response-residual/findings.md), [complete numbers](evidence/response-residual/summary.json), [raw LSODA check](evidence/response-residual/raw-lsoda-summary.json), [original inventory](evidence/numeric/inventory.json), and [previous rate-table refinement](evidence/numeric/dense-rate.json).

## 8. Additional statements and presentation details — retained for later selection

The substance of this finding is unchanged at the author's request; only manuscript locators have been converted to PDF sections/figures. These items remain candidates for later JScom comments, not edits performed in this audit.

- **The 100–1000 m/s “at most” conclusion is not a global bound over the displayed model.** Section V.B, “Isothermal case” (PDF p. 9) makes this claim for temperatures at least 1 MeV. A saved accepted state at **1 MeV, 4.654208 n0**, with interface fraction **0.878304**, has speed **8013.38 m/s**. The figure itself includes higher-speed contours. A statement about a restricted astrophysical density/metastability range needs that range specified.
- **Adiabatic gray labels are stronger than their construction.** The inherited boundaries are full-EOS enthalpy/branch conditions at prescribed interface temperature and at cold unit composition, not a same-temperature Gibbs comparison. Describing them as availability limits of this adiabatic branch is better supported than unqualified thermodynamic favorability. Their historical origin does not alone prove a bad boundary; the numerical solutions were validated separately. See the [figure audit](evidence/figure/figure-audit.md).
- **Two trajectory captions describe superseded plots.** the caption of Fig. 4 (PDF p. 7) says interface fraction 0.55; the plotted historical trajectory uses 0.538. the caption of Fig. 3 (PDF p. 6) describes red and green arrows that the current plot no longer contains. These trajectory caches use legacy solver APIs; this is not automatically a wrong thermodynamic path, but the current notebook does not regenerate the isothermal cache with the new API.
- **Compilation still contains unresolved scientific cross-references.** The received PDF visibly prints `Fig. ??` for `fig:u-analytical-loglog`, `fig:T_vs_nB0-`, and `fig:numerical`; the log also flags an empty citation. These are lower-priority than the physics issues, but prevent readers from tracing the conclusions. No figure clipping was seen on the inspected pages 8, 14, and 15 despite float-placement warnings.
- **The November 1 fit numbers reproduce, but their metric needs precise labeling.** Fresh refits recover xi = +0.740623 and -0.565885 exactly. The warm-panel reported offset of 0.07771 is a scaled polar-radius displacement, not a literal density-coordinate displacement in n0; the latter RMS is 0.06117 because of the ray-angle factor. The cold-row metric is a density displacement. Also, unavailable crossings are dropped, so reference and fitted RMS values need not use identical samples (331 versus 327 cold crossings). These facts qualify the metric and uncertainty interpretation; they do not show that the fitted numbers were computed incorrectly. See [fit checks](evidence/root/xi-fit-check.json).

## Proposed follow-up after this response

| Item | Disposition |
|---|---|
| Finite adiabatic interface temperature | Keep the 0.1 MeV contour; qualify the temperature-independence wording and the exact-cold solution class |
| Representative calibration | Later regenerate Figs. 4–5 with the 3 n0 calibration and a valid interface choice; Fig. 3 already has the target bag value to stored precision |
| Analytical reproducibility | Add the exact ceiling/endpoint clarification after D13 and the second-order equilibrium matching near E1–E2; keep the validated speed formulas |
| Xi captions and narrative | Defer to collaborators as requested |
| Numerical diagnostic integrals | Clarify definitions if retained in an error budget; they do not require new speed contours |
| Entropy/interface closure | Deferred model question; no requested change of ceiling or calculation |
| Low-temperature numerical accuracy | Core/speed checks support the tested results; local tail accuracy and adaptive-profile preservation are targeted future quality work |
| Finding 8 | Preserve for the author's later selection of comments |

## What the audit did verify

| Check | Result |
|---|---|
| Intended isothermal API and current solver | Production uses `solve_front_isothermal_slow(initial_guess_mode="auto")`; solver SHA256 matches live v4.9.6 source |
| Isothermal numerical checks | Ten saved states reproduce bit-for-bit; method-aware acceptance passes; manual weak-rate and diffusion calculations agree at floating precision |
| Adiabatic numerical archive | All **749** solutions have finite diagnostics within their recorded limits; one fresh same-input/same-flux-guess solve reproduces bit-for-bit |
| Adiabatic profile microphysics | All **585545** stored nodes match the revised rate and full diffusion to maximum relative errors **4.44e-16** and **6.66e-16** |
| Adiabatic conservation | Maximum pressure error **6.24e-9**, enthalpy-flux error **1.81e-10**, density variation **6.63e-10** |
| Analytical arithmetic | All **3691** accepted isothermal analytical states reconstruct to **8.9e-16** relative from independent formulas |
| Analytical integrals | Closed adiabatic integral, its primitive, and second-order enthalpy relation verified symbolically; independent cold quadrature agrees at floating precision |
| Published cached adiabatic contours | Six actual xi = 0 crossing coordinates checked by fresh analytical calls; maximum speed residual **0.03493%**, below 0.1% |
| November 1 panel fits | Both saved best-fit xi values reproduce exactly from the current saved grids and original fitting objective |
| Transport constants and units | Revised `(muB/3)^5` Madsen prescription, alpha_s = 0.4, exact h_D, and conversion to m/s are used |
| Tests | The original audit recorded **45 passing targeted tests**: 22 analytical/cache, 10 cold isothermal, 13 acceptance/masking; this response adds the checks below |
| New physical ODE audit | Eight profiles, 63561 off-node samples; all seven sampled production speeds reproduce exactly; small core residuals with explicit tail limitations |
| New cold uniqueness check | Conditional comparison proof, explicit degenerate waiting family, independent scalar roots, eight seed checks and eight positive-temperature probes |
| New diagnostic dependency check | Removing disputed diagnostics in memory from all 3596 accepted records leaves numerical speeds, fitted-xi arrays and tested contour offsets unchanged |
| Contour masks and method styles | Failed points remain holes; no speed extrapolation across failures found; numerical solid / analytical dashed mapping is correct |
| Figure provenance | All 11 active combustion figures mapped; original source unavailable for two qualitative schematics; current comparison legends inspected in actual PDFs |

The old `exact_nonleptonic` compatibility label does not mean the weak phase-space integral is exact. The calculation uses the approximate prescription explicitly chosen for this project. No evidence was found of accidentally reverting to the old coupling, old prefactor, or relativistic contour solver in the new production speed grids.

## Files and reproducibility

- **Numerical isothermal engine and data:** [isothermal workflow](/Users/janshao/NSM_related/new_paper_calculations/26-10-27/isothermal), with `highT/isothermal-highT-{numerical,analytic}.npy`, `lowT/isothermal-lowT-{numerical,analytic}.npy`, and their numerical profile subfolders.
- **Numerical adiabatic data:** [base scan](/Users/janshao/NSM_related/new_paper_calculations/26-10-24/T0plus0p1-adiabatic-slow.npy) and [extension](/Users/janshao/NSM_related/new_paper_calculations/26-10-26/nonrel-contour-extension.npy).
- **Analytical adiabatic plotting cache:** [cached xi = 0 contours](/Users/janshao/NSM_related/new_paper_calculations/26-10-26/xi_fit/cached-xi-plus0.npy), backed by `reusable_xi_cache.npy` in the same folder.
- **Plotting notebook:** [All_Plots_new.ipynb](/Users/janshao/NSM_related/All_Plots_new.ipynb). The complete cell-to-data-to-PDF map is in [figure-audit.md](evidence/figure/figure-audit.md).
- **Actual included figures:** [manuscript plot directory](</Users/janshao/NSM_related/Latex_writting/Hydrodynamical combustion/Plots>), resolved through the active `graphicspath`; the local preview exports live under `local_analysis_results/All_Plots_new/`.
- **Detailed independent evidence:** [analytical review](evidence/analytic/REPORT.md), [numerical review](evidence/numeric/README.md), [adiabatic archive audit](evidence/numeric/adiabatic-extension.json), and [claim checks](evidence/root/claims.json). Script copies are included beside their outputs. They write only to the isolated audit scratch directory, not to production artifact locations.

Reproduce the new checks from the repository root (these commands write only audit evidence):

```sh
export PYTHONPATH=local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64:.:tests
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR=/private/tmp/nsm-audit-mpl
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
./bin/python3 -B docs/reviews/2026-11-03-combustion-physics-audit/evidence/response-cold/check_cold_uniqueness.py
./bin/python3 -B docs/reviews/2026-11-03-combustion-physics-audit/evidence/response-residual/audit_residuals.py
./bin/python3 -B docs/reviews/2026-11-03-combustion-physics-audit/evidence/response-residual/check_lsoda.py
./bin/python3 -B docs/reviews/2026-11-03-combustion-physics-audit/evidence/response-residual/plot_residuals.py
./bin/python3 -B docs/reviews/2026-11-03-combustion-physics-audit/evidence/response-recipe/trace_diagnostics.py
```

The residual script also accepts `--reuse-captures` to recompute the independent derivatives and direct formulas from the saved audit curves without rerunning the BVP. The scripts, dense audit curves, summary JSON and PNG/PDF figures remain separate from production results. Earlier test commands and raw audit evidence are linked above.

This audit independently samples fresh solves and checks complete stored datasets where the required diagnostics exist. It is not an exhaustive new spatial/contour mesh-convergence campaign. Original isothermal scalar records omit several physical residual fields, and their original environment hashes are incomplete; fresh spot checks corroborate them but cannot retroactively supply every missing acceptance record. No scientific model or figure was changed as part of resolving these findings.

The [original audit manifest](evidence/audit-manifest.json) and [response verification manifest](evidence/response-verification.json) record source hashes, checks and protected-file comparisons. The new manifest also verifies the report links and plot artifacts.
