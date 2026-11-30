---
summary: Response audit distinguishes the cold waiting-family ambiguity from a unique integrated-current branch, verifies isothermal core residuals, and documents local cold-tail errors without changing production results.
status: current
updated: 2026-11-05
tags: [paper, audit, physics, isothermal, adiabatic]
---

# Referee-style audit of the current calculations

The [November 3 report](../../docs/reviews/2026-11-03-combustion-physics-audit/REPORT.md) now incorporates the author's response and independent physical-ODE plots.
Manuscript references use PDF sections, figures and equations.
No manuscript, production result, plotting notebook, solver or calculation script was edited.

## Revised conclusions

- **The author's cold non-Lipschitz objection is valid.** The inverse-diffusion-only adiabatic equations admit a continuum of cold waiting-plateau solutions. The current integrated-density constitutive law excludes these plateaus and has a unique positive eigenvalue on the fixed massless physical branch, by scalar comparison. This is conditional on that constitutive law, not uniqueness of every weak interpretation of the degenerate density equation. The earlier report's unqualified cold-uniqueness implication is superseded; convergence alone was insufficient.
- Independent scalar roots agree with BVP speeds within $3.6\times10^{-8}$ relatively. Eight flux-seed checks pass; decreasing positive interface temperatures approach the selected no-waiting branch. At the two audited states, $T(0^+)=0.1$ MeV is 10.86–13.58% below that branch. The author retains this finite-temperature contour; no rerun is requested and no global 20% bound is claimed.
- **November 5 limit verification:** [[adiabatic-positive-temperature-limit]] extends positive temperatures down to $10^{-12}$ MeV and proves a single continuous root on the fixed massless branch. The speed deficit follows the predicted cube-root law. Six clean tighter seed checks agree within 4.7e-10 relative. Six separate over-refined tail trials returned NaN RMS diagnostics despite `success=True`; these are retained as an acceptance-gap finding and excluded from clean convergence evidence.
- **New isothermal residual audit:** eight profiles, 63561 off-node samples, including two shooting fallbacks. Seven production speeds reproduce bit-for-bit. Independent density/current differentiation and direct EOS/rate/diffusion checks give maximum core local residual $3.41\times10^{-4}$, below the $5\times10^{-4}$ physical-residual gate. Pressure conservation is within $7.90\times10^{-10}$.
- **Uniform cold-tail relative accuracy fails.** Several local reaction residuals reach 17–65%; the net density-gradient equation can have a sign disagreement. Rate-table error persists in raw LSODA profiles, while final Hermite reconstruction adds density error. These are small on global/core scales, but must not be hidden by global normalization. The report embeds core and full-profile residual figures; it does not identify the numerical tail scale with the active conversion-layer width.
- `I1_num`, `I2_num`, and `xi_profile` are diagnostics postprocessed from full numerical profiles, not the analytical-cache `I2`. They omit the density-gradient term relative to the literal fraction-derivative integrals. Removing them in memory from all 3596 accepted records leaves numerical speeds, fitted-xi arrays and tested contour offsets unchanged. Constant density remains a legitimate declared analytical approximation; diagnostic relabeling/recomputation is separate.

## Agreed scope of later changes

- Regenerate example Figs. 4–5 with the cold nuclear $3n_0$ bag calibration and a valid interface choice. At upstream 10 MeV and $3n_0$, the new cold fraction is about 0.115237, so the old 0.538 cannot simply be retained. Figure 3 already uses the target calibration rounded to 189.1566 MeV. No contour changes follow.
- After Appendix D Eq. (D13), explain that the code uses an exact EOS ceiling and endpoint choices while retaining the reduced closed integral and leading diffusion. Near Eqs. (E1)–(E2), specify downstream equilibrium matching and the consistently second-order enthalpy-per-baryon relation; no correction to the checked closed adiabatic integral is indicated.
- Xi-caption/narrative cleanup is deferred to collaborators. Interface entropy remains a conditional, deferred modeling question; no replacement ceiling or contour recalculation is requested. Finding 8 is preserved for later JScom selection.
- If accurate cold-tail profiles are required later, improve near-equilibrium table refinement, off-node local residual validation and adaptive-profile preservation. This is a targeted numerical-quality task, not a requested manuscript discussion of compactification scales.

## Prior evidence retained

The original audit verified 749 adiabatic solutions and microphysics at 585545 profile nodes; all 3691 isothermal analytical states reconstruct independently, six cached adiabatic contour crossings agree within 0.03493%, and 45 targeted tests passed.
Current accepted isothermal coverage is 2282 warm and 1314 cold states, with 160 cold shooting fallbacks.
The full report distinguishes those complete saved-data checks from sampled fresh-solve validation; it does not certify every profile or every contour tolerance.

Related: [[isothermal-slow-shooting-initializer]], [[isothermal-contours-polar-and-row-meshes]], [[analytic-slow-front-solvers]], [[nonrelativistic-adiabatic-contour]], [[interface-second-law]], [[manuscript-figure-standard]].
