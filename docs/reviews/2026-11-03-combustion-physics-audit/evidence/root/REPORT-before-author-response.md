# Referee-style audit of the current combustion calculations and figures

**2026-11-03 — current working-tree manuscript and figures, not just the last commit.**

**Verdict:** the recent contour calculations largely reproduce the equations implemented in the intended nonrelativistic solvers, and the low-temperature isothermal fix works for the independently tested speeds. However, the manuscript and accompanying analysis are **not yet free of substantive discrepancies**. Several statements describe different calculations from the ones plotted. There is also an unresolved interface-thermodynamics question that numerical convergence cannot settle.

No manuscript, existing result, plotting notebook, solver, or calculation script was edited. New audit scripts, evidence, and this report are separate. The audit covers the October 26 adiabatic results, October 27/28 isothermal results and repairs, November 1 analysis, and all 11 active combustion figures in `Latex_writting/Main.tex`. It does not certify the entire historical repository or independently reproduce the gravitational-wave literature.

## Findings that should be addressed before presenting the results as validated

### 1. The adiabatic 0.1 MeV calculation is not the converged cold maximum

**Confirmed scientific-description error; high priority.** [Main.tex:704](/Users/janshao/NSM_related/Latex_writting/Main.tex:704), repeated in the adiabatic-results discussion, says that setting the interface temperature to 0.1 MeV makes the speed independent of that choice. Fresh same-state BVP calculations contradict this:

| Upstream temperature [MeV] | Upstream density / n0 | Speed at interface 0.1 MeV [m/s] | At 0.01 MeV | At exactly 0 |
|---:|---:|---:|---:|---:|
| 10 | 3 | 20.593462 | 22.347925 | 23.830239 |
| 70.673594 | 1.434488 | 223.212203 | 237.804607 | 250.418688 |

All six converge with valid conservation and residual checks. The 0.1 MeV speeds are **13.58% and 10.86% below** the corresponding exact-cold mathematical solutions. Even 0.01 MeV remains 6.22% and 5.04% below them. This difference is much larger than the numerical tolerances.

The existing numerical contour is a legitimate **fixed-interface-temperature 0.1 MeV contour**. The comparison figure correctly distinguishes numerical 0.1 MeV from analytical zero in its legend. It does not compare two calculations at the same interface temperature, and their discrepancy cannot all be assigned to the analytical approximation or to xi. Exact zero is itself a formal diffusion-model limit; this check does not establish LTE validity there.

Evidence: [cold-limit evaluations](evidence/analytic/cold_limit.json), [analytical audit](evidence/analytic/REPORT.md). A third tested state encounters a table-refinement failure at one setting; rejected trials are retained as failures rather than included in the table above.

### 2. The displayed example profile is not the profile described in the Results text

**Confirmed figure-to-text mismatch; high priority.** [Main.tex:697](/Users/janshao/NSM_related/Latex_writting/Main.tex:697) announces the 189.2 MeV bag calibration; [Main.tex:703](/Users/janshao/NSM_related/Latex_writting/Main.tex:703) then describes Fig. 5 as the cold, maximum-speed example obtained by prescribing a 0.1 MeV interface.

The actual `boundary_schematic_real.pdf`, `All_Plots_new.ipynb` cells 1/3, and provenance-checked profile files instead use:

- Bag fourth root **180 MeV**, upstream temperature **10 MeV**, upstream density **3 n0**.
- **Prescribed interface fraction 0.538**, rather than prescribed interface temperature.
- Resulting interface temperature **6.990575 MeV**, downstream temperature **31.824030 MeV**, and speed **104.140816 m/s**.

Thus the explanation of the displayed near-interface shape through a temperature tending to zero does not describe that example. The source and CSV hashes match; this is not a failed solve or a stale-file guess. The actual PDF visibly dips only to about 7 MeV. The example is useful, but its parameter choices and interpretation need to agree with the text.

Evidence: [matched-profile provenance](/Users/janshao/NSM_related/local_analysis_results/All_Plots_new/matched_boundary_profiles.json), [compiled page 8](evidence/root/manuscript-p8.png), [figure audit](evidence/figure/figure-audit.md).

### 3. The paper does not fully specify the analytical recipe used in its figures

**Confirmed reproducibility gap; high priority.** The closed integrals and normalization constants check out; the missing information concerns endpoints and approximation order.

**Isothermal:** [Main.tex:570](/Users/janshao/NSM_related/Latex_writting/Main.tex:570) and [Main.tex:1115](/Users/janshao/NSM_related/Latex_writting/Main.tex:1115) direct the reader to the displayed Taylor approximation for the maximum interface fraction. The plotted analytical calculation instead solves the exact full-EOS equality between the upstream chemical potential and `muB_0plus + a_0plus*muK_0plus`, evaluates transport at the **interface chemical potential**, and uses the **equilibrium density** in `lambda_n`. These distinct endpoint choices are not specified by the single constant-background notation in the paper.

Using the Taylor expression at the correct equilibrium chemical potential differs from the exact ceiling by up to **7.10%** on the low-temperature grid and **8.53%** on the high-temperature grid. It exceeds one at **360/1400** and **868/2291** analytical states where the actual code still returns finite speeds. For example, at 0.119377664 MeV and 4.792380045 n0, the exact fraction is 0.908411, the equilibrium-based Taylor result is 0.950897, and inserting the interface chemical potential into that expression gives 1.548830. A reader following only the displayed substitutions cannot reproduce the curves over the full domain.

There is a related derivation qualification: the finite-temperature numerator in that Taylor formula requires the mixed pressure term proportional to `muK^2*T^2`, or the full-EOS susceptibility. It does not follow from the displayed jointly quadratic pressure alone, as the surrounding sentence implies.

**Adiabatic:** the current active appendix omits the second-order heat-matching prescription used by the corrected solver. The code expands the enthalpy-per-baryon relation consistently to second order and sets the constant quark density from conserved enthalpy, rather than solving the unexpanded ratio of truncated expressions. At one audited state, these two procedures yield maximum fractions **0.890527 versus 1.124491**, changing admissibility. Older wiki claims that the necessary explanation is present are stale relative to the active manuscript.

This finding does **not** recommend changing the validated code or replacing the exact isothermal ceiling with the Taylor estimate. It identifies the missing recipe needed to reproduce the figures. Evidence: [formula audit and Wolfram inputs](evidence/analytic/REPORT.md), [numeric comparisons](evidence/analytic/results.json), [live analytical implementation](/Users/janshao/NSM_related/RMFsolver/phase_velocity.py:10639).

### 4. Two captions use obsolete xi values, and the universal profile bound is false

**Confirmed presentation and interpretation errors.** The actual included PDFs and notebook both use **xi = 0**. Nevertheless:

| Figure | Caption says | Actual analytical curve |
|---|---:|---:|
| Low-temperature isothermal comparison, Fig. 9 | -0.57 | 0 |
| Adiabatic comparison, Fig. 11 | +0.07 | 0 |

The new linear-temperature isothermal caption correctly says zero. These mismatches are visible in the compiled PDF, not just the source: [page 14](evidence/root/manuscript-p14.png), [page 15](evidence/root/manuscript-p15.png). Source: [Main.tex:1128](/Users/janshao/NSM_related/Latex_writting/Main.tex:1128), [Main.tex:1146](/Users/janshao/NSM_related/Latex_writting/Main.tex:1146).

[Main.tex:1250](/Users/janshao/NSM_related/Latex_writting/Main.tex:1250) also asserts that every exact numerical solution gives a profile-shape xi between -1 and 1. The November 1 analysis itself provides counterexamples. I reproduced its counts: **831/2282** high-temperature profiles have a diffusive-flux peak above its interface value; **59** give the literal profile xi above one, with maximum about **1.087**. A fresh full-profile calculation at 91.457705 MeV gives xi = **1.030598**, so this is not merely differentiation noise in the saved sparse data.

The upper bound needs an additional bound on the diffusive flux; monotonic composition alone is insufficient. Furthermore, a fitted xi that absorbs EOS/rate/diffusion errors is not automatically the physical profile-shape xi.

At xi = 0, the isothermal analytical-to-numerical **same-state speed ratios** span 0.430–1.099 on accepted low-temperature points within the plotted 100–1,000,000 m/s range, and 0.641–2.598 on warm points within 50–5000 m/s. These are approximation errors, not contour-placement errors. Old fitted-xi agreement statistics cannot describe the new zero-xi figures.

### 5. The stored isothermal profile integrals are not literally the manuscript integrals

**Confirmed diagnostic-definition error; does not change the BVP speeds.** [_iso_evaluate.py:86](/Users/janshao/NSM_related/new_paper_calculations/26-10-27/isothermal/_iso_evaluate.py:86) assumes that the derivative of the local fraction equals the K-density derivative divided by baryon density. The correct relation is

$$
a' = \frac{n_K'}{n_B} - \frac{a\,n_B'}{n_B}.
$$

The stored `I1_num`, `I2_num`, and `xi_profile` omit the density-gradient contribution. The later November 1 plot script corrects the literal profile-shape definition, but its discussion still describes the stored numerical I2 as the manuscript integral. That identification is not exact on the varying-density isothermal path.

At the report's 91.457705 MeV example, baryon density rises **12.55%**, and the actual interface value of `-D_K*a'` is **1.5434 times** the diffusive current per baryon used in the jump condition. The stored-definition I2 is **10.41% smaller** than the literal manuscript integral; its I1 is **18.93% smaller**. At 94.673426 MeV the discrepancies are 10.73% and 19.46%. These comparisons use fresh full profiles and EOS derivatives, avoiding the saved-grid finite-difference ambiguity.

Accordingly, the quantitative decomposition of fitted-xi error into I2 and density factors needs consistent definitions. The qualitative statement that the full analytical approximation differs from the numerical model remains supported. The blanket density-variation statement at [Main.tex:1284](/Users/janshao/NSM_related/Latex_writting/Main.tex:1284) must be limited to massless adiabatic paths; it is false for the isothermal profiles.

Evidence: [independent claim checks](evidence/root/claims.json), [audit script](evidence/root/audit_claims.py).

### 6. The maximum-speed interface prescription has an unresolved entropy-admissibility problem

**Serious physical-model question; conditional on the stated entropy-flux assumptions, not a demonstrated numerical bug.** This was already raised as an unsigned open question in [interface-second-law.md](/Users/janshao/NSM_related/wiki/physics/interface-second-law.md). I independently reproduced its sign and endpoint test using the current solver.

Let the entropy current include both heat and K diffusion, in the standard first-order baryon-frame form. With the Euler relation for enthalpy and the manuscript's conserved total energy, baryon, and interface K currents, its isothermal interface jump is

$$
\frac{J_s(0^+)-J_s(0^-)}{j_B}
=\frac{\mu_B(0^-)-\mu_B(0^+)-\mu_K(0^+)}{T}.
$$

The automatic ceiling instead sets the upstream chemical potential equal to the local bulk Gibbs energy per baryon, yielding

$$
\frac{J_s(0^+)-J_s(0^-)}{j_B}
=-\frac{[1-a(0^+)]\mu_K(0^+)}{T}<0.
$$

All **3596** accepted isothermal endpoints have this negative affinity. At 10 MeV and 3 n0, a fresh solve gives interface fraction 0.146108787, K chemical potential 38.852749 MeV, and affinity **-33.176021 MeV per baryon**, or entropy-current jump per baryon current **-3.317602**. The corresponding adiabatic 0.1 MeV test also gives a negative jump under the same total-energy/entropy-current interpretation.

Assumptions: valid LTE endpoint thermodynamics, a steady interface with no omitted energy/entropy reservoir, K-current continuity through the microscopic interface, and the standard first-order entropy current including charge diffusion. The charge-diffusion entropy term is supported by [Monnai and Hirano, Appendix A](https://arxiv.org/pdf/1003.3087); the application to this interface is the audit's derivation. Wolfram verifies the algebra, but does not establish the physical adequacy of this interface model.

The manuscript does not specify an alternative interface entropy/energy closure that resolves this. A non-LTE microscopic interface or omitted diffusive energy transport requires an explicit treatment; convergence of the bulk BVP cannot supply it. Until resolved, the ceiling is a **formal model prescription**, not an established physically attainable maximum. No replacement ceiling or new contour calculation is proposed or implemented here. The exact verifier inputs and outputs are recorded in [symbolic-checks.md](evidence/root/symbolic-checks.md).

### 7. Cold tail length, profile preservation, and remaining failures need qualifications

**The low-temperature speed fix is supported.** All ten sampled production states reproduce their saved speeds bit-for-bit, including shooting fallbacks and a repaired state. Tightened accepted calculations show very small speed changes. The November 1 explanation of an unresolved compact-coordinate conversion layer is borne out by fresh calculations.

However, three limitations remain:

1. **Tail advection is not negligible just because the front is nonrelativistic.** At 0.01 MeV and 3.5 n0, the composition half-width is **0.105 mm**, the true equilibrium tail scale is **144.585 m**, and the diffusion-only tail estimate is **0.120668 m**. The relevant advection-to-diffusion ratio is **1198**, despite a speed far below light speed. The diffusion-only thickness estimate at [Main.tex:589](/Users/janshao/NSM_related/Latex_writting/Main.tex:589) therefore needs its separate small-advection condition. Some stored cold tails are kilometer-scale. This does not make the active conversion layer kilometer-thick or demonstrate a comparable speed error, but the two lengths cannot be conflated when arguing for planar geometry.
2. **The saved cold profiles lose the conversion layer.** The export samples 256 uniformly spaced compact-coordinate points. Of 1314 accepted cold profiles, **691** lose over half the composition in the first sample interval, and **127** lose over 99%. At 0.01 MeV and 5.068136 n0, the actual half-width is **0.131 mm**, versus a first saved interval of **7.49 m**. These sidecars cannot reliably support later gradient or layer-integral studies. The speed and original integrals were calculated before downsampling, so this is not evidence that those speeds were computed on the inadequate export grid.
3. **Not every tighter solve succeeds, and global residuals do not certify relative far-tail accuracy.** At that same dense cold state, `path_rtol=1e-8` leads to a rejected profile; the trial speed's agreement is not a valid convergence pass. Independent mesh/tolerance/tail changes and a moderate joint refinement do pass. At another cold state, replacing the in-memory rate table with 610 direct samples removes a **55.4% relative tiny-imbalance interpolation error**, but changes the speed by only **3.7e-10** relatively. Thus the speed is insensitive in that test, while pointwise relative tail accuracy is not established by the default table.

No failure was relabeled a physical exclusion. Numerical holes remain masked in the contour code. The upper-temperature termination of an incompletely supported high-speed contour is not, by itself, a physical nonexistence boundary. Current coverage is **2282/2291** warm and **1314/1400** cold accepted points; November 1's rounded 94% remains reasonable, but older exact counts of 1310 and 156 shooting fallbacks are stale. There are now 160 shooting fallbacks.

Evidence: [numerical audit](evidence/numeric/README.md), [inventory](evidence/numeric/inventory.json), [fresh solves](evidence/numeric/fresh.json), [refinements](evidence/numeric/refine.json), [dense-rate test](evidence/numeric/dense-rate.json).

### 8. Additional statements and presentation details need correction or qualification

- **The 100–1000 m/s “at most” conclusion is not a global bound over the displayed model.** [Main.tex:766](/Users/janshao/NSM_related/Latex_writting/Main.tex:766) makes this claim for temperatures at least 1 MeV. A saved accepted state at **1 MeV, 4.654208 n0**, with interface fraction **0.878304**, has speed **8013.38 m/s**. The figure itself includes higher-speed contours. A statement about a restricted astrophysical density/metastability range needs that range specified.
- **Adiabatic gray labels are stronger than their construction.** The inherited boundaries are full-EOS enthalpy/branch conditions at prescribed interface temperature and at cold unit composition, not a same-temperature Gibbs comparison. Describing them as availability limits of this adiabatic branch is better supported than unqualified thermodynamic favorability. Their historical origin does not alone prove a bad boundary; the numerical solutions were validated separately. See the [figure audit](evidence/figure/figure-audit.md).
- **Two trajectory captions describe superseded plots.** [Main.tex:654](/Users/janshao/NSM_related/Latex_writting/Main.tex:654) says interface fraction 0.55; the plotted historical trajectory uses 0.538. [Main.tex:584](/Users/janshao/NSM_related/Latex_writting/Main.tex:584) describes red and green arrows that the current plot no longer contains. These trajectory caches use legacy solver APIs; this is not automatically a wrong thermodynamic path, but the current notebook does not regenerate the isothermal cache with the new API.
- **Compilation still contains unresolved scientific cross-references.** The received PDF visibly prints `Fig. ??` for `fig:u-analytical-loglog`, `fig:T_vs_nB0-`, and `fig:numerical`; the log also flags an empty citation. These are lower-priority than the physics issues, but prevent readers from tracing the conclusions. No figure clipping was seen on the inspected pages 8, 14, and 15 despite float-placement warnings.
- **The November 1 fit numbers reproduce, but their metric needs precise labeling.** Fresh refits recover xi = +0.740623 and -0.565885 exactly. The warm-panel reported offset of 0.07771 is a scaled polar-radius displacement, not a literal density-coordinate displacement in n0; the latter RMS is 0.06117 because of the ray-angle factor. The cold-row metric is a density displacement. Also, unavailable crossings are dropped, so reference and fitted RMS values need not use identical samples (331 versus 327 cold crossings). These facts qualify the metric and uncertainty interpretation; they do not show that the fitted numbers were computed incorrectly. See [fit checks](evidence/root/xi-fit-check.json).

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
| Tests | **45 targeted tests pass**: 22 analytical/cache, 10 cold isothermal, 13 acceptance/masking |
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

Representative reproduction commands from the repository root:

```sh
export PYTHONPATH=local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64:.:tests
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR=/private/tmp/nsm-audit-mpl
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
mkdir -p /private/tmp/nsm-audit-2026-11-03/analytic /private/tmp/nsm-audit-2026-11-03/numeric
./bin/python3 -B -m unittest test_phase_velocity_analytic_slow test_analytic_xi_cache
./bin/python3 -B docs/reviews/2026-11-03-combustion-physics-audit/evidence/analytic/cold_limit.py
./bin/python3 -B docs/reviews/2026-11-03-combustion-physics-audit/evidence/numeric/fresh.py
```

This audit independently samples fresh solves and checks complete stored datasets where the required diagnostics exist. It is not an exhaustive new spatial/contour mesh-convergence campaign. Original isothermal scalar records omit several physical residual fields, and their original environment hashes are incomplete; fresh spot checks corroborate them but cannot retroactively supply every missing acceptance record. No scientific model or figure was changed as part of resolving these findings.

The [audit manifest](evidence/audit-manifest.json) records the final source hash, test counts, link checks, and confirmation that none of the 28624 protected existing files changed during the audit.
