# Read-only analytical physics/code correspondence audit, 2026-11-03

Scope: active `Latex_writting/Main.tex`; three slow analytical APIs in `RMFsolver/phase_velocity.py`; current isothermal high-T/low-T analytic payloads and adiabatic reusable xi cache. Existing project files were not modified. All new evidence is in this directory.

## Priority findings

0. **Fresh numerical solutions contradict the claimed 0.1 MeV cold-limit convergence.** `Main.tex:703-704` says the result no longer depends on the interface temperature once it is 0.1 MeV. New live `solve_front_adiabatic_slow` calls at fixed upstream states give:

   | Upstream T [MeV] | Density / n0 | Speed at T_0plus=0.1 [m/s] | At 0.01 [m/s] | At exactly 0 [m/s] | 0.1 deficit from cold |
   |---:|---:|---:|---:|---:|---:|
   | 10 | 3 | 20.593462084 | 22.347924616 | 23.830238606 | 13.5826% |
   | 70.673594375 | 1.434488038 | 223.212202685 | 237.804606684 | 250.418687831 | 10.8644% |

   Even 0.01 MeV remains 6.2203% and 5.0372% below the exact cold speed. All six are accepted collocation solutions at bag=189.1565957288247 MeV, massless QMC-RMF3 PNM, tail_eps=1e-8, n_mesh=300, tol_bvp=1e-4, max_nodes=50000, path_rtol=1e-6. The successful diagnostic checks are saved in `cold_limit.json`, with the full fresh-call script `cold_limit.py`. A third state, upstream T=45.6 MeV and density=3.25*n0, gives accepted speeds 276.736426065 and 291.068585018 m/s at 0.01 and 0; its 0.1 MeV path table failed to converge at both path_rtol=1e-6 and 2.5e-7, so no value is inferred.

   At T=10 MeV and density=3*n0, doubling the mesh to 600 and tightening tol_bvp fourfold to 2.5e-5 gives speeds 20.593461881, 22.347924720 and 23.830239448 m/s, changing every value by less than 3.54e-8 relative. All three remain accepted. Maximum physical residual among these refinements is 1.76e-7, maximum boundary residual 1.12e-11, and maximum pressure/enthalpy/baryon conservation error 1.81e-11. See `cold_limit_refinement.json`. Tightening path_rtol independently to 2.5e-7 also reproduced the 0.1-MeV value, but the 0.01-MeV table failed; that failure is not concealed by the successful spatial refinement. This sensitivity has a physical mathematical explanation: leading D_K is proportional to T^(-5/3), while da/dT is proportional to T near the cold endpoint, so the missing cold segment of I2 scales as T_0plus^(1/3), which converges slowly.

1. **The displayed isothermal recipe does not specify the recipe used to draw its analytical curves.** `Main.tex:570-573` says A_iso is given by the Taylor formula, repeated at `1115-1121`. The production API instead solves the full neutral EOS ceiling `muB_0minus = muB_0plus + a_0plus*muK_0plus` (`phase_velocity.py:10680-10696`, helper `2424-2534`), freezes transport at the interface chemical potential (`10709-10713`), and uses the equilibrium density in lambda_n (`10609`). The Taylor ceiling requires the equilibrium chemical potential, whereas transport in the plotted recipe uses the interface value; a single constant `muB^(+)` does not specify this distinction. This is a reproducibility/manuscript issue, not a speed-arithmetic bug.

   Independent reconstruction over all accepted analytical mesh states gives Taylor-ceiling relative errors up to 7.101% (1400 low-T states) and 8.534% (2291 high-T states), evaluated at the correct equilibrium chemical potential. The approximation exceeds unity at 360 low-T and 868 high-T states where the actual exact-ceiling calculation still returns finite speed. At T=0.119377664 MeV and density=4.792380045*n0, the exact ceiling is 0.908410771, the correct equilibrium-based Taylor value is 0.950896566, and inserting the interface chemical potential into that same printed formula gives 1.548829959. Therefore the plotted finite-speed contours cannot be reproduced by literally substituting the displayed ceiling throughout the claimed domain.

2. **The current manuscript omits the approximation-order prescription that determines the adiabatic analytical endpoint.** The active appendix (`Main.tex:1154-1229`) contains the ellipse and A_adb formula but no explicit second-order heat-matching equation or specification of conserved density. The code correctly uses `H = muB + 9*pi^2*T_inf^2/muB`, the physical quartic root, and `nB = 4*(P+bag^4)/H` (`phase_velocity.py:10743-10772`). It records the difference from the derivative of the truncated EOS as a higher-order diagnostic. The wiki says an explanatory insertion was made on October 26, but it is absent from the current active source.

   This omission matters numerically: at upstream T=97.761521936 MeV and density=n0, the implemented second-order ceiling is 0.890526732. Solving the unexpanded ratio of the displayed quadratic enthalpy and derivative density instead gives 1.124490526 (choosing the branch continuous with the cold equilibrium endpoint), changing the branch classification. At the other audited examples, the corresponding pairs are 0.155353244 versus 0.156193242 and 0.501293341 versus 0.532033323. These alternate values illustrate why readers need the expansion-order prescription; they are not proposed replacements for the code.

3. **Finite-T susceptibility attribution is incomplete.** `Main.tex:1117` attributes the displayed A_iso finite-T formula to the jointly quadratic pressure at `899-917`. That pressure gives `2*P_muKmuK/P_muB = 9*muB/(muB^2+9*pi^2*T^2)` at muK=0. The manuscript's extra numerator factor `muB^2+3*pi^2*T^2` requires the mixed pressure term `muK^2*T^2/4` (or the full EOS susceptibility). Wolfram verified both expressions. This is a derivation qualification, with no effect on the code's exact ceiling.

4. **Old fitted-xi accuracy claims should not be applied to the current xi=0 figures.** At the same accepted numerical mesh states, independently rescaled xi=0 analytical/numerical speed ratios span 0.4164–1.2003 for the low-T mesh (1314 matched states) and 0.4938–2.5986 for the high-T mesh (2282). Medians are 0.8724 and 1.3462. These are pointwise speed ratios, not contour displacement errors or a grid convergence result. `Main.tex:1128` and `1146` still label the logarithmic isothermal and adiabatic comparison captions with xi=-0.57 and +0.07, respectively; the parent audit is checking current plot generation/provenance.

## What passed

- 22 direct tests in `test_phase_velocity_analytic_slow` and `test_analytic_xi_cache`, in 22.996 seconds; see `unit-tests.log`.
- All 3691 accepted saved isothermal analytical states reproduce from independent diffusion, weak-rate, I2 and speed formulas to a maximum relative discrepancy of 8.89e-16. Exact interface chemical-potential ceiling residuals are below 1.57e-10 MeV.
- Six live isothermal xi=0 evaluations reproduce saved-cache rescaling to floating precision, covering fractions near 0.15, 0.5 and 0.9 in each temperature mesh.
- Every accepted adiabatic cache transport factor equals `log(c*sqrt(2*I2)/lambda_n)` to at most 8.89e-16. Three live adiabatic xi=0 evaluations reproduce cache values to better than 5e-16 relative. Independent regular cold quadrature agrees with closed I2 to better than 8e-16.
- Six actual interpolated published coordinates from `xi_fit/cached-xi-plus0.npy` (ray indices 10 and 30, levels 100, 500 and 5000 m/s) were evaluated directly with the live analytical API. All succeed; the largest relative residual to the intended contour level is 0.000349321, or 0.0349321%, below a 0.1% criterion. This validates those displayed crossings, not every contour. See `published_crossings.json` and `check_published_crossings.py`.
- The full neutral massless enthalpy identity, exact HP93 h_D, alpha_s=0.4, MeV density conversion, Cabibbo/Fermi constants and speed-of-light conversion correspond to the manuscript. Unrounded speed normalizations are 98.297267363 m/s (isothermal) and 81.760114273 m/s (adiabatic), consistent with printed 98 and 82 rounding.
- The two forms of the printed adiabatic I2 are identical. The finite cold limit and warm-interface bracket are correctly implemented. The phrase `Setting a(0+)=A_adb` immediately before the general warm-interface I2 at `Main.tex:1184` is redundant/misleading wording, not an algebraic error.
- Full analytical versus semi-analytical differences reflect declared modeling approximations, not unexplained coefficient bugs: the analytic branches use leading Landau diffusion and a frozen cubic source; the semi-analytic branch uses the full two-term diffusion and the local modified Madsen polynomial along the exact neutral conserved path. The latter is not an exact weak phase-space rate despite legacy compatibility names. Three xi=0 adiabatic samples have analytic/semi speed ratios 1.1025, 1.1377 and 1.3019; near the last sample the quadratic and full-EOS interface fractions are 0.890527 and 0.868475, and the conserved versus derivative-density difference is 2.296%. These approximations are not uniformly controlled near unit composition or high temperature.

## Wolfram verification

The initial context tool returned an internal error, but the language evaluator worked. Inputs are symbolic quantities, not data lookups.

```wolfram
FullSimplify[(27/(56 Sqrt[2])) (8+(1-z)^(1/6)(z-8))-
 (9/(8 Sqrt[2])) (24/7-3(1-z)^(1/6)-(3/7)(1-z)^(7/6)),
 Assumptions->0<z<1]
(* 0: equality of printed adiabatic I2 forms *)

FullSimplify[D[A^(7/3)(3-3(1-a^2/A^2)^(1/6)+
 (3/7)(1-(1-a^2/A^2)^(7/6))),a]-
 a(2 A^2-a^2)/(A^2-a^2)^(5/6), Assumptions->0<a<A]
(* 0: closed primitive differentiates to ellipse-rate integrand *)

Normal[Series[4(m^4/(108 Pi^2)+m^2 t^2/6)/
 (m^3/(27 Pi^2)+m t^2/3),{t,0,2}]]
(* m + 9 Pi^2 t^2/m: retained heat relation *)

p2=-bag+mu^4/(108 Pi^2)+mu^2*k^2/(12 Pi^2)+mu^2*temp^2/6;
p4=p2+k^2*temp^2/4;
FullSimplify[(2 D[p2,{k,2}]/D[p2,mu])/.k->0]
(* 9 mu/(mu^2+9 Pi^2 temp^2) *)
FullSimplify[((2 D[p4,{k,2}]/D[p4,mu])/.k->0)-
 (9/mu)*(mu^2+3 Pi^2 temp^2)/(mu^2+9 Pi^2 temp^2)]
(* 0 *)
```

## Reproduction and limits

`audit.py` reconstructs all saved isothermal analytical formulas, checks selected live/cache states, regular quadrature, and unexpanded endpoint ambiguity; `results.json` contains the numeric evidence. Run from the project root:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64:.:tests MPLCONFIGDIR=/private/tmp/nsm-audit-mpl ./bin/python3 -B /private/tmp/nsm-audit-2026-11-03/analytic/audit.py
```

The follow-up numerical BVP cold-limit tests above supplement the original analytical audit. No exact collision integral, complete contour convergence test, physical validation of the selected interface chemical-potential ceiling, or external literature check was performed in this subaudit. Current-source cache hashes may have changed because of unrelated solver edits; direct selected analytical evaluations establish local continued correspondence, not universal cache revalidation. Saved finite speeds used for ratio statistics all have accepted numerical status. The parent audit owns profile-xi bounds and isothermal cold numerical robustness.
