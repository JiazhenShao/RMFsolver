# A unique positive-temperature limit despite the exact-zero waiting family

**November 5, 2026. The proposed distinction is correct for the audited massless, nonrelativistic adiabatic branch.** Positive-temperature fronts approach one limiting speed. At exactly zero, the density equation multiplied by inverse diffusion permits a larger family of waiting-plateau solutions. The limit selects the solution with no waiting interval.

The qualification is what “exact zero is not well defined” means. The **degenerate inverse-diffusion equations alone do not select one speed**. Exact zero becomes a well-defined selected problem if one specifies continuation from positive temperature, or equivalently the integrated-current constitutive condition used here. This is not a claim that every interpretation of the exact-zero equations is unique.

No solver, manuscript, production result, or notebook was changed. This report extends [the earlier cold-uniqueness analysis](../response-cold/findings.md), which constructs explicit members of the exact-zero family.

## Fresh numerical evidence

Settings: massless quarks, QMC-RMF3 PNM, bag fourth root 189.1565957288247 MeV, the revised weak rate, and strong coupling 0.4. Upstream conditions remain fixed while only the interface temperature changes. Both upstream states are the author's previous examples.

| Interface temperature [MeV] | Speed at upstream 10 MeV, density $3n_0$ [m/s] | Speed at upstream 70.673594 MeV, density $1.434488n_0$ [m/s] |
|---:|---:|---:|
| 0.1 | 20.593462 | 223.212200 |
| 0.01 | 22.347925 | 237.804604 |
| 0.001 | 23.145709 | 244.563566 |
| 0.000001 | 23.762027 | 249.833021 |
| 0.000000001 | 23.823421 | 250.360118 |
| 0.000000000001 | 23.829557 | 250.412829 |
| Selected exact-cold root | **23.830240** | **250.418687** |

The table uses an independently integrated scalar phase-plane equation. Its roots use the existing EOS path, but neither production shooting nor spatial collocation. The small final-digit differences from earlier BVP tables are numerical; they are covered by the refinement checks below.

![Positive-temperature speeds converge to the selected cold root, with a cube-root deficit](positive-temperature-limit.png)

Top: speeds divided by the selected cold root; the horizontal dotted line is one. Bottom: fractional speed deficits. Dashed lines are predictions from the cold-endpoint coefficients and flux sensitivity, **not fitted power laws**; they nearly coincide with the calculated points. Exact zero is represented by the reference speed, not placed on the logarithmic temperature axis. [PDF](positive-temperature-limit.pdf).

The remaining deficits at the smallest positive temperature are **0.002862%** and **0.002339%**. Fitting the deficit over interface temperatures from one millionth to one trillionth of an MeV gives exponents **0.333345** and **0.333323**, consistent with one third. Quadratic extrapolation in the cube root of temperature, using only positive-temperature speeds with a free intercept, recovers the selected cold roots within **4.5e-9 relative**. That intercept agreement is numerical evidence, not a claim of physical accuracy to nine digits.

## Why the limit is unique on this branch

The massless EOS gives $h=4(P+U_{\mathrm{bag}})$. Fixed pressure and fixed enthalpy per baryon therefore fix the quark baryon density. All these interface temperatures are endpoints on **one and the same thermodynamic path**; the downstream state does not change. A positive-temperature interface simply truncates that path before its cold endpoint. The audit checks this construction against fresh BVP solves that build their own temperature-specific tables.

Use the existing diffusive composition current $g=-D_Ka'$. On this path,

$$
n_Bg=J_K-j_Ba>0,
\qquad
\frac{dg}{dr}=\frac{\Gamma_K}{n_B^2g}
 -\frac{j_B}{n_B}\frac{da}{dr},
\qquad
\frac{da}{dr}=\frac{1}{n_BD_K}\geq0.
$$

The positive equilibrium-tail orbit is unique for a fixed trial flux. Raising that flux lowers $g$ at every fixed positive $r$, by the scalar comparison argument in the earlier analysis. The interface requires $n_Bg=j_B(1-a)$: its left-hand side decreases with trial flux, while its right-hand side increases. The mismatch is positive at zero flux and negative at sufficiently large flux. Thus each admissible positive-temperature interface has exactly one root, not just one root found from the tested guesses.

To check continuity of that root as the interface moves, define the already-used interface mismatch explicitly as $F(r,j_B)=n_Bg(r;j_B)-j_B[1-a(r)]$. This notation makes the cancellation and root sensitivity explicit:

$$
\frac{\partial F}{\partial r}
=\frac{\Gamma_K}{n_Bg}>0,
\qquad
\frac{\partial F}{\partial j_B}
=n_B\frac{\partial g}{\partial j_B}-(1-a)<0,
\qquad
\frac{dj_B}{dr}=-\frac{\partial F/\partial r}{\partial F/\partial j_B}>0.
$$

The interface moves to larger $r$ as its temperature decreases. The flux therefore increases monotonically toward the cold root. At the cold endpoint, $g$ is positive, the source is finite, and $a<1$, so the mismatch derivative in flux remains nonzero. Continuous dependence and the implicit-function argument give a **single continuous limiting root**. No arbitrary waiting length survives this positive-temperature continuation.

This argument assumes the selected massless physical branch, positive chemical imbalance in the interior, a positive-temperature equilibrium endpoint, and interface fraction strictly below one. It is not a proof for finite strange-quark mass, a different EOS branch, or the older relativistic problem.

## Why convergence is slow

Near the cold endpoint, the K-density deficit is proportional to $T^2$, while $D_K$ is proportional to $T^{-5/3}$. The omitted portion of the diffusion integral therefore behaves as

$$
\int_0^{T(0^+)}D_K\left|\frac{dn_K}{dT}\right|\,dT
\ \propto\ \int_0^{T(0^+)}T^{-2/3}\,dT
\ \propto\ [T(0^+)]^{1/3}.
$$

The nonzero root sensitivity above transfers this power to the speed deficit. Decreasing interface temperature by a factor of 1000 reduces the leading deficit by about a factor of ten. Uniqueness of the limit consequently does **not** imply that 0.1 MeV is already temperature-independent.

For the two examples, the predicted leading speed-deficit coefficients are **6.818722** and **58.568939 m/s per MeV to the power one third**. They were computed from the cold density derivative, transport coefficient, and integrated flux sensitivity; the low-temperature calculations reproduce them. The algebraic integral and sensitivity cancellation were checked with Wolfram; [literal inputs and returned results](wolfram-checks.md) are recorded.

At the smallest temperatures, direct subtraction of two EOS densities loses the thermal correction to floating-point precision. The audit instead uses the existing quadrature regular in the cube root of temperature. Every requested positive temperature remains positive in the transport evaluation; inverse diffusion remains positive. At the exact-zero endpoint alone it is zero and diffusion is infinite. **No temperature floor was used.**

## What remains nonunique at exactly zero

The inverse-diffusion equations allow $n_K'=0$ on a cold segment even while $J_K'=-\Gamma_K$ changes its current. For fluxes above the selected root, a suitable waiting length then connects to the downstream orbit. This is a real continuum of solutions to those degenerate equations, demonstrated explicitly in the earlier report.

The integrated constitutive law instead requires $r'=j_Ba-J_K$. A constant cold segment has constant $r$, which would require constant $J_K=j_Ba$ throughout it, contradicting the nonzero reaction rate. It excludes the waiting interval. In the explicit waiting family, the positive-temperature limit is its **zero-waiting, minimum-speed member**, rather than an arbitrary member chosen by an initial guess.

For example, the larger degenerate class also permits speeds of **47.660479** and **500.837373 m/s**, twice the selected cold values, with the positive waiting lengths constructed in the earlier audit. The positive-temperature sequence here does not approach those speeds.

## Refinement, initial guesses, and a diagnostic caveat

- Twelve positive interface temperatures per upstream state were sampled, plus exact zero. Thirty warm BVP comparisons cover initial fluxes 0.1, 1, and 10 times the independent root, mesh refinement, tail truncation, and new EOS tables. Their speeds agree with the scalar roots within **6.5e-6 relative** at the default or separately refined settings.
- Tightening path tolerance from 1e-6 to 2.5e-7 and 1e-7 changes selected speeds by at most **1.04e-8 relative**. Changing the scalar integrator from DOP853 to Radau, tightening its tolerance by 100, and starting two decades closer to equilibrium changes them by at most **4.0e-9 relative**.
- Six clean, tighter BVP checks at interface temperature one trillionth of an MeV use 1000 initial nodes, tolerance 1e-7, and the standard tail truncation 1e-8. The three flux guesses agree within **4.7e-10 relative** for the first state and **1.7e-11** for the second. They agree with the independent roots within **4.2e-9**. All collocation RMS diagnostics are finite and below the requested tolerance; conservation errors are below **6.8e-10**.
- **Excluded diagnostic trials:** additionally combining tolerance 1e-7 with the more extreme tail truncation 1e-10 produced six `success=True` results with **NaN collocation RMS residuals**, accompanied by invalid-division warnings from SciPy. Their finite physical residuals and speeds agree with the independent calculations, but they do not constitute clean collocation convergence evidence. They remain in `limit-results.json`; the clean replacements are in `tight-seeds.json`. The current solver's acceptance checks do not explicitly reject a nonfinite collocation RMS diagnostic. A future numerical-quality update should handle that condition; this read-only audit makes no solver change.

The final full scan and refinements took about **88 seconds**, and the six clean replacement checks another **9 seconds**. Source/manuscript/notebook hashes and the previous cold-audit JSON files are unchanged. [Machine-readable verification](verification.json) separates the six excluded trials from the clean checks.

## Implication for the manuscript contour

The author's statement is defensible with the solution class made explicit: **use a small positive interface temperature to avoid the underdetermined exact-zero density formulation; its positive-temperature limit nevertheless selects a unique speed.** The present integrated solver can also calculate that selected limit directly.

Keeping the existing 0.1 MeV contour remains the author's modeling choice. In these two examples its speed deficits relative to the limit are **13.58%** and **10.86%**. This audit neither requests a rerun nor establishes a uniform 20% bound across the contour window. It also does not establish microscopic validity of the transport prescription at arbitrarily small temperature.

## Files and reproduction

All new calculations, plots, and checks are in this directory. [Raw scan](limit-results.json), [clean seed checks](tight-seeds.json), [verification](verification.json), [plot source](plot_limit.py). No saved production contour is overwritten.

Run from the repository root:

```bash
export PYTHONPATH=local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64:.:tests
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR=/private/tmp/nsm-audit-mpl
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
audit_dir=docs/reviews/2026-11-03-combustion-physics-audit/evidence/cold-limit-2026-11-05
./bin/python3 -B "$audit_dir/check_limit.py"
./bin/python3 -B "$audit_dir/check_tight_seeds.py"
./bin/python3 -B "$audit_dir/verify_limit.py"
./bin/python3 -B "$audit_dir/plot_limit.py"
```
