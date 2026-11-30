---
summary: Positive interface temperatures select a unique massless adiabatic speed with a cube-root deficit; exact-zero inverse-diffusion equations still permit waiting plateaus.
status: current
updated: 2026-11-06
tags: [solver, adiabatic, cold-limit, uniqueness, audit]
---

# Positive-temperature limit versus exact-zero degeneracy

For the fixed physical massless, nonrelativistic adiabatic branch, the author's proposed distinction is correct: positive interface temperatures approach one speed, while the inverse-diffusion equations at exactly zero admit a waiting-plateau continuum. The limit selects the no-waiting member. “Exact zero is undefined” should mean underdetermined **without** that selection condition, rather than absence of a well-defined positive-temperature limit.

## Why the limit is unique

Fixed pressure and enthalpy per baryon give constant quark density through the exact massless identity $h=4(P+U_{\mathrm{bag}})$. Every interface temperature truncates the same EOS path. Using the manuscript current $g=-D_Ka'$,

$$
n_Bg=J_K-j_Ba>0,
\qquad
\frac{dg}{dr}=\frac{\Gamma_K}{n_B^2g}-\frac{j_B}{n_B}\frac{da}{dr},
\qquad \frac{da}{dr}=\frac{1}{n_BD_K}\geq0.
$$

The positive equilibrium-tail orbit decreases with increasing trial flux, while the required interface value $j_B(1-a)$ increases. The interface mismatch therefore has a unique zero. Its derivative along the path is $Gamma_K/(n_Bg)>0$, and its flux derivative is strictly negative. The root depends continuously on the endpoint, including the finite cold endpoint, and increases as interface temperature decreases.

The K-density deficit scales as $T^2$ and diffusion as $T^{-5/3}$, so the missing diffusion integral scales as $[T(0^+)]^{1/3}$. The speed deficit has the same leading power. Reducing interface temperature by 1000 reduces the leading speed deficit by about ten, not 1000.

This proof assumes a physical massless branch with positive interior source, warm equilibrium, and $0<a(0^+)<1$. It does not certify other EOS branches, massive quarks, or the older relativistic system. At exact zero the integrated-current law additionally excludes waiting intervals; multiplication by inverse diffusion loses this condition. See [[unmax-degeneracy]] and [[slow-front-solvers]].

## Analytical approximations and the singular endpoint

The cold ambiguity belongs to the inverse-diffusion differential equations, not to numerical discretization; an analytical solution of the same degenerate system must also specify its solution class.
The manuscript's analytical speed derivation retains the constitutive current, integrates by parts and rewrites the integrals along the composition path, while the semi-analytical method evaluates the regular diffusion integral on the full EOS path.
These operations require the current-compatible chain rule at the cold endpoint; a waiting plateau satisfying only the inverse-diffusion equations is not included.
Their finite cold values therefore do not establish uniqueness of the unrestricted zero-temperature equations, but can be interpreted as approximations to the selected positive-temperature limit.
Choosing xi closes a profile-shape approximation; it is not a proof of uniqueness or of accuracy against that limit.
For the quadratic adiabatic path, T squared is proportional to A_ad-a near the endpoint, giving D_K proportional to (A_ad-a)^(-5/6): the singularity is integrable, although the inverse-diffusion derivative diverges.
Wolfram verified `Assuming[A>0,{Integrate[(A-a)^(-5/6),{a,0,A}],Limit[D[(A-a)^(5/6),a],a->A,Direction->"FromBelow"]}]`, returning `{6*A^(1/6),-Infinity}`.
See [[analytic-slow-front-solvers]] and the current manuscript's definitions of I1, I2 and the interface diffusive current.

## November 5 numerical evidence

QMC-RMF3 PNM, massless quarks, bag fourth root 189.1565957288247 MeV, current rate and transport constants. For upstream states 10 MeV at $3n_0$, and 70.673594375 MeV at $1.434488038n_0$:

- Selected limiting speeds: **23.830240** and **250.418687 m/s**.
- Twelve positive interface temperatures per state, from 0.1 down to $10^{-12}$ MeV; no temperature floor. At the smallest temperature, speed deficits are 0.002862% and 0.002339%.
- Measured deficit exponents: 0.333345 and 0.333323. Positive-only extrapolations recover the cold roots within 4.5e-9 relative.
- Independent scalar integration, tighter EOS tables, different integrator/tail starts, and 30 ordinary or separately refined warm BVP checks. Table refinement changes speeds by at most 1.04e-8 relative.
- Six additional clean tight BVP checks use initial fluxes 0.1, 1, and 10 times the scalar root, 1000 initial nodes, tolerance 1e-7, and standard tail truncation 1e-8. Within-case speed spread is below 4.7e-10 relative, scalar agreement below 4.2e-9, conservation errors below 6.8e-10, and collocation RMS diagnostics finite and below tolerance.

⚠ Six *other* trials combining tolerance 1e-7 with tail truncation 1e-10 returned `success=True` despite NaN collocation RMS values and SciPy invalid-division warnings. Physical residuals and speeds were finite, but these trials are excluded from clean collocation evidence. The current acceptance checks do not explicitly reject a nonfinite collocation RMS diagnostic. This read-only audit records that gap without editing the solver. The standard-tail tight checks above avoid it.

The author retains the 0.1 MeV contour, whose deficits in these two examples are 13.58% and 10.86%. This is not a global 20% bound and does not require a contour rerun.

## Evidence and scope

[Detailed report, readable figure, raw data, verification, and reproduction scripts](../../docs/reviews/2026-11-03-combustion-physics-audit/evidence/cold-limit-2026-11-05/findings.md). The final scan took 88 seconds plus 9 seconds for the clean replacement seed checks. No solver, manuscript, production result, or notebook changes. Parent report: [[combustion-physics-audit-2026-11-03]].
