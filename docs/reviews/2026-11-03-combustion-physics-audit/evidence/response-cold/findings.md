# Exact-cold adiabatic uniqueness: which solution class?

The user's non-Lipschitz objection is correct for the density equation multiplied by `invD`. The previous unqualified statement that numerical convergence establishes a unique exact-cold speed should be withdrawn. The current integral-field solver selects a unique speed **within a stronger constitutive class**, on the fixed massless thermodynamic branch described below. The larger inverse-D-only class has a continuum of cold waiting solutions, including speeds above that selected value. These two conclusions are compatible.

This audit changes no solver, manuscript, notebook, saved scientific result, or wiki file. Its files are confined to this evidence directory. It does not request a contour rerun.

## Equations and assumptions

For the audited PNM cases, the upstream composition is `a(0-)=1`. The massless neutral bag EOS gives `h=4*(P+U_bag)`, with `U_bag=B_one_forth^4`. Fixed `P` and `h/nB` therefore imply a constant quark `nB`, exactly; constant chemical potentials are not assumed. On the selected physical path, `a(infinity)=0`, `0<a(0+)<1`, `Gamma_K>0` for positive imbalance, and `D_K>0` in the warm interior. The path and interface state are independent of trial `jB`. The numerical cases use QMC-RMF3 PNM, `B_one_forth=189.1565957288247 MeV`, `ms=0`, and `n0=0.16 fm^-3`.

The current solver evolves the diffusion integral and current:

```text
r(nK) = integral from 0 to nK of D_K(s) ds
dr/dx = jB*a - J_K
dJ_K/dx = -Gamma_K
r(0+) fixed, J_K(0+)=jB, r(infinity)=J_K(infinity)=0.
```

Here and below a function of `r` is the same physical function evaluated along this fixed thermodynamic path. Source: `RMFsolver/phase_velocity.py`, `_SlowFrontPath` at lines 9711 onward, the conformal constraint at 9793 onward, the cold integral at 9896 onward, and the spatial RHS/boundary at 10278–10321. The solver separately checks the integral equation at 10395–10410, so its acceptance is stronger than a density residual alone.

“Finite-current constitutive class” means `r(nK(x))` is absolutely continuous and `J_K=jB*a-dr/dx` holds almost everywhere, together with current balance. Merely requiring `J_K` to be finite does not itself impose this condition. This is the natural integrated diffusion law, often called the Kirchhoff formulation, and is the regular continuation from positive temperature. At zero temperature it is an admissibility choice, not an invertible smooth change of variables for every solution of the inverse-D equation.

## The cold singularity and why the integral law excludes waiting

For an interior massless cold composition, the density EOS has positive thermal pressure derivative and positive composition pressure derivative. For each flavor at fixed density, direct series expansion gives

```text
P_f(n_f,T) = pi^(2/3)*n_f^(4/3)/4
             + pi^(4/3)*n_f^(2/3)*T^2/6 + O(T^4).
n_u=nB, n_d=nB+nK, n_s=nB-nK.
```

Consequently, along fixed `P,nB`, `nK(0+)-nK` is a positive constant times `T^2` to leading order. HP93 diffusion in the implementation has `D_K` proportional to `T^(-5/3)`. These imply

```text
invD_K proportional to [nK(0+)-nK]^(5/6),
r(0+)-r proportional to T^(1/3),
nK(0+)-nK proportional to [r(0+)-r]^6.
```

Thus the density ODE is genuinely non-Lipschitz at the endpoint. The regular coordinate does not erase that mathematical fact. It instead retains a constitutive constraint which multiplication by `invD_K=0` loses.

At the cold interface the integral law requires

```text
dr/dx at 0+ = -jB*[1-a(0+)] < 0.
```

The front departs immediately in `r`. Locally `T` grows as `x^3`, and the density drop grows as `x^6`. A finite interval with `T=0,nK=nK(0+)` would instead have constant `r`; the constitutive law would require `J_K=jB*a(0+)` throughout it, while reaction requires `dJ_K/dx=-Gamma_K(0+)<0`. It therefore cannot be a solution in this class. Density values alone, or a tiny density residual, cannot distinguish the sixth-power departure from a waiting plateau.

The Wolfram inputs and outputs verifying the pressure series, integrable endpoint power, and tail-slope derivative are saved in `wolfram-checks.md`. No Wolfram result is being used as a substitute for the solution-class argument.

## A comparison proof of a unique eigenvalue in that class

Use the manuscript's existing diffusive composition current `g=-D_K*da/dx`. Constant `nB` gives

```text
nB*g = J_K-jB*a,
dr/dx = -nB*g,
dg/dr = Gamma_K/(nB^2*g) - (jB/nB)*(da/dr),
da/dr = 1/(nB*D_K) >= 0.
```

The final inequality is exact for the physical massless path, strictly positive away from the cold endpoint. This nonnegative derivative is essential to the proof; it is not automatically guaranteed for a finite-mass path with varying `nB`.

At equilibrium the regular spatial system has a saddle with one decaying direction. Its positive tail, unique as a phase-plane graph for each `jB`, obeys

```text
g(r;jB) = lambda_inf*r/nB + o(r),
lambda_inf^2 + jB*(da/dr at infinity)*lambda_inf
             - (dGamma_K/dr at infinity) = 0,
lambda_inf > 0.
```

Both equilibrium path derivatives are positive. The positive root `lambda_inf` strictly decreases with `jB`. For two trial currents, increasing `jB` therefore starts with a smaller `g` near equilibrium. It cannot overtake the smaller-current solution: at any first interior crossing, the difference of their `dg/dr` values is `-(difference in jB)*(da/dr)/nB < 0`. Equivalently, the difference satisfies a linear equation with a nonpositive forcing and positive integrating factor. Strict ordering extends to the cold endpoint, where both `g` values are positive and the equation is regular.

The required interface current is `nB*g(r(0+);jB)=jB*[1-a(0+)]`. The left side strictly decreases with `jB`; the right side strictly increases. There is at most one positive solution.

There is also a solution. At zero trial flux the positive tail integrates explicitly:

```text
nB*g(r;0) = sqrt(2*integral from 0 to r of Gamma_K(s) ds).
```

It is finite and positive at the interface. At positive trial flux, comparison bounds `g(r;jB)` above by this zero-flux value. Hence the interface mismatch is positive at zero flux and negative once

```text
jB > sqrt(2*integral from 0 to r(0+) of Gamma_K(s) ds) / [1-a(0+)].
```

The positive branch extends to the interface: on any interval away from equilibrium, the `Gamma_K/g` term prevents it from hitting zero, while the zero-flux comparison bounds it above. Continuous dependence supplies a crossing. Strict ordering supplies uniqueness.

This covers every connection staying on the stated physical branch, not merely a convenient monotone ansatz. At a hypothetical interior zero of `g`, its spatial derivative is `dg/dx=-Gamma_K/nB<0`; after crossing to negative `g`, the profile turns away from equilibrium and cannot cross back to positive `g` there. A physical connection from the interface to equilibrium must therefore have `g>0` throughout its interior.

The result is a unique positive eigenvalue and a unique profile with the interface fixed at `x=0`, conditional on the stated branch and constitutive law. It does not establish uniqueness of all possible EOS branches, the relativistic moving-flux problem, finite-mass fronts, or microscopic transport at exact zero temperature.

## Explicit continuum for the inverse-D-only equations

The non-Lipschitz objection can be demonstrated constructively. For any `jB` above the unique regular root, take its positive phase-plane orbit from equilibrium and evaluate its interface `g`. Prepend a cold segment of length

```text
L = [jB*(1-a(0+)) - nB*g(r(0+);jB)] / Gamma_K(0+) >= 0.
```

On this segment set

```text
nK(x)=nK(0+), T(x)=0,
J_K(x)=jB-Gamma_K(0+)*x,   0<=x<=L.
```

At `x=L`, this current equals the current of the interior orbit, so it joins continuously to the sixth-power density departure and then the equilibrium tail. It satisfies both `dnK/dx=invD_K*(jB*a-J_K)` and `dJ_K/dx=-Gamma_K`, including the interface and downstream boundary conditions. It violates the integral constitutive law on the cold interval. The selected regular root is therefore the **minimum flux in this waiting-family continuum**, with `L=0`; every higher flux has `L>0`. For fixed trial flux the downstream condition fixes this waiting length, while allowing the flux to vary leaves a continuum.

The double-root-flux examples constructed in the evidence are:

| Upstream state | Formal inverse-D-only speed | Waiting length | Integral-law residual magnitude divided by `jB` |
|---|---:|---:|---:|
| 10 MeV, 3 n0 | 47.660479 m/s | 2.73654e-6 m | 0.430–0.885 |
| 70.673594375 MeV, 1.434488038 n0 | 500.837373 m/s | 2.20626e-7 m | 0.252–0.533 |

These are counterexamples to unqualified uniqueness in the inverse-D-only class, not accepted solutions of the current solver. Their zero density and reaction residuals on the plateau follow identically from the construction; they are not independent discretization accuracy claims.

## Numerical checks, distinct from the proof

`check_cold_uniqueness.py` implements a scalar phase-plane IVP in `log(r/r(0+))`, with a separate bracketed scalar root. It uses the existing EOS path but neither the production BVP nor production shooting routines for that root. It checks 51 trial fluxes across six decades, four BVP seeds, tighter scalar tolerances/tail starts, and direct microphysics instead of the `a`/rate splines. This is an independent integration method, not a fully independent EOS implementation.

| Quantity | 10 MeV, 3 n0 | 70.673594375 MeV, 1.434488038 n0 |
|---|---:|---:|
| Regular cold scalar speed (m/s) | 23.830239453 | 250.418686429 |
| Scalar/BVP relative difference | +3.56e-8 | -5.60e-9 |
| Tighter scalar root relative change | -3.90e-11 | -9.81e-11 |
| Direct transport root relative change | -4.93e-11 | -1.77e-10 |
| Largest relative difference across four BVP seeds vs scalar | 3.56e-8 | 1.35e-8 |
| Speed at interface T=0.1 MeV (m/s) | 20.593462084 | 223.212202685 |
| Speed at interface T=0.01 MeV (m/s) | 22.347924616 | 237.804606684 |
| Speed at interface T=0.001 MeV (m/s) | 23.145709045 | 244.563568248 |
| Speed at interface T=1e-5 MeV (m/s) | 23.683216469 | 249.156967836 |

All eight seeded BVP results pass their reported physical and integral residual gates. The mismatch is strictly decreasing on both six-decade scans. Positive-temperature solutions approach the selected regular cold branch; their remaining deficits at `1e-5 MeV` are 0.617% and 0.504%. The `0.1 MeV` deficits are 13.58% and 10.86%, consistent with the user's accepted approximation at these two states. These samples do not establish a global 20% bound.

The stored spline for `a(r)` has tiny negative `da/dz` excursions near the extremely flat cold endpoint: minima about `-7.0e-12` and `-4.7e-12`, where `z=r/r(0+)`. The mathematical proof uses the exact positive `1/(nB*D_K)`, not an assertion that every cubic-spline derivative is positive. Replacing that spline derivative by the nonnegative direct transport expression and recomputing the rate changes the roots by at most `1.8e-10` relatively. A scalar endpoint reconstruction also produced `T=-6e-46 MeV` from floating-point inversion roundoff; the audit's direct-coefficient check uses the exact known interface state at `z=1`, with no temperature floor and no solver changes.

The cold density coefficient is accurately recovered at `0.01–0.001 MeV`; its subtraction loses digits at `1e-5 MeV`, as expected. The diffusion integral remains resolved and approaches the predicted `T^(1/3)` scaling. No uniqueness conclusion relies on subtracting nearly equal cold densities.

## Recommended report language

> The finite 0.1 MeV interface temperature is an accepted cold approximation for the present comparison. At two checked states it gives speeds 10.9–13.6% below the regular zero-temperature reference. The zero-temperature density equation by itself is non-Lipschitz and admits waiting-plateau solutions with a continuum of speeds, so convergence or seed agreement is not a uniqueness proof. For the massless, flux-independent thermodynamic branch, the implemented diffusion-integral constitutive law excludes those plateaus and admits a unique positive eigenvalue by phase-plane comparison. It selects the no-waiting branch approached by positive-temperature solutions. This conditional statement should replace any unqualified claim of exact-cold uniqueness.

## Reproduction

From the repository root:

```bash
env PYTHONPATH=local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64:.:tests PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/private/tmp/nsm-audit-mpl OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ./bin/python3 -B docs/reviews/2026-11-03-combustion-physics-audit/evidence/response-cold/check_cold_uniqueness.py
```

The computation took about 25 seconds. Full values and diagnostics are in `cold-uniqueness.json`; the two-panel comparison is `cold-uniqueness.png` and `cold-uniqueness.pdf`. The lower panel displays physical waiting length in meters. No contour grid is evaluated.
