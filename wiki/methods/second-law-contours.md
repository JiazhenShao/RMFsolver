---
summary: The 2026-12-16 numerical contours with second-law interface closures. Isothermal speeds fall to a median 0.22 (high T) and 0.094 (low T) of the g-matching contour, on unchanged edges. Adiabatic speeds fall to about 0.1 of the T(0+)=0.1 MeV contour, between new edges that add a neutron-matter-stable band.
status: current
updated: 2026-12-17
tags: [methods, contour, closure, entropy, isothermal, adiabatic, second-law]
---

# Second-law contours (2026-12-16)

Both numerical contours were recomputed with the interface second law $J_S^x(0^-)\le J_S^x(0^+)$ taken at equality. Equality gives the fastest allowed front. The physics is in [[interface-second-law]] and [[entropy-flux-interface-closure]].
The manuscript is unchanged. Physics, meshes and acceptance follow the published figures: [[isothermal-contours-polar-and-row-meshes]] and [[nonrelativistic-adiabatic-contour]].

| closure | fourth interface condition | `interface_closure` |
|---|---|---|
| isothermal, affinity ceiling | $\mu_n(0^-)=\mu_B(0^+)+\mu_K(0^+)$ | `solve_front_isothermal_slow(..., interface_closure="second_law")` |
| adiabatic, entropy-flux continuity | $(h/n_B-\mu_B-\mu_K)/T\,\vert_{0^+}=s/n_B\,\vert_{0^-}$ | `solve_front_adiabatic_slow(..., interface_closure="second_law")` |

The defaults (`"gibbs"`, `"prescribed"`) reproduce every legacy payload. Every slow result now reports `entropy_flux_jump_per_baryon`.

## Isothermal

- **Edges unchanged.** The affinity and Gibbs residuals coincide at $a\to0$ and $a\to1$. Recomputed edges match 26-10-27 to $1.5\times10^{-11}$ on the polar rays and $6\times10^{-13}$ on the rows, so the 26-10-27 meshes are reused as they are.
- **Coverage.** High $T$: 2291 of 2291 points accepted (the $g$-matching run left 9 unresolved). Low $T$: 1393 of 1400 accepted. The 7 failures are outermost points at $T\le0.03$ MeV and $f\ge0.99$.
- **Speeds.** Over common accepted points, new/old has median 0.221 (10–90%: 0.070–0.386, maximum 0.475) at high $T$. At low $T$ the median is 0.094 (10–90%: 0.0023–0.25, minimum $1.7\times10^{-4}$). The cut is deepest next to the inner edge at low $T$, where $a(0^+)\to0$ and the affinity root sits far below the Gibbs one.
- **Checks.** Every accepted point has $|\Delta J_S/j_B|\le1.3\times10^{-8}$. Points read off four drawn contours solve directly to within 0.16% of their level. Tight tolerances change speeds by $\le6\times10^{-9}$ at 9 of 10 spot points; the extreme corner $(5.293n_0, 0.01\,\mathrm{MeV})$ did not converge at the tight setting.

## Adiabatic

- **Mesh.** The 26-10-24 polar transform and 30 angles. The 18 published fractions plus 0.005 (inner) and 0.93, 0.97, 0.99, 0.997 (the steep rise as $a(0^+)\to1$) run between the new edges of each ray.
- **Edges.** Each edge is a separate bisection of the outcome along the ray, on 30 mesh rays and 91 dense rays.
  - The blue edge is $T(\infty)=0$: 60.4 MeV at $1n_0$.
  - The inner edge is $s/n_B(\infty)=s/n_B(0^-)$: 88.2 MeV at $1n_0$. On the $T=0$ axis it coincides with the blue edge at $3.0n_0$.
  - The outer edge is $udd$ matter on the adiabat reaching $J_S=s/n_B(0^-)$. It sits at $5.298n_0$ on the axis and crosses the 125 MeV panel top near $3.3n_0$.
  - The neutron-matter-stable band between blue and inner is present on 29 of 30 rays.
  - The edges reproduce all 4641 outcomes of the 2026-12-15 grid (802 no endpoint, 224 NM stable, 2752 front, 863 direct).
- **Coverage.** 623 accepted and 62 outside the panel. One point is unresolved and four are `worker_died`, all at $f\ge0.99$ on rays 0–4, at $5.23$–$5.29n_0$ and $T\le25$ MeV.
- **Speeds.** From 0.32 m/s to $1.1\times10^4$ m/s, with $T(0^+)$ of 4.6–60.7 MeV and $a(0^+)$ of 0.0027–0.996. Against the published $T(0^+)=0.1$ MeV contour, interpolated at the 439 new points inside its domain, new/old has median 0.081 (10–90%: 0.012–0.17, maximum 0.20). The example $3.5n_0$, 10 MeV gives 31.07 m/s.
- **Checks.**
  - Every accepted point has $|\Delta J_S/j_B|\le7.5\times10^{-10}$, and $J_S$ is nondecreasing along all 623 saved profiles.
  - Re-solving rays 6 and 8 outward with continuation at `tol_bvp=1e-5` reproduces speeds to $1.3\times10^{-8}$ up to 1041 m/s ($a(0^+)=0.958$).
  - Past $a(0^+)\approx0.92$–$0.98$ the tight solve fails, so the fastest points (about 700–$1.1\times10^4$ m/s) are verified at production tolerance only.
- The figure omits the 5000 m/s contour: it lies at $f\approx0.99$, where the failures break it into fragments.

## Traps

- ⚠ **Dead pool workers deadlock `multiprocessing.Pool`.** A worker killed by the OOM killer (a 400k-node BVP at $f=0.997$) loses its task, and `imap_unordered` then waits forever. The first jshaopc run sat idle for 6 h this way. The runner now uses one process per ray, checkpoints after each point and resumes after a death. A killed point is recorded as `worker_died`.
- ⚠ **The neutron-matter-stable band can be thinner than the coarse edge scan.** It exists on every $T>0$ ray, because $s/n_B(\infty)\to0$ at the blue edge. Bisecting a coarse `no_endpoint`→`interior` pair converges to the blue edge, not the inner one. Each edge is now a separate bisection of "outcome rank $\ge k$".
- ⚠ **Two PNM seeds can agree on an off-branch root.** At $4.359n_0$, 45.645 MeV, seeds agreed on $\sigma=195$ MeV against the physical 77.7 MeV. That faked a `direct_udd` sample in mid-interior and bent one dense edge ray. `_validated_pnm_state_from_nB` now keeps scanning when an earlier unconfirmed candidate has lower $f=\mu_Bn_B-P$, and returns the lowest-$f$ agreed branch. None of the 3684 isothermal or the adiabatic mesh upstream states changed.
- `_Timeout` must subclass `BaseException`, or `except Exception` inside the solver swallows the alarm.

## Files

- `new_paper_calculations/26-12-16/isothermal/`: copy of the 26-10-27 pipeline with `NUMERICAL["interface_closure"]="second_law"`. Payloads are `{highT,lowT}/isothermal-*-numerical.npy`; the old caches are kept as `*-26-10-27.*`.
- `new_paper_calculations/26-12-16/adiabatic/run_adiabatic_second_law.py`, giving `adiabatic-second-law.npy`, `profiles/` and `rays/`.
- `26-12-16.ipynb` (root) with helpers in `new_paper_calculations/26-12-16/second_law_plot.py`, written by `build_notebook.py`. Figures go to `local_analysis_results/26-12-16/`.
- Tests: `tests/test_phase_velocity_second_law.py`.
