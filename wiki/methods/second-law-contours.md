---
summary: The 2026-12-16 numerical contours with second-law interface closures (the solver default since v4.11.0). Isothermal speeds fall to a median 0.22 (high T) and 0.094 (low T) of the g-matching contour, on unchanged edges; the second-law analytic speed (xi=0) tracks them as well as the Gibbs analytic tracked the Gibbs numerics. Adiabatic speeds fall to about 0.1 of the T(0+)=0.1 MeV contour, between new edges that add a neutron-matter-stable band; the adiabatic panel now reaches 170 MeV, where the direct-udd edge meets the 1 n0 axis at 160.11 MeV (a model statement: nucleons-only hadronic side).
status: current
updated: 2026-12-19
tags: [methods, contour, closure, entropy, isothermal, adiabatic, second-law]
---

# Second-law contours (2026-12-16)

Both numerical contours were recomputed with the interface second law $J_S^x(0^-)\le J_S^x(0^+)$ taken at equality. Equality gives the fastest allowed front. The physics is in [[interface-second-law]] and [[entropy-flux-interface-closure]].
The manuscript figures were redrawn from these payloads on 2026-12-19 ([[second-law-manuscript-figures]]). Physics, meshes and acceptance follow the published figures: [[isothermal-contours-polar-and-row-meshes]] and [[nonrelativistic-adiabatic-contour]].

| closure | fourth interface condition | `interface_closure` |
|---|---|---|
| isothermal, affinity ceiling | $\mu_n(0^-)=\mu_B(0^+)+\mu_K(0^+)$ | `solve_front_isothermal_slow(..., interface_closure="second_law")` |
| adiabatic, entropy-flux continuity | $(h/n_B-\mu_B-\mu_K)/T\,\vert_{0^+}=s/n_B\,\vert_{0^-}$ | `solve_front_adiabatic_slow(..., interface_closure="second_law")` |

⚠ Since [v4.11.0] (2026-12-18) `"second_law"` is the **default** of both numerical APIs and of `analytic_velocity_isothermal_slow`. A call that leaves the interface free gets the second law; one that fixes it (explicit `a_0plus` or `T_0plus`) resolves to the legacy `"gibbs"`/`"prescribed"` and is unchanged. Published Gibbs results need `interface_closure="gibbs"` (the 26-10-27 pipeline, `matched_boundary_profiles.py` and the tests pin it). The second law needs `NM_type="PNM"`. Every slow result reports `entropy_flux_jump_per_baryon`. API details: [[slow-front-solvers]], [[analytic-slow-front-solvers]].

## Isothermal

- **Edges unchanged.** The affinity and Gibbs residuals coincide at $a\to0$ and $a\to1$. Recomputed edges match 26-10-27 to $1.5\times10^{-11}$ on the polar rays and $6\times10^{-13}$ on the rows, so the 26-10-27 meshes are reused as they are.
- **Coverage.** High $T$: 2291 of 2291 points accepted (the $g$-matching run left 9 unresolved). Low $T$: 1396 of 1400 accepted after the 2026-12-18 recovery (below). The 4 left are $f=0.9999$ at $T(0^-)=0.010$–$0.017$ MeV, rows 0–3. All speeds there are above $2\times10^6$ m/s, beyond the top drawn level ($10^6$), so no contour changes.
- **Speeds.** Over common accepted points, new/old has median 0.221 (10–90%: 0.070–0.386, maximum 0.475) at high $T$. At low $T$ the median is 0.094 (10–90%: 0.0023–0.25, minimum $1.7\times10^{-4}$). The cut is deepest next to the inner edge at low $T$, where $a(0^+)\to0$ and the affinity root sits far below the Gibbs one.
- **Checks.** Every accepted point has $|\Delta J_S/j_B|\le1.9\times10^{-8}$ (the recovered $(0,33)$ sets the maximum). Points read off four drawn contours solve directly to within 0.16% of their level. Tight tolerances change speeds by $\le6\times10^{-9}$ at 9 of 10 spot points; the extreme corner $(5.293n_0, 0.01\,\mathrm{MeV})$ did not converge at the tight setting.

## Isothermal analytic speed with the second-law ceiling (2026-12-18)

`analytic_velocity_isothermal_slow(..., interface_closure="second_law")` on the same polar and row meshes (`_iso_common.ANALYTIC`), run on jshaopc (runs 20261218-152951-q7k7, -153426-ymwy, -160018-8ypx).
Payloads: `new_paper_calculations/26-12-16/isothermal/{highT,lowT}/isothermal-*-analytic.npy` (stored at $\xi=-0.85$ with $I_2$, $\lambda_n$, $y_K(0^+)$, so any $\xi$ is an exact rescale). Figures at $\xi=0$: `26-12-18.ipynb`, built by `new_paper_calculations/26-12-18/build_notebook.py`, exported to `local_analysis_results/26-12-18/`.
- **Coverage.** 2291/2291 (high $T$) and 1400/1400 (low $T$) accepted. $|\Delta J_S/j_B|\le1.5\times10^{-9}$; ceiling residual $\le6\times10^{-11}$ MeV.
- **Same interface as the numerics.** Analytic and numerical second-law $y_K(0^+)$ agree to $3.3\times10^{-9}$ at every common point.
- **Leading order.** Where $Y_K^{\rm iso,Gibbs}<0.3$, $Y_K^{\rm iso,SL}/[(Y_K^{\rm iso,Gibbs})^2/2]$ has median 1.007 (high $T$) and 1.001 (low $T$), maximum 1.032 ([[isothermal-maximum-speed]]).
- **Analytic second law / analytic Gibbs** speed: median 0.227 (10–90%: 0.070–0.40) at high $T$, 0.126 (0.0027–0.32, minimum $1.7\times10^{-4}$) at low $T$; close to the numerical cut (0.221, 0.094 above).

Analytic/numerical speed ratio at $\xi=0$, over common accepted points:

| panel | second law: median (10–90%; range) | Gibbs: median (10–90%; range) |
|---|---|---|
| high $T$ (8–100 MeV) | 1.37 (1.05–1.71; 0.50–2.56) | 1.35 (0.94–1.91; 0.49–2.60) |
| low $T$ (0.01–10 MeV) | 1.01 (0.51–1.13; 0.44–1.20) | 0.87 (0.47–1.10; 0.42–1.20) |

So the closed-form estimate is as good under the second law as it was under Gibbs. It is about 1 below 10 MeV and overestimates by 1.4–2.6 above it, rising toward the $udd$ edge near 100 MeV.
Not done: the $\xi$ fits ([[isothermal-xi-fit]]) and the A4 analytic grid are still Gibbs-only. The manuscript figures use these payloads since 2026-12-19 ([[second-law-manuscript-figures]]).

The adiabatic counterpart is [[adiabatic-second-law-analytic-speed]] (v4.12.0, 2026-12-19). There, closed-form analytic/numerical at $\xi=0$ has median 1.35 and semi-analytic/numerical median 0.993 on the 690 points; $\xi_{\rm eff}\approx0$ away from the $udd$ edge.

## Adiabatic

- **Mesh.** The 26-10-24 polar transform and 30 angles. The 18 published fractions plus 0.005 (inner) and 0.93, 0.97, 0.99, 0.997 (the steep rise as $a(0^+)\to1$) run between the new edges of each ray.
- **Edges.** Each edge is a separate bisection of the outcome along the ray, on 30 mesh rays and 91 dense rays.
  - The blue edge is $T(\infty)=0$: 60.4 MeV at $1n_0$.
  - The inner edge is $s/n_B(\infty)=s/n_B(0^-)$: 88.2 MeV at $1n_0$. On the $T=0$ axis it coincides with the blue edge at $3.0n_0$.
  - The outer edge is $udd$ matter on the adiabat reaching $J_S=s/n_B(0^-)$. It sits at $5.298n_0$ on the $T=0$ axis and meets the $1n_0$ axis at 160.11 MeV (extension below).
  - The neutron-matter-stable band between blue and inner is present on 29 of 30 rays.
  - The edges reproduce all 4641 outcomes of the 2026-12-15 grid (802 no endpoint, 224 NM stable, 2752 front, 863 direct).
- **Coverage.** All 690 points accepted on the 170 MeV panel (628 on the original 125 MeV panel). The five $f\ge0.99$ failures on rays 0–4 were recovered on 2026-12-18 (below).
- **Speeds.** From 0.32 m/s to $2.5\times10^4$ m/s, with $T(0^+)$ of 4.2–65.4 MeV and $a(0^+)$ of 0.0027–0.998. Against the published $T(0^+)=0.1$ MeV contour, interpolated at the 439 new points inside its domain, new/old has median 0.081 (10–90%: 0.012–0.17, maximum 0.20). The example $3.5n_0$, 10 MeV gives 31.07 m/s.
- **Checks.**
  - Every accepted point has $|\Delta J_S/j_B|\le7.5\times10^{-10}$, and $J_S$ is nondecreasing along all 623 saved profiles.
  - All 48 points above 1000 m/s are verified at tight tolerance (2026-12-18). Each is re-solved from its own solution at `tol_bvp` $10^{-5}\to10^{-8}$, then on a 4000-node starting mesh. Speeds move by at most $4.1\times10^{-8}$. `tol_bvp` reached: $10^{-8}$ at 20 points, $10^{-7}$ at 20, $10^{-6}$ at 7, and $10^{-5}$ at $(1,22)$, 15584 m/s. Past that, the direct physical validation fails on its $10^{-7}$ residual bound even with `path_rtol` $10^{-8}$.
  - ⚠ The earlier "tight solve fails past $a(0^+)\approx0.92$–$0.98$" came from continuing *outward along a ray* at tight tolerance. Seeding the tight solve from the point's own production solution works at every point.
- The 5000 m/s contour is back in the figure (2026-12-18). It is one segment from $T=0$ to about 35 MeV and ends where the $f=0.997$ speeds fall below 5000 m/s, the same mesh limit that ends 2000 m/s near 85 MeV.

## Extension to 170 MeV (2026-12-18)

The first run searched edges only up to 160 MeV, and the outer edge meets the $1n_0$ axis at $T(0^-)=160.11$ MeV, so the 90° ray never found it. `adiabatic/extend_highT.py` (jshaopc, 14 min) raised the search window to 200 MeV and the panel to 170 MeV, with the mesh rule unchanged.
- **Edges.** Rays 0–28 reproduce the old edges to $\le1.9\times10^{-10}$ in $\rho$, so their old edge values and 616 points are reused bitwise. Ray 29 moves from the window value to 160.109 MeV. Above the edge, $1n_0$ stays direct $udd$ to at least 220 MeV.
- **New points: 74 of 74 accepted.** These are the 51 points on rays 21–28 above 125 MeV plus all 23 on ray 29. Speeds run 0.52–1048 m/s, with $T(0^+)$ 42–65 MeV and $a(0^+)\le0.985$. Only $(22,22)$ needed the $a(0^+)$ ladder.
- **Checks.**
  - Each extended ray first re-solved its last reused point without continuation, reproducing the stored speed to $\le1.3\times10^{-9}$.
  - New points have $|\Delta J_S/j_B|\le5\times10^{-11}$, and $J_S$ is nondecreasing on every new profile (minimum step $-4\times10^{-15}$, round-off).
  - The one new point above 1000 m/s, $(21,22)$ at 1048 m/s, reached `tol_bvp` $10^{-8}$ with a speed change of $1.4\times10^{-12}$.
  - The outer edge separates `interior` from `direct_udd` at $\rho(1\pm10^{-6})$ on the dense rays at 88°, 89° and 90°.
  - Six points read off the drawn 100, 200 and 500 m/s contours between 128 and 159 MeV solve directly within 0.10% of their level.
- ⚠ **Model caveat above about 150 MeV.** The hadronic side is QMC-RMF3 neutron matter with nucleons and antinucleons only: no pions, $\Delta$s or hyperons. At 160 MeV and $\mu_B\approx665$ MeV ($1n_0$) that is at or past the QCD crossover, where a hadron gas carries much more entropy. So where the $udd$ region meets the $1n_0$ axis is a property of this model (QMC-RMF3 PNM with the massless bag, $B^{1/4}=189.16$ MeV), not of QCD.
- **Upstream branch is safe there.** At 1–2 $n_0$ and 100–220 MeV the PNM equations have a second root with $\sigma\approx175$ MeV. It has negative pressure and $f/n_B$ higher by 1500–2900 MeV, so the lowest-$f$ rule in `_validated_pnm_state_from_nB` picks the physical branch ($\sigma=25$–45 MeV) at every state checked. $M^*$ does not collapse thermally up to 220 MeV.
- Figures: the speed contour and the $T(0^+)$ map run to 170 MeV, with $T(0^+)$ levels to 70 MeV. The comparison with $T(0^+)=0.1$ MeV stays at 125 MeV, where the old contour ends. The previous payload is `adiabatic-second-law-T125.npy`, and the replaced ray-29 profiles are in `profiles-T125/`.

## Recovery of the failures (2026-12-18)

Scripts `adiabatic/recover_and_verify.py` and `isothermal/lowT/recover_failures.py` ran on jshaopc, with one process per ray or row and a checkpoint after each point. `merge_recovery.py` folds them into the payloads.
- **Adiabatic, 5 of 5 recovered.**
  - Method: continuation from the accepted ray neighbour, then an adaptive prescribed-$a(0^+)$ ladder uniform in $\log(1-a)$ (16 initial steps, a failed step halves the step) on `n_mesh=1000`, `max_nodes=400000`. Each step and the final solve also walk the `path_rtol` ladder.
  - Results: $(0,21)$ 7990, $(0,22)$ 25394, $(1,22)$ 15584, $(3,22)$ 8455, $(4,22)$ 6777 m/s.
  - The old fixed 8-step ladder failed at $(0,21)$. $(0,22)$ also needed `path_rtol` $2\times10^{-7}$ ("EOS/diffusion table did not converge" above $a\approx0.9981$).
- **Isothermal, 3 of 7 recovered**: $(0,33)$ $4.473\times10^6$, $(1,33)$ $3.854\times10^6$, $(6,34)$ $2.367\times10^6$ m/s, by the same ladder with prescribed $a(0^+)$.
  - ⚠ **Node wall.** At $T(0^-)\le0.017$ MeV collocation needs about $4\times$ the nodes for each 7% drop in $1-a(0^+)$: 93k nodes at 0.99814, 394k at 0.99828. It passes `max_nodes=400000` near $a(0^+)=0.9983$, below the $f=0.9999$ target of 0.99864. Ladder steps must keep the adapted mesh (`initial_guess_mode="auto"`). `"default"` interpolates onto 1000 nodes and fails at once.
  - The backward-shooting fallback at `path_rtol` $2\times10^{-7}$–$10^{-8}$ gives speeds consistent to about $10^{-5}$ for the 4 left: $(0,34)$ $5.79\times10^6$, $(1,34)$ $4.99\times10^6$, $(2,34)$ $4.30\times10^6$, $(3,34)$ $3.70\times10^6$ m/s. None passes the $10^{-6}$ shot-flux self-check or the monotone-path check, so they stay unresolved.
- ⚠ **An address-space cap breaks SuperLU.** `RLIMIT_AS` = 3.5 GB per process made `splu` fail ("malloc fails for local dworkptr") at the outermost points on rays 0 and 4. Without the cap, peak RSS was about 2 GB.

## Traps

- ⚠ **Dead pool workers deadlock `multiprocessing.Pool`.** A worker killed by the OOM killer (a 400k-node BVP at $f=0.997$) loses its task, and `imap_unordered` then waits forever. The first jshaopc run sat idle for 6 h this way. The runner now uses one process per ray, checkpoints after each point and resumes after a death. A killed point is recorded as `worker_died`.
- ⚠ **The neutron-matter-stable band can be thinner than the coarse edge scan.** It exists on every $T>0$ ray, because $s/n_B(\infty)\to0$ at the blue edge. Bisecting a coarse `no_endpoint`→`interior` pair converges to the blue edge, not the inner one. Each edge is now a separate bisection of "outcome rank $\ge k$".
- ⚠ **Two PNM seeds can agree on an off-branch root.** At $4.359n_0$, 45.645 MeV, seeds agreed on $\sigma=195$ MeV against the physical 77.7 MeV. That faked a `direct_udd` sample in mid-interior and bent one dense edge ray. `_validated_pnm_state_from_nB` now keeps scanning when an earlier unconfirmed candidate has lower $f=\mu_Bn_B-P$, and returns the lowest-$f$ agreed branch. None of the 3684 isothermal or the adiabatic mesh upstream states changed.
- `_Timeout` must subclass `BaseException`, or `except Exception` inside the solver swallows the alarm.

## Files

- `new_paper_calculations/26-12-16/isothermal/`: copy of the 26-10-27 pipeline with `NUMERICAL["interface_closure"]="second_law"`. Payloads are `{highT,lowT}/isothermal-*-numerical.npy`; the old caches are kept as `*-26-10-27.*`.
- `new_paper_calculations/26-12-16/adiabatic/run_adiabatic_second_law.py`, giving `adiabatic-second-law.npy`, `profiles/` and `rays/`. The extension script is `extend_highT.py`, with outputs in `extension/` (`plan.pkl`, `rays/`, edge cache).
- `26-12-16.ipynb` (root) with helpers in `new_paper_calculations/26-12-16/second_law_plot.py`, written by `build_notebook.py`. Figures go to `local_analysis_results/26-12-16/`.
- Recovery: `adiabatic/recover_and_verify.py` (`recovery/`, `recovery-rays-0-4/`), `isothermal/lowT/recover_failures.py` (`recovery*/`), `merge_recovery.py`. Payload fields: `tight_verification` (adiabatic), `repairs` (isothermal).
- Tests: `tests/test_phase_velocity_second_law.py` (numerical closures, defaults and their resolution, and the analytic second-law ceiling).
