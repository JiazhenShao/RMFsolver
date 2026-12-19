---
summary: In the quadratic model the adiabatic second-law interface is closed form (cold upstream gives y_K(0+) = (Y_K^adb)^2); at xi = 0 the closed form overestimates the numerical second-law speed by a median 1.35, while the semi-analytic speed on the exact interface matches it to a median 0.993, because xi_eff is near 0 except next to the udd edge.
status: current
updated: 2026-12-19
tags: [physics, analytic, adiabatic, second-law, closure, front-speed]
---

# Adiabatic analytic speed at the second-law interface

Since [v4.12.0] (2026-12-19) both adiabatic analytic APIs take `interface_closure`, as `solve_front_adiabatic_slow` already did. Omitting `T_0plus` gives the second law $J_S(0^+)=J_S(0^-)$ ([[entropy-flux-interface-closure]]). Passing `T_0plus` gives the legacy prescribed interface, with results bitwise unchanged within one SciPy build. API details are in [[analytic-slow-front-solvers]]. The numerical reference is in [[second-law-contours]].

## Closed form in the quadratic model

The full-analytic branch ([[analytic-front-speed]]) freezes $\mu_B$ and sets $\mu_K=2\mu_By_K/9$. The ellipse gives $T^2=2\mu_B^2(Y^2-y_K^2)/(81\pi^2)$, with $Y\equiv Y_K^{\rm adb}$. The retained heat relation is $h/n_B-\mu_B=9\pi^2T^2(\infty)/\mu_B=2\mu_BY^2/9$. For PNM, $y_K(0^-)=1$ and $\mu_n=\mu_B(0^-)$, and every $\mu_B$ then drops out:

$$
\frac{J_S(0^+)}{j_B}=\frac{h/n_B-\mu_B-\mu_K(0^+)}{T(0^+)}=\frac{\sqrt2\,\pi\,(Y^2-y_K(0^+))}{\sqrt{Y^2-y_K^2(0^+)}}=\frac{s}{n_B}(0^-).
$$

The root with $Y^2-y_K>0$ is

$$
y_K(0^+)=Y\,\frac{2\pi^2Y-\frac{s}{n_B}(0^-)\sqrt{2\pi^2(1-Y^2)+\left(\frac{s}{n_B}(0^-)\right)^2}}{2\pi^2+\left(\frac{s}{n_B}(0^-)\right)^2},\qquad
T(0^+)=\frac{\sqrt2\,\mu_B}{9\pi}\sqrt{Y^2-y_K^2(0^+)} .
$$

- **Cold upstream:** $y_K(0^+)=Y^2$ and $T(0^+)=\sqrt2\,\mu_BY\sqrt{1-Y^2}/(9\pi)$, about 27 MeV at $Y=0.53$. This is the adiabatic counterpart of the isothermal $Y_K^{\rm iso,SL}\simeq(Y_K^{\rm iso,Gibbs})^2/2$ ([[isothermal-maximum-speed]]).
- **Model edges:** there is no front once $s/n_B(0^-)\ge\sqrt2\,\pi Y$, the model's $s/n_B(\infty)$. For $Y>1$ the flux has its minimum $\sqrt2\,\pi\sqrt{Y^2-1}$ at $y_K=1$, so the model converts directly to $udd$ when that minimum is $\ge s/n_B(0^-)$.
- **Speed:** the general manuscript integral (eq. speed_modified) is unchanged and is evaluated at this $y_K(0^+)$ instead of the cold endpoint $y_K(0^+)=Y$. Its bracket is $z+z^2/6+\dots$ with $z=y_K^2(0^+)/Y^2$. For a cold upstream at small $Y$, the new speed is about $\sqrt{7/24}\,Y/\sqrt{1+Y}$ of the cold-endpoint speed at $\xi=0$.
- **Example** ($3.5n_0$, 10 MeV): the closed form gives $y_K(0^+)=0.2434$ and $T(0^+)=27.61$ MeV against the exact 0.2423 and 28.48 MeV. The speeds are 40.10 m/s (closed form), 31.01 m/s (semi-analytic) and 31.08 m/s (numerical).

The semi-analytic branch uses the full-EOS interface of the BVP through the shared helper `_adiabatic_second_law_path`, so it differs from the BVP only through $\xi$.

## Validation on the 690-point numerical contour

`new_paper_calculations/26-12-19/adiabatic/run_analytic_second_law.py` was run on the Mac with 4 processes (33 min; jshaopc was unreachable). Both methods are at $\xi=0$, with $I_2$, $\lambda_n$ and $y_K(0^+)$ stored so any $\xi$ is an exact rescale.

| quantity | median | 10–90% | range |
|---|---|---|---|
| closed-form $y_K(0^+)$ / exact | 1.00 | 0.93–1.07 | 0.15–1.12 |
| closed-form $T(0^+)$ / exact | 0.94 | 0.81–0.99 | 0.50–1.00 |
| analytic / numerical speed (563 points) | 1.35 | 1.20–1.74 | 0.19–2.16 |
| analytic at the exact $y_K(0^+)$ / numerical | 1.32 | 1.23–1.45 | 0.99–1.67 |
| semi-analytic / numerical (690 points) | 0.993 | 0.80–1.00 | 0.19–1.00 |
| $\xi_{\rm eff}$ from semi / numerical | $-0.03$ | $-0.39$ to $0$ | $-0.97$ to $0$ |

- **Semi-analytic interface:** it equals the numerical one to $8.6\times10^{-8}$ in $y_K(0^+)$ and $7\times10^{-8}$ MeV in $T(0^+)$. All 690 points have fronts, with $|\Delta J_S/j_B|\le7.5\times10^{-10}$.
- **Closed form, by bin of the numerical $y_K(0^+)$:** analytic/numerical has median 1.19 for $y_K<0.05$, 1.27 at 0.05–0.2, 1.33 at 0.2–0.4, 1.40 at 0.4–0.6, 1.56 at 0.6–0.8 and 1.95 at 0.8–0.9. The excess is mostly the $I_2$ model: Landau-only $D_K$ plus ellipse and rate approximations, +10–18% at $T(0^+)=0$ in [[adiabatic-analytic-error-budget]], and larger at the hot interface. The interface error matters only near the two edges.
- **Model edges:** 127 numerical fronts have no closed-form front, 120 of them past the model $udd$ edge and 7 inside its neutron-matter-stable band. The blue edge is identical. The model inner edge at $1n_0$ is 89.82 MeV against 88.20 MeV. The model outer edge is at $5.062n_0$ against $5.298n_0$ on the $T=0$ axis, and at 154.87 MeV against 160.11 MeV on the $1n_0$ axis. Next to the inner edge, $y_K(0^+)$ is a small difference, so analytic/numerical drops to 0.19 there.
- **$\xi$:** under the second law $\xi_{\rm eff}$ is near 0 for $y_K(0^+)\lesssim0.5$ (median $-0.04$ at 0.4–0.6). It falls to $-0.28$ at 0.8–0.9 and to $-0.97$ at $y_K(0^+)=0.998$. So $\xi=0$, the manuscript choice, fits the second-law adiabatic contour well, unlike the $T(0^+)=0.1$ MeV contour, where the measured $\xi$ approached $-1$ ([[adiabatic-xi-diagnostics]]). The semi/numerical deficit is confined to the strip next to the $udd$ edge (0.87 at 0.8–0.9).

## Files

- Payloads `new_paper_calculations/26-12-19/adiabatic/adiabatic-second-law-{analytic,semi}.npy`. The analytic one also holds the model `edges` and `dense_edges` (30 mesh rays and 91 dense rays, the 26-12-16 window and bisection). The per-ray checkpoints are in `rays/`.
- Notebook `26-12-19.ipynb` (builder `new_paper_calculations/26-12-19/build_notebook.py`). Its figures are in `local_analysis_results/26-12-19/`: `adiabatic-second-law-{analytic,semi}-numerical`, `-speed-ratio`, `-analytic-ratio-map`, `-interface-model-vs-exact` and `-xi-eff`, each as `.png` and `.pdf`.
- Golden v4.11 values: `new_paper_calculations/26-12-19/golden_v4_11.{py,json}`. Tests: `AdiabaticAnalyticSecondLawTests` in `tests/test_phase_velocity_second_law.py`.

## Open

- Whether the manuscript replaces the 82 m/s cold-endpoint formula with the second-law form; Main.tex is unchanged. The closed form gives the right shape (contours parallel to the numerics) but runs 1.2–2 times high. The semi-analytic speed at $\xi=0$ is nearly exact away from the $udd$ edge.
- Equality is still the fastest second-law-allowed (reversible) interface, an upper bound, not a prediction ([[entropy-flux-interface-closure]]).
