---
summary: Since 2026-12-19 the manuscript contour PDFs (isothermal numerical linear/log T, Fig. 7 adiabatic, Fig. 8 isothermal analytic vs numerical) are second-law figures drawn by copies of the Gibbs cells in All_Plots_new.ipynb with only the data, the 26-12-16 contour levels, a 170 MeV adiabatic axis and a few label positions changed; Fig. 9 still waits for the v4.12.0 adiabatic analytic payload.
status: current
updated: 2026-12-19
tags: [paper, figures, contour, second-law, isothermal, adiabatic]
---

# Second-law manuscript contour figures (2026-12-19)

The manuscript contour PDFs under `Latex_writting/Hydrodynamical combustion/Plots/` now show the second-law contours of [[second-law-contours]].
They come from the `second-law-*` cells at the end of `All_Plots_new.ipynb`. Each figure cell is a copy of its Gibbs-closure cell with the data swapped, in the style of [[manuscript-figure-standard]].
The Gibbs cells still exist, but now write their manuscript PDFs to `gibbs-backup-2026-12-19/`. The pre-change PDFs are saved there too.

| PDF | Gibbs cell | second-law cell |
|---|---|---|
| `isothermal-numerical-contour.pdf` | `bfa6f5cf` | `second-law-isothermal-linear` |
| `isothermal-numerical-contour-logT.pdf` | `0c19e2fb` | `second-law-isothermal-logT` |
| `Numerical-contour.pdf` (Fig. 7) | `a1d69a14` | `second-law-adiabatic-contour` |
| `isothermal-analytic-numerical-logT.pdf` (Fig. 8) | `32bca296` | `second-law-isothermal-compare-logT` |
| `isothermal-analytic-numerical-linear.pdf` (Fig. 8) | `6c71188a` | `second-law-isothermal-compare-linear` |
| `Contour-diff-meth-0.1(-band).pdf` (Fig. 9) | `t0plus0p1-three-method` | pending |

## What differs from the Gibbs figures (owner, 2026-12-19)

- **Levels.** The levels of `26-12-16.ipynb`: 1, 10, 50, 100, 200, 500, 1000, 2000 and 5000 m/s in linear $T$; 1, 10, 100, 300 m/s and 1k to 1M m/s in log $T$. The colours of the old levels are unchanged.
- **Adiabatic axis.** $T$ runs to 170 MeV (ticks every 40 MeV), because the direct-$udd$ edge meets $n_B=n_0$ at 160.11 MeV.
- **Adiabatic regions.** The thin neutron-matter-stable band between the $T(\infty)=0$ and $s/n_B(\infty)=s/n_B(0^-)$ edges is shaded with the region below it, under the single label "Quark matter not favored". The inner shading therefore ends at the $s/n_B$ edge (88 MeV at $n_0$).
- **Fig. 7 star.** Still at $3.5n_0$, 10 MeV. Its $T(0^+)=0.1$ MeV check was dropped, because the second law fixes $T(0^+)$.
- **Legends.** The method legends read "Numerical" and "Analytical".
- **Contours.** The adiabatic contours are drawn from the polar mesh with the isothermal display pipeline (PCHIP along each ray between accepted points). The 5000 m/s contour is now on the main mesh.
- **Labels moved.** Only labels that collided or ran off their contour moved:
  - Fig. 7: 1000 m/s from 75 to 100 MeV, 2000 from 100 to 84, 5000 from 95 to 30.
  - Fig. 7: the "Direct conversion" text moved from $(4.34n_0, 112.3)$ to $(4.44n_0, 132)$ MeV, the nearest spot clear inside the larger $udd$ region.
  - Linear isothermal pair: 2000 m/s from 8 to 15 MeV, 5000 from 4 to 5.
  - Log-$T$ pair: 100k and 300k swapped heights, so 100k is now at 0.02 MeV and 300k at 0.04 MeV.
  - New levels: 1 and 10 m/s follow `26-12-16.ipynb`, except the Fig. 7 1 m/s label, which is at 30 MeV instead of 6 MeV.

## Checks

- **Gibbs cells reproduce the old figures.** Rerun on the old data, the six Gibbs cells reproduce five backup PDFs with zero differing pixels. The sixth, Fig. 9, differs from git HEAD only by the owner's 2026-12-03 edits (no saturation line, no $\xi$ in the legend).
- **Side-by-side PNGs.** Old beside new for every figure: `local_analysis_results/26-12-19/second-law-figures/side-by-side/`.
- **No label collisions.** The label boxes were checked automatically for overlaps and frame crossings, then by eye.

## Traps

- ⚠ **Stale source hashes.** `highT/boundary-curves.npz` and the $\xi$ caches carry a hash of `phase_velocity.py` from before v4.10. `build_boundary_curves.load` and `_iso_xi.retune` therefore refuse them. The cells read the curves directly and call `retune(..., check_source=False)`. The curves depend only on the static EoS and equal the 2026-10-27 ones to $10^{-9}$.
- ⚠ **Fingerprint mismatch.** The analytic high-$T$ payload has a different mesh fingerprint from the numerical one. The ray edges were rebuilt on another machine, but the points agree to $2\times10^{-10}$ in $x$ and $3.5\times10^{-8}$ MeV in $T$, so the loader compares points instead.

## Fig. 9 (pending)

Fig. 9 waits for the v4.12.0 payloads in `new_paper_calculations/26-12-19/adiabatic/` to be committed, together with a choice between the closed-form `adiabatic-second-law-analytic.npy` (563 of 690 points are fronts) and the full-EoS `adiabatic-second-law-semi.npy` (690 of 690). See [[adiabatic-second-law-analytic-speed]].
