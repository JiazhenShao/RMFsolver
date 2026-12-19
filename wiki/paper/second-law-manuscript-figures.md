---
summary: Both sets of manuscript contour PDFs are kept side by side (owner, 2026-12-19) — the Gibbs/T(0+) figures under their original names and the second-law figures under *-second-law.pdf names, drawn by copies of the Gibbs cells in All_Plots_new.ipynb with only the data, the 26-12-16 contour levels, a 170 MeV adiabatic axis and a few label positions changed; Main.tex picks the set; in the second-law Fig. 9 the closed-form dashed curves stop at the model's own edges (no 2000 or 5000 m/s, 1000 only a stub).
status: current
updated: 2026-12-19
tags: [paper, figures, contour, second-law, isothermal, adiabatic]
---

# Second-law manuscript contour figures (2026-12-19)

Both sets of manuscript contour PDFs are kept in `Latex_writting/Hydrodynamical combustion/Plots/` (owner, 2026-12-19, after a collaborator offered either keeping the Gibbs/$T(0^+)$ figures with added entropy-flux sentences or switching fully to the second law).
The Gibbs cells of `All_Plots_new.ipynb` write the original file names; the `second-law-*` cells at the end of the notebook write the same names with `-second-law` appended, for both the manuscript PDF and the copies in `local_analysis_results/All_Plots_new/`.
Each second-law cell is a copy of its Gibbs-closure cell with the data swapped, in the style of [[manuscript-figure-standard]], and shows the contours of [[second-law-contours]].
`Main.tex` chooses which set it includes; the agents do not edit it.

| Gibbs PDF (original name) | second-law PDF | Gibbs cell | second-law cell |
|---|---|---|---|
| `isothermal-numerical-contour.pdf` | `isothermal-numerical-contour-second-law.pdf` | `bfa6f5cf` | `second-law-isothermal-linear` |
| `isothermal-numerical-contour-logT.pdf` | `isothermal-numerical-contour-logT-second-law.pdf` | `0c19e2fb` | `second-law-isothermal-logT` |
| `Numerical-contour.pdf` (Fig. 7) | `Numerical-contour-second-law.pdf` | `a1d69a14` | `second-law-adiabatic-contour` |
| `isothermal-analytic-numerical-logT.pdf` (Fig. 8) | `isothermal-analytic-numerical-logT-second-law.pdf` | `32bca296` | `second-law-isothermal-compare-logT` |
| `isothermal-analytic-numerical-linear.pdf` (Fig. 8) | `isothermal-analytic-numerical-linear-second-law.pdf` | `6c71188a` | `second-law-isothermal-compare-linear` |
| `Contour-diff-meth-0.1(-band).pdf` (Fig. 9) | `Contour-diff-meth-0.1(-band)-second-law.pdf` | `t0plus0p1-three-method` | `second-law-adiabatic-compare` |

The local copies follow the same rule: `T0plus0p1-nonrelativistic-contour`, `isothermal-numerical-contour(-logT)`, `isothermal-analytic-numerical-{linear,logT}` and `T0plus0p1-three-method-comparison` (`.pdf`/`.png`) are Gibbs, and their `-second-law` twins are second law.

- ⚠ **Gibbs Fig. 9 is the 2026-12-03 version.** The Gibbs `Contour-diff-meth-0.1(-band).pdf` and `T0plus0p1-three-method-comparison.{pdf,png}` are the owner's uncommitted 2026-12-03 files (no $y_K(0^+)=1$ saturation line, legend "Analytical, $T(0^+)=0$" without $\xi$), not the 2026-11-29 commit `5b25d16d`, which still has both. They were overwritten once on 2026-12-19 and recovered byte-exactly from Orca checkpoint commit `bd5adc1e`; the working-tree Gibbs cell (`ANALYTICAL_SATURATION_SHOW = False`) draws this version.
- The temporary `gibbs-backup-2026-12-19/` folder and a stray `adiabatic-numerical-contour.pdf` (a byte copy of the second-law Fig. 7, included nowhere) were removed.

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

- **Gibbs cells reproduce the old figures.** Rerun on the old data, the six Gibbs cells reproduce the five Gibbs PDFs with zero differing pixels. The sixth, Fig. 9: its committed cell reproduces both committed Fig. 9 PDFs with zero differing pixels; the working-tree cell differs only by the owner's 2026-12-03 edits (no saturation line, no $\xi$ in the legend).
- **Side-by-side PNGs.** Old beside new for every figure: `local_analysis_results/26-12-19/second-law-figures/side-by-side/`.
- **No label collisions.** The label boxes were checked automatically for overlaps and frame crossings, then by eye.

## Traps

- ⚠ **Stale source hashes.** `highT/boundary-curves.npz` and the $\xi$ caches carry a hash of `phase_velocity.py` from before v4.10. `build_boundary_curves.load` and `_iso_xi.retune` therefore refuse them. The cells read the curves directly and call `retune(..., check_source=False)`. The curves depend only on the static EoS and equal the 2026-10-27 ones to $10^{-9}$.
- ⚠ **Fingerprint mismatch.** The analytic high-$T$ payload has a different mesh fingerprint from the numerical one. The ray edges were rebuilt on another machine, but the points agree to $2\times10^{-10}$ in $x$ and $3.5\times10^{-8}$ MeV in $T$, so the loader compares points instead.

## Fig. 9: closed-form analytic versus numerical (2026-12-19)

- **Dashed data.** The dashed curves are the v4.12.0 closed-form speed at $\xi=0$, `new_paper_calculations/26-12-19/adiabatic/adiabatic-second-law-analytic.npy` (owner's choice over the full-EoS `-semi` payload). It is evaluated on the 690 numerical mesh points and drawn with the same polar pipeline as the solid curves.
- **Where the model has no front.** The closed-form model has a front at 563 of the 690 points. Its own direct-$udd$ edge lies at $5.06n_0$ at $T=0$ and 154.9 MeV at $n_0$, inside the numerical edge ($5.30n_0$, 160.1 MeV). Its points beyond that edge (120) and 7 neutron-matter-stable points stay holes, and nothing is extrapolated.
- **How it looks.**
  - Dashed 10, 50, 100 and 200 m/s cross the whole panel, at lower density than the solid curves (the closed form is faster).
  - Dashed 500 m/s runs only from $T=0$ to 84 MeV ($x$ 4.12–4.81).
  - Dashed 1000 m/s is a stub at $4.97n_0$, $T\le7.5$ MeV.
  - There is no dashed 2000 or 5000 m/s: the closed-form maximum on the mesh is 1108 m/s.
  - Dashed 1 m/s breaks between 71 and 81 MeV, where the model's neutron-matter-stable points sit.
- **Labels.** As in the second-law Fig. 7 cell. Against the old Fig. 9, 1000 m/s moved from 75 to 100 MeV, 2000 from 100 to 84, 5000 from 95 to 30, and the "Direct conversion" text from $(4.35n_0, 112.2)$ to $(4.44n_0, 132)$ MeV. The comparison bands stay off, as before.
