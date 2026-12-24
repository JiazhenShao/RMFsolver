# RMFsolver

RMFsolver is a scientific Python package for relativistic mean-field (RMF) calculations of dense matter relevant to neutron stars. It solves RMF equations for hadronic matter, computes thermodynamic quantities and equations of state, evaluates neutron-star structure from tabulated EOS input, and analyzes hadron-to-quark phase-transition quantities — in particular phase-boundary and conversion-front velocity observables.

This repository holds three things: the package itself under `RMFsolver/`, the scripts and data that reproduce our paper under `paper/`, and the research knowledge base under `wiki/`. The other top-level folders and notebooks are working material and are not needed to use the package or reproduce the paper.

## Installation

Requires Python 3.12. The clone takes about 1 GB on disk because of the working notebooks; `--depth 1` skips their history.

```bash
git clone --depth 1 https://github.com/JiazhenShao/RMFsolver.git
cd RMFsolver
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-paper.txt    # exact versions used for the paper
pip install -e .
```

`requirements.txt` lists the same packages without versions, if you only want to use the package.

## Reproducing the paper

The scripts in `paper/` reproduce every figure and every number we computed in the arXiv v1 version of *Quark Matter Phase Boundary Propagation in Neutron Star Mergers* (M. G. Alford et al., 2026). Run them from the repository root:

```bash
python paper/make_figures.py      # all figures, about 10 seconds
python paper/quoted_numbers.py    # all quoted numbers, a few seconds
python paper/scan.py              # recompute a few scan points, under a minute
```

Figures are written to `paper/output/`. The arXiv v1 PDFs are in `paper/published/` under the same file names, for comparison.

| Paper | Command | Output in `paper/output/` | Computed from |
|---|---|---|---|
| Fig. 1 | `make_figures.py` | `pressure_mu_pos.pdf` | Nothing: a hand-drawn schematic, shipped as a PDF and copied |
| Fig. 2 | `make_figures.py` | `boundary_illustration.pdf` | `fig2_boundary_illustration.tex`; needs `pdflatex` with TikZ (skip with `--skip-tex`) |
| Fig. 3 | `fig3_isothermal_trajectory.py` | `isothermal_muB_muK_plane.pdf` | Solved on the spot; prints $y_K(0^+)=0.1461$ |
| Fig. 4 | `fig4_adiabatic_trajectory.py` | `adiabatic_T_a_plane.pdf` | Solved on the spot; prints $T(\infty)=32.085$ MeV |
| Fig. 5 | `fig5_adiabatic_profile.py` | `example_profile_adb.pdf` | Solved on the spot; prints $u(0^-)=189.389$ m/s |
| Fig. 6 | `fig6_isothermal_numerical.py` | `isothermal_numerical_contour.pdf` | Scan tables in `paper/data/` |
| Fig. 7 | `fig7_adiabatic_numerical.py` | `adiabatic_numerical_contour.pdf` | Scan tables in `paper/data/` |
| Fig. 8 | `fig8_isothermal_comparison.py` | `isothermal_num_ana_comparison.pdf` | Scan tables in `paper/data/` |
| Fig. 9 | `fig9_adiabatic_comparison.py` | `adiabatic_num_ana_comparison.pdf` | Scan tables in `paper/data/` |
| Numbers in the text | `quoted_numbers.py` | printed table: paper value, value computed here, equation or section | Solved on the spot |

With the pinned versions, the curves in all figures match the published PDFs. In Figs. 6-9 some contour labels, and the gaps in the lines around them, are shifted by less than a pixel.

`quoted_numbers.py` agrees with every printed value to the rounding used in the paper, with one exception: Eq. (26) prints $L_{\rm far}=430$ nm, while the formula in its first line gives 406 nm. Observational and literature values that the paper cites, such as the postmerger frequency of 2.5 kHz, are inputs and are not recomputed.

### Recomputing the scans

Figs. 6-9 are drawn from saved tables of front speeds over upstream density and temperature. `paper/scan.py` recomputes the points in those tables and prints the largest difference from the saved values:

```bash
python paper/scan.py --points 20 --workers 8                      # larger sample of every table
python paper/scan.py --all --table adiabatic_numerical --workers 8 # every point of one table
python paper/make_figures.py --data paper/output/scan              # figures from your own full scan
```

The last command needs all five tables, that is, `python paper/scan.py --all`. We checked this script on samples of every table but have not re-run it in full. The original scans took about 5 minutes (adiabatic numerical), 20 minutes (adiabatic analytic), 1 hour (isothermal above 10 MeV) and 5 to 6 hours (isothermal below 10 MeV) on 4 to 8 processes. In our samples, speeds agree with the tables to better than $10^{-5}$ and the positions of contours and region edges to better than $10^{-3}$. The script reports `CHECK` for a difference above $2\times10^{-3}$. Points that failed in the original scan, all close to the direct-conversion edge, are left empty in the tables.

### Settings that differ from the package defaults

The paper uses chemical-potential matching at the isothermal interface (`interface_closure="gibbs"`) and a prescribed interface temperature $T(0^+)=0.1$ MeV for the adiabatic front (`interface_closure="prescribed", T_0plus=0.1`). The package default is now `"second_law"`, a stricter condition that gives lower speeds, so pass these options explicitly to get the paper's numbers. The scripts in `paper/` do. For example, the adiabatic front of Fig. 5:

```python
from RMFsolver import constants, phase_velocity

n0 = 0.16 * constants.MeV_fm**3          # MeV^3
front = phase_velocity.solve_front_adiabatic_slow(
    10.0, 3.5 * n0, 189.1565957288247,   # T(0-) [MeV], n_B(0-), bag constant^(1/4) [MeV]
    T_0plus=0.1, interface_closure="prescribed", tol_bvp=1e-5)
print(front["u_0minus"] * constants.c_SI)   # 189.389 m/s
```

## Quick example

```python
from RMFsolver import RMFparameter, Solver, constants

params = RMFparameter.paraQMCRMF3
n0 = params[10]

pressure = Solver.RMFpressurePNM(n0, "nB", 0.0, params) / constants.MeV_fm**3
energy_density = Solver.RMFedensPNM(n0, "nB", 0.0, params) / constants.MeV_fm**3

print(f"P(n0) = {pressure:.3f} MeV/fm^3")
print(f"epsilon(n0) = {energy_density:.3f} MeV/fm^3")
```

## Package structure

| File | Role |
|------|------|
| `Solver.py` | Core RMF solvers and thermodynamic routines: beta-equilibrated matter, pure neutron matter (PNM), symmetric nuclear matter (SYM). |
| `phase_velocity.py` | Phase-transition front calculations: isothermal and adiabatic front solvers (`solve_front_isothermal_slow`, `solve_front_adiabatic_slow`), their analytic approximations (`analytic_velocity_*_slow`), and older bounds and solvers. |
| `SQMsolver.py` | Strange- and quark-matter thermodynamics, including finite-temperature quark-matter EOS. |
| `tov.py` | TOV solver for neutron-star structure from a tabulated EOS. Pass `add_crust=False`: the crust table it reads by default is not in this repository. |
| `constants.py` | Physical constants and unit conversions. |
| `RMFparameter.py` | Built-in RMF parameter sets (`paraQMCRMF3` is the default used throughout). |
| `TM1ecrust+BPS.table` | Crust EOS table, for your own use; `tov.py` does not read it. |

## Conventions

- All thermodynamic quantities are in natural MeV/fm units unless stated otherwise; `constants.MeV_fm = 197.327 MeV·fm` is the key conversion.
- Endpoints across the conversion front use location-based names: `_0minus` (nuclear side), `_0plus` (just inside the quark side), `_inf` (downstream asymptote). In formulas these are written `X(0^-)`, `X(0^+)`, `X(\infty)`.
- Quark densities: `P_f`, `E_f`, `n_B` are single-species helpers with spin included and color excluded, while `n_u`, `n_d`, `n_s` include the color factor.

## `wiki/` — research knowledge base

`wiki/` is a standalone [Obsidian](https://obsidian.md) vault recording the durable conclusions behind the code: the physics, solver behavior, numerical methodology, and known issues. It is written for retrieval rather than reading front to back — start at [`wiki/index.md`](wiki/index.md), which lists every page with a one-line summary. `wiki/SCHEMA.md` defines the page format.

Live code is authoritative for current behavior; the wiki is authoritative for conclusions, reversals, and history.

## Scope and limitations

- This is a research code, not a full astrophysical simulation framework, and not a turnkey inference pipeline.
- The microphysics is simplified and model-dependent relative to production EOS pipelines.
- Phase-transition results should be interpreted within the assumptions of the chosen RMF and quark-matter descriptions.

## Citation

If you use the front solvers, please cite the paper above. Otherwise cite the relevant literature for the RMF model or method you apply, or contact the author for project-specific citation guidance.
