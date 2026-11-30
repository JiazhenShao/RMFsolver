---
summary: Figures 4-5 use the 3.5n0 adiabatic example at T(0+)=0.1 MeV as in the speed plots (MGA, 2026-11-09), giving a(0+)=0.51515 and 189.39 m/s; the cold nuclear 3n0 bag calibration and isothermal example are unchanged.
status: current
updated: 2026-11-10
tags: [methods, notebooks, figures, manuscript]
---

# Trajectory Figure Exports

`All_Plots_new.ipynb` uses solid red numerical profiles, dashed black reference curves, and matching fonts and endpoint markers for its two manuscript trajectories.
The adiabatic plot labels the reference curve "Analytic approximation", the red curve "Numerical solution", and the cold intercept `A_adb`.
Since 2026-10-30 (user) $A_{\rm adb}$ sits at the upper right of the open $T=0$ marker and the red star is labelled $a(0^+)$ instead of $x=0^+$: the old $A_{\rm adb}$ label stood beside the star's dotted projection and read as the star's $a$, although the star is at $a(0^+)=0.538$ and the intercept at $A_{\rm adb}=0.571$.
The isothermal reference is the full neutral constant-pressure isobar, not the quadratic approximation; its legend says "Quark-matter isobar".

The original isothermal plotting cell is retained.
The new code cell immediately below it has ID `isothermal-matching-trajectory-style`; it keeps the positive composition-imbalance branch and the upstream point, without the old flow arrows or curved crossing arrow.
Run this new cell last because both versions overwrite `Latex_writting/Hydrodynamical combustion/Plots/isothermal_muB_muK_plane.pdf`.
The adiabatic plot overwrites `T_a_constant_pressure.pdf` in the same directory.
Figure input labels use `U_bag^(1/4)` rather than `B^(1/4)`.

The isothermal calculation cell now saves `local_analysis_results/All_Plots_new/isothermal_mu_plane_plot_data.npz` as well as its original profile.
The new plotting cell loads this cache if its in-memory payload is absent, so it does not require a BVP rerun after a kernel restart.
For the 2026-10-15 export, the isobar was reconstructed from the saved neutral massless EOS profile without importing the production solver; relative pressure residuals were below 1e-15 and the interface chemical potential agreed to 2.3e-13 MeV.
No numerical profiles or solver files changed.

Three trajectory-style tests and eight existing contour-band tests pass, and all 23 unrelated notebook cells were preserved exactly.
The two figure PDFs and notebook outputs were refreshed and visually checked.
Only the two matching captions in `Latex_writting/Main.tex` were updated: they use the bag-energy notation, describe the new isothermal markers rather than the removed arrows, and quote the cached adiabatic interface fraction 0.538 rather than 0.55.
The completed adiabatic-label comment was removed; the manuscript body was not changed.
The manuscript rebuild succeeds with its pre-existing undefined-citation/reference and float-placement warnings.
See [[quark-matter-eos]] and [[steady-front-bvp]].

## Current Adiabatic Example: $T(0^+)=0.1$ MeV (2026-11-09)

MGA asked for the example at $T(0^+)=0.1$ MeV, the value used in every speed plot, instead of 5 MeV.
Cell `matched-boundary-profile-solves` of `All_Plots_new.ipynb` now sets `T_0PLUS_MEV = 0.1`; $n_B(0^-)=3.5\,n_0$, $T(0^-)=10$ MeV and $U_{\rm bag}^{1/4}=189.1566$ MeV are unchanged.
`solve_front_adiabatic_slow` gives $a(0^+)=0.5151525$, $u(0^-)=189.388542$ m/s and $T(\infty)=32.084773$ MeV; doubling the mesh and tightening `tol_bvp`, `tail_eps` and `path_rtol` changes none of these digits.
The profile is `local_analysis_results/All_Plots_new/adiabatic_slow_T10_nB3p5n0_cold3n0_T0plus0p1.csv` (decimal points in the tag are now written as `p`); the isothermal example reproduced exactly, $u(0^-)=16.993265$ m/s.
Fig. 4 (`T_a_constant_pressure.pdf`, cell 11): the star now sits on the $a$ axis beside the open $A_{\rm adb}$ circle (analytic intercept 0.5317), so the dotted projections are off, the edge markers are drawn unclipped with the star above the circle, and the $A_{\rm adb}$ label is raised to offset (6, 12) pt, clear of the $a=0.6$ tick (LB); the $a$ tick labels sit 10 pt below the axis (`X_TICK_LABEL_PAD`), so the star no longer covers the 0.5 (user, 2026-11-09).
Fig. 5 (`boundary_schematic_real.pdf`, cell 3): the speed panel runs to 240 m/s with ticks 0/100/200, because $u(0^-)$ exceeded the old 160 m/s limit.
2026-11-10 (user): the $a$ panel of Fig. 5 now starts at $a=0$, so its $x$ axis sits on $a=0$ (it sat at $-0.06$); every panel's axis is now at zero. Fig. `speed-adiabatic` (`Numerical-contour.pdf`, cell 16) marks this example's upstream state, $n_B(0^-)=3.5\,n_0$ and $T(0^-)=10$ MeV, with a black star read from the profile CSV; the cell refuses a profile whose $T(0^+)$ differs from the map's, and the caption names the star.
In `Main.tex` both trajectory captions now open "Isobaric trajectory" (LB), and the text and both adiabatic captions quote $T(0^+)=0.1$ MeV, $u(0^-)=189.4$ m/s and $a(0^+)\simeq0.52$; the comment macros were left for the authors to remove.
This supersedes the $T(0^+)=5$ MeV example ($a(0^+)=0.50919$, $u(0^-)=127.50$ m/s).

## Current Cold-3n0 Examples (2026-11-06)

Both current examples use T(0-)=10 MeV, with the bag parameter calibrated by equal cold nuclear and equilibrated quark pressures at nuclear density 3 n0.
The adiabatic upstream density is now 3.5 n0; the isothermal example retains 3 n0.
The live EOS gives U_bag^(1/4)=189.156595743 MeV, consistent with the contour calibration to its quoted precision; the cold pressure residual is below 1e-15.
The adiabatic solution now prescribes T(0+)=5 MeV at 3.5 n0 and gives a(0+)=0.5091864, u(0-)=127.502481 m/s and T(inf)=32.084773 MeV.
A scan at 3.5 n0 gave a(0+)=0.514206, 0.513016, 0.511345 and 0.509186 for interface temperatures 2, 3, 4 and 5 MeV; the 5 MeV case was selected without needing to increase the density to 4 n0.
The scan is saved as `local_analysis_results/All_Plots_new/adiabatic_example_density_scan.json`.
This supersedes the 3 n0 examples: T(0+)=2 MeV gave a(0+)=0.110254 and 14.239446 m/s, while T(0+)=5 MeV gave a(0+)=0.07905467455 and 8.333540 m/s.
The isothermal solution uses the solver's chemical-potential matching ceiling instead of the old fixed a(0+)=0.538; it gives a(0+)=0.1461087855 and u(0-)=16.993265 m/s at T=10 MeV.
Figure 3 and the four-panel isothermal overview use this same current numerical profile, while Figures 4 and 5 share the new adiabatic profile.
The generator saves `*_cold3n0_*` CSV/NPZ files, the full neutral isobar cache, and provenance under `local_analysis_results/All_Plots_new/`; the existing manuscript PDF filenames are unchanged.
The adiabatic four-panel profile shows x from -400 to 600 nm; the isothermal overview retains -4000 to 6000 nm, both with open axes, the 40:60 phase split and body-sized text.
The adiabatic four-panel plot draws the nuclear and quark pieces separately, without colored vertical connectors at x=0; the gray dotted interface guide remains.
Fifteen focused tests pass; tighter mesh/tail controls change the two speeds by less than 2e-11 relatively, and the maximum composition difference is below 5e-8.
Conservation residuals are below 8e-11.
The captions and directly affected example values in Main.tex were updated; Main.pdf builds with existing unrelated citation/reference warnings.
No solver source or contour data was changed.

## Superseded 180 MeV Adiabatic Example (2026-11-06)

This initial 5 MeV update was superseded by the common cold-3n0 calibration above, including the isothermal example.

The user replaced the arbitrary prescribed a(0+)=0.538 example with prescribed T(0+)=5 MeV.
Upstream T(0-)=10 MeV, nB(0-)=3 n0, and U_bag^(1/4)=180 MeV are unchanged; this is explicitly an example calibration, distinct from the 189.2 MeV contour calibration.
The latest `solve_front_adiabatic_slow` returns a(0+)=0.5442285881, u(0-)=114.377408 m/s, and T(inf)=31.824030 MeV.
Notebook Figure 4 (`T_a_constant_pressure.pdf`) and Figure 5 (`boundary_schematic_real.pdf`) now read the same `adiabatic_slow_T10_nB3n0_Ubag180_T0plus5.csv` under `local_analysis_results/All_Plots_new/`.
The trajectory uses the saved equilibrium thermodynamic endpoint; its dashed approximation is unchanged.
The profile generator and descriptions distinguish temperature control for the adiabatic case from the unchanged isothermal a(0+)=0.538 example.
Both existing figure filenames and their executed notebook outputs were refreshed, and the captions and directly affected example text now describe the 5 MeV case instead of a 0.1 MeV maximum-speed case.
Doubling the mesh and tightening tolerance/tail controls changes the adiabatic flux by 8.01e-11 relatively; conservation errors are below 1e-10.
The two exported figures and their placement on manuscript pages 7 and 8 were visually checked, with nominal text at least 10 pt at column width.
Scripts are under `new_paper_calculations/26-11-06/`; solver source and contour data were not changed.

## Historical Matched Profiles (2026-10-27)

Both sets of inputs and values below are superseded by the November 6 cold-3n0 examples above.

The first six cells of `All_Plots_new.ipynb` now generate and plot matched adiabatic/isothermal profiles with `solve_front_adiabatic_slow` and `solve_front_isothermal_slow`; see [[slow-front-solvers]].
Both prescribe T(0-) = 10 MeV, nB(0-) = 3 n0, U_bag^(1/4) = 180 MeV, a(0+) = 0.538, massless quarks, and QMCRMF3 PNM.
These use the current approximate modified Madsen rate with (muB/3)^5 and alpha_s = 0.4, not the exact phase-space rate.
The adiabatic solution has u(0-) = 104.140816 m/s, T(0+) = 6.990575 MeV, and T(inf) = 31.824030 MeV; the isothermal solution has u(0-) = 125.727416 m/s and T = 10 MeV throughout.
The displayed quark-side ranges are 600 nm and 6000 nm respectively, with the same four panels, vertical scales, 22-point fonts, colors, open axes and 40:60 phase split.
All solver samples are retained; the finite plot edges are not labeled equilibrium.

`matched-boundary-profile-solves` saves CSV/NPZ files and `matched_boundary_profiles.json` under `local_analysis_results/All_Plots_new/`, recording solver source hashes, inputs, controls and residuals.
The plot cells reject stale sources or altered CSVs; rerun the solver cell to refresh them.
The adiabatic export still overwrites `Latex_writting/Hydrodynamical combustion/Plots/boundary_schematic_real.pdf`; the new isothermal export is `boundary_schematic_isothermal_real.pdf` in the same directory.
The new PDF is not inserted into Main.tex; no manuscript or solver source was edited.
Older trajectory calculations and outputs are preserved under a separately labeled legacy heading and do not supply these two overviews.

Fourteen profile/data/style tests pass.
Doubling the mesh and tightening BVP/tail controls changes the flux by 9.61e-10 relatively (adiabatic) and 1.09e-9 (isothermal); the largest visible composition difference is 1.03e-7.
Both profiles pass conservation checks below 4e-10, and nine direct microphysics samples per closure agree with the saved rate/diffusion fields.
Reproduction and verification scripts are under `new_paper_calculations/26-10-27/`; results are in `matched_boundary_profiles_validation.json`.
Both rendered PDFs were inspected.

### Earlier manuscript boundary-condition check (2026-11-06)

The mismatches below were subsequently corrected for Figures 4 and 5 by the prescribed-5-MeV update above.

The live notebook, saved CSV hash, and all solver source hashes still agree with the matched-profile metadata.
The example in `Latex_writting/Main.tex` (label `fig:boundary_schematic_real`) prescribes a(0+)=0.538 and obtains T(0+)=6.990575 MeV; it is not the T(0+)=0.1 MeV maximum-speed example described in the current paragraph.
Its bag parameter is 180 MeV, not the 189.2 MeV stated just before that subsection; both differences need to be resolved before using the paragraph as the figure description.
The following description of an imposed temperature drop determining composition reverses this calculation's input/output choice, and the zero-temperature diffusion divergence is not attained by this finite-temperature profile.
The saved interface current satisfies J_K(0+)/jB=1 to 1.2e-13; pressure and enthalpy-flux residuals are below 7e-11, and the truncated tail reaches a=1.11e-8.
No manuscript, notebook, solver or figure was changed by this check; see also [[combustion-physics-audit-2026-11-03]].

## Historical Numerical Boundary Overview (2026-10-19)

The data and speed values in this section are superseded by the October 27 current-solver profiles above; the layout history remains applicable.

The cell `adiabatic-boundary-profile`, immediately after the shared profile-generation cells in `All_Plots_new.ipynb`, replaces the schematic with four shallow panels for baryon density, fluid speed, K fraction, and temperature.
It reads the existing `local_analysis_results/All_Plots_new/energy_conserving_nK_TN10_TQstar3_nBN3n0_B180.csv` without importing or rerunning the solver.
The legacy filename is misleading: this saved profile has T(0-) = 10 MeV, T(0+) = 6.990575 MeV, nB(0-) = 3 n0, U_bag^(1/4) = 180 MeV, and a(0+) = 0.538.
All 200 quark samples are plotted directly, after unit conversion, through 548.219 nm; the final composition is 0.003318, not exactly zero, and the endpoint is not labeled infinity.
Density jumps from 3 to 4.527883 n0 and speed from 137.627 to 91.1864 m/s; both remain constant on the quark side in this massless example, unlike the former sketch.
The green/magenta/blue curves retain the original colors, with red added for temperature, open axes, and a dotted interface marker.
The cell overwrites `Latex_writting/Hydrodynamical combustion/Plots/boundary_schematic.pdf` and writes a PNG to `local_analysis_results/All_Plots_new/adiabatic_boundary_profile.png`.
As of October 20, the notebook exports instead to `boundary_schematic_real.pdf` in the same folder, preserving `boundary_schematic.pdf` for the separate original figure.
Axis labels, ticks, panel labels, and phase headings use 22-point source fonts, which render at 11.37 points at the manuscript's full column width, above its 10-point body text.
The source figure was initially 6.4 by 5.1 inches; the October 20 layout revision increases it to 6.4 by 6.6 inches, includes zero on the density/speed axes, and centers the interface between equal-width phase regions.
The headings fit wholly within their respective regions, with symmetric flow arrows; seven profile/layout tests now cover these constraints as well as font scaling and unchanged numerical data.
On October 26, the x limits changed to -400 through 600 nm for an exact 40:60 neutron/quark split, with ticks every 200 nm on both sides.
The phase headings use the narrower STIX serif at the unchanged source font size so they remain inside their regions; the exported full-column text size is about 11.0 points.
Eight profile/layout tests pass, including the split and negative-tick checks, and the notebook overwrites the same `boundary_schematic_real.pdf` referenced by Main.tex.
Only the corresponding figure width and caption changed in `Latex_writting/Main.tex`; its 17-page PDF builds with no unresolved references, and the figure was checked on page 2.
All 27 pre-existing notebook cells are preserved, and four numerical-profile checks plus three existing trajectory-style tests pass.

## Historical Momentum-Flux Profile

The original constant-momentum-flux contour figure was located in `26-04-09.ipynb`, cell 9 (zero based), with its matching vector PDF under `jargon/entropy_tqguess_uagrad_pi_qm_contour.pdf`.
The saved figure has interface temperature 0.10 MeV and downstream temperature 17.34 MeV; the old calculation cell has since been changed to different inputs, so a top-to-bottom rerun does not reproduce the stored output.
No matching raw profile was found.

The final two cells of `26-10-14.ipynb` now record the provenance and replot the original PDF's six vector contours, four sample points, and three endpoints using location labels and larger fonts.
Coordinates and source hash are cached in `local_analysis_results/26-10-14/constant-momentum-profile-data.json`; no raster digitization, new EOS/BVP run, or solver edit was used.
The endpoint change is approximately 0.073 MeV (0.0064%) at figure precision, supporting a nearly constant baryon chemical potential for this historical example, not uniformly across current-model solutions.
The PNG is embedded in `26-10-14.md`; PNG/PDF exports and the recovery/plotting scripts live under the corresponding October 14 results/calculation directories.
All nine pre-existing notebook cells are preserved, and four focused tests cover coordinate consistency, labels and tuning parameters, cached rendering, and Markdown embedding.
