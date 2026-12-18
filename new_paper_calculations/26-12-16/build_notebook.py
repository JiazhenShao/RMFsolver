"""Write 26-12-16.ipynb (repo root): visualization of the second-law contours.

Run once to create the notebook; afterwards edit the notebook itself.
  python new_paper_calculations/26-12-16/build_notebook.py
"""
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "26-12-16.ipynb"

INTRO = r"""# Second-law interface closures: new contours (2026-12-16)

The fourth interface condition is replaced by the interface second law $J_S^x(0^-)\le J_S^x(0^+)$, taken at equality (the fastest allowed front; the speed rises monotonically with $a(0^+)$):

- **Isothermal** (affinity ceiling, replaces $g$ matching): $\mu_n(0^-)=\mu_B(0^+)+\mu_K(0^+)$.
- **Adiabatic** (entropy-flux continuity, replaces the prescribed $T(0^+)=0.1$ MeV): $\left(h/n_B-\mu_B-\mu_K\right)/T\,\big|_{0^+}=s/n_B\,\big|_{0^-}$.

Solver: `RMFsolver/phase_velocity.py`, `interface_closure="second_law"` (v4.10.0). Physics, meshes and acceptance are those of the published figures (QMC-RMF3 PNM, massless quarks, $B^{1/4}=189.157$ MeV).
- Isothermal: the 26-10-27 polar ($81\times29$) and row ($40\times35$) meshes. Their edges are unchanged, because the affinity and Gibbs residuals coincide at $a\to0$ and $a\to1$.
- Adiabatic: the 26-10-24 polar rule (30 angles), between the new second-law edges.

Payloads: `new_paper_calculations/26-12-16/{isothermal,adiabatic}/`, computed on jshaopc. Figures go to `local_analysis_results/26-12-16/`. The manuscript is not touched."""

LOADER = r"""from pathlib import Path
import sys
import numpy as np

ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "RMFsolver/phase_velocity.py").is_file())
if str(ROOT / "new_paper_calculations/26-12-16") not in sys.path:
    sys.path.insert(0, str(ROOT / "new_paper_calculations/26-12-16"))
import second_law_plot as slp

iso_new = {panel: slp.load_iso(panel, "new") for panel in ("highT", "lowT")}
iso_old = {panel: slp.load_iso(panel, "old") for panel in ("highT", "lowT")}
iso_curves = slp.iso_boundaries("new")
adb_new = slp.load(slp.PATHS["adiabatic_new"])
adb_old = slp.load_old_adiabatic()
adb_regions, adb_edges = slp.adiabatic_region_polygons(adb_new)


def accepted_records(payload):
    records = payload["records"]
    records = records.values() if isinstance(records, dict) else np.ravel(records)
    return [r for r in records if isinstance(r, dict) and r.get("status") == "accepted"]


print(f"{'payload':<22}{'closure':<14}{'max |dJ_S/j_B|':>16}  status counts")
for panel in ("highT", "lowT"):
    good = accepted_records(iso_new[panel])
    print(f"{'isothermal ' + panel:<22}{good[0]['interface_closure']:<14}"
          f"{max(abs(r['entropy_flux_jump_per_baryon']) for r in good):>16.2e}  {slp.status_counts(iso_new[panel])}")
    print(f"{'  (26-10-27, g match)':<22}{'gibbs':<14}{'':>16}  {slp.status_counts(iso_old[panel])}")
good = accepted_records(adb_new)
print(f"{'adiabatic':<22}{adb_new['identity']['interface_closure']:<14}"
      f"{max(abs(r['entropy_flux_jump_per_baryon']) for r in good):>16.2e}  {slp.status_counts(adb_new)}")

# Isothermal edges: identical to the 26-10-27 ones (affinity = Gibbs at a -> 0 and a -> 1).
d_rho = max(max(abs(a["rho_inner"] - b["rho_inner"]), abs(a["rho_outer"] - b["rho_outer"]))
            for a, b in zip(iso_new["highT"]["mesh"]["boundaries"], iso_old["highT"]["mesh"]["boundaries"]))
d_x = max(np.max(np.abs(iso_new["lowT"]["mesh"][k] - iso_old["lowT"]["mesh"][k])) for k in ("x_inner", "x_outer"))
print(f"isothermal edge change vs 26-10-27: polar |d rho| <= {d_rho:.1e}, rows |d x| <= {d_x:.1e}")
print("adiabatic edges (theta, x_blue, x_inner, x_outer [n0], T at each [MeV]):")
for e in adb_new["edges"][::5]:
    print(f"  {np.degrees(e['theta']):5.1f} deg  blue ({e['x_blue']:.3f}, {e['T_blue']:6.2f})  "
          f"inner ({e['x_inner']:.3f}, {e['T_inner']:6.2f})  outer ({e['x_outer']:.3f}, {e['T_outer']:6.2f})"
          + ("  [window]" if e["outer_is_window"] else ""))"""

ADB_MD = r"""## Adiabatic contour, entropy-flux continuity

Regions, from the 91-ray edge scan:
- **Quark matter not favored**: the fixed-$(P,h/n_B)$ quark adiabat has no positive-$T$ endpoint.
- **Neutron matter stable**: an endpoint exists, but $s/n_B(\infty)<s/n_B(0^-)$, so any conversion lowers the entropy flux.
- **Direct conversion to $udd$**: $udd$ matter on the adiabat already has $J_S\ge s/n_B(0^-)$.

The star is the Fig. 5 upstream state, $3.5n_0$ and 10 MeV.

The panel reaches 170 MeV (extended 2026-12-18): the direct-$udd$ edge meets the $1n_0$ axis at $T(0^-)=160.11$ MeV.
⚠ **Model caveat above about 150 MeV.** The hadronic side is QMC-RMF3 neutron matter with nucleons and antinucleons only (no pions, $\Delta$s or hyperons). Near 160 MeV and $\mu_B\approx665$ MeV this is at or past the QCD crossover, where a hadron gas would carry much more entropy. So where the $udd$ region meets the $1n_0$ axis is a property of this model (with the massless bag, $B^{1/4}=189.16$ MeV), not of QCD."""

ADB_CONTOUR = r"""# Tunable plotting parameters
# Text at the 10 pt manuscript body size (21.07 pt at 7.2 in), contour labels 17 pt (user, 2026-11-06).
# 5000 m/s restored (2026-12-18): the five f >= 0.99 failures were recovered by an a(0+) continuation ladder.
# Panel to 170 MeV (2026-12-18, extend_highT.py): the direct-udd edge meets the 1 n0 axis at 160.11 MeV.
VELOCITY_CONTOUR_LEVELS_M_S = (1.0, 10.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0)
VELOCITY_CONTOUR_COLORS = ('#6a2c91', '#3d3d9e', '#192b84', '#0063b8', '#007155', '#7d841e', '#c86100',
                           '#b31a40', '#631b3d')
CONTOUR_LINE_STYLE = "-"
CONTOUR_LINE_WIDTH = 1.8
CONTOUR_ZORDER = 3
RADIAL_UPSAMPLE = 8                      # display-only PCHIP refinement along rays in -ln(1-f)
CONTOUR_LABEL_TEMPERATURES_MEV = {1.0: 6.0, 10.0: 12.0, 50.0: 25.0, 100.0: 35.0, 200.0: 45.0, 500.0: 55.0,
                                  1000.0: 62.0, 2000.0: 70.0, 5000.0: 20.0}
CONTOUR_LABEL_FONT_SIZE = 17
CONTOUR_LABEL_BOX_PAD = 0.08
NO_FRONT_REGION_COLOR = "#dceaf3"
NM_STABLE_REGION_COLOR = "#f2c9c9"
DIRECT_UDD_REGION_COLOR = "#f4dcc8"
REGION_ZORDER = 0
EDGE_LINE_COLOR = "0.35"
EDGE_LINE_WIDTH = 0.8
REGION_TEXT_FONT_SIZE = 21.0732
REGION_TEXT_COLOR = "0.10"
NM_STABLE_TEXT_COLOR = "#9b1c1c"
NO_FRONT_TEXT = "Quark matter\nnot favored"
NO_FRONT_TEXT_POSITION = (1.75, 12.0)
NM_STABLE_TEXT = "Neutron matter\nstable"
NM_STABLE_TEXT_POSITION = (1.70, 64.0)   # inside the band, along it
NM_STABLE_TEXT_ROTATION = -32.0
DIRECT_UDD_TEXT = "Direct\nconversion\nto $udd$\nquark matter"
DIRECT_UDD_TEXT_POSITION = (4.30, 140.0)
SHOW_FAILED_POINTS = True
FAILED_MARKER = "x"
FAILED_MARKER_SIZE = 7
FAILED_MARKER_COLOR = "0.25"
EXAMPLE_POINT = (3.5, 10.0)              # Fig. 5 upstream state (n_B/n_0, T in MeV)
EXAMPLE_MARKER = "*"
EXAMPLE_MARKER_SIZE = 22
EXAMPLE_MARKER_FACE_COLOR = "black"
EXAMPLE_MARKER_EDGE_COLOR = "white"
FIGURE_SIZE = (7.2, 7.2)
FIGURE_DPI = 160
EXPORT_DPI = 220
X_LIMITS = (1.0, 5.5)
Y_LIMITS_MEV = (0.0, 170.0)
X_TICKS = (1.0, 2.0, 3.0, 4.0, 5.0)
Y_TICKS_MEV = (0.0, 40.0, 80.0, 120.0, 160.0)
TITLE = 'Adiabatic speed, second law [$\\mathrm{m\\,s^{-1}}$]'
X_LABEL = "Neutron matter $n_B$ [$n_0$]"
Y_LABEL = "Neutron matter temperature [MeV]"
AXIS_LABEL_FONT_SIZE = 21.0732
TICK_LABEL_FONT_SIZE = 21.0732
LABEL_FONT_FAMILY = "cmr10"
MATH_FONTSET = "cm"
OUTPUT_STEM = "local_analysis_results/26-12-16/adiabatic-second-law-contour"

import matplotlib.pyplot as plt

with plt.rc_context({"mathtext.fontset": MATH_FONTSET, "axes.unicode_minus": False}):
    figure, axis = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI, constrained_layout=True)
    for name, color in (("no_front", NO_FRONT_REGION_COLOR), ("nm_stable", NM_STABLE_REGION_COLOR),
                        ("direct_udd", DIRECT_UDD_REGION_COLOR)):
        axis.fill(*adb_regions[name].T, color=color, zorder=REGION_ZORDER, linewidth=0)
    for name in ("blue", "inner", "outer"):
        axis.plot(*adb_edges[name], color=EDGE_LINE_COLOR, linewidth=EDGE_LINE_WIDTH, zorder=REGION_ZORDER + 1)
    adb_lines = slp.polar_lines(slp.adiabatic_pseudo_payload(adb_new), VELOCITY_CONTOUR_LEVELS_M_S, RADIAL_UPSAMPLE)
    slp.line_set(axis, adb_lines, VELOCITY_CONTOUR_COLORS, CONTOUR_LINE_STYLE, CONTOUR_LINE_WIDTH, CONTOUR_ZORDER)
    slp.label_lines(axis, adb_lines, VELOCITY_CONTOUR_COLORS, CONTOUR_LABEL_TEMPERATURES_MEV,
                    CONTOUR_LABEL_FONT_SIZE, LABEL_FONT_FAMILY, box_pad=CONTOUR_LABEL_BOX_PAD)
    if SHOW_FAILED_POINTS:
        failed = np.isin(np.asarray(adb_new["status"]).astype(str), ("unresolved", "timeout", "worker_died"))
        axis.plot(adb_new["x"][failed], adb_new["T"][failed], linestyle="none", marker=FAILED_MARKER,
                  markersize=FAILED_MARKER_SIZE, color=FAILED_MARKER_COLOR, zorder=CONTOUR_ZORDER + 1)
    axis.plot(*EXAMPLE_POINT, linestyle="none", marker=EXAMPLE_MARKER, markersize=EXAMPLE_MARKER_SIZE,
              markerfacecolor=EXAMPLE_MARKER_FACE_COLOR, markeredgecolor=EXAMPLE_MARKER_EDGE_COLOR, zorder=7)
    slp.region_text(axis, NO_FRONT_TEXT_POSITION, NO_FRONT_TEXT, REGION_TEXT_COLOR, REGION_TEXT_FONT_SIZE, LABEL_FONT_FAMILY)
    slp.region_text(axis, NM_STABLE_TEXT_POSITION, NM_STABLE_TEXT, NM_STABLE_TEXT_COLOR, REGION_TEXT_FONT_SIZE,
                    LABEL_FONT_FAMILY, rotation=NM_STABLE_TEXT_ROTATION)
    slp.region_text(axis, DIRECT_UDD_TEXT_POSITION, DIRECT_UDD_TEXT, REGION_TEXT_COLOR, REGION_TEXT_FONT_SIZE,
                    LABEL_FONT_FAMILY)
    slp.style_axes(axis, x_limits=X_LIMITS, y_limits=Y_LIMITS_MEV, x_ticks=X_TICKS, y_ticks=Y_TICKS_MEV,
                   x_label=X_LABEL, y_label=Y_LABEL, title=TITLE, label_font_size=AXIS_LABEL_FONT_SIZE,
                   tick_font_size=TICK_LABEL_FONT_SIZE, font_family=LABEL_FONT_FAMILY)
    print("saved", slp.export(figure, OUTPUT_STEM, EXPORT_DPI))
    example = min(accepted_records(adb_new), key=lambda r: np.hypot((r["x"] - EXAMPLE_POINT[0]) / 4.5, (r["T"] - EXAMPLE_POINT[1]) / 120.0))
    print(f"nearest mesh point to the star: ({example['x']:.3f} n0, {example['T']:.2f} MeV) -> {example['speed_m_s']:.4g} m/s")
    plt.show()"""

ADB_T0PLUS = r"""# Tunable plotting parameters
T0PLUS_LEVELS_MEV = tuple(np.arange(0.0, 71.0, 5.0))   # T(0+) reaches 65.4 MeV near (1 n0, 145 MeV)
T0PLUS_COLORMAP = "viridis"
RADIAL_UPSAMPLE = 8
EXCLUDED_REGION_COLOR = "0.88"
EDGE_LINE_COLOR = "0.35"
EDGE_LINE_WIDTH = 0.8
COLORBAR_LABEL = "$T(0^+)$ [MeV]"
COLORBAR_FRACTION = 0.046
COLORBAR_PAD = 0.03
FIGURE_SIZE = (7.2, 7.2)
FIGURE_DPI = 160
EXPORT_DPI = 220
X_LIMITS = (1.0, 5.5)
X_TICKS = (1.0, 2.0, 3.0, 4.0, 5.0)
TITLE = "Quark-side interface temperature"
# Every ray now ends at its outer edge inside the panel (extend_highT.py, 2026-12-18), so the map reaches 170 MeV.
Y_LIMITS_MEV = (0.0, 170.0)
Y_TICKS_MEV = (0.0, 40.0, 80.0, 120.0, 160.0)
X_LABEL = "Neutron matter $n_B$ [$n_0$]"
Y_LABEL = "Neutron matter temperature [MeV]"
AXIS_LABEL_FONT_SIZE = 21.0732
TICK_LABEL_FONT_SIZE = 21.0732
LABEL_FONT_FAMILY = "cmr10"
MATH_FONTSET = "cm"
OUTPUT_STEM = "local_analysis_results/26-12-16/adiabatic-second-law-T0plus"

import matplotlib.pyplot as plt

with plt.rc_context({"mathtext.fontset": MATH_FONTSET, "axes.unicode_minus": False}):
    figure, axis = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI, constrained_layout=True)
    for name in ("no_front", "nm_stable", "direct_udd"):
        axis.fill(*adb_regions[name].T, color=EXCLUDED_REGION_COLOR, zorder=0, linewidth=0)
    for name in ("blue", "inner", "outer"):
        axis.plot(*adb_edges[name], color=EDGE_LINE_COLOR, linewidth=EDGE_LINE_WIDTH, zorder=1)
    x, T, log_T0 = slp.iso_plot.contour_arrays(slp.adiabatic_pseudo_payload(adb_new, "T_0plus"), RADIAL_UPSAMPLE)
    T0 = 10 ** log_T0
    filled = axis.contourf(x, T, T0, levels=T0PLUS_LEVELS_MEV, cmap=T0PLUS_COLORMAP, zorder=2)
    colorbar = figure.colorbar(filled, ax=axis, fraction=COLORBAR_FRACTION, pad=COLORBAR_PAD)
    colorbar.set_label(COLORBAR_LABEL, fontsize=AXIS_LABEL_FONT_SIZE, fontfamily=LABEL_FONT_FAMILY)
    colorbar.ax.tick_params(labelsize=TICK_LABEL_FONT_SIZE, labelfontfamily=LABEL_FONT_FAMILY)
    slp.style_axes(axis, x_limits=X_LIMITS, y_limits=Y_LIMITS_MEV, x_ticks=X_TICKS, y_ticks=Y_TICKS_MEV,
                   x_label=X_LABEL, y_label=Y_LABEL, title=TITLE, label_font_size=AXIS_LABEL_FONT_SIZE,
                   tick_font_size=TICK_LABEL_FONT_SIZE, font_family=LABEL_FONT_FAMILY)
    print("saved", slp.export(figure, OUTPUT_STEM, EXPORT_DPI))
    ok = np.asarray(adb_new["status"]).astype(str) == "accepted"
    print(f"T(0+) over accepted points: {np.nanmin(adb_new['T_0plus'][ok]):.3g} to {np.nanmax(adb_new['T_0plus'][ok]):.3g} MeV")
    plt.show()"""

ADB_COMPARE = r"""# Tunable plotting parameters
COMPARE_LEVELS_M_S = (50.0, 200.0, 1000.0)
NEW_COLOR = "#0063b8"
OLD_COLOR = "0.40"
NEW_LINE_STYLE = "-"
OLD_LINE_STYLE = "--"
LINE_WIDTH = 2.0
EDGE_LINE_WIDTH = 1.0
EDGE_LINE_STYLE = "-."
RADIAL_UPSAMPLE = 8
NEW_LABEL_TEMPERATURES_MEV = {50.0: 30.0, 200.0: 50.0, 1000.0: 65.0}
OLD_LABEL_TEMPERATURES_MEV = {50.0: 25.0, 200.0: 60.0, 1000.0: 75.0}
CONTOUR_LABEL_FONT_SIZE = 17
NEW_NAME_TEXT = "Second law"
NEW_NAME_POSITION = (2.3, 120.0)
OLD_NAME_TEXT = "$T(0^+)$ = 0.1 MeV"
OLD_NAME_POSITION = (2.05, 80.0)
NAME_FONT_SIZE = 21.0732
FIGURE_SIZE = (7.2, 7.2)
FIGURE_DPI = 160
EXPORT_DPI = 220
X_LIMITS = (1.0, 5.5)
Y_LIMITS_MEV = (0.0, 125.0)
X_TICKS = (1.0, 2.0, 3.0, 4.0, 5.0)
Y_TICKS_MEV = (0.0, 20.0, 40.0, 60.0, 80.0, 100.0, 120.0)
TITLE = 'Adiabatic speed [$\\mathrm{m\\,s^{-1}}$]'
X_LABEL = "Neutron matter $n_B$ [$n_0$]"
Y_LABEL = "Neutron matter temperature [MeV]"
AXIS_LABEL_FONT_SIZE = 21.0732
TICK_LABEL_FONT_SIZE = 21.0732
LABEL_FONT_FAMILY = "cmr10"
MATH_FONTSET = "cm"
OUTPUT_STEM = "local_analysis_results/26-12-16/adiabatic-second-law-vs-T0plus0p1"

import matplotlib.pyplot as plt
from scipy.interpolate import griddata

with plt.rc_context({"mathtext.fontset": MATH_FONTSET, "axes.unicode_minus": False}):
    figure, axis = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI, constrained_layout=True)
    new_lines = slp.polar_lines(slp.adiabatic_pseudo_payload(adb_new), COMPARE_LEVELS_M_S, RADIAL_UPSAMPLE)
    old_contours = axis.contour(*adb_old["body"], levels=COMPARE_LEVELS_M_S, colors=OLD_COLOR,
                                linestyles=OLD_LINE_STYLE, linewidths=LINE_WIDTH, zorder=3)
    old_lines = {level: [s for s in segments if len(s) > 1] for level, segments in zip(COMPARE_LEVELS_M_S, old_contours.allsegs)}
    slp.line_set(axis, new_lines, [NEW_COLOR] * len(COMPARE_LEVELS_M_S), NEW_LINE_STYLE, LINE_WIDTH, 4)
    slp.label_lines(axis, new_lines, [NEW_COLOR] * len(COMPARE_LEVELS_M_S), NEW_LABEL_TEMPERATURES_MEV,
                    CONTOUR_LABEL_FONT_SIZE, LABEL_FONT_FAMILY)
    slp.label_lines(axis, old_lines, [OLD_COLOR] * len(COMPARE_LEVELS_M_S), OLD_LABEL_TEMPERATURES_MEV,
                    CONTOUR_LABEL_FONT_SIZE, LABEL_FONT_FAMILY)
    for name in ("inner", "outer"):
        axis.plot(*adb_old[name], color=OLD_COLOR, linestyle=EDGE_LINE_STYLE, linewidth=EDGE_LINE_WIDTH, zorder=2)
        axis.plot(*adb_edges[name], color=NEW_COLOR, linestyle=EDGE_LINE_STYLE, linewidth=EDGE_LINE_WIDTH, zorder=2)
    slp.region_text(axis, NEW_NAME_POSITION, NEW_NAME_TEXT, NEW_COLOR, NAME_FONT_SIZE, LABEL_FONT_FAMILY)
    slp.region_text(axis, OLD_NAME_POSITION, OLD_NAME_TEXT, OLD_COLOR, NAME_FONT_SIZE, LABEL_FONT_FAMILY)
    slp.style_axes(axis, x_limits=X_LIMITS, y_limits=Y_LIMITS_MEV, x_ticks=X_TICKS, y_ticks=Y_TICKS_MEV,
                   x_label=X_LABEL, y_label=Y_LABEL, title=TITLE, label_font_size=AXIS_LABEL_FONT_SIZE,
                   tick_font_size=TICK_LABEL_FONT_SIZE, font_family=LABEL_FONT_FAMILY)
    print("saved", slp.export(figure, OUTPUT_STEM, EXPORT_DPI))
    plt.show()

# Speed ratio at the new accepted points that lie inside the old domain (old field interpolated linearly in log v).
ok = np.asarray(adb_new["status"]).astype(str) == "accepted"
old_x, old_T, old_v = (np.ravel(a) for a in adb_old["body"])
old_at_new = 10 ** griddata((old_x, old_T / 120.0), np.log10(old_v), (adb_new["x"][ok], adb_new["T"][ok] / 120.0))
ratio = adb_new["speed_m_s"][ok] / old_at_new
ratio = ratio[np.isfinite(ratio)]
print(f"new/old speed at {ratio.size} common points: median {np.median(ratio):.3g}, "
      f"10-90% {np.percentile(ratio, 10):.3g}-{np.percentile(ratio, 90):.3g}, range {ratio.min():.3g}-{ratio.max():.3g}")"""

ISO_MD = r"""## Isothermal contours, affinity ceiling

The edges are the 26-10-27 ones. Above 10 MeV the contours come from the polar mesh, below it from the row mesh."""

ISO_LINEAR = r"""# Tunable plotting parameters
VELOCITY_CONTOUR_LEVELS_M_S = (1.0, 10.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0)
VELOCITY_CONTOUR_COLORS = ('#6a2c91', '#3d3d9e', '#192b84', '#0063b8', '#007155', '#7d841e', '#c86100',
                           '#b31a40', '#631b3d')
CONTOUR_LINE_STYLE = "-"
CONTOUR_LINE_WIDTH = 1.8
CONTOUR_ZORDER = 3
UPSAMPLE = 8                            # display-only PCHIP refinement within each saved mesh
SPLIT_TEMPERATURE_MEV = 10.0            # row mesh below, polar mesh above
CONTOUR_LABEL_TEMPERATURES_MEV = {1.0: 45.0, 10.0: 60.0, 50.0: 50.0, 100.0: 40.0, 200.0: 30.0, 500.0: 22.0,
                                  1000.0: 15.0, 2000.0: 8.0, 5000.0: 4.0}
CONTOUR_LABEL_FONT_SIZE = 17
INNER_REGION_COLOR = "#dceaf3"
OUTER_REGION_COLOR = "#f4dcc8"
REGION_TEXT_COLOR = "0.10"
REGION_TEXT_FONT_SIZE = 21.0732
INNER_REGION_TEXT = "Quark matter\nnot favored"
INNER_REGION_TEXT_POSITION = (1.89, 19.9)
OUTER_REGION_TEXT = "Direct conversion to\n$udd$ quark matter"
OUTER_REGION_TEXT_POSITION = (4.18, 87.0)
FIGURE_SIZE = (7.2, 7.2)
FIGURE_DPI = 160
EXPORT_DPI = 220
X_LIMITS = (1.0, 5.5)
Y_LIMITS_MEV = (0.0, 100.0)
X_TICKS = (1.0, 2.0, 3.0, 4.0, 5.0)
Y_TICKS_MEV = (0.0, 20.0, 40.0, 60.0, 80.0, 100.0)
TITLE = 'Isothermal speed, second law [$\\mathrm{m\\,s^{-1}}$]'
X_LABEL = "Neutron matter $n_B$ [$n_0$]"
Y_LABEL = "Neutron matter temperature [MeV]"
AXIS_LABEL_FONT_SIZE = 21.0732
TICK_LABEL_FONT_SIZE = 21.0732
LABEL_FONT_FAMILY = "cmr10"
MATH_FONTSET = "cm"
OUTPUT_STEM = "local_analysis_results/26-12-16/isothermal-second-law-contour"

import matplotlib.pyplot as plt

with plt.rc_context({"mathtext.fontset": MATH_FONTSET, "axes.unicode_minus": False}):
    figure, axis = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI, constrained_layout=True)
    polygons = slp.iso_plot.gray_polygons(iso_curves, X_LIMITS, Y_LIMITS_MEV)
    axis.fill(*polygons["lower"].T, color=INNER_REGION_COLOR, zorder=0, linewidth=0)
    axis.fill(*polygons["upper"].T, color=OUTER_REGION_COLOR, zorder=0, linewidth=0)
    iso_lines = slp.iso_full_lines(iso_new["lowT"], iso_new["highT"], VELOCITY_CONTOUR_LEVELS_M_S, UPSAMPLE,
                                   SPLIT_TEMPERATURE_MEV)
    slp.line_set(axis, iso_lines, VELOCITY_CONTOUR_COLORS, CONTOUR_LINE_STYLE, CONTOUR_LINE_WIDTH, CONTOUR_ZORDER)
    slp.label_lines(axis, iso_lines, VELOCITY_CONTOUR_COLORS, CONTOUR_LABEL_TEMPERATURES_MEV,
                    CONTOUR_LABEL_FONT_SIZE, LABEL_FONT_FAMILY)
    slp.region_text(axis, INNER_REGION_TEXT_POSITION, INNER_REGION_TEXT, REGION_TEXT_COLOR, REGION_TEXT_FONT_SIZE,
                    LABEL_FONT_FAMILY)
    slp.region_text(axis, OUTER_REGION_TEXT_POSITION, OUTER_REGION_TEXT, REGION_TEXT_COLOR, REGION_TEXT_FONT_SIZE,
                    LABEL_FONT_FAMILY)
    slp.style_axes(axis, x_limits=X_LIMITS, y_limits=Y_LIMITS_MEV, x_ticks=X_TICKS, y_ticks=Y_TICKS_MEV,
                   x_label=X_LABEL, y_label=Y_LABEL, title=TITLE, label_font_size=AXIS_LABEL_FONT_SIZE,
                   tick_font_size=TICK_LABEL_FONT_SIZE, font_family=LABEL_FONT_FAMILY)
    print("saved", slp.export(figure, OUTPUT_STEM, EXPORT_DPI))
    plt.show()"""

ISO_LOG = r"""# Tunable plotting parameters
CONTOUR_LEVELS_M_S = (1.0, 10.0, 100.0, 300.0, 1000.0, 3000.0, 1e4, 3e4, 1e5, 3e5, 1e6)
CONTOUR_COLORS = ('#6a2c91', '#3d3d9e', '#192b84', '#0655b5', '#006e89', '#1c7036', '#7d841e', '#be7200',
                  '#d0321a', '#a01746', '#631b3d')
CONTOUR_LINE_STYLE = "-"
CONTOUR_LINE_WIDTH = 1.8
CONTOUR_ZORDER = 3
UPSAMPLE = 8
SPLIT_TEMPERATURE_MEV = 10.0
CONTOUR_LABEL_TEMPERATURES_MEV = {1.0: 30.0, 10.0: 12.0, 100.0: 5.0, 300.0: 2.0, 1000.0: 1.0, 3000.0: 0.5,
                                  1e4: 0.2, 3e4: 0.1, 1e5: 0.05, 3e5: 0.022, 1e6: 0.0125}
CONTOUR_LABEL_FORMAT = {1.0: "1", 10.0: "10", 100.0: "100", 300.0: "300", 1000.0: "1k", 3000.0: "3k",
                        1e4: "10k", 3e4: "30k", 1e5: "100k", 3e5: "300k", 1e6: "1M"}
CONTOUR_LABEL_FONT_SIZE = 17
INNER_REGION_COLOR = "#dceaf3"
OUTER_REGION_COLOR = "#f4dcc8"
REGION_TEXT_COLOR = "0.12"
REGION_TEXT_FONT_SIZE = 21.0732
INNER_REGION_TEXT = "Quark matter not favored"
INNER_REGION_TEXT_POSITION = (1.9, 0.5)
OUTER_REGION_TEXT = "Direct conversion to $udd$ quark matter"
OUTER_REGION_TEXT_POSITION = (5.63, 1.6)
REGION_TEXT_ROTATION = 90
FIGURE_SIZE = (7.2, 7.2)
FIGURE_DPI = 160
EXPORT_DPI = 220
X_LIMITS = (1.0, 6.0)
Y_LIMITS_MEV = (0.01, 100.0)
X_TICKS = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
Y_TICKS_MEV = (0.01, 0.1, 1.0, 10.0, 100.0)
Y_TICK_LABELS = ("0.01", "0.1", "1", "10", "100")
TITLE = 'Isothermal speed, second law [$\\mathrm{m\\,s^{-1}}$]'
X_LABEL = "Neutron matter $n_B$ [$n_0$]"
Y_LABEL = "Neutron matter temperature [MeV]"
AXIS_LABEL_FONT_SIZE = 21.0732
TICK_LABEL_FONT_SIZE = 21.0732
LABEL_FONT_FAMILY = "cmr10"
MATH_FONTSET = "cm"
OUTPUT_STEM = "local_analysis_results/26-12-16/isothermal-second-law-contour-logT"

import matplotlib.pyplot as plt

with plt.rc_context({"mathtext.fontset": MATH_FONTSET, "axes.unicode_minus": False}):
    figure, axis = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI, constrained_layout=True)
    polygons = slp.iso_plot.gray_polygons(iso_curves, X_LIMITS, Y_LIMITS_MEV)
    axis.fill(*polygons["lower"].T, color=INNER_REGION_COLOR, zorder=0, linewidth=0)
    axis.fill(*polygons["upper"].T, color=OUTER_REGION_COLOR, zorder=0, linewidth=0)
    iso_log_lines = slp.iso_full_lines(iso_new["lowT"], iso_new["highT"], CONTOUR_LEVELS_M_S, UPSAMPLE,
                                       SPLIT_TEMPERATURE_MEV)
    slp.line_set(axis, iso_log_lines, CONTOUR_COLORS, CONTOUR_LINE_STYLE, CONTOUR_LINE_WIDTH, CONTOUR_ZORDER)
    slp.label_lines(axis, iso_log_lines, CONTOUR_COLORS, CONTOUR_LABEL_TEMPERATURES_MEV, CONTOUR_LABEL_FONT_SIZE,
                    LABEL_FONT_FAMILY, fmt=CONTOUR_LABEL_FORMAT, log_T=True)
    slp.region_text(axis, INNER_REGION_TEXT_POSITION, INNER_REGION_TEXT, REGION_TEXT_COLOR, REGION_TEXT_FONT_SIZE,
                    LABEL_FONT_FAMILY, rotation=REGION_TEXT_ROTATION)
    slp.region_text(axis, OUTER_REGION_TEXT_POSITION, OUTER_REGION_TEXT, REGION_TEXT_COLOR, REGION_TEXT_FONT_SIZE,
                    LABEL_FONT_FAMILY, rotation=REGION_TEXT_ROTATION)
    slp.style_axes(axis, x_limits=X_LIMITS, y_limits=Y_LIMITS_MEV, x_ticks=X_TICKS, y_ticks=Y_TICKS_MEV,
                   y_tick_labels=Y_TICK_LABELS, y_scale="log", x_label=X_LABEL, y_label=Y_LABEL, title=TITLE,
                   label_font_size=AXIS_LABEL_FONT_SIZE, tick_font_size=TICK_LABEL_FONT_SIZE,
                   font_family=LABEL_FONT_FAMILY)
    axis.minorticks_off()
    print("saved", slp.export(figure, OUTPUT_STEM, EXPORT_DPI))
    plt.show()"""

ISO_COMPARE = r"""# Tunable plotting parameters
COMPARE_LEVELS_M_S = (100.0, 1000.0, 1e4, 1e5)
NEW_COLOR = "#0063b8"
OLD_COLOR = "0.40"
NEW_LINE_STYLE = "-"
OLD_LINE_STYLE = "--"
LINE_WIDTH = 2.0
UPSAMPLE = 8
SPLIT_TEMPERATURE_MEV = 10.0
NEW_LABEL_TEMPERATURES_MEV = {100.0: 3.0, 1000.0: 0.3, 1e4: 0.06, 1e5: 0.015}
OLD_LABEL_TEMPERATURES_MEV = {100.0: 15.0, 1000.0: 5.0, 1e4: 0.6, 1e5: 0.12}
CONTOUR_LABEL_FORMAT = {100.0: "100", 1000.0: "1k", 1e4: "10k", 1e5: "100k"}
CONTOUR_LABEL_FONT_SIZE = 17
NEW_NAME_TEXT = "Second law"
NEW_NAME_POSITION = (2.3, 0.014)       # beside the solid lines' low-T ends
OLD_NAME_TEXT = "$g$ matching"
OLD_NAME_POSITION = (2.3, 0.035)       # beside the dashed lines' low-T ends
NAME_FONT_SIZE = 21.0732
INNER_REGION_COLOR = "#dceaf3"
OUTER_REGION_COLOR = "#f4dcc8"
FIGURE_SIZE = (7.2, 7.2)
FIGURE_DPI = 160
EXPORT_DPI = 220
X_LIMITS = (1.0, 6.0)
Y_LIMITS_MEV = (0.01, 100.0)
X_TICKS = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
Y_TICKS_MEV = (0.01, 0.1, 1.0, 10.0, 100.0)
Y_TICK_LABELS = ("0.01", "0.1", "1", "10", "100")
TITLE = 'Isothermal speed [$\\mathrm{m\\,s^{-1}}$]'
X_LABEL = "Neutron matter $n_B$ [$n_0$]"
Y_LABEL = "Neutron matter temperature [MeV]"
AXIS_LABEL_FONT_SIZE = 21.0732
TICK_LABEL_FONT_SIZE = 21.0732
LABEL_FONT_FAMILY = "cmr10"
MATH_FONTSET = "cm"
OUTPUT_STEM = "local_analysis_results/26-12-16/isothermal-second-law-vs-g-matching"

import matplotlib.pyplot as plt

with plt.rc_context({"mathtext.fontset": MATH_FONTSET, "axes.unicode_minus": False}):
    figure, axis = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI, constrained_layout=True)
    polygons = slp.iso_plot.gray_polygons(iso_curves, X_LIMITS, Y_LIMITS_MEV)
    axis.fill(*polygons["lower"].T, color=INNER_REGION_COLOR, zorder=0, linewidth=0)
    axis.fill(*polygons["upper"].T, color=OUTER_REGION_COLOR, zorder=0, linewidth=0)
    for payloads, color, style, targets in ((iso_new, NEW_COLOR, NEW_LINE_STYLE, NEW_LABEL_TEMPERATURES_MEV),
                                            (iso_old, OLD_COLOR, OLD_LINE_STYLE, OLD_LABEL_TEMPERATURES_MEV)):
        lines = slp.iso_full_lines(payloads["lowT"], payloads["highT"], COMPARE_LEVELS_M_S, UPSAMPLE, SPLIT_TEMPERATURE_MEV)
        slp.line_set(axis, lines, [color] * len(COMPARE_LEVELS_M_S), style, LINE_WIDTH, 3)
        slp.label_lines(axis, lines, [color] * len(COMPARE_LEVELS_M_S), targets, CONTOUR_LABEL_FONT_SIZE,
                        LABEL_FONT_FAMILY, fmt=CONTOUR_LABEL_FORMAT, log_T=True)
    slp.region_text(axis, NEW_NAME_POSITION, NEW_NAME_TEXT, NEW_COLOR, NAME_FONT_SIZE, LABEL_FONT_FAMILY)
    slp.region_text(axis, OLD_NAME_POSITION, OLD_NAME_TEXT, OLD_COLOR, NAME_FONT_SIZE, LABEL_FONT_FAMILY)
    slp.style_axes(axis, x_limits=X_LIMITS, y_limits=Y_LIMITS_MEV, x_ticks=X_TICKS, y_ticks=Y_TICKS_MEV,
                   y_tick_labels=Y_TICK_LABELS, y_scale="log", x_label=X_LABEL, y_label=Y_LABEL, title=TITLE,
                   label_font_size=AXIS_LABEL_FONT_SIZE, tick_font_size=TICK_LABEL_FONT_SIZE,
                   font_family=LABEL_FONT_FAMILY)
    axis.minorticks_off()
    print("saved", slp.export(figure, OUTPUT_STEM, EXPORT_DPI))
    plt.show()

for panel in ("highT", "lowT"):
    ratio = slp.speed_ratio(iso_new[panel], iso_old[panel])
    print(f"{panel}: new/old over {ratio.size} common points: median {np.median(ratio):.3g}, "
          f"10-90% {np.percentile(ratio, 10):.3g}-{np.percentile(ratio, 90):.3g}, range {ratio.min():.3g}-{ratio.max():.3g}")"""

ISO_RATIO = r"""# Tunable plotting parameters
RATIO_COLORMAP = "magma"
RATIO_LIMITS_LOG10 = (-3.0, 0.0)
MARKER_SIZE = 18
INNER_REGION_COLOR = "#dceaf3"
OUTER_REGION_COLOR = "#f4dcc8"
COLORBAR_LABEL = r"$\log_{10}$ speed ratio"
COLORBAR_FRACTION = 0.046
COLORBAR_PAD = 0.03
FIGURE_SIZE = (7.2, 7.2)
FIGURE_DPI = 160
EXPORT_DPI = 220
X_LIMITS = (1.0, 6.0)
Y_LIMITS_MEV = (0.01, 100.0)
X_TICKS = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
Y_TICKS_MEV = (0.01, 0.1, 1.0, 10.0, 100.0)
Y_TICK_LABELS = ("0.01", "0.1", "1", "10", "100")
TITLE = "Isothermal speed: second law / $g$ matching"
X_LABEL = "Neutron matter $n_B$ [$n_0$]"
Y_LABEL = "Neutron matter temperature [MeV]"
AXIS_LABEL_FONT_SIZE = 21.0732
TICK_LABEL_FONT_SIZE = 21.0732
LABEL_FONT_FAMILY = "cmr10"
MATH_FONTSET = "cm"
SPLIT_TEMPERATURE_MEV = 10.0
OUTPUT_STEM = "local_analysis_results/26-12-16/isothermal-speed-ratio"

import matplotlib.pyplot as plt

with plt.rc_context({"mathtext.fontset": MATH_FONTSET, "axes.unicode_minus": False}):
    figure, axis = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI, constrained_layout=True)
    polygons = slp.iso_plot.gray_polygons(iso_curves, X_LIMITS, Y_LIMITS_MEV)
    axis.fill(*polygons["lower"].T, color=INNER_REGION_COLOR, zorder=0, linewidth=0)
    axis.fill(*polygons["upper"].T, color=OUTER_REGION_COLOR, zorder=0, linewidth=0)
    for panel, keep in (("highT", lambda T: T >= SPLIT_TEMPERATURE_MEV), ("lowT", lambda T: T < SPLIT_TEMPERATURE_MEV)):
        new, old = iso_new[panel], iso_old[panel]
        x, T = new["mesh"]["x"], new["mesh"]["T"]
        both = ((np.asarray(new["status"]).astype(str) == "accepted") & (np.asarray(old["status"]).astype(str) == "accepted")
                & keep(np.asarray(T)))
        points = axis.scatter(x[both], T[both], c=np.log10(new["speed_m_s"][both] / old["speed_m_s"][both]),
                              s=MARKER_SIZE, cmap=RATIO_COLORMAP, vmin=RATIO_LIMITS_LOG10[0], vmax=RATIO_LIMITS_LOG10[1],
                              linewidths=0, zorder=3)
    colorbar = figure.colorbar(points, ax=axis, fraction=COLORBAR_FRACTION, pad=COLORBAR_PAD)
    colorbar.set_label(COLORBAR_LABEL, fontsize=AXIS_LABEL_FONT_SIZE, fontfamily=LABEL_FONT_FAMILY)
    colorbar.ax.tick_params(labelsize=TICK_LABEL_FONT_SIZE, labelfontfamily=LABEL_FONT_FAMILY)
    slp.style_axes(axis, x_limits=X_LIMITS, y_limits=Y_LIMITS_MEV, x_ticks=X_TICKS, y_ticks=Y_TICKS_MEV,
                   y_tick_labels=Y_TICK_LABELS, y_scale="log", x_label=X_LABEL, y_label=Y_LABEL, title=TITLE,
                   label_font_size=AXIS_LABEL_FONT_SIZE, tick_font_size=TICK_LABEL_FONT_SIZE,
                   font_family=LABEL_FONT_FAMILY)
    axis.minorticks_off()
    print("saved", slp.export(figure, OUTPUT_STEM, EXPORT_DPI))
    plt.show()"""


def main():
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_markdown_cell(INTRO), nbformat.v4.new_code_cell(LOADER),
                nbformat.v4.new_markdown_cell(ADB_MD), nbformat.v4.new_code_cell(ADB_CONTOUR),
                nbformat.v4.new_code_cell(ADB_T0PLUS), nbformat.v4.new_code_cell(ADB_COMPARE),
                nbformat.v4.new_markdown_cell(ISO_MD), nbformat.v4.new_code_cell(ISO_LINEAR),
                nbformat.v4.new_code_cell(ISO_LOG), nbformat.v4.new_code_cell(ISO_COMPARE),
                nbformat.v4.new_code_cell(ISO_RATIO)]
    nb.metadata["kernelspec"] = dict(name="python3", display_name="Python 3", language="python")
    nbformat.write(nb, NOTEBOOK)
    print("wrote", NOTEBOOK)


if __name__ == "__main__":
    main()
