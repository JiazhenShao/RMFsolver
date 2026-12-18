"""Write 26-12-18.ipynb (root): isothermal analytic vs numerical speeds, both with the
second-law (affinity) choice of y_K(0+), RMFsolver v4.11.0. Read-only: loads saved payloads.

    ./bin/python3 new_paper_calculations/26-12-18/build_notebook.py
    PYTHONPATH=local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64:. \
        ./bin/jupyter nbconvert --to notebook --execute --inplace 26-12-18.ipynb
"""
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[2]

INTRO = r"""# Isothermal analytic speed with the second-law $y_K(0^+)$ (2026-12-18)

`analytic_velocity_isothermal_slow` now takes `interface_closure`, and since RMFsolver [v4.11.0] the second law is the default of it, `solve_front_isothermal_slow` and `solve_front_adiabatic_slow`.
At fixed $T$ and $P$ the two closures differ only in the condition that fixes $Y_K^{\rm iso}$:

| closure | condition |
|---|---|
| Gibbs ($g$ matching, published figures) | $\mu_n(0^-)=\mu_B(0^+)+y_K(0^+)\,\mu_K(0^+)$ |
| second law, $J_S(0^+)=J_S(0^-)$ | $\mu_n(0^-)=\mu_B(0^+)+\mu_K(0^+)$ |

The speed formula is unchanged and is evaluated at the new $y_K(0^+)$; to leading order $Y_K^{\rm iso,SL}=(Y_K^{\rm iso,Gibbs})^2/2$.
Payloads: analytic `new_paper_calculations/26-12-16/isothermal/{highT,lowT}/isothermal-*-analytic.npy` (jshaopc run 20261218-152951-q7k7, $\xi=-0.85$ stored, redrawn here exactly at $\xi=0$ from the saved $I_2$, $\lambda_n$, $y_K(0^+)$); numerical: the 2026-12-16 second-law contours. Gibbs counterparts: `new_paper_calculations/26-10-27/isothermal/`.
Figures go to `local_analysis_results/26-12-18/`."""

SETUP = r'''from pathlib import Path
import sys
import numpy as np

ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "RMFsolver/phase_velocity.py").is_file())
if str(ROOT / "new_paper_calculations/26-12-16") not in sys.path:
    sys.path.insert(0, str(ROOT / "new_paper_calculations/26-12-16"))
import second_law_plot as slp

XI = 0.0                 # every manuscript comparison uses xi = 0
C_M_S = 299792458.0
PANELS = ("highT", "lowT")


def load_analytic(version, panel):
    return slp.load(slp.PATHS["iso_" + version] / panel / f"isothermal-{panel}-analytic.npy")


def retuned(payload, xi):
    """Copy of an analytic payload with speed_m_s rescaled exactly to xi:
    v = c sqrt(2 I2 / (lambda_n^2 (1 - y_K)(1 + xi y_K))), with I2, lambda_n, y_K(0+) independent of xi."""
    speed = np.full(np.shape(payload["status"]), np.nan)
    for index in np.ndindex(speed.shape):
        r = payload["records"][index]
        if isinstance(r, dict) and r.get("status") == "accepted":
            a = r["a_0plus"]
            speed[index] = C_M_S * np.sqrt(2 * r["I2"] / (r["lambda_n"] ** 2 * (1 - a) * (1 + xi * a)))
    return dict(payload, speed_m_s=speed)


def field(payload, key):
    out = np.full(np.shape(payload["status"]), np.nan)
    for index in np.ndindex(out.shape):
        r = payload["records"][index]
        if isinstance(r, dict) and r.get("status") == "accepted":
            out[index] = r.get(key, np.nan)
    return out


ana = {v: {p: retuned(load_analytic(v, p), XI) for p in PANELS} for v in ("new", "old")}
num = {v: {p: slp.load_iso(p, v) for p in PANELS} for v in ("new", "old")}
iso_curves = slp.iso_boundaries("new")

for p in PANELS:
    a = ana["new"][p]
    good = [r for r in np.ravel(a["records"]) if isinstance(r, dict) and r.get("status") == "accepted"]
    print(f"{p}: analytic closure {sorted({r['interface_closure'] for r in good})}, "
          f"max |dJ_S/j_B| {max(abs(r['entropy_flux_jump_per_baryon']) for r in good):.1e}, "
          f"max |ceiling residual| {max(abs(r['a_0plus_max_residual']) for r in good):.1e} MeV, {slp.status_counts(a)}")
    y_new, y_old = field(a, "a_0plus"), field(ana["old"][p], "a_0plus")
    y_num = field(num["new"][p], "a_0plus")
    both = np.isfinite(y_new) & np.isfinite(y_num)
    print(f"   y_K(0+) analytic vs numerical second law: max |diff| {np.max(np.abs(y_new - y_num)[both]):.1e}")
    ok = np.isfinite(y_new) & np.isfinite(y_old) & (y_old < 0.3)
    q = y_new[ok] / (y_old[ok] ** 2 / 2)
    print(f"   Y_K(SL) / [Y_K(Gibbs)^2/2] where Y_K(Gibbs) < 0.3: median {np.median(q):.3f}, range {q.min():.3f}-{q.max():.3f}")
    for label, n, d in (("analytic SL / numerical SL", ana["new"][p], num["new"][p]),
                        ("analytic Gibbs / numerical Gibbs", ana["old"][p], num["old"][p]),
                        ("analytic SL / analytic Gibbs", ana["new"][p], ana["old"][p])):
        r = slp.speed_ratio(n, d)
        print(f"   {label:<34} n={r.size:4d}: median {np.median(r):.3g}, "
              f"10-90% {np.percentile(r, 10):.3g}-{np.percentile(r, 90):.3g}, range {r.min():.3g}-{r.max():.3g}")
'''

LOG_FIGURE = r'''# Tunable plotting parameters
LEVELS_M_S = (1.0, 10.0, 100.0, 1000.0, 1e4, 1e5)
NUMERICAL_COLOR = "#0063b8"
ANALYTIC_COLOR = "#c86100"
NUMERICAL_LINE_STYLE = "-"
ANALYTIC_LINE_STYLE = "--"
LINE_WIDTH = 2.0
UPSAMPLE = 8
SPLIT_TEMPERATURE_MEV = 10.0
NUMERICAL_LABEL_TEMPERATURES_MEV = {1.0: 30.0, 10.0: 3.0, 100.0: 0.5, 1000.0: 0.1, 1e4: 0.03, 1e5: 0.014}
ANALYTIC_LABEL_TEMPERATURES_MEV = {1.0: 60.0, 10.0: 8.0, 100.0: 1.2, 1000.0: 0.25, 1e4: 0.06}
CONTOUR_LABEL_FORMAT = {1.0: "1", 10.0: "10", 100.0: "100", 1000.0: "1k", 1e4: "10k", 1e5: "100k"}
CONTOUR_LABEL_FONT_SIZE = 17
NUMERICAL_NAME_TEXT = "Numerical"
NUMERICAL_NAME_POSITION = (2.05, 0.02)
ANALYTIC_NAME_TEXT = "Analytic"
ANALYTIC_NAME_POSITION = (2.05, 0.045)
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
TITLE = 'Isothermal speed, second law [$\\mathrm{m\\,s^{-1}}$]'
X_LABEL = "Neutron matter $n_B$ [$n_0$]"
Y_LABEL = "Neutron matter temperature [MeV]"
AXIS_LABEL_FONT_SIZE = 21.0732
TICK_LABEL_FONT_SIZE = 21.0732
LABEL_FONT_FAMILY = "cmr10"
MATH_FONTSET = "cm"
OUTPUT_STEM = "local_analysis_results/26-12-18/isothermal-second-law-analytic-numerical-logT"

import matplotlib.pyplot as plt

with plt.rc_context({"mathtext.fontset": MATH_FONTSET, "axes.unicode_minus": False}):
    figure, axis = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI, constrained_layout=True)
    polygons = slp.iso_plot.gray_polygons(iso_curves, X_LIMITS, Y_LIMITS_MEV)
    axis.fill(*polygons["lower"].T, color=INNER_REGION_COLOR, zorder=0, linewidth=0)
    axis.fill(*polygons["upper"].T, color=OUTER_REGION_COLOR, zorder=0, linewidth=0)
    for payloads, color, style, targets in ((num["new"], NUMERICAL_COLOR, NUMERICAL_LINE_STYLE, NUMERICAL_LABEL_TEMPERATURES_MEV),
                                            (ana["new"], ANALYTIC_COLOR, ANALYTIC_LINE_STYLE, ANALYTIC_LABEL_TEMPERATURES_MEV)):
        lines = slp.iso_full_lines(payloads["lowT"], payloads["highT"], LEVELS_M_S, UPSAMPLE, SPLIT_TEMPERATURE_MEV)
        slp.line_set(axis, lines, [color] * len(LEVELS_M_S), style, LINE_WIDTH, 3)
        slp.label_lines(axis, lines, [color] * len(LEVELS_M_S), targets, CONTOUR_LABEL_FONT_SIZE,
                        LABEL_FONT_FAMILY, fmt=CONTOUR_LABEL_FORMAT, log_T=True)
    slp.region_text(axis, NUMERICAL_NAME_POSITION, NUMERICAL_NAME_TEXT, NUMERICAL_COLOR, NAME_FONT_SIZE, LABEL_FONT_FAMILY)
    slp.region_text(axis, ANALYTIC_NAME_POSITION, ANALYTIC_NAME_TEXT, ANALYTIC_COLOR, NAME_FONT_SIZE, LABEL_FONT_FAMILY)
    slp.style_axes(axis, x_limits=X_LIMITS, y_limits=Y_LIMITS_MEV, x_ticks=X_TICKS, y_ticks=Y_TICKS_MEV,
                   y_tick_labels=Y_TICK_LABELS, y_scale="log", x_label=X_LABEL, y_label=Y_LABEL, title=TITLE,
                   label_font_size=AXIS_LABEL_FONT_SIZE, tick_font_size=TICK_LABEL_FONT_SIZE,
                   font_family=LABEL_FONT_FAMILY)
    axis.minorticks_off()
    print("saved", slp.export(figure, OUTPUT_STEM, EXPORT_DPI))
    plt.show()
'''

LINEAR_FIGURE = r'''# Tunable plotting parameters
LEVELS_M_S = (10.0, 20.0, 50.0, 100.0, 200.0, 500.0)
NUMERICAL_COLOR = "#0063b8"
ANALYTIC_COLOR = "#c86100"
NUMERICAL_LINE_STYLE = "-"
ANALYTIC_LINE_STYLE = "--"
LINE_WIDTH = 2.0
UPSAMPLE = 8
NUMERICAL_LABEL_TEMPERATURES_MEV = {10.0: 14.0, 20.0: 70.0, 50.0: 50.0, 100.0: 35.0, 200.0: 20.0, 500.0: 12.0}
ANALYTIC_LABEL_TEMPERATURES_MEV = {10.0: 30.0, 20.0: 50.0, 50.0: 35.0, 100.0: 25.0, 200.0: 15.0, 500.0: 45.0}
CONTOUR_LABEL_FORMAT = "%g"
CONTOUR_LABEL_FONT_SIZE = 17
NUMERICAL_NAME_TEXT = "Numerical"
NUMERICAL_NAME_POSITION = (1.75, 26.0)    # inside the quark-matter-not-favored region
ANALYTIC_NAME_TEXT = "Analytic"
ANALYTIC_NAME_POSITION = (1.75, 17.0)
NAME_FONT_SIZE = 21.0732
INNER_REGION_COLOR = "#dceaf3"
OUTER_REGION_COLOR = "#f4dcc8"
FIGURE_SIZE = (7.2, 7.2)
FIGURE_DPI = 160
EXPORT_DPI = 220
X_LIMITS = (1.0, 5.5)
Y_LIMITS_MEV = (8.0, 100.0)
X_TICKS = (1.0, 2.0, 3.0, 4.0, 5.0)
Y_TICKS_MEV = (20.0, 40.0, 60.0, 80.0, 100.0)
TITLE = 'Isothermal speed, second law [$\\mathrm{m\\,s^{-1}}$]'
X_LABEL = "Neutron matter $n_B$ [$n_0$]"
Y_LABEL = "Neutron matter temperature [MeV]"
AXIS_LABEL_FONT_SIZE = 21.0732
TICK_LABEL_FONT_SIZE = 21.0732
LABEL_FONT_FAMILY = "cmr10"
MATH_FONTSET = "cm"
OUTPUT_STEM = "local_analysis_results/26-12-18/isothermal-second-law-analytic-numerical-linear"

import matplotlib.pyplot as plt

with plt.rc_context({"mathtext.fontset": MATH_FONTSET, "axes.unicode_minus": False}):
    figure, axis = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI, constrained_layout=True)
    polygons = slp.iso_plot.gray_polygons(iso_curves, X_LIMITS, Y_LIMITS_MEV)
    axis.fill(*polygons["lower"].T, color=INNER_REGION_COLOR, zorder=0, linewidth=0)
    axis.fill(*polygons["upper"].T, color=OUTER_REGION_COLOR, zorder=0, linewidth=0)
    for payload, color, style, targets in ((num["new"]["highT"], NUMERICAL_COLOR, NUMERICAL_LINE_STYLE, NUMERICAL_LABEL_TEMPERATURES_MEV),
                                           (ana["new"]["highT"], ANALYTIC_COLOR, ANALYTIC_LINE_STYLE, ANALYTIC_LABEL_TEMPERATURES_MEV)):
        lines = slp.polar_lines(payload, LEVELS_M_S, UPSAMPLE)
        slp.line_set(axis, lines, [color] * len(LEVELS_M_S), style, LINE_WIDTH, 3)
        slp.label_lines(axis, lines, [color] * len(LEVELS_M_S), targets, CONTOUR_LABEL_FONT_SIZE,
                        LABEL_FONT_FAMILY, fmt=CONTOUR_LABEL_FORMAT)
    slp.region_text(axis, NUMERICAL_NAME_POSITION, NUMERICAL_NAME_TEXT, NUMERICAL_COLOR, NAME_FONT_SIZE, LABEL_FONT_FAMILY)
    slp.region_text(axis, ANALYTIC_NAME_POSITION, ANALYTIC_NAME_TEXT, ANALYTIC_COLOR, NAME_FONT_SIZE, LABEL_FONT_FAMILY)
    slp.style_axes(axis, x_limits=X_LIMITS, y_limits=Y_LIMITS_MEV, x_ticks=X_TICKS, y_ticks=Y_TICKS_MEV,
                   x_label=X_LABEL, y_label=Y_LABEL, title=TITLE,
                   label_font_size=AXIS_LABEL_FONT_SIZE, tick_font_size=TICK_LABEL_FONT_SIZE,
                   font_family=LABEL_FONT_FAMILY)
    print("saved", slp.export(figure, OUTPUT_STEM, EXPORT_DPI))
    plt.show()
'''

RATIO_FIGURE = r'''# Tunable plotting parameters
SECOND_LAW_COLOR = "#0063b8"
GIBBS_COLOR = "0.45"
MARKER = "o"
MARKER_SIZE = 9
MARKER_ALPHA = 0.55
SECOND_LAW_NAME_TEXT = "Second law"
SECOND_LAW_NAME_POSITION = (0.04, 0.33)
GIBBS_NAME_TEXT = "Gibbs ($g$ matching)"
GIBBS_NAME_POSITION = (0.25, 2.4)
NAME_FONT_SIZE = 21.0732
UNITY_COLOR = "0.15"
UNITY_LINE_STYLE = ":"
UNITY_LINE_WIDTH = 1.4
FIGURE_SIZE = (7.2, 6.4)
FIGURE_DPI = 160
EXPORT_DPI = 220
X_LIMITS_MEV = (0.01, 100.0)
Y_LIMITS = (0.25, 5.0)
X_TICKS_MEV = (0.01, 0.1, 1.0, 10.0, 100.0)
X_TICK_LABELS = ("0.01", "0.1", "1", "10", "100")
Y_TICKS = (0.3, 1.0, 3.0)
Y_TICK_LABELS = ("0.3", "1", "3")
TITLE = "Analytic / numerical speed ($\\xi=0$)"
X_LABEL = "Neutron matter temperature [MeV]"
Y_LABEL = "Speed ratio"
AXIS_LABEL_FONT_SIZE = 21.0732
TICK_LABEL_FONT_SIZE = 21.0732
LABEL_FONT_FAMILY = "cmr10"
MATH_FONTSET = "cm"
OUTPUT_STEM = "local_analysis_results/26-12-18/isothermal-analytic-over-numerical-ratio"

import matplotlib.pyplot as plt


def ratio_points(analytic, numerical):
    both = (np.asarray(analytic["status"]).astype(str) == "accepted") & (np.asarray(numerical["status"]).astype(str) == "accepted")
    return (np.asarray(numerical["mesh"]["T"], float)[both],
            np.asarray(analytic["speed_m_s"], float)[both] / np.asarray(numerical["speed_m_s"], float)[both])


with plt.rc_context({"mathtext.fontset": MATH_FONTSET, "axes.unicode_minus": False}):
    figure, axis = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI, constrained_layout=True)
    axis.axhline(1.0, color=UNITY_COLOR, linestyle=UNITY_LINE_STYLE, linewidth=UNITY_LINE_WIDTH, zorder=1)
    for version, color in (("old", GIBBS_COLOR), ("new", SECOND_LAW_COLOR)):
        for p in PANELS:
            T, r = ratio_points(ana[version][p], num[version][p])
            axis.scatter(T, r, s=MARKER_SIZE, color=color, alpha=MARKER_ALPHA, marker=MARKER, linewidths=0, zorder=2)
    slp.region_text(axis, SECOND_LAW_NAME_POSITION, SECOND_LAW_NAME_TEXT, SECOND_LAW_COLOR, NAME_FONT_SIZE, LABEL_FONT_FAMILY)
    slp.region_text(axis, GIBBS_NAME_POSITION, GIBBS_NAME_TEXT, GIBBS_COLOR, NAME_FONT_SIZE, LABEL_FONT_FAMILY)
    axis.set_xscale("log")
    slp.style_axes(axis, x_limits=X_LIMITS_MEV, y_limits=Y_LIMITS, x_ticks=X_TICKS_MEV, y_ticks=Y_TICKS,
                   y_tick_labels=Y_TICK_LABELS, y_scale="log", x_label=X_LABEL, y_label=Y_LABEL, title=TITLE,
                   label_font_size=AXIS_LABEL_FONT_SIZE, tick_font_size=TICK_LABEL_FONT_SIZE,
                   font_family=LABEL_FONT_FAMILY, box_aspect=0.8)
    axis.set_xticks(X_TICKS_MEV, labels=X_TICK_LABELS)
    axis.minorticks_off()
    print("saved", slp.export(figure, OUTPUT_STEM, EXPORT_DPI))
    plt.show()
'''

cells = [nbformat.v4.new_markdown_cell(INTRO), nbformat.v4.new_code_cell(SETUP),
         nbformat.v4.new_markdown_cell("## Analytic vs numerical contours, both with the second-law $Y_K^{\\rm iso}$"),
         nbformat.v4.new_code_cell(LOG_FIGURE), nbformat.v4.new_code_cell(LINEAR_FIGURE),
         nbformat.v4.new_markdown_cell("## Analytic accuracy under each closure"),
         nbformat.v4.new_code_cell(RATIO_FIGURE)]
notebook = nbformat.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbformat.write(notebook, ROOT / "26-12-18.ipynb")
print("wrote", ROOT / "26-12-18.ipynb")
