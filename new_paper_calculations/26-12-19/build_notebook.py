"""Write 26-12-19.ipynb (root): adiabatic analytic and semi-analytic speeds at the second-law
interface (RMFsolver v4.12.0) against the 2026-12-16/18 numerical second-law contour.
Read-only: loads saved payloads, no solver calls.

    ./bin/python3 new_paper_calculations/26-12-19/build_notebook.py
    PYTHONPATH=local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64:. \
        ./bin/jupyter nbconvert --to notebook --execute --inplace 26-12-19.ipynb
"""
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[2]

INTRO = r"""# Adiabatic analytic speed at the second-law interface (2026-12-19)

Since RMFsolver [v4.12.0], `analytic_velocity_adiabatic_slow` and `semi_analytic_velocity_adiabatic_slow` take `interface_closure`. Omitting `T_0plus` gives the second law $J_S(0^+)=J_S(0^-)$, as in `solve_front_adiabatic_slow`. Passing `T_0plus` keeps the legacy prescribed interface, with unchanged results.

**Closed form (full analytic).** On the manuscript quadratic adiabat, $\mu_B$ is frozen, $\mu_K=2\mu_B y_K/9$, and the ellipse gives $T^2=2\mu_B^2(Y^2-y_K^2)/(81\pi^2)$ with $Y\equiv Y_K^{\rm adb}$. The retained heat relation is $h/n_B-\mu_B=2\mu_B Y^2/9$. With these, the PNM entropy flux per baryon flux contains no $\mu_B$:

$$
\frac{J_S(0^+)}{j_B}=\frac{h/n_B-\mu_B-\mu_K(0^+)}{T(0^+)}=\frac{\sqrt2\,\pi\,\bigl(Y^2-y_K(0^+)\bigr)}{\sqrt{Y^2-y_K^2(0^+)}} .
$$

Setting it equal to $s/n_B(0^-)$ gives

$$
y_K(0^+)=Y\,\frac{2\pi^2Y-\frac{s}{n_B}(0^-)\sqrt{2\pi^2(1-Y^2)+\left(\frac{s}{n_B}(0^-)\right)^2}}{2\pi^2+\left(\frac{s}{n_B}(0^-)\right)^2},
\qquad T(0^+)=\frac{\sqrt2\,\mu_B}{9\pi}\sqrt{Y^2-y_K^2(0^+)} .
$$

A cold upstream gives $y_K(0^+)=Y^2$. The model has no front when $s/n_B(0^-)\ge\sqrt2\,\pi Y$, which is its $s/n_B(\infty)$. It converts directly to $udd$ when $Y>1$ and $\sqrt2\,\pi\sqrt{Y^2-1}\ge s/n_B(0^-)$. The speed is the general manuscript integral (eq. speed_modified) evaluated at this $y_K(0^+)$ instead of the cold endpoint $y_K(0^+)=Y$.

**Semi-analytic.** This uses the full-EOS second-law interface of the numerical solver (the shared helper `_adiabatic_second_law_path`) and the full-EOS conserved-path $I_2$. It therefore differs from the BVP only through $\xi$: $(u_{\rm semi}/u_{\rm num})^2=1+\xi_{\rm eff}\,y_K(0^+)$ at $\xi=0$.

Payloads:
- `new_paper_calculations/26-12-19/adiabatic/adiabatic-second-law-{analytic,semi}.npy` (`run_analytic_second_law.py`), at $\xi=0$ with $I_2$, $\lambda_n$ and $y_K(0^+)$ stored.
- The numerical reference is `new_paper_calculations/26-12-16/adiabatic/adiabatic-second-law.npy` (690 points, 170 MeV panel).

Figures go to `local_analysis_results/26-12-19/`. The manuscript is not touched."""

SETUP = r'''from pathlib import Path
import sys
import numpy as np

ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "RMFsolver/phase_velocity.py").is_file())
if str(ROOT / "new_paper_calculations/26-12-16") not in sys.path:
    sys.path.insert(0, str(ROOT / "new_paper_calculations/26-12-16"))
import second_law_plot as slp

HERE = ROOT / "new_paper_calculations/26-12-19/adiabatic"
num = slp.load(slp.PATHS["adiabatic_new"])
ana = slp.load(HERE / "adiabatic-second-law-analytic.npy")
semi = slp.load(HERE / "adiabatic-second-law-semi.npy")
num_regions, num_edges = slp.adiabatic_region_polygons(num)


def as_mesh_payload(method):
    """A method payload on the numerical polar mesh, accepted where the method gives a front."""
    ok = np.zeros(num["status"].shape, bool)
    for r in method["records"]:
        ok[r["i"], r["j"]] = bool(r.get("success")) and np.isfinite(r.get("velocity_m_s", np.nan))
    return dict(num, speed_m_s=np.where(ok, method["velocity_m_s"], np.nan),
                status=np.where(ok, "accepted", "no_front"), a_0plus=method["a_0plus"],
                T_0plus=method["T_0plus"])


def model_edge_curves(payload):
    """Closed-form-model edges on the dense rays, as (x, T) ordered in theta."""
    curves = {}
    for name in ("blue", "inner", "outer"):
        rows = sorted((e for e in payload["dense_edges"] if np.isfinite(e["rho_" + name])), key=lambda e: e["theta"])
        curves[name] = (np.array([e["x_" + name] for e in rows]), np.array([e["T_" + name] for e in rows]))
    return curves


def bracket(z):
    """24/7 - 3 (1-z)^(1/6) - (3/7)(1-z)^(7/6), z = y_K(0+)^2 / Y^2."""
    log = np.log1p(-z)
    return -3 * np.expm1(log / 6) - 3 / 7 * np.expm1(7 * log / 6)


ana_mesh, semi_mesh = as_mesh_payload(ana), as_mesh_payload(semi)
model_edges = model_edge_curves(ana)
accepted = num["status"].astype(str) == "accepted"
v_num, y_num, T0_num = num["speed_m_s"], num["a_0plus"], num["T_0plus"]
v_ana, y_ana, T0_ana, Y = ana["velocity_m_s"], ana["a_0plus"], ana["T_0plus"], ana["A_adb"]
v_semi, y_semi, T0_semi = semi["velocity_m_s"], semi["a_0plus"], semi["T_0plus"]
both_ana = accepted & np.isfinite(v_ana)
both_semi = accepted & np.isfinite(v_semi)
# Diagnostic split: the closed-form speed re-evaluated at the exact (full-EOS) y_K(0+), all else fixed.
with np.errstate(invalid="ignore", divide="ignore"):
    v_ana_exact_y = v_ana * np.sqrt(bracket((y_num / Y) ** 2) / bracket((y_ana / Y) ** 2) * (1 - y_ana) / (1 - y_num))
    xi_eff = ((v_semi / v_num) ** 2 - 1) / y_num


def stats(label, r):
    r = r[np.isfinite(r)]
    print(f"{label:<44} n={r.size:3d}  median {np.median(r):.3g}  10-90% {np.percentile(r, 10):.3g}-"
          f"{np.percentile(r, 90):.3g}  range {r.min():.3g}-{r.max():.3g}")


print("numerical:", slp.status_counts(num))
for name, p in (("analytic", ana), ("semi", semi)):
    statuses = [str(r["status"]) for r in p["records"]]
    print(f"{name}: {len(statuses)} points;", {s: statuses.count(s) for s in sorted(set(statuses))},
          f"| max |dJ_S/j_B| {np.nanmax(np.abs(p['entropy_flux_jump_per_baryon'])):.1e}",
          f"| scipy {p['identity']['versions']['scipy']}")
rel = np.abs(y_semi / y_num - 1)[both_semi]
print(f"semi vs numerical interface: max |y_K/y_K - 1| {rel.max():.1e}, "
      f"max |T(0+) diff| {np.abs(T0_semi - T0_num)[both_semi].max():.1e} MeV")
stats("closed-form y_K(0+) / exact", (y_ana / y_num)[both_ana])
stats("closed-form T(0+) / exact", (T0_ana / T0_num)[both_ana])
stats("analytic / numerical speed (xi = 0)", (v_ana / v_num)[both_ana])
stats("analytic at exact y_K(0+) / numerical", (v_ana_exact_y / v_num)[both_ana])
stats("semi / numerical speed (xi = 0)", (v_semi / v_num)[both_semi])
stats("xi_eff from semi / numerical", xi_eff[both_semi])
for lo, hi in ((0, 0.05), (0.05, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 0.9), (0.9, 1.0)):
    band = both_ana & (y_num >= lo) & (y_num < hi)
    if band.any():
        stats(f"  y_K in [{lo}, {hi}): analytic / numerical", (v_ana / v_num)[band])
        stats(f"  y_K in [{lo}, {hi}): semi / numerical", (v_semi / v_num)[band & both_semi])
        stats(f"  y_K in [{lo}, {hi}): xi_eff", xi_eff[band & both_semi])
lost = accepted & ~np.isfinite(v_ana)
print(f"numerical fronts with no closed-form front: {lost.sum()}",
      sorted({str(r['status']) for r in ana['records'] if not r.get('success')}))
print("edges on the T = 0 axis and the 1 n0 axis (x in n0, T in MeV):")
for name in ("blue", "inner", "outer"):
    for label, curves in (("numerical", num_edges), ("model", model_edges)):
        x, T = curves[name]
        if x.size:
            print(f"   {name:<6}{label:<10} T=0: x = {x[np.argmin(T)]:.4f}   x=1: T = {T[np.argmin(np.abs(x - 1))]:.2f}")
'''

CONTOUR_TEMPLATE = r'''# Tunable plotting parameters
# Text at the 10 pt manuscript body size (21.07 pt at 7.2 in), contour labels 17 pt (user, 2026-11-06).
LEVELS_M_S = (1.0, 10.0, 100.0, 1000.0)
NUMERICAL_COLOR = "#0063b8"
METHOD_COLOR = "#c86100"
NUMERICAL_LINE_STYLE = "-"
METHOD_LINE_STYLE = "--"
LINE_WIDTH = 2.0
CONTOUR_ZORDER = 3
RADIAL_UPSAMPLE = 8
NUMERICAL_LABEL_TEMPERATURES_MEV = __NUM_LABELS__
METHOD_LABEL_TEMPERATURES_MEV = __METHOD_LABELS__
CONTOUR_LABEL_FORMAT = {1.0: "1", 10.0: "10", 100.0: "100", 1000.0: "1000"}
CONTOUR_LABEL_FONT_SIZE = 17
CONTOUR_LABEL_BOX_PAD = 0.08
NO_FRONT_REGION_COLOR = "#dceaf3"
NM_STABLE_REGION_COLOR = "#f2c9c9"
DIRECT_UDD_REGION_COLOR = "#f4dcc8"
NUMERICAL_EDGE_COLOR = "0.35"
NUMERICAL_EDGE_LINE_WIDTH = 0.8
SHOW_MODEL_EDGES = __SHOW_MODEL_EDGES__
MODEL_EDGE_LINE_STYLE = ":"
MODEL_EDGE_LINE_WIDTH = 2.0
NUMERICAL_NAME_TEXT = "Numerical"
NUMERICAL_NAME_POSITION = (1.75, 30.0)    # inside the quark-matter-not-favored region
METHOD_NAME_TEXT = "__METHOD_NAME__"
METHOD_NAME_POSITION = (1.75, 15.0)
NAME_FONT_SIZE = 21.0732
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
OUTPUT_STEM = "local_analysis_results/26-12-19/__STEM__"

import matplotlib.pyplot as plt

method_mesh = __METHOD_MESH__
with plt.rc_context({"mathtext.fontset": MATH_FONTSET, "axes.unicode_minus": False}):
    figure, axis = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI, constrained_layout=True)
    for name, color in (("no_front", NO_FRONT_REGION_COLOR), ("nm_stable", NM_STABLE_REGION_COLOR),
                        ("direct_udd", DIRECT_UDD_REGION_COLOR)):
        axis.fill(*num_regions[name].T, color=color, zorder=0, linewidth=0)
    for name in ("blue", "inner", "outer"):
        axis.plot(*num_edges[name], color=NUMERICAL_EDGE_COLOR, linewidth=NUMERICAL_EDGE_LINE_WIDTH, zorder=1)
        if SHOW_MODEL_EDGES and model_edges[name][0].size:
            axis.plot(*model_edges[name], color=METHOD_COLOR, linestyle=MODEL_EDGE_LINE_STYLE,
                      linewidth=MODEL_EDGE_LINE_WIDTH, zorder=2)
    for payload, color, style, targets in ((num, NUMERICAL_COLOR, NUMERICAL_LINE_STYLE, NUMERICAL_LABEL_TEMPERATURES_MEV),
                                           (method_mesh, METHOD_COLOR, METHOD_LINE_STYLE, METHOD_LABEL_TEMPERATURES_MEV)):
        lines = slp.polar_lines(slp.adiabatic_pseudo_payload(payload), LEVELS_M_S, RADIAL_UPSAMPLE)
        slp.line_set(axis, lines, [color] * len(LEVELS_M_S), style, LINE_WIDTH, CONTOUR_ZORDER)
        slp.label_lines(axis, lines, [color] * len(LEVELS_M_S), targets, CONTOUR_LABEL_FONT_SIZE,
                        LABEL_FONT_FAMILY, box_pad=CONTOUR_LABEL_BOX_PAD, fmt=CONTOUR_LABEL_FORMAT)
    slp.region_text(axis, NUMERICAL_NAME_POSITION, NUMERICAL_NAME_TEXT, NUMERICAL_COLOR, NAME_FONT_SIZE, LABEL_FONT_FAMILY)
    slp.region_text(axis, METHOD_NAME_POSITION, METHOD_NAME_TEXT, METHOD_COLOR, NAME_FONT_SIZE, LABEL_FONT_FAMILY)
    slp.style_axes(axis, x_limits=X_LIMITS, y_limits=Y_LIMITS_MEV, x_ticks=X_TICKS, y_ticks=Y_TICKS_MEV,
                   x_label=X_LABEL, y_label=Y_LABEL, title=TITLE, label_font_size=AXIS_LABEL_FONT_SIZE,
                   tick_font_size=TICK_LABEL_FONT_SIZE, font_family=LABEL_FONT_FAMILY)
    print("saved", slp.export(figure, OUTPUT_STEM, EXPORT_DPI))
    plt.show()
'''


def contour_cell(method_mesh, name, stem, show_model_edges, num_labels, method_labels):
    return (CONTOUR_TEMPLATE.replace("__METHOD_MESH__", method_mesh).replace("__METHOD_NAME__", name)
            .replace("__STEM__", stem).replace("__SHOW_MODEL_EDGES__", str(show_model_edges))
            .replace("__NUM_LABELS__", num_labels).replace("__METHOD_LABELS__", method_labels))


ANALYTIC_CONTOUR = contour_cell("ana_mesh", "Analytic", "adiabatic-second-law-analytic-numerical", True,
                                "{1.0: 8.0, 10.0: 20.0, 100.0: 40.0, 1000.0: 75.0}",
                                "{1.0: 52.0, 10.0: 36.0, 100.0: 100.0, 1000.0: 4.0}")
SEMI_CONTOUR = contour_cell("semi_mesh", "Semi-analytic", "adiabatic-second-law-semi-numerical", False,
                            "{1.0: 8.0, 10.0: 20.0, 100.0: 40.0, 1000.0: 75.0}",
                            "{1.0: 50.0, 10.0: 60.0, 100.0: 100.0, 1000.0: 30.0}")

RATIO_FIGURE = r'''# Tunable plotting parameters
ANALYTIC_COLOR = "#c86100"
SEMI_COLOR = "#0063b8"
EXACT_Y_COLOR = "0.45"
MARKER = "o"
MARKER_SIZE = 16
MARKER_ALPHA = 0.7
SHOW_EXACT_Y = True                       # closed-form speed at the exact y_K(0+): isolates the I2 model error
ANALYTIC_NAME_TEXT = "Analytic"
ANALYTIC_NAME_POSITION = (0.12, 2.6)
EXACT_Y_NAME_TEXT = "Analytic at exact $y_K(0^+)$"
EXACT_Y_NAME_POSITION = (0.40, 0.48)
SEMI_NAME_TEXT = "Semi-analytic"
SEMI_NAME_POSITION = (0.55, 0.3)
NAME_FONT_SIZE = 21.0732
UNITY_COLOR = "0.15"
UNITY_LINE_STYLE = ":"
UNITY_LINE_WIDTH = 1.4
FIGURE_SIZE = (7.2, 6.4)
FIGURE_DPI = 160
EXPORT_DPI = 220
X_LIMITS = (0.0, 1.0)
Y_LIMITS = (0.15, 5.0)
X_TICKS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
Y_TICKS = (0.2, 0.5, 1.0, 2.0, 5.0)
Y_TICK_LABELS = ("0.2", "0.5", "1", "2", "5")
TITLE = "Speed / numerical speed ($\\xi=0$)"
X_LABEL = "Numerical $y_K(0^+)$"
Y_LABEL = "Speed ratio"
AXIS_LABEL_FONT_SIZE = 21.0732
TICK_LABEL_FONT_SIZE = 21.0732
LABEL_FONT_FAMILY = "cmr10"
MATH_FONTSET = "cm"
OUTPUT_STEM = "local_analysis_results/26-12-19/adiabatic-second-law-speed-ratio"

import matplotlib.pyplot as plt

with plt.rc_context({"mathtext.fontset": MATH_FONTSET, "axes.unicode_minus": False}):
    figure, axis = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI, constrained_layout=True)
    axis.axhline(1.0, color=UNITY_COLOR, linestyle=UNITY_LINE_STYLE, linewidth=UNITY_LINE_WIDTH, zorder=1)
    series = [(both_semi, v_semi, SEMI_COLOR), (both_ana, v_ana, ANALYTIC_COLOR)]
    if SHOW_EXACT_Y:
        series.insert(1, (both_ana, v_ana_exact_y, EXACT_Y_COLOR))
    for mask, values, color in series:
        axis.scatter(y_num[mask], values[mask] / v_num[mask], s=MARKER_SIZE, color=color, alpha=MARKER_ALPHA,
                     marker=MARKER, linewidths=0, zorder=2)
    slp.region_text(axis, ANALYTIC_NAME_POSITION, ANALYTIC_NAME_TEXT, ANALYTIC_COLOR, NAME_FONT_SIZE, LABEL_FONT_FAMILY)
    if SHOW_EXACT_Y:
        slp.region_text(axis, EXACT_Y_NAME_POSITION, EXACT_Y_NAME_TEXT, EXACT_Y_COLOR, NAME_FONT_SIZE, LABEL_FONT_FAMILY)
    slp.region_text(axis, SEMI_NAME_POSITION, SEMI_NAME_TEXT, SEMI_COLOR, NAME_FONT_SIZE, LABEL_FONT_FAMILY)
    slp.style_axes(axis, x_limits=X_LIMITS, y_limits=Y_LIMITS, x_ticks=X_TICKS, y_ticks=Y_TICKS,
                   y_tick_labels=Y_TICK_LABELS, y_scale="log", x_label=X_LABEL, y_label=Y_LABEL, title=TITLE,
                   label_font_size=AXIS_LABEL_FONT_SIZE, tick_font_size=TICK_LABEL_FONT_SIZE,
                   font_family=LABEL_FONT_FAMILY, box_aspect=0.8)
    axis.set_yticks(Y_TICKS, labels=Y_TICK_LABELS)
    axis.minorticks_off()
    print("saved", slp.export(figure, OUTPUT_STEM, EXPORT_DPI))
    plt.show()
'''

RATIO_MAP = r'''# Tunable plotting parameters
RATIO_COLORMAP = "RdBu_r"
RATIO_LIMITS = (0.25, 4.0)               # log-symmetric about 1
MARKER = "o"
MARKER_SIZE = 46
EDGE_COLOR = "0.35"
EDGE_LINE_WIDTH = 0.8
COLORBAR_LABEL = "Analytic / numerical speed"
COLORBAR_TICKS = (0.25, 0.5, 1.0, 2.0, 4.0)
COLORBAR_TICK_LABELS = ("0.25", "0.5", "1", "2", "4")
COLORBAR_FRACTION = 0.046
COLORBAR_PAD = 0.03
FIGURE_SIZE = (8.4, 7.2)
FIGURE_DPI = 160
EXPORT_DPI = 220
X_LIMITS = (1.0, 5.5)
Y_LIMITS_MEV = (0.0, 170.0)
X_TICKS = (1.0, 2.0, 3.0, 4.0, 5.0)
Y_TICKS_MEV = (0.0, 40.0, 80.0, 120.0, 160.0)
TITLE = "Analytic / numerical ($\\xi=0$)"
X_LABEL = "Neutron matter $n_B$ [$n_0$]"
Y_LABEL = "Neutron matter temperature [MeV]"
AXIS_LABEL_FONT_SIZE = 24.5854            # 21.07 pt scaled to the 8.4 in width
TICK_LABEL_FONT_SIZE = 24.5854
LABEL_FONT_FAMILY = "cmr10"
MATH_FONTSET = "cm"
OUTPUT_STEM = "local_analysis_results/26-12-19/adiabatic-second-law-analytic-ratio-map"

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

with plt.rc_context({"mathtext.fontset": MATH_FONTSET, "axes.unicode_minus": False}):
    figure, axis = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI, constrained_layout=True)
    for name in ("blue", "inner", "outer"):
        axis.plot(*num_edges[name], color=EDGE_COLOR, linewidth=EDGE_LINE_WIDTH, zorder=1)
    points = axis.scatter(num["x"][both_ana], num["T"][both_ana], c=(v_ana / v_num)[both_ana], s=MARKER_SIZE,
                          marker=MARKER, cmap=RATIO_COLORMAP, norm=LogNorm(*RATIO_LIMITS), linewidths=0, zorder=2)
    bar = figure.colorbar(points, ax=axis, fraction=COLORBAR_FRACTION, pad=COLORBAR_PAD)
    bar.set_ticks(COLORBAR_TICKS, labels=COLORBAR_TICK_LABELS)
    bar.minorticks_off()
    bar.set_label(COLORBAR_LABEL, fontsize=AXIS_LABEL_FONT_SIZE, fontfamily=LABEL_FONT_FAMILY)
    bar.ax.tick_params(labelsize=TICK_LABEL_FONT_SIZE, labelfontfamily=LABEL_FONT_FAMILY)
    slp.style_axes(axis, x_limits=X_LIMITS, y_limits=Y_LIMITS_MEV, x_ticks=X_TICKS, y_ticks=Y_TICKS_MEV,
                   x_label=X_LABEL, y_label=Y_LABEL, title=TITLE, label_font_size=AXIS_LABEL_FONT_SIZE,
                   tick_font_size=TICK_LABEL_FONT_SIZE, font_family=LABEL_FONT_FAMILY)
    print("saved", slp.export(figure, OUTPUT_STEM, EXPORT_DPI))
    plt.show()
'''

INTERFACE_FIGURE = r'''# Tunable plotting parameters
POINT_COLOR = "#c86100"
MARKER = "o"
MARKER_SIZE = 16
MARKER_ALPHA = 0.7
DIAGONAL_COLOR = "0.15"
DIAGONAL_LINE_STYLE = ":"
DIAGONAL_LINE_WIDTH = 1.4
FIGURE_SIZE = (14.4, 7.2)
FIGURE_DPI = 160
EXPORT_DPI = 220
Y_LIMITS = (0.0, 1.0)
Y_X_TICKS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
Y_Y_TICKS = (0.2, 0.4, 0.6, 0.8, 1.0)          # no second zero at the corner
T0_LIMITS_MEV = (0.0, 70.0)
T0_X_TICKS_MEV = (0.0, 20.0, 40.0, 60.0)
T0_Y_TICKS_MEV = (20.0, 40.0, 60.0)
Y_TITLE = "Interface $y_K(0^+)$"
T0_TITLE = "Interface $T(0^+)$ [MeV]"
X_LABEL = "Numerical (full EOS)"
Y_LABEL = "Closed-form model"
AXIS_LABEL_FONT_SIZE = 21.0732            # each panel is 7.2 in wide
TICK_LABEL_FONT_SIZE = 21.0732
LABEL_FONT_FAMILY = "cmr10"
MATH_FONTSET = "cm"
OUTPUT_STEM = "local_analysis_results/26-12-19/adiabatic-second-law-interface-model-vs-exact"

import matplotlib.pyplot as plt

with plt.rc_context({"mathtext.fontset": MATH_FONTSET, "axes.unicode_minus": False}):
    figure, axes = plt.subplots(1, 2, figsize=FIGURE_SIZE, dpi=FIGURE_DPI, constrained_layout=True)
    for axis, exact, model, limits, x_ticks, y_ticks, title in (
            (axes[0], y_num, y_ana, Y_LIMITS, Y_X_TICKS, Y_Y_TICKS, Y_TITLE),
            (axes[1], T0_num, T0_ana, T0_LIMITS_MEV, T0_X_TICKS_MEV, T0_Y_TICKS_MEV, T0_TITLE)):
        axis.plot(limits, limits, color=DIAGONAL_COLOR, linestyle=DIAGONAL_LINE_STYLE, linewidth=DIAGONAL_LINE_WIDTH, zorder=1)
        axis.scatter(exact[both_ana], model[both_ana], s=MARKER_SIZE, color=POINT_COLOR, alpha=MARKER_ALPHA,
                     marker=MARKER, linewidths=0, zorder=2)
        slp.style_axes(axis, x_limits=limits, y_limits=limits, x_ticks=x_ticks, y_ticks=y_ticks, x_label=X_LABEL,
                       y_label=Y_LABEL, title=title, label_font_size=AXIS_LABEL_FONT_SIZE,
                       tick_font_size=TICK_LABEL_FONT_SIZE, font_family=LABEL_FONT_FAMILY)
    print("saved", slp.export(figure, OUTPUT_STEM, EXPORT_DPI))
    plt.show()
'''

XI_FIGURE = r'''# Tunable plotting parameters
POINT_COLOR = "#0063b8"
MARKER = "o"
MARKER_SIZE = 16
MARKER_ALPHA = 0.7
REFERENCE_XI = (0.0, -0.85)               # manuscript xi and the earlier best constant
REFERENCE_COLORS = ("0.15", "#b31a40")
REFERENCE_LINE_STYLE = ":"
REFERENCE_LINE_WIDTH = 1.4
REFERENCE_TEXTS = ("$\\xi=0$", "$\\xi=-0.85$")
REFERENCE_TEXT_X = 0.85
REFERENCE_TEXT_OFFSET = 0.07
NAME_FONT_SIZE = 21.0732
FIGURE_SIZE = (7.2, 6.4)
FIGURE_DPI = 160
EXPORT_DPI = 220
X_LIMITS = (0.0, 1.0)
Y_LIMITS = (-1.05, 0.3)
X_TICKS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
Y_TICKS = (-1.0, -0.5, 0.0)
TITLE = "Effective $\\xi$ (semi-analytic vs numerical)"
X_LABEL = "Numerical $y_K(0^+)$"
Y_LABEL = "$\\xi_{\\rm eff}$"
AXIS_LABEL_FONT_SIZE = 21.0732
TICK_LABEL_FONT_SIZE = 21.0732
LABEL_FONT_FAMILY = "cmr10"
MATH_FONTSET = "cm"
OUTPUT_STEM = "local_analysis_results/26-12-19/adiabatic-second-law-xi-eff"

import matplotlib.pyplot as plt

with plt.rc_context({"mathtext.fontset": MATH_FONTSET, "axes.unicode_minus": False}):
    figure, axis = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI, constrained_layout=True)
    for value, color, text in zip(REFERENCE_XI, REFERENCE_COLORS, REFERENCE_TEXTS):
        axis.axhline(value, color=color, linestyle=REFERENCE_LINE_STYLE, linewidth=REFERENCE_LINE_WIDTH, zorder=1)
        slp.region_text(axis, (REFERENCE_TEXT_X, value + REFERENCE_TEXT_OFFSET), text, color, NAME_FONT_SIZE,
                        LABEL_FONT_FAMILY)
    axis.scatter(y_num[both_semi], xi_eff[both_semi], s=MARKER_SIZE, color=POINT_COLOR, alpha=MARKER_ALPHA,
                 marker=MARKER, linewidths=0, zorder=2)
    slp.style_axes(axis, x_limits=X_LIMITS, y_limits=Y_LIMITS, x_ticks=X_TICKS, y_ticks=Y_TICKS,
                   x_label=X_LABEL, y_label=Y_LABEL, title=TITLE, label_font_size=AXIS_LABEL_FONT_SIZE,
                   tick_font_size=TICK_LABEL_FONT_SIZE, font_family=LABEL_FONT_FAMILY, box_aspect=0.8)
    print("saved", slp.export(figure, OUTPUT_STEM, EXPORT_DPI))
    plt.show()
'''

cells = [nbformat.v4.new_markdown_cell(INTRO), nbformat.v4.new_code_cell(SETUP),
         nbformat.v4.new_markdown_cell("## Contours: closed-form analytic vs numerical\n"
                                       "Dotted orange lines are the closed-form model's own edges; gray lines and shading are the numerical ones."),
         nbformat.v4.new_code_cell(ANALYTIC_CONTOUR),
         nbformat.v4.new_markdown_cell("## Contours: semi-analytic vs numerical\nSame interface and edges as the numerics; only $\\xi$ differs."),
         nbformat.v4.new_code_cell(SEMI_CONTOUR),
         nbformat.v4.new_markdown_cell("## Speed ratios"),
         nbformat.v4.new_code_cell(RATIO_FIGURE), nbformat.v4.new_code_cell(RATIO_MAP),
         nbformat.v4.new_markdown_cell("## Interface state: closed-form model vs full EOS"),
         nbformat.v4.new_code_cell(INTERFACE_FIGURE),
         nbformat.v4.new_markdown_cell("## Effective shape factor\n$(u_{\\rm semi}/u_{\\rm num})^2=1+\\xi_{\\rm eff}\\,y_K(0^+)$, with the semi-analytic speed at $\\xi=0$."),
         nbformat.v4.new_code_cell(XI_FIGURE)]
notebook = nbformat.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbformat.write(notebook, ROOT / "26-12-19.ipynb")
print("wrote", ROOT / "26-12-19.ipynb")
