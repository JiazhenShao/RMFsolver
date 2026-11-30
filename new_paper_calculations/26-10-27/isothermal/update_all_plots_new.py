"""Replace the isothermal-contour section of All_Plots_new.ipynb with the 26-10-27 results.

The old section (archived 26-09-16 / 26-10-01 snapshots) is located by content, the new
cells (tagged TAG) are executed solver-free in an IPython shell, and the notebook is
written back only if nobody saved it in the meantime. Each figure cell writes its PNG/PDF
to local_analysis_results/All_Plots_new/ and the PDF the manuscript includes to
Latex_writting/Hydrodynamical combustion/Plots/. Rerunning replaces the tagged cells.

    PYTHONPATH=local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64:. \
    ./bin/python3 -B new_paper_calculations/26-10-27/isothermal/update_all_plots_new.py
"""
import inspect
import os
from pathlib import Path
import re
import sys

import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.core.pylabtools import select_figure_formats
from IPython.utils.capture import capture_output
import matplotlib
import numpy as np

matplotlib.use("module://matplotlib_inline.backend_inline")
from matplotlib_inline.backend_inline import flush_figures  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
NOTEBOOK = ROOT / "All_Plots_new.ipynb"
TAG = "isothermal-contours-26-10-27"
OLD_FIRST = "# Numerical isothermal contour\n"
NEXT_SECTION = "# GW signal section"
sys.path[:0] = [str(HERE)]
import _iso_plot  # noqa: E402

LATEX_PLOTS = "Latex_writting/Hydrodynamical combustion/Plots"
# Main.tex embeds these 7.2-inch figures at 246 pt. All text except the contour labels prints at the 10 pt
# body size: 10 * 72 * 7.2 / 246 = 21.0732 source points. Contour labels are 17 pt (8.1 pt printed): 13 pt was
# too small, 21.07 pt oversized, 19 pt slightly too big; the boxes are clipped off the shaded regions (user, 2026-11-06).
BODY_LABEL_FONT_SIZE = round(10.0 * 72 * 7.2 / 246.0, 4)   # 21.0732 pt prints at 10.00001 pt
MANUSCRIPT_FONTS = dict(tick_label_font_size=BODY_LABEL_FONT_SIZE, contour_label_font_size=17, region_text_font_size=BODY_LABEL_FONT_SIZE,
                        legend_font_size=BODY_LABEL_FONT_SIZE, speed_legend_font_size=BODY_LABEL_FONT_SIZE,
                        axis_label_font_size=BODY_LABEL_FONT_SIZE,
                        title_font_size=BODY_LABEL_FONT_SIZE)
FONT_NOTE = ("# All text prints at the 10 pt manuscript body size except the contour labels, 17 pt (user, 2026-11-06).\n"
             "# Contour colors run dark cool-to-hot, neighbours clearly distinct, none pale (MGA, 2026-11-08).\n"
             "# a font prints at size * 246 / (72 * figure width) pt")


# Layout that keeps the text clear of the data: both region names centred in their gray regions (user,
# 2026-11-03: balanced, never touching the white region), contour labels boxed as in the adiabatic contour
# cell, and the manuscript's axis names. The centres maximize the clearance of the centred text box from
# everything that is not that gray region (frame, ticks, white region): 83 pt for the inner name, 89 pt for
# the outer one, as rendered on the linear numerical panel with T up to 100 MeV. The label boxes are clipped
# to the white region, and the 500/1000/2000/5000 labels sit where neither their digits nor their boxes touch the
# shading or another speed's line; 2000 and 5000 sit below the 10 MeV join, on the row-mesh lines (user, 2026-11-06).
# 2026-11-10 (user): axes named "Neutron matter n_B" / "Neutron matter temperature", and the upper region
# "Direct conversion to udd quark matter"; its centre moved to the largest clearance of the longer name (15 pt printed).
MANUSCRIPT_LAYOUT = dict(outer_region_text="Direct conversion to\n$udd$ quark matter",
                         outer_region_text_position=(4.18, 87.0), inner_region_text_position=(1.89, 19.9),
                         y_limits_mev=(0.0, 100.0),   # the udd boundary peaks at 94.7 MeV (user, 2026-11-06)
                         contour_label_temperatures_mev={50.0: 50.0, 100.0: 55.0, 200.0: 60.0, 500.0: 50.0,
                                                         1000.0: 25.0, 2000.0: 8.0, 5000.0: 4.0},
                         region_text_alignment="center", region_text_vertical_alignment="center",
                         x_label="Neutron matter $n_B$ [$n_0$]", y_label="Neutron matter temperature [MeV]",
                         label_font_family="cmr10", tick_label_font_family="cmr10", region_text_font_family="cmr10",
                         legend_font_family="cmr10",
                         contour_label_background_color="white",
                         contour_label_background_style="square", contour_label_background_pad=0.08,
                         contour_label_background_alpha=1.0,
                         contour_label_color=None,   # each label in its contour's color (user, 2026-11-06)
                         analytical_legend_label="Analytical\n$\\xi={xi:g}$")


# Square axes match the linear panels; the wider density range includes the high-T mesh.
LOG_PANEL_SHAPE = dict(figure_size=(7.2, 7.2), box_aspect=1.0, x_limits=(1.0, 6.0), x_ticks=(1., 2., 3., 4., 5., 6.),
                       y_limits=(0.01, 100.0), y_ticks=(0.01, 0.1, 1., 10., 100.),
                       y_tick_labels=('0.01', '0.1', '1', '10', '100'),
                       inner_region_text="Quark matter not favored", inner_region_position=(1.9, 0.5),
                       inner_region_rotation=90, inner_region_alignment="center",
                       inner_region_vertical_alignment="center",
                       outer_region_text="Direct conversion to $udd$ quark matter", outer_region_position=(5.63, 1.6))
# The comparison legend sits between the title and the square axes on a taller canvas.
# The row must stay narrower than the axes: any overhang widens constrained layout's margins and shrinks the box.
LOG_COMPARISON_LEGEND = dict(figure_size=(7.2, 7.85), title_pad=54, legend_location="lower center",
                             legend_anchor=(0.5, 1.0), legend_columns=2, legend_frame=False,
                             legend_border_axes_pad=0.15, legend_handle_length=1.0, legend_column_spacing=0.6,
                             legend_handle_text_pad=0.4, analytical_legend_label="Analytical, $\\xi={xi:g}$")


# MGA (2026-11-08): the cividis contour colors were too similar and pale at the faster speeds. Slow to fast, the
# lines now run navy, blue, teal, green, olive, orange, red, crimson, maroon: neighbouring lines are 11-14 OKLab
# units apart (cividis 6-8) and every color, label text included, has at least 3.7:1 contrast on white (cividis 2.0).
CONTOUR_PALETTES = {7: ("#192b84", "#0063b8", "#007155", "#7d841e", "#c86100", "#b31a40", "#631b3d"),
                    9: ("#192b84", "#0655b5", "#006e89", "#1c7036", "#7d841e", "#be7200", "#d0321a", "#a01746",
                        "#631b3d")}
TITLE = "Isothermal speed [$\\mathrm{m\\,s^{-1}}$]"   # "numerical" dropped from the title (MGA, 2026-11-08)


def manuscript_style(style):
    result = dict(style, **{key: value for key, value in {**MANUSCRIPT_FONTS, **MANUSCRIPT_LAYOUT}.items()
                            if key in style})
    key = "contour_colors" if "contour_colors" in style else "velocity_contour_colors"
    result[key] = CONTOUR_PALETTES[len(style[key])]
    result["title"] = TITLE
    return result

MARKDOWN = r"""# Isothermal contours (2026-10-27 production)

Numerical speeds from `solve_front_isothermal_slow(initial_guess_mode="auto")` and analytical speeds from `analytic_velocity_isothermal_slow`, `RMFsolver` [v4.9.6]: massless quarks, QMC-RMF3 pure neutron matter, $\alpha_s=0.4$, revised Madsen rate, non-relativistic equations.
Above 10 MeV the points lie on a polar mesh between the two phase boundaries; below 10 MeV on 40 logarithmic temperature rows.
No point is evaluated inside a shaded excluded region, failed points stay holes, and contours are refined for display only.
The payloads live in `new_paper_calculations/26-10-27/isothermal/`; these cells call no solver.
Each figure cell writes PNG/PDF to `local_analysis_results/All_Plots_new/` and the PDF included by `Latex_writting/Main.tex` to `Latex_writting/Hydrodynamical combustion/Plots/`, so recompiling the manuscript picks up any change made here."""

LOAD = r'''from pathlib import Path
import sys
import numpy as np

ISO_ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "RMFsolver/phase_velocity.py").is_file())
ISO_WORKFLOW = ISO_ROOT / "new_paper_calculations/26-10-27/isothermal"
ISO_SCIPY_RUNTIME = ISO_ROOT / "local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64"
if "scipy" not in sys.modules and ISO_SCIPY_RUNTIME.is_dir():
    sys.path.insert(0, str(ISO_SCIPY_RUNTIME))   # the venv SciPy wheel does not load on macOS 27
for iso_path in (ISO_WORKFLOW, ISO_WORKFLOW / "highT"):
    if str(iso_path) not in sys.path:
        sys.path.insert(0, str(iso_path))
import _iso_common as iso_common
import _iso_plot as iso_plot
import _iso_xi as iso_xi
import build_boundary_curves as iso_boundary_curves

iso_payloads = {f"{method}_{panel}": iso_common.load(ISO_WORKFLOW / f"{panel}/isothermal-{panel}-{method}.npy")
                for method in ("numerical", "analytic") for panel in ("highT", "lowT")}
for panel in ("highT", "lowT"):
    numerical, analytic = iso_payloads[f"numerical_{panel}"], iso_payloads[f"analytic_{panel}"]
    assert numerical["mesh"]["fingerprint"] == analytic["mesh"]["fingerprint"], panel
    assert numerical["identity"]["sources"] == analytic["identity"]["sources"], panel
    for name, payload in (("numerical", numerical), ("analytic", analytic)):
        statuses = payload["status"].astype(str)
        print(f"{panel} {name}: { {s: int(np.sum(statuses == s)) for s in np.unique(statuses)} }")
iso_boundaries = iso_boundary_curves.load(iso_payloads["numerical_highT"]["mesh"]["boundaries"])
iso_xi_caches = {panel: iso_xi.build_cache(iso_payloads[f"analytic_{panel}"]) for panel in ("highT", "lowT")}
iso_xi_cache_lowT = iso_xi_caches["lowT"]'''


def tuning_block(prefix, style, keys, extra):
    lines = ["# Tunable plotting parameters", FONT_NOTE]
    lines += [f"{prefix}{key.upper()} = {style[key]!r}" for key in keys]
    return "\n".join(lines + extra)


def used_log_keys():
    """Style keys read by the log-figure drawing code, plus the figure-level ones."""
    source = "".join(inspect.getsource(function) for function in (
        _iso_plot.draw_log_reference, _iso_plot._label_log_contours, _iso_plot._set_label_font_family))
    keys = set(re.findall(r"""style(?:\[|\.get\()["'](\w+)["']""", source))
    keys |= {"figure_size", "figure_dpi", "export_dpi", "constrained_layout", "background_color",
             "font_family", "math_font_set", "use_tex"}
    return [key for key in _iso_plot.LOG_REFERENCE_STYLE if key in keys]


# Labels whose temperature lies below the 10 MeV join go on the row-mesh lines: above 10 MeV the 2000 and 5000 m/s
# contours hug the udd boundary and each other, too close for a 17 pt label box (user, 2026-11-06). clabel places them
# on an invisible copy of the row contour, and the label box covers the drawn line as an inline gap would.
LOW_T_LABELS = r'''
    pfx_low_labels = {level: target for level, target in PFX_CONTOUR_LABEL_TEMPERATURES_MEV.items()
                      if target < PFX_HIGH_T_CLIP_MEV}
    pfx_rows = iso_plot.contour_lines(*iso_plot.contour_arrays(iso_payloads["numerical_lowT"], PFX_LOW_T_UPSAMPLE,
                                                               "logit"), list(pfx_low_labels), log_T=True)
    for iso_level, iso_target in pfx_low_labels.items():
        iso_segment = max(pfx_rows[iso_level], key=len)
        iso_order = np.argsort(iso_segment[:, 1])
        iso_carrier = ContourSet(pfx_axis, [iso_level], [[iso_segment]], colors=[PFX_VELOCITY_CONTOUR_COLORS[
            list(PFX_VELOCITY_CONTOUR_LEVELS_M_S).index(iso_level)]])   # a None label color takes this
        for iso_text in pfx_axis.clabel(iso_carrier, fmt=PFX_CONTOUR_LABEL_FORMAT, colors=PFX_CONTOUR_LABEL_COLOR,
                                        fontsize=PFX_CONTOUR_LABEL_FONT_SIZE, inline=False,
                                        manual=[(float(np.interp(iso_target, iso_segment[iso_order, 1],
                                                                 iso_segment[iso_order, 0])), iso_target)]):
            iso_text.set_fontfamily(PFX_LABEL_FONT_FAMILY)
            iso_text.set_bbox(dict(boxstyle=f"{PFX_CONTOUR_LABEL_BACKGROUND_STYLE},pad={PFX_CONTOUR_LABEL_BACKGROUND_PAD}",
                                   facecolor=PFX_CONTOUR_LABEL_BACKGROUND_COLOR, edgecolor="none",
                                   alpha=PFX_CONTOUR_LABEL_BACKGROUND_ALPHA))
            iso_text.set_zorder(PFX_REGION_TEXT_ZORDER)
        iso_carrier.set_visible(False)'''


def low_t_labels(prefix):
    return LOW_T_LABELS.replace("PFX_", prefix).replace("pfx_", prefix.lower())


LINEAR_FIGURE = tuning_block("ISO_LIN_", manuscript_style(_iso_plot.LINEAR_REFERENCE_STYLE),
                             _iso_plot.LINEAR_REFERENCE_STYLE, [
    "ISO_LIN_HIGH_T_CLIP_MEV = 10.0   # polar mesh above, row mesh below",
    "ISO_LIN_RADIAL_UPSAMPLE = 8   # display-only PCHIP refinement along rays in -ln(1-f)",
    "ISO_LIN_LOW_T_UPSAMPLE = 8    # display-only PCHIP refinement along rows in logit(f)",
    'ISO_LIN_OUTPUT_PNG = "local_analysis_results/All_Plots_new/isothermal-numerical-contour.png"',
    'ISO_LIN_OUTPUT_PDF = "local_analysis_results/All_Plots_new/isothermal-numerical-contour.pdf"',
    f'ISO_LIN_OUTPUT_LATEX_PDF = "{LATEX_PLOTS}/isothermal-numerical-contour.pdf"   # Fig. speed-isothermal-linear',
]) + r'''

import matplotlib as mpl
from matplotlib.contour import ContourSet
import matplotlib.path as mpath
import matplotlib.pyplot as plt

iso_lin_style = {name[len("ISO_LIN_"):].lower(): value for name, value in list(globals().items())
                 if name.startswith("ISO_LIN_")}
iso_lin_figure, iso_lin_axis, iso_lin_rc = iso_plot.new_axes(iso_lin_style)
with mpl.rc_context(iso_lin_rc):
    iso_plot.draw_background(iso_lin_axis, iso_boundaries, iso_lin_style)
    iso_plot.draw_contours(iso_lin_axis, iso_payloads["numerical_highT"], T_range=(ISO_LIN_HIGH_T_CLIP_MEV, np.inf),
                           style=iso_lin_style, radial_upsample=ISO_LIN_RADIAL_UPSAMPLE)
    iso_plot.draw_row_contours(iso_lin_axis, iso_payloads["numerical_lowT"], ISO_LIN_VELOCITY_CONTOUR_LEVELS_M_S,
                               ISO_LIN_VELOCITY_CONTOUR_COLORS, ISO_LIN_VELOCITY_CONTOUR_LINE_STYLE,
                               ISO_LIN_VELOCITY_CONTOUR_LINE_WIDTH, ISO_LIN_CONTOUR_ZORDER,
                               T_range=(ISO_LIN_Y_LIMITS_MEV[0], ISO_LIN_HIGH_T_CLIP_MEV), x_limits=ISO_LIN_X_LIMITS,
                               radial_upsample=ISO_LIN_LOW_T_UPSAMPLE)''' + low_t_labels("ISO_LIN_") + r'''
    # Contour-label boxes hide neighbouring lines but stop at the shaded regions (user, 2026-11-06).
    iso_lin_white = mpath.Path(np.vstack([[(iso_boundaries["inner"][0][0], ISO_LIN_Y_LIMITS_MEV[0])],
                                       np.column_stack(iso_boundaries["inner"]),
                                       np.column_stack(iso_boundaries["outer"])[::-1],
                                       [(iso_boundaries["outer"][0][0], ISO_LIN_Y_LIMITS_MEV[0])]]))
    for iso_text in iso_lin_axis.texts:
        if iso_text.get_bbox_patch() is not None:
            iso_text.get_bbox_patch().set_clip_path(iso_lin_white, iso_lin_axis.transData)
    iso_plot.finish_axes(iso_lin_axis, iso_lin_style)
    for iso_output, iso_dpi in ((ISO_LIN_OUTPUT_PNG, ISO_LIN_EXPORT_DPI), (ISO_LIN_OUTPUT_PDF, None),
                                (ISO_LIN_OUTPUT_LATEX_PDF, None)):
        (ISO_ROOT / iso_output).parent.mkdir(parents=True, exist_ok=True)
        iso_lin_figure.savefig(ISO_ROOT / iso_output, dpi=iso_dpi or "figure", facecolor=ISO_LIN_BACKGROUND_COLOR)
        print(f"Saved {iso_output}")
    plt.show()'''

LINEAR_COMPARISON_MARKDOWN = r"""# Isothermal contour: analytical versus numerical, linear temperature

The full 0–100 MeV range of the linear numerical panel above: numerical solid, analytical dashed at `ISO_LCMP_XI` $=0$ on both meshes (polar above 10 MeV, rows below), rescaled exactly from the saved intermediates.
Same axes box as the numerical panel, with the method legend in one row between the title and the axes, as in the log-$T$ comparison."""

LINEAR_COMPARISON_FIGURE = tuning_block("ISO_LCMP_", dict(manuscript_style(_iso_plot.LINEAR_REFERENCE_STYLE),
                                                          figure_size=(7.2, 7.85), title_pad=54),
                                        _iso_plot.LINEAR_REFERENCE_STYLE, [
    "ISO_LCMP_XI = 0.0   # every manuscript comparison uses xi = 0 (user, 2026-11-03)",
    "ISO_LCMP_ANALYTICAL_LINE_STYLE = '--'",
    "ISO_LCMP_NUMERICAL_LINE_STYLE = '-'",
    "ISO_LCMP_ANALYTICAL_LEGEND_LABEL = " + repr("Analytical, $\\xi={xi:g}$"),
    f"ISO_LCMP_LEGEND_FONT_SIZE = {BODY_LABEL_FONT_SIZE!r}",
    "ISO_LCMP_LEGEND_FONT_FAMILY = 'cmr10'",
    "ISO_LCMP_LEGEND_HANDLE_COLOR = '0.15'",
    "ISO_LCMP_LEGEND_LOCATION = 'lower center'",
    "ISO_LCMP_LEGEND_ANCHOR = (0.5, 1.0)",
    "ISO_LCMP_LEGEND_COLUMNS = 2",
    "ISO_LCMP_LEGEND_FRAME = False",
    "ISO_LCMP_LEGEND_BORDER_AXES_PAD = 0.15",
    "ISO_LCMP_LEGEND_HANDLE_LENGTH = 1.0",
    "ISO_LCMP_LEGEND_COLUMN_SPACING = 0.6",
    "ISO_LCMP_LEGEND_HANDLE_TEXT_PAD = 0.4",
    "ISO_LCMP_HIGH_T_CLIP_MEV = 10.0   # polar mesh above, row mesh below",
    "ISO_LCMP_RADIAL_UPSAMPLE = 8   # display-only PCHIP refinement along rays in -ln(1-f)",
    "ISO_LCMP_LOW_T_UPSAMPLE = 8    # display-only PCHIP refinement along rows in logit(f)",
    'ISO_LCMP_OUTPUT_PNG = "local_analysis_results/All_Plots_new/isothermal-analytic-numerical-linear.png"',
    'ISO_LCMP_OUTPUT_PDF = "local_analysis_results/All_Plots_new/isothermal-analytic-numerical-linear.pdf"',
    f'ISO_LCMP_OUTPUT_LATEX_PDF = "{LATEX_PLOTS}/isothermal-analytic-numerical-linear.pdf"   # Fig. isothermal-contour-compare-linear',
]) + r'''

import matplotlib as mpl
from matplotlib.contour import ContourSet
import matplotlib.path as mpath
import matplotlib.pyplot as plt

iso_lcmp_style = {name[len("ISO_LCMP_"):].lower(): value for name, value in list(globals().items())
                  if name.startswith("ISO_LCMP_")}
iso_lcmp_analytic = {panel: dict(iso_payloads[f"analytic_{panel}"], speed_m_s=iso_xi.retune(iso_xi_caches[panel], ISO_LCMP_XI))
                     for panel in ("highT", "lowT")}
iso_lcmp_figure, iso_lcmp_axis, iso_lcmp_rc = iso_plot.new_axes(iso_lcmp_style)
with mpl.rc_context(iso_lcmp_rc):
    iso_plot.draw_background(iso_lcmp_axis, iso_boundaries, iso_lcmp_style)
    for iso_payload, iso_line_style, iso_label in ((iso_payloads["numerical_highT"], ISO_LCMP_NUMERICAL_LINE_STYLE, True),
                                                   (iso_lcmp_analytic["highT"], ISO_LCMP_ANALYTICAL_LINE_STYLE, False)):
        iso_plot.draw_contours(iso_lcmp_axis, iso_payload, T_range=(ISO_LCMP_HIGH_T_CLIP_MEV, np.inf), style=iso_lcmp_style,
                               line_style=iso_line_style, label=iso_label, radial_upsample=ISO_LCMP_RADIAL_UPSAMPLE)
    for iso_payload, iso_line_style in ((iso_payloads["numerical_lowT"], ISO_LCMP_NUMERICAL_LINE_STYLE),
                                        (iso_lcmp_analytic["lowT"], ISO_LCMP_ANALYTICAL_LINE_STYLE)):
        iso_plot.draw_row_contours(iso_lcmp_axis, iso_payload, ISO_LCMP_VELOCITY_CONTOUR_LEVELS_M_S,
                                   ISO_LCMP_VELOCITY_CONTOUR_COLORS, iso_line_style, ISO_LCMP_VELOCITY_CONTOUR_LINE_WIDTH,
                                   ISO_LCMP_CONTOUR_ZORDER, T_range=(ISO_LCMP_Y_LIMITS_MEV[0], ISO_LCMP_HIGH_T_CLIP_MEV),
                                   x_limits=ISO_LCMP_X_LIMITS, radial_upsample=ISO_LCMP_LOW_T_UPSAMPLE)''' + low_t_labels("ISO_LCMP_") + r'''
    # Contour-label boxes hide neighbouring lines but stop at the shaded regions (user, 2026-11-06).
    iso_lcmp_white = mpath.Path(np.vstack([[(iso_boundaries["inner"][0][0], ISO_LCMP_Y_LIMITS_MEV[0])],
                                       np.column_stack(iso_boundaries["inner"]),
                                       np.column_stack(iso_boundaries["outer"])[::-1],
                                       [(iso_boundaries["outer"][0][0], ISO_LCMP_Y_LIMITS_MEV[0])]]))
    for iso_text in iso_lcmp_axis.texts:
        if iso_text.get_bbox_patch() is not None:
            iso_text.get_bbox_patch().set_clip_path(iso_lcmp_white, iso_lcmp_axis.transData)
    iso_plot.finish_axes(iso_lcmp_axis, iso_lcmp_style)
    iso_plot.method_legend(iso_lcmp_axis, [(ISO_LCMP_ANALYTICAL_LEGEND_LABEL.format(xi=ISO_LCMP_XI), ISO_LCMP_ANALYTICAL_LINE_STYLE),
                                           ("Numerical", ISO_LCMP_NUMERICAL_LINE_STYLE)],
                           font_size=ISO_LCMP_LEGEND_FONT_SIZE, font_family=ISO_LCMP_LEGEND_FONT_FAMILY,
                           location=ISO_LCMP_LEGEND_LOCATION, color=ISO_LCMP_LEGEND_HANDLE_COLOR,
                           line_width=ISO_LCMP_VELOCITY_CONTOUR_LINE_WIDTH, bbox_to_anchor=ISO_LCMP_LEGEND_ANCHOR,
                           ncols=ISO_LCMP_LEGEND_COLUMNS, frameon=ISO_LCMP_LEGEND_FRAME,
                           borderaxespad=ISO_LCMP_LEGEND_BORDER_AXES_PAD, handlelength=ISO_LCMP_LEGEND_HANDLE_LENGTH,
                           columnspacing=ISO_LCMP_LEGEND_COLUMN_SPACING, handletextpad=ISO_LCMP_LEGEND_HANDLE_TEXT_PAD)
    for iso_output, iso_dpi in ((ISO_LCMP_OUTPUT_PNG, ISO_LCMP_EXPORT_DPI), (ISO_LCMP_OUTPUT_PDF, None),
                                (ISO_LCMP_OUTPUT_LATEX_PDF, None)):
        (ISO_ROOT / iso_output).parent.mkdir(parents=True, exist_ok=True)
        iso_lcmp_figure.savefig(ISO_ROOT / iso_output, dpi=iso_dpi or "figure", facecolor=ISO_LCMP_BACKGROUND_COLOR)
        print(f"Saved {iso_output}")
    plt.show()'''

LOG_NUMERICAL_MARKDOWN = r"""# Isothermal numerical contour: logarithmic temperature

Full numerical speeds over 0.01–100 MeV: row mesh below 10 MeV and polar mesh above, with half-decade levels labelled on the lines.
The square axes box matches the linear panel; pale blue denotes quark matter not favored and pale peach denotes direct conversion to udd quark matter."""

COMPARISON_MARKDOWN = r"""# Isothermal contour: analytical versus numerical, logarithmic temperature

Numerical solid, analytical dashed, same levels and labels as above.
The analytical speed is rescaled exactly from the saved intermediates at `ISO_CMP_XI` $=0$, the linear ramp, as in every comparison of the manuscript (user, 2026-11-03); the contour fit for 0.01–10 MeV would be $\xi=-0.57$ (`wiki/methods/isothermal-xi-fit.md`).
Same axes box and x range as the numerical panel above, with the method legend between the title and the axes."""



def log_cell(prefix, stem, latex_note, numerical_only,
             xi_line="0.0   # every manuscript comparison uses xi = 0 (user, 2026-11-03)"):
    """Log-T figure cell: numerical only, or analytical (dashed) versus numerical (solid)."""
    style = dict(manuscript_style(_iso_plot.LOG_REFERENCE_STYLE), **LOG_PANEL_SHAPE)
    extra = [f"{prefix}UPSAMPLE = 8    # display-only PCHIP refinement within each saved mesh",
             f"{prefix}SPLIT_TEMPERATURE_MEV = 10.0    # row mesh below, polar mesh above"]
    if numerical_only:
        style.update(show_method_legend=False)
    else:
        style.update(LOG_COMPARISON_LEGEND)
        extra.insert(0, f"{prefix}XI = {xi_line}")
    extra += [f'{prefix}OUTPUT_PNG = "local_analysis_results/All_Plots_new/{stem}.png"',
              f'{prefix}OUTPUT_PDF = "local_analysis_results/All_Plots_new/{stem}.pdf"',
              f'{prefix}OUTPUT_LATEX_PDF = "{LATEX_PLOTS}/{stem}.pdf"   # {latex_note}']
    keys = list(dict.fromkeys(used_log_keys() + ["show_method_legend"]))
    body = r"""

import matplotlib.path as mpath
import matplotlib.pyplot as plt

pfx_style = {name[len("PFX_"):].lower(): value for name, value in list(globals().items()) if name.startswith("PFX_")}
pfx_lines = {"numerical": iso_plot.full_temperature_contour_lines(
    iso_payloads["numerical_lowT"], iso_payloads["numerical_highT"], PFX_CONTOUR_LEVELS,
    PFX_UPSAMPLE, PFX_SPLIT_TEMPERATURE_MEV)}
""" + ('pfx_lines["analytic"] = {}\npfx_xi = None\n' if numerical_only else
       """pfx_analytic = {panel: dict(iso_payloads[f"analytic_{panel}"],
    speed_m_s=iso_xi.retune(iso_xi_caches[panel], PFX_XI)) for panel in ("lowT", "highT")}
pfx_lines["analytic"] = iso_plot.full_temperature_contour_lines(
    pfx_analytic["lowT"], pfx_analytic["highT"], PFX_CONTOUR_LEVELS,
    PFX_UPSAMPLE, PFX_SPLIT_TEMPERATURE_MEV)
pfx_xi = PFX_XI
""") + r"""
with plt.rc_context({"font.family": PFX_FONT_FAMILY, "mathtext.fontset": PFX_MATH_FONT_SET, "text.usetex": PFX_USE_TEX}):
    pfx_figure, pfx_axis = plt.subplots(figsize=PFX_FIGURE_SIZE, dpi=PFX_FIGURE_DPI,
                                        constrained_layout=PFX_CONSTRAINED_LAYOUT, facecolor=PFX_BACKGROUND_COLOR)
    pfx_axis.set_facecolor(PFX_BACKGROUND_COLOR)
    iso_plot.draw_log_reference(pfx_axis, iso_boundaries, pfx_lines["numerical"], pfx_lines["analytic"], pfx_xi,
                                pfx_style)
    # Contour-label boxes hide neighbouring lines but stop at the shaded regions (user, 2026-11-06).
    pfx_white = mpath.Path(np.vstack([[(iso_boundaries["inner"][0][0], PFX_Y_LIMITS[0])],
                                      np.column_stack(iso_boundaries["inner"]),
                                      np.column_stack(iso_boundaries["outer"])[::-1],
                                      [(iso_boundaries["outer"][0][0], PFX_Y_LIMITS[0])]]))
    for iso_text in pfx_axis.texts:
        if iso_text.get_bbox_patch() is not None:
            iso_text.get_bbox_patch().set_clip_path(pfx_white, pfx_axis.transData)
    for iso_output, iso_dpi in ((PFX_OUTPUT_PNG, PFX_EXPORT_DPI), (PFX_OUTPUT_PDF, None), (PFX_OUTPUT_LATEX_PDF, None)):
        (ISO_ROOT / iso_output).parent.mkdir(parents=True, exist_ok=True)
        pfx_figure.savefig(ISO_ROOT / iso_output, dpi=iso_dpi or "figure", facecolor=PFX_BACKGROUND_COLOR)
        print(f"Saved {iso_output}")
    plt.show()"""
    body = body.replace("PFX_", prefix).replace("pfx_", prefix.lower())   # tokens absent from the prefixes
    return tuning_block(prefix, style, keys, extra) + body


LOG_NUMERICAL_FIGURE = log_cell("ISO_LOGN_", "isothermal-numerical-contour-logT",
                                "Fig. speed-isothermal-log", numerical_only=True)
COMPARISON_FIGURE = log_cell("ISO_CMP_", "isothermal-analytic-numerical-logT",
                             "Fig. isothermal-contour-compare", numerical_only=False)


def section_bounds(cells):
    """[start, stop) of the isothermal section: tagged cells, else the old archived section."""
    tagged = [i for i, c in enumerate(cells) if TAG in c.metadata.get("tags", [])]
    if tagged:
        return tagged[0], tagged[-1] + 1
    start = next(i for i, c in enumerate(cells) if c.source.startswith(OLD_FIRST))
    stop = next(i for i, c in enumerate(cells) if i > start and c.source.startswith(NEXT_SECTION))
    assert stop - start == 6, (start, stop)   # 2 markdown + 4 code cells of the archived section
    return start, stop


def execute(cells):
    shell = InteractiveShell.instance()
    select_figure_formats(shell, {"png"})
    shell.run_cell(f"import os; os.chdir({str(ROOT)!r})", store_history=False)
    for cell in cells:
        if cell.cell_type != "code":
            continue
        with capture_output(stdout=True, stderr=True, display=True) as captured:
            result = shell.run_cell(cell.source, store_history=True)
            flush_figures()
        if result.error_before_exec or result.error_in_exec:
            print(captured.stdout, captured.stderr)
            raise result.error_before_exec or result.error_in_exec
        cell.outputs = ([nbformat.v4.new_output("stream", name="stdout", text=captured.stdout)]
                        if captured.stdout else [])
        cell.outputs += [nbformat.v4.new_output("display_data", data=item.data, metadata=item.metadata)
                         for item in captured.outputs]


def main():
    before = os.stat(NOTEBOOK).st_mtime_ns
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    start, stop = section_bounds(notebook.cells)
    new = [nbformat.v4.new_markdown_cell(MARKDOWN), nbformat.v4.new_code_cell(LOAD),
           nbformat.v4.new_code_cell(LINEAR_FIGURE), nbformat.v4.new_markdown_cell(LOG_NUMERICAL_MARKDOWN),
           nbformat.v4.new_code_cell(LOG_NUMERICAL_FIGURE), nbformat.v4.new_markdown_cell(COMPARISON_MARKDOWN),
           nbformat.v4.new_code_cell(COMPARISON_FIGURE), nbformat.v4.new_markdown_cell(LINEAR_COMPARISON_MARKDOWN),
           nbformat.v4.new_code_cell(LINEAR_COMPARISON_FIGURE)]
    for cell in new:
        cell.metadata["tags"] = [TAG]
    execute(new)
    if os.stat(NOTEBOOK).st_mtime_ns != before:
        raise RuntimeError(f"{NOTEBOOK} was saved by someone else meanwhile; nothing written, rerun")
    notebook.cells[start:stop] = new
    nbformat.write(notebook, NOTEBOOK)
    print(f"replaced cells {start}-{stop - 1} of {NOTEBOOK.name} with {len(new)} cells")
    return 0


if __name__ == "__main__":
    sys.exit(main())
