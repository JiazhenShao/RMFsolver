"""Append the fitted-xi full-analytical contour cells to 26-10-26.ipynb and execute only them.

Cells 1 and 8 run first (outputs discarded) to load the numerical grids and the xi=-0.85 manifest.
Existing cells, outputs and exported figures are left untouched. Re-running replaces the tagged cells.
"""
from pathlib import Path
import shutil

import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.core.pylabtools import select_figure_formats
from IPython.utils.capture import capture_output
import matplotlib

matplotlib.use('module://matplotlib_inline.backend_inline')
from matplotlib_inline.backend_inline import flush_figures

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
NOTEBOOK = ROOT / '26-10-26.ipynb'
TAG = 'xi-fit-analytical-contours'

MARKDOWN = r"""## Full analytical contours with fitted $\xi=-0.46$

Here the sharpness factor is calibrated rather than taken from the profile shape.
Fitting the radial offsets between the full-analytical contours ($T(0^+)=0$) and the numerical contours ($T(0^+)=0.1\,\mathrm{MeV}$) over 30 rays and the seven levels gives $\xi=-0.46$.
This lowers the RMS offset from 0.032 to 0.013 in plot-normalized units.
The value absorbs the analytical approximations (leading Landau diffusion, cubic rate, quadratic isobar and ceiling) and the interface-temperature difference, so it is an effective parameter, not the profile-shape value $\xi=-0.85$.

The data are a complete rerun of `analytic_velocity_adiabatic_slow` at $\xi=-0.46$, saved separately; the $\xi=-0.85$ scans and figures above are unchanged.
Fit and rerun details: `new_paper_calculations/26-10-26/xi_fit/`."""

LOAD = r'''XI_FIT = -0.46
XI_FIT_PATH = ROOT / "new_paper_calculations/26-10-26/local/adiabatic-T0plus0-xi-minus0p46-second-order.npy"
cold_xi = np.load(XI_FIT_PATH, allow_pickle=True).item()
assert cold_xi["complete"] and set(cold_xi["coverage"]) == {"analytic"}
coverage_xi = cold_xi["coverage"]["analytic"]
assert not coverage_xi["failures"] and not coverage_xi["unresolved"] and not coverage_xi["unresolved_boundaries"]
physics_xi = cold_xi["identity"]["physics"]
assert physics_xi["xi"] == XI_FIT and physics_xi["T_0plus_MeV"] == 0
# Same physics as the xi=-0.85 scans above, apart from xi itself
assert ({k: v for k, v in physics_xi.items() if k != "xi"}
        == {k: v for k, v in cold["identity"]["physics"].items() if k != "xi"})
assert cold_xi["calibration"] == nonrel["calibration"]
print(f"Full analytical, xi = {XI_FIT}:", coverage_xi)'''

STANDALONE = r'''# Tunable plotting parameters
FIGURE_SIZE = (7.2, 8.4)
FIGURE_DPI = 160
EXPORT_DPI = 220
EXPORT_FORMATS = ("png", "pdf")
BACKGROUND_COLOR = "white"
FONT_FAMILY = "DejaVu Sans"
MATH_FONTSET = "cm"
TITLE = r"Full analytical $u(0^-)$ [$\mathrm{m\,s^{-1}}$], fitted $\xi$"
TITLE_FONT_SIZE = 18
AXIS_LABEL_FONT_SIZE = 18
TICK_LABEL_FONT_SIZE = 18
LINE_WIDTH = 1.8
LINE_STYLE = "--"
CONTOUR_ZORDER = 3
LEVELS_M_S = (50., 100., 200., 500., 1000., 2000., 5000.)
LEVEL_COLORS = ("#1f77b4", "#17becf", "#ff7f0e", "#8c6d31", "#2ca02c", "#1f77b4", "#9467bd")
EXCLUDED_REGION_COLOR = "0.72"
EXCLUDED_REGION_ZORDER = 0
BOUNDARY_COLOR = "0.5"
BOUNDARY_LINE_WIDTH = .8
BOUNDARY_ZORDER = 1
REGION_LABEL = "Stable Neutron\nMatter"
REGION_LABEL_POSITION = (1.1, 38.)
REGION_LABEL_FONT_SIZE = 18
REGION_LABEL_COLOR = "0.10"
CEILING_LABEL = r"$a(0^+)\geq 1$"
CEILING_LABEL_POSITION = (4.3, 103.)
LABEL_ZORDER = 5
X_LIMITS = (1., 5.5)
Y_LIMITS_MEV = (0., 115.)
X_TICKS = (1., 2., 3., 4., 5.)
Y_TICKS_MEV = (0., 20., 40., 60., 80., 100.)
BOX_ASPECT = 1.
X_LABEL = r"$n_B(0^-)/n_0$"
Y_LABEL = r"$T(0^-)$ [MeV]"
TICK_DIRECTION = "in"
TICK_LENGTH = 4
TICK_WIDTH = .9
SPINE_LINE_WIDTH = .8
LEGEND_FONT_SIZE = 16
LEGEND_HANDLE_LENGTH = 2.2
LEVEL_LEGEND_LOCATION = "outside upper center"
LEVEL_LEGEND_COLUMNS = 4
METHOD_LEGEND_LOCATION = "outside lower center"
METHOD_LABEL = rf"Full analytical, $T(0^+)=0$, $\xi={XI_FIT}$"
OUTPUT_STEM = "local_analysis_results/26-10-26/adiabatic-full-analytical-cold-xi-minus0p46"

with plt.rc_context({"font.family": FONT_FAMILY, "mathtext.fontset": MATH_FONTSET}):
    figure, axis = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI, layout="constrained",
                                facecolor=BACKGROUND_COLOR)
    for polygon in excluded_polygons(cold_xi, "analytic", X_LIMITS, Y_LIMITS_MEV):
        axis.fill(polygon[:, 0], polygon[:, 1], color=EXCLUDED_REGION_COLOR, linewidth=0,
                  zorder=EXCLUDED_REGION_ZORDER)
    axis.text(*REGION_LABEL_POSITION, REGION_LABEL, fontsize=REGION_LABEL_FONT_SIZE,
              color=REGION_LABEL_COLOR, zorder=LABEL_ZORDER)
    if boundary_segments(cold_xi, "analytic", "composition_ceiling"):
        axis.text(*CEILING_LABEL_POSITION, CEILING_LABEL, fontsize=REGION_LABEL_FONT_SIZE,
                  color=REGION_LABEL_COLOR, zorder=LABEL_ZORDER)
    for name in ("stable_matter", "composition_ceiling"):
        for curve in boundary_segments(cold_xi, "analytic", name):
            axis.plot(curve[:, 0], curve[:, 1], color=BOUNDARY_COLOR, linestyle=LINE_STYLE,
                      linewidth=BOUNDARY_LINE_WIDTH, zorder=BOUNDARY_ZORDER)
    level_handles = []
    for level, color in zip(LEVELS_M_S, LEVEL_COLORS):
        for curve in segments(cold_xi, "analytic", level):
            axis.plot(curve[:, 0], curve[:, 1], color=color, linestyle=LINE_STYLE,
                      linewidth=LINE_WIDTH, zorder=CONTOUR_ZORDER)
        level_handles.append(Line2D([], [], color=color, linewidth=LINE_WIDTH, label=format(level, "g")))
    figure.legend(handles=level_handles, loc=LEVEL_LEGEND_LOCATION, ncols=LEVEL_LEGEND_COLUMNS,
                  fontsize=LEGEND_FONT_SIZE, title=TITLE, title_fontsize=TITLE_FONT_SIZE, frameon=False,
                  handlelength=LEGEND_HANDLE_LENGTH)
    figure.legend(handles=[Line2D([], [], color="0.15", linestyle=LINE_STYLE, linewidth=LINE_WIDTH,
                                  label=METHOD_LABEL)],
                  loc=METHOD_LEGEND_LOCATION, fontsize=LEGEND_FONT_SIZE, frameon=False,
                  handlelength=LEGEND_HANDLE_LENGTH)
    axis.set(xlim=X_LIMITS, ylim=Y_LIMITS_MEV, xticks=X_TICKS, yticks=Y_TICKS_MEV)
    axis.set_box_aspect(BOX_ASPECT)
    axis.set_xlabel(X_LABEL, fontsize=AXIS_LABEL_FONT_SIZE)
    axis.set_ylabel(Y_LABEL, fontsize=AXIS_LABEL_FONT_SIZE)
    axis.tick_params(direction=TICK_DIRECTION, top=True, right=True, length=TICK_LENGTH,
                     width=TICK_WIDTH, labelsize=TICK_LABEL_FONT_SIZE)
    for spine in axis.spines.values():
        spine.set_linewidth(SPINE_LINE_WIDTH)
    output = ROOT / OUTPUT_STEM
    output.parent.mkdir(parents=True, exist_ok=True)
    for extension in EXPORT_FORMATS:
        figure.savefig(output.with_suffix("." + extension), dpi=EXPORT_DPI, facecolor=BACKGROUND_COLOR)
    print("Saved", output)
    plt.show()'''

OVERLAY = r'''# Tunable plotting parameters
FIGURE_SIZE = (7.2, 9.6)
FIGURE_DPI = 160
EXPORT_DPI = 220
EXPORT_FORMATS = ("png", "pdf")
BACKGROUND_COLOR = "white"
FONT_FAMILY = "DejaVu Sans"
MATH_FONTSET = "cm"
TITLE = r"Adiabatic $u(0^-)$ [$\mathrm{m\,s^{-1}}$]"
TITLE_FONT_SIZE = 18
AXIS_LABEL_FONT_SIZE = 18
TICK_LABEL_FONT_SIZE = 18
LINE_WIDTH = 1.8
NUMERICAL_LINE_WIDTH = 1.5
CONTOUR_ZORDER = 3
LEVELS_M_S = (50., 100., 200., 500., 1000., 2000., 5000.)
LEVEL_COLORS = ("#1f77b4", "#17becf", "#ff7f0e", "#8c6d31", "#2ca02c", "#1f77b4", "#9467bd")
NUMERICAL_LINE_STYLE = "-"
NUMERICAL_SPLIT_LEVEL_M_S = 5000.
FIT_LINE_STYLE = "--"
REFERENCE_LINE_STYLE = ":"
REFERENCE_ALPHA = .55
SHOW_REFERENCE_XI = True
NUMERICAL_LABEL = r"Numerical, $T(0^+)=0.1\,\mathrm{MeV}$"
FIT_LABEL = rf"Full analytical, $T(0^+)=0$, $\xi={XI_FIT}$"
REFERENCE_LABEL = r"Full analytical, $T(0^+)=0$, $\xi=-0.85$"
X_LIMITS = (1., 5.5)
Y_LIMITS_MEV = (0., 115.)
X_TICKS = (1., 2., 3., 4., 5.)
Y_TICKS_MEV = (0., 20., 40., 60., 80., 100.)
BOX_ASPECT = 1.
X_LABEL = r"$n_B(0^-)/n_0$"
Y_LABEL = r"$T(0^-)$ [MeV]"
TICK_DIRECTION = "in"
TICK_LENGTH = 4
TICK_WIDTH = .9
SPINE_LINE_WIDTH = .8
LEGEND_FONT_SIZE = 16
LEGEND_HANDLE_LENGTH = 2.2
LEVEL_LEGEND_LOCATION = "outside upper center"
LEVEL_LEGEND_COLUMNS = 4
METHOD_LEGEND_LOCATION = "outside lower center"
OUTPUT_STEM = "local_analysis_results/26-10-26/adiabatic-cold-analytical-xi-minus0p46-vs-numerical"

with plt.rc_context({"font.family": FONT_FAMILY, "mathtext.fontset": MATH_FONTSET}):
    figure, axis = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI, layout="constrained",
                                facecolor=BACKGROUND_COLOR)
    for grid, selected in ((NR_GRID, [v for v in LEVELS_M_S if v < NUMERICAL_SPLIT_LEVEL_M_S]),
                           (NR_OUTER_STRIP, [v for v in LEVELS_M_S if v == NUMERICAL_SPLIT_LEVEL_M_S])):
        axis.contour(*grid, levels=selected, colors=[LEVEL_COLORS[LEVELS_M_S.index(v)] for v in selected],
                     linestyles=NUMERICAL_LINE_STYLE, linewidths=NUMERICAL_LINE_WIDTH, zorder=CONTOUR_ZORDER)
    analytic_sets = [(cold_xi, FIT_LINE_STYLE, 1.)]
    if SHOW_REFERENCE_XI:
        analytic_sets.append((cold, REFERENCE_LINE_STYLE, REFERENCE_ALPHA))
    for payload, style, alpha in analytic_sets:
        for level, color in zip(LEVELS_M_S, LEVEL_COLORS):
            for curve in segments(payload, "analytic", level):
                axis.plot(curve[:, 0], curve[:, 1], color=color, linestyle=style, linewidth=LINE_WIDTH,
                          alpha=alpha, zorder=CONTOUR_ZORDER)
    level_handles = [Line2D([], [], color=color, linewidth=LINE_WIDTH, label=format(level, "g"))
                     for level, color in zip(LEVELS_M_S, LEVEL_COLORS)]
    figure.legend(handles=level_handles, loc=LEVEL_LEGEND_LOCATION, ncols=LEVEL_LEGEND_COLUMNS,
                  fontsize=LEGEND_FONT_SIZE, title=TITLE, title_fontsize=TITLE_FONT_SIZE, frameon=False,
                  handlelength=LEGEND_HANDLE_LENGTH)
    method_handles = [Line2D([], [], color="0.15", linestyle=NUMERICAL_LINE_STYLE,
                             linewidth=NUMERICAL_LINE_WIDTH, label=NUMERICAL_LABEL),
                      Line2D([], [], color="0.15", linestyle=FIT_LINE_STYLE, linewidth=LINE_WIDTH,
                             label=FIT_LABEL)]
    if SHOW_REFERENCE_XI:
        method_handles.append(Line2D([], [], color="0.15", linestyle=REFERENCE_LINE_STYLE,
                                     linewidth=LINE_WIDTH, alpha=REFERENCE_ALPHA, label=REFERENCE_LABEL))
    figure.legend(handles=method_handles, loc=METHOD_LEGEND_LOCATION, fontsize=LEGEND_FONT_SIZE,
                  frameon=False, handlelength=LEGEND_HANDLE_LENGTH)
    axis.set(xlim=X_LIMITS, ylim=Y_LIMITS_MEV, xticks=X_TICKS, yticks=Y_TICKS_MEV)
    axis.set_box_aspect(BOX_ASPECT)
    axis.set_xlabel(X_LABEL, fontsize=AXIS_LABEL_FONT_SIZE)
    axis.set_ylabel(Y_LABEL, fontsize=AXIS_LABEL_FONT_SIZE)
    axis.tick_params(direction=TICK_DIRECTION, top=True, right=True, length=TICK_LENGTH,
                     width=TICK_WIDTH, labelsize=TICK_LABEL_FONT_SIZE)
    for spine in axis.spines.values():
        spine.set_linewidth(SPINE_LINE_WIDTH)
    output = ROOT / OUTPUT_STEM
    output.parent.mkdir(parents=True, exist_ok=True)
    for extension in EXPORT_FORMATS:
        figure.savefig(output.with_suffix("." + extension), dpi=EXPORT_DPI, facecolor=BACKGROUND_COLOR)
    print("Saved", output)
    plt.show()'''


def main():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    backup = HERE / '26-10-26.before-xi-fit.ipynb'
    if not backup.exists():
        shutil.copy2(NOTEBOOK, backup)
    notebook.cells = [c for c in notebook.cells if TAG not in c.metadata.get('tags', [])]
    new = [nbformat.v4.new_markdown_cell(MARKDOWN), nbformat.v4.new_code_cell(LOAD),
           nbformat.v4.new_code_cell(STANDALONE), nbformat.v4.new_code_cell(OVERLAY)]
    for cell in new:
        cell.metadata['tags'] = [TAG]
    notebook.cells.extend(new)

    shell = InteractiveShell.instance()
    select_figure_formats(shell, {'png'})
    shell.execution_count = 1 + max((c.get('execution_count') or 0 for c in notebook.cells), default=0)
    for index in (1, 8):   # numerical grids, cold manifest and plotting helpers
        with capture_output(stdout=True, stderr=True, display=True):
            result = shell.run_cell(notebook.cells[index].source, store_history=False)
        if result.error_before_exec or result.error_in_exec:
            raise result.error_before_exec or result.error_in_exec
    for cell in new:
        if cell.cell_type != 'code':
            continue
        with capture_output(stdout=True, stderr=True, display=True) as captured:
            result = shell.run_cell(cell.source, store_history=True)
            flush_figures()
        if result.error_before_exec or result.error_in_exec:
            print(captured.stdout, captured.stderr)
            raise result.error_before_exec or result.error_in_exec
        outputs = []
        if captured.stdout:
            outputs.append(nbformat.v4.new_output('stream', name='stdout', text=captured.stdout))
        if captured.stderr:
            outputs.append(nbformat.v4.new_output('stream', name='stderr', text=captured.stderr))
        for item in captured.outputs:
            outputs.append(nbformat.v4.new_output('display_data', data=item.data, metadata=item.metadata))
        cell.outputs = outputs
        cell.execution_count = shell.execution_count - 1
        print(captured.stdout.strip())
    nbformat.validate(notebook)
    nbformat.write(notebook, NOTEBOOK)
    print('Appended and executed', len(new), 'cells in', NOTEBOOK)


if __name__ == '__main__':
    main()
