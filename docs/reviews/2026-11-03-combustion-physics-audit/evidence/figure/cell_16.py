# Tunable plotting parameters
# Manuscript font standard, shared by every contour figure: at 7.2 in, 13 pt contour labels; all other
# text (axis and tick labels, title, region names, legend) prints at the 10 pt body size in cmr10 (21.0732 pt);
# a font prints at size * 246 / (72 * figure width) pt in Main.tex
BASE_PATH = "new_paper_calculations/26-10-24/T0plus0p1-adiabatic-slow.npy"
DOMAIN_PATH = "new_paper_calculations/26-10-24/T0plus0p1-domain.npy"
EXTENSION_PATH = "new_paper_calculations/26-10-26/nonrel-contour-extension.npy"
T0PLUS_MEV = 0.1
VELOCITY_CONTOUR_LEVELS_M_S = (50., 100., 200., 500., 1000., 2000., 5000.)
VELOCITY_CONTOUR_COLORS = ("#1f77b4", "#17becf", "#ff7f0e", "#8c6d31", "#2ca02c", "#1f77b4", "#9467bd")
NONRELATIVISTIC_LINE_STYLE = "-"
NONRELATIVISTIC_LINE_WIDTH = 1.8
NONRELATIVISTIC_ALPHA = 1.0
CONTOUR_ZORDER = 3
CONTOUR_LABEL_FONT_SIZE = 13
CONTOUR_LABEL_FORMAT = "%g"
CONTOUR_LABEL_INLINE = True
CONTOUR_LABEL_INLINE_SPACING = 4
CONTOUR_LABEL_FACE_COLOR = "white"
CONTOUR_LABEL_EDGE_COLOR = "none"
CONTOUR_LABEL_BOX_PADDING = .08
CONTOUR_LABEL_BACKGROUND_ALPHA = 1.
CONTOUR_LABEL_TEMPERATURES = {50.: 41., 100.: 46., 200.: 54., 500.: 62., 1000.: 73., 2000.: 81., 5000.: 89.}
BOUNDARY_INTERPOLATION_SAMPLES = 401
EXCLUDED_REGION_COLOR = "0.72"
EXCLUDED_REGION_ALPHA = 1.0
EXCLUDED_REGION_ZORDER = 0
A_REGION_TEXT = '$udd$ quark\nmatter favored'
A_REGION_TEXT_POSITION = (4.55, 103.3)   # centre of the largest clearance in the gray region (2026-11-03)
INNER_REGION_TEXT = 'Quark matter\nnot favored'
INNER_REGION_TEXT_POSITION = (1.97, 13.5)   # centre of the largest clearance in the gray region
REGION_TEXT_ALIGNMENT = 'center'
REGION_TEXT_VERTICAL_ALIGNMENT = 'center'
REGION_TEXT_COLOR = "0.10"
REGION_TEXT_FONT_SIZE = 21.0732
REGION_TEXT_FONT_FAMILY = "cmr10"   # Computer Modern Roman, the Main.tex body font
REGION_TEXT_ZORDER = 5
FIGURE_SIZE = (7.2, 7.2)
FIGURE_DPI = 160
EXPORT_DPI = 220
BACKGROUND_COLOR = "white"
CONSTRAINED_LAYOUT = True
FONT_FAMILY = "DejaVu Sans"
MATH_FONTSET = "cm"
X_LIMITS = (1., 5.5)
Y_LIMITS_MEV = (0., 115.)
X_SCALE = "linear"
Y_SCALE = "linear"
X_TICKS = (1., 2., 3., 4., 5.)
Y_TICKS_MEV = (0., 20., 40., 60., 80., 100.)
BOX_ASPECT = 1.
TITLE = 'Adiabatic numerical speed [$\\mathrm{m\\,s^{-1}}$]'
TITLE_FONT_SIZE = 21.0732
TITLE_PAD = 8
X_LABEL = "Nuclear baryon number density [$n_0$]"
Y_LABEL = "Nuclear phase temperature [MeV]"
AXIS_LABEL_FONT_SIZE = 21.0732
LABEL_FONT_FAMILY = "cmr10"   # Computer Modern Roman, the Main.tex body font
TICK_LABEL_FONT_SIZE = 21.0732
TICK_LABEL_FONT_FAMILY = "cmr10"   # Computer Modern Roman, the Main.tex body font
TICK_DIRECTION = "in"
TICKS_TOP = True
TICKS_RIGHT = True
TICK_LENGTH = 4
TICK_WIDTH = .9
SPINE_LINE_WIDTH = .8
GRID_ENABLED = False
OUTPUT_STEM = 'local_analysis_results/All_Plots_new/T0plus0p1-nonrelativistic-contour'

OUTPUT_LATEX_PDF = "Latex_writting/Hydrodynamical combustion/Plots/Numerical-contour.pdf"
NUMERICAL_SPLIT_LEVEL_M_S = 5000.
CONTOUR_LABEL_BOX_STYLE = "square"

from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt

ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "RMFsolver/phase_velocity.py").is_file())
sys.path.insert(0, str(ROOT / "new_paper_calculations/26-10-26/shared"))
from nonrel_plot import load_contour_data, boundary_curve, label_positions

saved_nonrel = load_contour_data(ROOT / BASE_PATH, ROOT / DOMAIN_PATH, ROOT / EXTENSION_PATH, T0PLUS_MEV)
assert saved_nonrel["model"] == "nonrelativistic_isobaric"
NR_GRID, NR_OUTER_STRIP = saved_nonrel["body"], saved_nonrel["outer"]
BOUNDARY, TRANSFORM = saved_nonrel["boundary"], saved_nonrel["transform"]

with plt.rc_context({"font.family": FONT_FAMILY, "mathtext.fontset": MATH_FONTSET}):
    figure, axis = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI,
                                constrained_layout=CONSTRAINED_LAYOUT, facecolor=BACKGROUND_COLOR)
    axis.set_facecolor(BACKGROUND_COLOR)
    inner_x, inner_y = boundary_curve(BOUNDARY["gap_curve_records_by_T0plus"][T0PLUS_MEV], TRANSFORM, BOUNDARY_INTERPOLATION_SAMPLES)
    outer_x, outer_y = boundary_curve(BOUNDARY["A_curve_records"], TRANSFORM, BOUNDARY_INTERPOLATION_SAMPLES)
    axis.fill(np.r_[inner_x, X_LIMITS[0], inner_x[0]], np.r_[inner_y, Y_LIMITS_MEV[0], Y_LIMITS_MEV[0]],
              color=EXCLUDED_REGION_COLOR, alpha=EXCLUDED_REGION_ALPHA, zorder=EXCLUDED_REGION_ZORDER)
    axis.fill(np.r_[outer_x, X_LIMITS[0], X_LIMITS[1], X_LIMITS[1], outer_x[0]],
              np.r_[outer_y, Y_LIMITS_MEV[1], Y_LIMITS_MEV[1], Y_LIMITS_MEV[0], Y_LIMITS_MEV[0]],
              color=EXCLUDED_REGION_COLOR, alpha=EXCLUDED_REGION_ALPHA, zorder=EXCLUDED_REGION_ZORDER)

    body_levels = [v for v in VELOCITY_CONTOUR_LEVELS_M_S if v < NUMERICAL_SPLIT_LEVEL_M_S]
    body_colors = [c for v, c in zip(VELOCITY_CONTOUR_LEVELS_M_S, VELOCITY_CONTOUR_COLORS) if v < NUMERICAL_SPLIT_LEVEL_M_S]
    outer_levels = [v for v in VELOCITY_CONTOUR_LEVELS_M_S if v == NUMERICAL_SPLIT_LEVEL_M_S]
    outer_colors = [c for v, c in zip(VELOCITY_CONTOUR_LEVELS_M_S, VELOCITY_CONTOUR_COLORS) if v == NUMERICAL_SPLIT_LEVEL_M_S]
    if any(v > NUMERICAL_SPLIT_LEVEL_M_S for v in VELOCITY_CONTOUR_LEVELS_M_S):
        raise ValueError("Additional levels above 5000 m/s require additional numerical coverage")
    contour_sets = []
    for data, levels, colors in ((NR_GRID, body_levels, body_colors), (NR_OUTER_STRIP, outer_levels, outer_colors)):
        if not levels:
            continue
        contours = axis.contour(*data, levels=levels, colors=colors,
                                linestyles=NONRELATIVISTIC_LINE_STYLE, linewidths=NONRELATIVISTIC_LINE_WIDTH,
                                alpha=NONRELATIVISTIC_ALPHA, zorder=CONTOUR_ZORDER)
        labels = axis.clabel(contours, inline=CONTOUR_LABEL_INLINE, fmt=CONTOUR_LABEL_FORMAT,
                    fontsize=CONTOUR_LABEL_FONT_SIZE, inline_spacing=CONTOUR_LABEL_INLINE_SPACING,
                    manual=label_positions(contours, CONTOUR_LABEL_TEMPERATURES))
        for label in labels:
            label.set_bbox(dict(facecolor=CONTOUR_LABEL_FACE_COLOR, edgecolor=CONTOUR_LABEL_EDGE_COLOR,
                                boxstyle=f"{CONTOUR_LABEL_BOX_STYLE},pad={CONTOUR_LABEL_BOX_PADDING}",
                                alpha=CONTOUR_LABEL_BACKGROUND_ALPHA))
        contour_sets.append(contours)

    axis.text(*A_REGION_TEXT_POSITION, A_REGION_TEXT, color=REGION_TEXT_COLOR,
              fontsize=REGION_TEXT_FONT_SIZE, zorder=REGION_TEXT_ZORDER, fontfamily=REGION_TEXT_FONT_FAMILY,
              ha=REGION_TEXT_ALIGNMENT, va=REGION_TEXT_VERTICAL_ALIGNMENT)
    axis.text(*INNER_REGION_TEXT_POSITION, INNER_REGION_TEXT, color=REGION_TEXT_COLOR,
              fontsize=REGION_TEXT_FONT_SIZE, zorder=REGION_TEXT_ZORDER, fontfamily=REGION_TEXT_FONT_FAMILY,
              ha=REGION_TEXT_ALIGNMENT, va=REGION_TEXT_VERTICAL_ALIGNMENT)
    axis.set_xlim(*X_LIMITS)
    axis.set_ylim(*Y_LIMITS_MEV)
    axis.set_xscale(X_SCALE)
    axis.set_yscale(Y_SCALE)
    axis.set_xticks(X_TICKS)
    axis.set_yticks(Y_TICKS_MEV)
    axis.set_box_aspect(BOX_ASPECT)
    axis.set_xlabel(X_LABEL, fontsize=AXIS_LABEL_FONT_SIZE, fontfamily=LABEL_FONT_FAMILY)
    axis.set_ylabel(Y_LABEL, fontsize=AXIS_LABEL_FONT_SIZE, fontfamily=LABEL_FONT_FAMILY)
    axis.set_title(TITLE, fontsize=TITLE_FONT_SIZE, pad=TITLE_PAD, fontfamily=LABEL_FONT_FAMILY)
    axis.tick_params(direction=TICK_DIRECTION, top=TICKS_TOP, right=TICKS_RIGHT,
                     length=TICK_LENGTH, width=TICK_WIDTH, labelsize=TICK_LABEL_FONT_SIZE,
                     labelfontfamily=TICK_LABEL_FONT_FAMILY)
    axis.grid(GRID_ENABLED)
    for spine in axis.spines.values():
        spine.set_linewidth(SPINE_LINE_WIDTH)
    output = ROOT / OUTPUT_STEM
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output.with_suffix(".png"), dpi=EXPORT_DPI, facecolor=BACKGROUND_COLOR)
    figure.savefig(output.with_suffix(".pdf"), facecolor=BACKGROUND_COLOR)
    print(f"Saved {output.with_suffix('.png')} and PDF")
    latex_output = ROOT / OUTPUT_LATEX_PDF
    latex_output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(latex_output, facecolor=BACKGROUND_COLOR)
    print(f"Nonrelativistic grid: {saved_nonrel['base_points']} points; extension: {saved_nonrel['extra_points']} accepted BVPs")
    print(f"Saved {latex_output}")
    plt.show()
