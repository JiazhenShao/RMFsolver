# Tunable plotting parameters
# Manuscript font standard: 10.4 pt text as printed in the 246 pt Main.tex column (22 pt at 7.2 in);
# this figure exports at about 6.1 in (bbox tight), hence 18.6 pt. The axis and tick labels print at
# the 10 pt body size in cmr10: they are sized before export from the exported page width.
PLOT_DATA_PATH = "local_analysis_results/All_Plots_new/isothermal_mu_plane_plot_data.npz"
OUTPUT_PDF = "Latex_writting/Hydrodynamical combustion/Plots/isothermal_muB_muK_plane.pdf"
OUTPUT_PNG = "local_analysis_results/All_Plots_new/isothermal_muB_muK_plane.png"
FIGURE_SIZE = (6.2, 4.6)
FIGURE_DPI = 180
EXPORT_DPI = 300
AXIS_LABEL_FONT_SIZE = 20.3   # start value; rescaled before export to print at the body size
MANUSCRIPT_BODY_FONT_SIZE_PT = 10.0   # Main.tex body text (revtex4-1 10pt, Computer Modern Roman)
MANUSCRIPT_LINE_WIDTH_PT = 246.0   # \linewidth: Main.tex scales the bbox-tight page to this width
LABEL_FIT_ITERATIONS = 4
TICK_LABEL_FONT_SIZE = 18.6   # start value; rescaled before export to print at the body size
TICK_LABEL_FONT_FAMILY = "cmr10"   # Computer Modern Roman, the Main.tex body font
LEGEND_FONT_SIZE = 18.6
ANNOTATION_FONT_SIZE = 18.6
INPUT_LABEL_FONT_SIZE = 18.6
ISOBAR_LINE_WIDTH = 2.6
PROFILE_LINE_WIDTH = 3.1
PROFILE_COLOR = "#c62828"
ISOBAR_COLOR = "#202020"
UPSTREAM_COLOR = "#1646d8"
INPUT_LABEL_COLOR = "black"
ISOBAR_LINE_STYLE = "--"
PROFILE_LINE_STYLE = "-"
ISOBAR_LABEL = "Quark-matter isobar"
PROFILE_LABEL = "Numerical solution"
ISOBAR_ZORDER = 1
PROFILE_ZORDER = 3
MARKER_ZORDER = 5
INTERFACE_MARKER_STYLE = "*"
INTERFACE_MARKER_SIZE = 330
INTERFACE_EDGE_COLOR = "black"
INTERFACE_EDGE_LINE_WIDTH = 1.0
DOWNSTREAM_MARKER_STYLE = "s"
DOWNSTREAM_MARKER_SIZE = 99
UPSTREAM_MARKER_STYLE = "o"
UPSTREAM_MARKER_SIZE = 99
CLIP_ENDPOINT_MARKERS = False
INTERFACE_LABEL = r"$x=0^+$"
DOWNSTREAM_LABEL = r"$x=\infty$"
UPSTREAM_LABEL = r"$x=0^-$"
INTERFACE_LABEL_OFFSET = (8, 8)
DOWNSTREAM_LABEL_OFFSET = (-68, 10)
UPSTREAM_LABEL_OFFSET = (-20, 10)
INPUT_LABEL_POSITION = (1182.2, 7.0)
INPUT_LABEL_ALIGNMENT = "left"
INPUT_LABEL_VERTICAL_ALIGNMENT = "bottom"
BAG_LABEL_DECIMAL_PLACES = 4
X_AXIS_LABEL = r"$\mu_B\ \mathrm{[MeV]}$"
Y_AXIS_LABEL = r"$\mu_K\ \mathrm{[MeV]}$"
X_LIMITS_MEV = (1182.0, 1192.0)
Y_LIMITS_MEV = (0.0, 60.0)
X_TICKS_MEV = (1182.0, 1184.0, 1186.0, 1188.0, 1190.0, 1192.0)
Y_TICKS_MEV = (0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0)
HIDE_ZERO_Y_LABEL = True
TICK_DIRECTION = "in"
X_TICK_LABEL_PAD = 10
SHOW_TOP_TICKS = True
SHOW_RIGHT_TICKS = True
SHOW_GRID = False
GRID_ALPHA = 0.15
LEGEND_LOCATION = "upper right"
LEGEND_FRAME = False
LEGEND_BBOX_TO_ANCHOR = (0.99, 0.99)
MATHTEXT_FONTSET = "cm"
MATHTEXT_ROMAN = "serif"
MATHTEXT_ITALIC = "serif:italic"
MATHTEXT_BOLD = "serif:bold"
SAVE_TRANSPARENT = False
BOUNDING_BOX = "tight"
EXPORT_PAD_INCHES = 0.1   # matplotlib's default pad, stated for the label sizing

import io
from pathlib import Path
import re

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

plot_data = globals().get("ISOTHERMAL_MU_PLANE_DATA")
if not isinstance(plot_data, dict):
    with np.load(PLOT_DATA_PATH) as cached_data:
        plot_data = {name: cached_data[name].copy() for name in cached_data.files}

muB_isobar = np.asarray(plot_data["muB_isobar"], dtype=float)
muK_isobar = np.asarray(plot_data["muK_isobar"], dtype=float)
muB_profile = np.asarray(plot_data["muB_profile"], dtype=float)
muK_profile = np.asarray(plot_data["muK_profile"], dtype=float)
# Only the positive-strangeness-imbalance branch is traversed by this front.
physical_branch = muK_isobar >= 0
muB_0plus = float(plot_data["muB_0plus"])
muK_0plus = float(plot_data["muK_0plus"])
muB_inf = float(plot_data["muB_inf"])
muK_inf = float(plot_data["muK_inf"])
muB_0minus = float(plot_data["muB_0minus"])
temperature_0minus = float(plot_data["T_0minus"])
density_0minus_over_n0 = float(plot_data["nB_0minus_over_n0"])
bag_one_fourth = float(plot_data["B_one_forth"])

with mpl.rc_context({
    "mathtext.fontset": MATHTEXT_FONTSET,
    "mathtext.rm": MATHTEXT_ROMAN,
    "mathtext.it": MATHTEXT_ITALIC,
    "mathtext.bf": MATHTEXT_BOLD,
}):
    figure, axis = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI)
    axis.plot(muB_isobar[physical_branch], muK_isobar[physical_branch],
              color=ISOBAR_COLOR, linewidth=ISOBAR_LINE_WIDTH,
              linestyle=ISOBAR_LINE_STYLE, label=ISOBAR_LABEL, zorder=ISOBAR_ZORDER)
    axis.plot(muB_profile, muK_profile, color=PROFILE_COLOR,
              linewidth=PROFILE_LINE_WIDTH, linestyle=PROFILE_LINE_STYLE,
              label=PROFILE_LABEL, zorder=PROFILE_ZORDER)
    axis.scatter(muB_0plus, muK_0plus, s=INTERFACE_MARKER_SIZE,
                 marker=INTERFACE_MARKER_STYLE, color=PROFILE_COLOR,
                 edgecolor=INTERFACE_EDGE_COLOR, linewidths=INTERFACE_EDGE_LINE_WIDTH,
                 zorder=MARKER_ZORDER, clip_on=CLIP_ENDPOINT_MARKERS)
    axis.scatter(muB_inf, muK_inf, s=DOWNSTREAM_MARKER_SIZE,
                 marker=DOWNSTREAM_MARKER_STYLE, color=PROFILE_COLOR,
                 zorder=MARKER_ZORDER, clip_on=CLIP_ENDPOINT_MARKERS)
    axis.scatter(muB_0minus, 0.0, s=UPSTREAM_MARKER_SIZE,
                 marker=UPSTREAM_MARKER_STYLE, color=UPSTREAM_COLOR,
                 zorder=MARKER_ZORDER, clip_on=CLIP_ENDPOINT_MARKERS)
    axis.annotate(INTERFACE_LABEL, (muB_0plus, muK_0plus),
                  xytext=INTERFACE_LABEL_OFFSET, textcoords="offset points",
                  fontsize=ANNOTATION_FONT_SIZE, color=PROFILE_COLOR)
    axis.annotate(DOWNSTREAM_LABEL, (muB_inf, muK_inf),
                  xytext=DOWNSTREAM_LABEL_OFFSET, textcoords="offset points",
                  fontsize=ANNOTATION_FONT_SIZE, color=PROFILE_COLOR)
    axis.annotate(UPSTREAM_LABEL, (muB_0minus, 0.0),
                  xytext=UPSTREAM_LABEL_OFFSET, textcoords="offset points",
                  fontsize=ANNOTATION_FONT_SIZE, color=UPSTREAM_COLOR)
    #axis.text(
    #    *INPUT_LABEL_POSITION,
    #    rf"$T(0^-)={temperature_0minus:g}\,\mathrm{{MeV}}$" "\n"
    #    rf"$n_B(0^-)={density_0minus_over_n0:g}n_0$" "\n"
    #    rf"$U_{{\rm bag}}^{{1/4}}={bag_one_fourth:.{BAG_LABEL_DECIMAL_PLACES}f}\,\mathrm{{MeV}}$",
    #    fontsize=INPUT_LABEL_FONT_SIZE, color=INPUT_LABEL_COLOR,
    #    ha=INPUT_LABEL_ALIGNMENT, va=INPUT_LABEL_VERTICAL_ALIGNMENT,
    #)
    axis.set_xlabel(X_AXIS_LABEL, fontsize=AXIS_LABEL_FONT_SIZE)
    axis.set_ylabel(Y_AXIS_LABEL, fontsize=AXIS_LABEL_FONT_SIZE)
    axis.set_xlim(*X_LIMITS_MEV)
    axis.set_ylim(*Y_LIMITS_MEV)
    axis.set_xticks(X_TICKS_MEV)
    axis.set_yticks(Y_TICKS_MEV)
    if HIDE_ZERO_Y_LABEL:
        axis.set_yticklabels(["" if np.isclose(y, 0.0) else f"{y:g}" for y in Y_TICKS_MEV])
    axis.tick_params(which="both", direction=TICK_DIRECTION,
                     top=SHOW_TOP_TICKS, right=SHOW_RIGHT_TICKS,
                     labelsize=TICK_LABEL_FONT_SIZE, labelfontfamily=TICK_LABEL_FONT_FAMILY)
    axis.tick_params(axis="x", which="both", pad=X_TICK_LABEL_PAD)
    if SHOW_GRID:
        axis.grid(alpha=GRID_ALPHA)
    axis.legend(frameon=LEGEND_FRAME, fontsize=LEGEND_FONT_SIZE,
                loc=LEGEND_LOCATION, bbox_to_anchor=LEGEND_BBOX_TO_ANCHOR)
    figure.tight_layout()
    # Size the axis and tick labels from the exported page width so they print at the body size in Main.tex.
    for _ in range(LABEL_FIT_ITERATIONS):
        page = io.BytesIO()   # the PDF renderer's tight bbox, which Agg's differs from by ~0.4 %
        figure.savefig(page, format="pdf", bbox_inches=BOUNDING_BOX, pad_inches=EXPORT_PAD_INCHES)
        page_width_pt = float(re.search(rb"/MediaBox\s*\[\s*\S+\s+\S+\s+(\S+)", page.getvalue()).group(1))
        for label in (axis.xaxis.label, axis.yaxis.label):
            label.set_fontsize(MANUSCRIPT_BODY_FONT_SIZE_PT * page_width_pt / MANUSCRIPT_LINE_WIDTH_PT)
        axis.tick_params(labelsize=MANUSCRIPT_BODY_FONT_SIZE_PT * page_width_pt / MANUSCRIPT_LINE_WIDTH_PT)
        figure.tight_layout()
    for filename in (OUTPUT_PDF, OUTPUT_PNG):
        output_path = Path(filename)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=EXPORT_DPI, bbox_inches=BOUNDING_BOX,
                       pad_inches=EXPORT_PAD_INCHES, transparent=SAVE_TRANSPARENT)
    plt.show()

print(f"Axis and tick labels: {axis.xaxis.label.get_fontsize():.2f} pt, printing at {MANUSCRIPT_BODY_FONT_SIZE_PT:g} pt")
print(f"Saved manuscript figure: {OUTPUT_PDF}")
