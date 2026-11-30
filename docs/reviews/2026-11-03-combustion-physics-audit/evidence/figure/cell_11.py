# Tunable plotting parameters
# Manuscript font standard: 10.4 pt text as printed in the 246 pt Main.tex column (22 pt at 7.2 in);
# this figure exports at about 6.1 in (bbox tight), hence 18.6 pt. The axis and tick labels print at
# the 10 pt body size in cmr10: they are sized before export from the exported page width.
PROFILE_CSV = "local_analysis_results/All_Plots_new/energy_conserving_nK_TN10_TQstar3_nBN3n0_B180.csv"
OUTPUT_PDF = "Latex_writting/Hydrodynamical combustion/Plots/T_a_constant_pressure.pdf"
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
LINE_WIDTH = 2.6
PROFILE_LINE_WIDTH = 3.1
PROJECTION_LINE_WIDTH = 1.0
MARKER_SIZE = 180
ENDPOINT_MARKER_SCALE = 0.55
MARKER_ZORDER = 5
QSTAR_MARKER_STYLE = "*"
QSTAR_MARKER_SIZE = 330
QSTAR_EDGE_COLOR = "black"
QSTAR_EDGE_LINE_WIDTH = 1.0
DOWNSTREAM_MARKER_STYLE = "s"
ENDPOINT_FACE_COLOR = "white"
PROFILE_COLOR = "#c62828"
ELLIPSE_COLOR = "#202020"
PROJECTION_COLOR = "#777777"
ELLIPSE_LINE_STYLE = "--"
PROJECTION_LINE_STYLE = ":"
GRID_POINTS = 300
X_LIMITS = (0.0, 0.65)
Y_LIMITS = (0.0, 42.0)
X_TICKS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
Y_TICKS = (0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0)
TICK_DIRECTION = "in"
SHOW_TOP_TICKS = True
SHOW_RIGHT_TICKS = True
LEGEND_LOCATION = "upper right"   # in the headroom above the curves
LEGEND_FRAME = False
LEGEND_BBOX_TO_ANCHOR = (0.995, 0.995)
ELLIPSE_LABEL = "Analytic approximation"
PROFILE_LABEL = "Numerical solution"
DOWNSTREAM_ENDPOINT_LABEL = r"$x = \infty$"
INTERFACE_ENDPOINT_LABEL = r"$a(0^+)$"   # the star marks the interface K fraction a(0^+)
X_AXIS_LABEL = r"$a$"
Y_AXIS_LABEL = r"$T\ \mathrm{[MeV]}$"
QBAR_LABEL_OFFSET = (6, -22)
QSTAR_LABEL_OFFSET = (-66, 6)
ENDPOINT_LABEL_OFFSET = (6, 5)   # upper right of the open T = 0 marker that A_adb names
SHOW_GRID = False
GRID_ALPHA = 0.15
SHOW_QSTAR_PROJECTIONS = True
SHOW_ENDPOINT_LABEL = True
ENDPOINT_LABEL = r"$A_{\rm adb}$"
SAVE_TRANSPARENT = False
BOUNDING_BOX = "tight"
EXPORT_PAD_INCHES = 0.1   # matplotlib's default pad, stated for the label sizing

import io
from pathlib import Path
import re

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

profile_path = Path(PROFILE_CSV)
output_pdf_path = Path(OUTPUT_PDF)
output_pdf_path.parent.mkdir(parents=True, exist_ok=True)

data = pd.read_csv(profile_path)
profile = data[data["D"].notna()].copy()
profile = profile.sort_values("a")

# The first row after sorting is the equilibrated downstream endpoint.
qbar = profile.iloc[0]
qstar = profile.iloc[-1]
T_Q = float(qbar["T"])
muB_Q = float(qbar["muB"])

# A is the zero-temperature endpoint of the isobar in the (a,T) plane:
# A = 9*pi*T_Q/(sqrt(2)*muB_Q), so that T(a)^2/T_Q^2 + (a/A)^2 = 1.
A_endpoint = (9.0 * np.pi / np.sqrt(2.0)) * (T_Q / muB_Q)
a_isobar = np.linspace(0.0, A_endpoint, GRID_POINTS)
T_isobar = T_Q * np.sqrt(np.maximum(1.0 - (a_isobar / A_endpoint) ** 2, 0.0))

# Evaluate the same approximation on the numerical profile for a diagnostic.
profile_a = profile["a"].to_numpy(dtype=float)
T_profile_isobar = T_Q * np.sqrt(
    np.maximum(1.0 - (profile_a / A_endpoint) ** 2, 0.0)
)
max_temperature_difference = np.max(np.abs(profile["T"].to_numpy() - T_profile_isobar))

mpl.rcParams.update(
    {
        "mathtext.fontset": "cm",
        "mathtext.rm": "serif",
        "mathtext.it": "serif:italic",
        "mathtext.bf": "serif:bold",
    }
)

fig, ax = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI)
ax.plot(
    a_isobar,
    T_isobar,
    color=ELLIPSE_COLOR,
    linewidth=LINE_WIDTH,
    linestyle=ELLIPSE_LINE_STYLE,
    label=ELLIPSE_LABEL,
)
ax.plot(
    profile["a"],
    profile["T"],
    color=PROFILE_COLOR,
    linewidth=PROFILE_LINE_WIDTH,
    label=PROFILE_LABEL,
)

ax.scatter(
    qbar["a"], qbar["T"],
    s=ENDPOINT_MARKER_SCALE * MARKER_SIZE,
    marker=DOWNSTREAM_MARKER_STYLE,
    color=PROFILE_COLOR,
    zorder=MARKER_ZORDER,
)
ax.scatter(
    qstar["a"], qstar["T"],
    s=QSTAR_MARKER_SIZE,
    marker=QSTAR_MARKER_STYLE,
    color=PROFILE_COLOR,
    edgecolor=QSTAR_EDGE_COLOR,
    linewidths=QSTAR_EDGE_LINE_WIDTH,
    zorder=MARKER_ZORDER,
)
ax.scatter(
    A_endpoint, 0.0,
    s=ENDPOINT_MARKER_SCALE * MARKER_SIZE,
    facecolor=ENDPOINT_FACE_COLOR,
    edgecolor=ELLIPSE_COLOR,
    zorder=MARKER_ZORDER,
)

ax.annotate(
    DOWNSTREAM_ENDPOINT_LABEL,
    (qbar["a"], qbar["T"]),
    xytext=QBAR_LABEL_OFFSET,
    textcoords="offset points",
    fontsize=ANNOTATION_FONT_SIZE,
    color=PROFILE_COLOR,
)
ax.annotate(
    INTERFACE_ENDPOINT_LABEL,
    (qstar["a"], qstar["T"]),
    xytext=QSTAR_LABEL_OFFSET,
    textcoords="offset points",
    fontsize=ANNOTATION_FONT_SIZE,
    color=PROFILE_COLOR,
)
if SHOW_ENDPOINT_LABEL:
    ax.annotate(
        ENDPOINT_LABEL,
        (A_endpoint, 0.0),
        xytext=ENDPOINT_LABEL_OFFSET,
        textcoords="offset points",
        fontsize=ANNOTATION_FONT_SIZE,
    )

if SHOW_QSTAR_PROJECTIONS:
    ax.plot(
        [qstar["a"], qstar["a"]],
        [0.0, qstar["T"]],
        color=PROJECTION_COLOR,
        linewidth=PROJECTION_LINE_WIDTH,
        linestyle=PROJECTION_LINE_STYLE,
    )
    ax.plot(
        [0.0, qstar["a"]],
        [qstar["T"], qstar["T"]],
        color=PROJECTION_COLOR,
        linewidth=PROJECTION_LINE_WIDTH,
        linestyle=PROJECTION_LINE_STYLE,
    )

ax.set_xlabel(X_AXIS_LABEL, fontsize=AXIS_LABEL_FONT_SIZE)
ax.set_ylabel(Y_AXIS_LABEL, fontsize=AXIS_LABEL_FONT_SIZE)
ax.set_xlim(*X_LIMITS)
ax.set_ylim(*Y_LIMITS)
ax.set_xticks(X_TICKS)
ax.set_yticks(Y_TICKS)
ax.set_yticklabels(["" if np.isclose(y, 0.0) else f"{y:g}" for y in Y_TICKS])
ax.tick_params(
    which="both",
    direction=TICK_DIRECTION,
    top=SHOW_TOP_TICKS,
    right=SHOW_RIGHT_TICKS,
    labelsize=TICK_LABEL_FONT_SIZE,
    labelfontfamily=TICK_LABEL_FONT_FAMILY,
)
if SHOW_GRID:
    ax.grid(alpha=GRID_ALPHA)
ax.legend(
    frameon=LEGEND_FRAME,
    fontsize=LEGEND_FONT_SIZE,
    loc=LEGEND_LOCATION,
    bbox_to_anchor=LEGEND_BBOX_TO_ANCHOR,
)

fig.tight_layout()
# Size the axis and tick labels from the exported page width so they print at the body size in Main.tex.
for _ in range(LABEL_FIT_ITERATIONS):
    page = io.BytesIO()   # the PDF renderer's tight bbox, which Agg's differs from by ~0.4 %
    fig.savefig(page, format="pdf", bbox_inches=BOUNDING_BOX, pad_inches=EXPORT_PAD_INCHES)
    page_width_pt = float(re.search(rb"/MediaBox\s*\[\s*\S+\s+\S+\s+(\S+)", page.getvalue()).group(1))
    for label in (ax.xaxis.label, ax.yaxis.label):
        label.set_fontsize(MANUSCRIPT_BODY_FONT_SIZE_PT * page_width_pt / MANUSCRIPT_LINE_WIDTH_PT)
    ax.tick_params(labelsize=MANUSCRIPT_BODY_FONT_SIZE_PT * page_width_pt / MANUSCRIPT_LINE_WIDTH_PT)
    fig.tight_layout()
fig.savefig(
    output_pdf_path,
    dpi=EXPORT_DPI,
    bbox_inches=BOUNDING_BOX,
    pad_inches=EXPORT_PAD_INCHES,
    transparent=SAVE_TRANSPARENT,
)
plt.show()

print(f"Profile: {profile_path}")
print(f"T_Q = {T_Q:.6f} MeV")
print(f"muB_Q = {muB_Q:.6f} MeV")
print(f"A endpoint = {A_endpoint:.6f}")
print(f"Interface: a = {qstar['a']:.6f}, T = {qstar['T']:.6f} MeV")
print(f"Maximum |T_profile - T_isobar| = {max_temperature_difference:.6f} MeV")
print(f"Axis and tick labels: {ax.xaxis.label.get_fontsize():.2f} pt, printing at {MANUSCRIPT_BODY_FONT_SIZE_PT:g} pt")
print(f"Saved: {output_pdf_path}")
