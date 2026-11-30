# Tunable plotting parameters
PROFILE_CSV = "local_analysis_results/All_Plots_new/isothermal_slow_T10_nB3n0_Ubag180_a0p538.csv"
PROFILE_METADATA = "local_analysis_results/All_Plots_new/matched_boundary_profiles.json"
PROFILE_CLOSURE = "isothermal"
OUTPUT_PDF = "Latex_writting/Hydrodynamical combustion/Plots/boundary_schematic_isothermal_real.pdf"
OUTPUT_PNG = "local_analysis_results/All_Plots_new/isothermal_boundary_profile.png"
FIGURE_SIZE = (6.4, 6.6)
FIGURE_DPI = 180
EXPORT_DPI = 300
FONT_FAMILY = "serif"
MATH_FONT_SET = "cm"
AXIS_LABEL_FONT_SIZE = 22   # start value; rescaled before export to print at the body size
MANUSCRIPT_BODY_FONT_SIZE_PT = 10.0   # Main.tex body text (revtex4-1 10pt, Computer Modern Roman)
MANUSCRIPT_LINE_WIDTH_PT = 246.0   # \linewidth: Main.tex scales the bbox-tight page to this width
LABEL_FIT_ITERATIONS = 4
TICK_LABEL_FONT_SIZE = 22   # start value; rescaled before export to print at the body size
TICK_LABEL_FONT_FAMILY = "cmr10"   # Computer Modern Roman, the Main.tex body font
TICK_LABEL_USE_MATHTEXT = True   # cmr10 has no Unicode minus; mathtext draws it from cmsy10
ANNOTATION_FONT_SIZE = 22
PHASE_LABEL_FONT_SIZE = 22
PHASE_LABEL_FONT_FAMILY = "STIXGeneral"
LINE_WIDTH = 2.1
JUMP_LINE_WIDTH = 1.3
PROFILE_LINE_STYLE = "-"
AXIS_LINE_WIDTH = 0.8
AXIS_COLOR = "black"
INTERFACE_COLOR = "#888888"
INTERFACE_LINE_WIDTH = 0.7
INTERFACE_LINE_STYLE = ":"
INTERFACE_ALPHA = 0.65
PROFILE_COLORS = ("#009900", "#c000c0", "#0000ff", "#c62828")
PROFILE_FIELDS = ("nB", "u", "a", "T")
PANEL_LABELS = ("Baryon density", "Fluid speed", "K fraction", "Temperature")
Y_AXIS_LABELS = (r"$n_B/n_0$", r"$u\ [\mathrm{m\,s^{-1}}]$", r"$a$", r"$T\ [\mathrm{MeV}]$")
PANEL_LABEL_POSITIONS = ((0.98, 0.30), (0.98, 0.77), (0.98, 0.77), (0.98, 0.77))
Y_LIMITS = ((0.0, 5.2), (0.0, 160.0), (-0.06, 1.12), (0.0, 36.0))
Y_TICKS = ((0.0, 3.0, 4.5), (0.0, 75.0, 150.0), (0.0, 0.5, 1.0), (0.0, 10.0, 30.0))
X_LIMITS_NM = (-4000.0, 6000.0)
X_TICKS_NM = (-3000.0, 0.0, 3000.0, 6000.0)
X_AXIS_LABEL = r"$x\ [\mathrm{nm}]$"
TICK_DIRECTION = "out"
TICK_LENGTH = 3.0
TICK_WIDTH = 0.7
TICK_LABEL_PAD = 3.0
Y_AXIS_LABEL_PAD = 8.0
X_AXIS_LABEL_PAD = 5.0
PHASE_LABEL_Y = 1.18
PHASE_LABELS = ("Neutron matter", "Quark matter")
PHASE_LABEL_X_NM = (-2000.0, 3000.0)
FLOW_ARROW_COLOR = "#c000c0"
FLOW_ARROW_Y = 1.08
FLOW_ARROW_EXTENTS_NM = ((-2900.0, -1100.0), (2100.0, 3900.0))
FLOW_ARROW_STYLE = "->"
FLOW_ARROW_LINE_WIDTH = 0.8
FLOW_ARROW_SIZE = 10
X_ARROW_STYLE = "-|>"
X_ARROW_SIZE = 10
X_ARROW_START_FRACTION = 0.98
X_ARROW_END_FRACTION = 1.025
SUBPLOT_LEFT = 0.15
SUBPLOT_RIGHT = 0.97
SUBPLOT_BOTTOM = 0.10
SUBPLOT_TOP = 0.87
SUBPLOT_HSPACE = 0.38
SAVE_TRANSPARENT = False
EXPORT_BOUNDING_BOX = "tight"
EXPORT_PAD_INCHES = 0.06

import io
import hashlib
import re
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# Refuse stale profiles after solver changes or accidental cache replacement.
provenance = json.loads(Path(PROFILE_METADATA).read_text())
saved = provenance["results"][PROFILE_CLOSURE]
if (Path(saved["csv"]).resolve() != Path(PROFILE_CSV).resolve()
        or hashlib.sha256(Path(PROFILE_CSV).read_bytes()).hexdigest() != saved["csv_sha256"]):
    raise RuntimeError("Profile/provenance mismatch: rerun the matched solver cell")
for source_path, digest in provenance["source_sha256"].items():
    if hashlib.sha256(Path(source_path).read_bytes()).hexdigest() != digest:
        raise RuntimeError("Solver source changed: rerun the matched solver cell")
data = np.genfromtxt(PROFILE_CSV, delimiter=",", names=True)
upstream_rows = data[~np.isfinite(data["D"])]
profile = data[np.isfinite(data["D"])]
profile = np.sort(profile, order="x")
if len(upstream_rows) != 1 or not np.all(np.diff(profile["x"]) > 0):
    raise ValueError("Expected one upstream state and an ordered numerical quark profile")
upstream = upstream_rows[0]

# Natural-unit conversion uses the same hbar*c as the saved calculation.
hbar_c_mev_fm = 197.326960
n0_mev3 = 0.16 * hbar_c_mev_fm**3
light_speed_m_s = 299792458.0
x_nm = profile["x"] * hbar_c_mev_fm * 1.0e-6
field_scales = (1.0 / n0_mev3, light_speed_m_s, 1.0, 1.0)
profile_lines = []
jump_lines = []

with mpl.rc_context({"font.family": FONT_FAMILY, "mathtext.fontset": MATH_FONT_SET,
                     "axes.formatter.use_mathtext": TICK_LABEL_USE_MATHTEXT}):
    fig, axes = plt.subplots(len(PROFILE_FIELDS), 1, sharex=True,
                             figsize=FIGURE_SIZE, dpi=FIGURE_DPI)
    fig.subplots_adjust(left=SUBPLOT_LEFT, right=SUBPLOT_RIGHT,
                        bottom=SUBPLOT_BOTTOM, top=SUBPLOT_TOP,
                        hspace=SUBPLOT_HSPACE)
    for index, (axis, field, scale, color) in enumerate(
        zip(axes, PROFILE_FIELDS, field_scales, PROFILE_COLORS)
    ):
        # Extend only the homogeneous upstream state; preserve every saved downstream sample.
        axis.plot([X_LIMITS_NM[0], 0.0], [upstream[field] * scale] * 2,
                  color=color, linewidth=LINE_WIDTH, linestyle=PROFILE_LINE_STYLE)
        jump, = axis.plot([0.0, 0.0], [upstream[field] * scale, profile[field][0] * scale],
                          color=color, linewidth=JUMP_LINE_WIDTH, linestyle=PROFILE_LINE_STYLE)
        line, = axis.plot(x_nm, profile[field] * scale, color=color,
                          linewidth=LINE_WIDTH, linestyle=PROFILE_LINE_STYLE)
        jump_lines.append(jump)
        profile_lines.append(line)
        axis.axvline(0.0, color=INTERFACE_COLOR, linewidth=INTERFACE_LINE_WIDTH,
                     linestyle=INTERFACE_LINE_STYLE, alpha=INTERFACE_ALPHA)
        axis.set_xlim(*X_LIMITS_NM)
        axis.set_ylim(*Y_LIMITS[index])
        axis.set_xticks(X_TICKS_NM)
        axis.set_yticks(Y_TICKS[index])
        axis.set_ylabel(Y_AXIS_LABELS[index], fontsize=AXIS_LABEL_FONT_SIZE,
                        labelpad=Y_AXIS_LABEL_PAD)
        axis.text(*PANEL_LABEL_POSITIONS[index], PANEL_LABELS[index],
                  transform=axis.transAxes, ha="right", va="center",
                  fontsize=ANNOTATION_FONT_SIZE, color=color)
        axis.spines[["top", "right"]].set_visible(False)
        for side in ("left", "bottom"):
            axis.spines[side].set_linewidth(AXIS_LINE_WIDTH)
            axis.spines[side].set_color(AXIS_COLOR)
        axis.tick_params(axis="both", direction=TICK_DIRECTION, length=TICK_LENGTH,
                         width=TICK_WIDTH, pad=TICK_LABEL_PAD,
                         labelsize=TICK_LABEL_FONT_SIZE, labelfontfamily=TICK_LABEL_FONT_FAMILY, top=False, right=False,
                         labelbottom=index == len(axes) - 1)
        axis.annotate("", (X_ARROW_END_FRACTION, 0.0), (X_ARROW_START_FRACTION, 0.0),
                      xycoords="axes fraction", annotation_clip=False,
                      arrowprops={"arrowstyle": X_ARROW_STYLE, "color": AXIS_COLOR,
                                  "lw": AXIS_LINE_WIDTH, "mutation_scale": X_ARROW_SIZE})

    for position, label in zip(PHASE_LABEL_X_NM, PHASE_LABELS):
        axes[0].text(position, PHASE_LABEL_Y, label,
                     transform=axes[0].get_xaxis_transform(), ha="center", va="bottom",
                     fontsize=PHASE_LABEL_FONT_SIZE,
                     fontfamily=PHASE_LABEL_FONT_FAMILY, clip_on=False)
    for start, stop in FLOW_ARROW_EXTENTS_NM:
        axes[0].annotate("", (stop, FLOW_ARROW_Y), (start, FLOW_ARROW_Y),
                         xycoords=axes[0].get_xaxis_transform(), annotation_clip=False,
                         arrowprops={"arrowstyle": FLOW_ARROW_STYLE,
                                     "color": FLOW_ARROW_COLOR,
                                     "lw": FLOW_ARROW_LINE_WIDTH,
                                     "mutation_scale": FLOW_ARROW_SIZE})
    axes[-1].set_xlabel(X_AXIS_LABEL, fontsize=AXIS_LABEL_FONT_SIZE,
                        labelpad=X_AXIS_LABEL_PAD)
    fig.align_ylabels(axes)
    # Size the axis and tick labels from the exported page width so they print at the body size in Main.tex.
    axis_labels = [axis.yaxis.label for axis in axes] + [axes[-1].xaxis.label]
    for _ in range(LABEL_FIT_ITERATIONS):
        page = io.BytesIO()   # the PDF renderer's tight bbox, which Agg's differs from by ~0.4 %
        fig.savefig(page, format="pdf", bbox_inches=EXPORT_BOUNDING_BOX, pad_inches=EXPORT_PAD_INCHES)
        page_width_pt = float(re.search(rb"/MediaBox\s*\[\s*\S+\s+\S+\s+(\S+)", page.getvalue()).group(1))
        body_size = MANUSCRIPT_BODY_FONT_SIZE_PT * page_width_pt / MANUSCRIPT_LINE_WIDTH_PT
        for label in axis_labels:
            label.set_fontsize(body_size)
        for axis in axes:
            axis.tick_params(labelsize=body_size)
    for output in (OUTPUT_PDF, OUTPUT_PNG):
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=EXPORT_DPI, bbox_inches=EXPORT_BOUNDING_BOX,
                    pad_inches=EXPORT_PAD_INCHES, transparent=SAVE_TRANSPARENT)
    plt.show()

print(f"Saved numerical profile: {PROFILE_CSV}")
print(f"Quark samples: {len(profile)}; saved through x = {x_nm[-1]:.2f} nm (not infinity)")
print(f"Displayed window: x = {X_LIMITS_NM[0]:g} to {X_LIMITS_NM[1]:g} nm; "
      f"a at right edge = {np.interp(X_LIMITS_NM[1], x_nm, profile['a']):.6g}")
print(f"Solver: {saved['solver']}; rate: {saved['rate_approximation']}; alpha_s = {saved['alpha_s']}")
print(f"Interface a(0+) = {profile['a'][0]:.3f}; T(0-) = {upstream['T']:.2f} MeV; T(0+) = {profile['T'][0]:.2f} MeV")
print(f"Last saved state: a = {profile['a'][-1]:.6f}; T = {profile['T'][-1]:.2f} MeV")
print(f"Axis and tick labels: {axis_labels[0].get_fontsize():.2f} pt, printing at {MANUSCRIPT_BODY_FONT_SIZE_PT:g} pt")
print(f"Saved: {OUTPUT_PDF}")
