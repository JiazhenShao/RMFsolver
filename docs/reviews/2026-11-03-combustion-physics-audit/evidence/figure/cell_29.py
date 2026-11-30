# GW-section figure: finite-rate frequency deficit for simulation-calibrated
# Delta_f_PT. Five cases (all BLh/BLQ + DD2F/DD2F-SF1 1.289+1.289) are from
# Table IV of Prakash+ arXiv:2310.06025; the DD2F/DD2F-SF1 1.35+1.35 case is
# from Bauswein+ arXiv:1809.01116. A second Bauswein+ case (q=0.8) was dropped:
# its m1,m2 split could not be verified, see comment at DD2F_CASES below.
# Uses the paper's two-lobed (taiji) geometry:
# X_q = min(1, ((R_0 + u*Delta_t_pm)/R_lobe)^3).
# Design: no boxed legend; color = EOS family, direct mass tags on plateaus,
# dotted delta_f_min guide. All text >= 10 pt for 1:1 columnwidth inclusion.
# Run from the repo root; writes the PDF used by the v2 drop-in section.
import numpy as np
import matplotlib.pyplot as plt

# Tunable plotting parameters
FIGURE_SIZE = (3.4, 3.5)
DPI = 300
FONT_FAMILY = "STIXGeneral"
MATH_FONTSET = "stix"
AXIS_LABEL_FONT_SIZE = 11
TICK_LABEL_FONT_SIZE = 11
TAG_FONT_SIZE = 11
FAMILY_FONT_SIZE = 11
ANNOTATION_FONT_SIZE = 11
LINE_WIDTH = 2.0
BLH_SHADES = ["#003A5D", "#0072B2", "#3E96C6", "#74B5D8"]   # dark -> light
DD2F_SHADES = ["#8A3D00", "#D55E00", "#F08C3C"]
BLH_ANCHOR = "#0072B2"
DD2F_ANCHOR = "#D55E00"
BAND_COLOR = "0.55"
BAND_ALPHA = 0.28
U_MAX_BAND = (1.0e1, 1.0e3)     # merger-relevant weak-limited u(0^-) range, m/s
DFMIN_KHZ = 0.10                # next-generation resolution (Clark+, Breschi+)
DFMIN_COLOR = "0.35"
DFMIN_STYLE = ":"
DFMIN_WIDTH = 1.3
VLINE_COLOR = "0.3"
VLINE_STYLE = "--"
VLINE_WIDTH = 1.0
GRID_COLOR = "0.88"
GRID_LINE_WIDTH = 0.6
X_LIMITS = (1.0e1, 1.0e6)
Y_LIMITS = (0.0, 0.62)
Y_TICKS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
LEADER_COLOR = "0.45"
LEADER_WIDTH = 0.8
N_SPEED_SAMPLES = 2000
OUTPUT_STEM = "Latex_writting/Hydrodynamical combustion/Plots/"
OUTPUT_STEM_2 = "Latex_drop_in_integrated/v2/Plots/"

# Model parameters (paper reference values)
R0_M = 1000.0                   # pre-merger quark-core radius R_0 (fiducial)
R_LOBE_M = 3000.0               # effective lobe radius R_lobe (fiducial)
DT_PM_S = 10.0e-3               # postmerger emission window (fiducial)
# Geometry is NOT known per binary (Prakash+ and Bauswein+ quote no core radii),
# so one fiducial geometry is applied to all seven cases: X_q(u) is then common
# and Delta_f_PT only rescales each curve vertically. The band below shows how
# far u_sat would move over the plausible geometry range.
R_LOBE_RANGE_M = (2000.0, 4000.0)   # "a few km" quark cores in the simulations
DT_PM_RANGE_S = (5.0e-3, 20.0e-3)   # postmerger emission window range
GEOM_BAND_COLOR = "0.45"
GEOM_BAND_ALPHA = 0.13
TAG_X = 1.4e3            # colored-label anchor, between the two gray bands
LEADER_X_LO = 4.2e3      # leader-line start (just right of the tag text)
FAMILY_X = 1.3e1         # anchor for q=0.8 and the family names (back on the left)

# (Delta_f_PT [kHz], color, linestyle); endpoint calibrations, see docstring
BLH_CASES = [
    (0.197, BLH_SHADES[0], "-"),    # 1.398+1.198
    (0.181, BLH_SHADES[1], "-."),   # 1.481+1.257
    (0.123, BLH_SHADES[2], "--"),   # 1.298+1.298
    (0.123, BLH_SHADES[3], ":"),    # 1.363+1.363
]
DD2F_CASES = [
    (0.465, DD2F_SHADES[1], "--"),  # 1.289+1.289
    (0.442, DD2F_SHADES[2], "-."),  # 1.35+1.35
]
# A second Bauswein+ (1809.01116) case, q=0.8, was dropped: its m1,m2 split
# could not be verified (that paper reports only the ratio), and Prakash+
# Table IV -- the source for the OTHER five Delta_f_PT values above, but not
# the 1.35+1.35 case -- has no matching asymmetric DD2F/DD2F-SF1 entry to
# substitute in with clearly defined masses.

# Direct tags: (text, x, y_center, color, ha)
TAGS = [
    (r"$1.289{+}1.289,$", TAG_X, 0.470, DD2F_SHADES[1], "left"),
    (r"$1.35{+}1.35$", TAG_X, 0.390, DD2F_SHADES[2], "left"),
    (r"$1.398{+}1.198,$", TAG_X, 0.220, BLH_SHADES[0], "left"),
    (r"$1.481{+}1.257$", TAG_X, 0.140, BLH_SHADES[1], "left"),
    (r"$1.298{+}1.298,$", TAG_X, 0.072, BLH_SHADES[2], "left"),
    (r"$1.363{+}1.363$", TAG_X, 0.028, BLH_SHADES[3], "left"),
]
LEADERS = [                                      # stacked tag group -> its curves
    #((LEADER_X_LO, LEADER_X_LO), (0.452, 0.478)),  # DD2F 0.465/0.442 pair
    ((LEADER_X_LO, LEADER_X_LO), (0.156, 0.170)),  # BLh 0.197/0.181 pair
    ((LEADER_X_LO, LEADER_X_LO), (0.094, 0.116)),  # BLh 0.123 pair
]

FAMILY_LABELS = [
    ("DD2F/DD2F-SF1", FAMILY_X, 0.580, DD2F_ANCHOR),
    ("BLh/BLQ", FAMILY_X, 0.535, BLH_ANCHOR),
]

plt.rcParams.update({
    "font.family": FONT_FAMILY,
    "mathtext.fontset": MATH_FONTSET,
    "axes.labelsize": AXIS_LABEL_FONT_SIZE,
    "xtick.labelsize": TICK_LABEL_FONT_SIZE,
    "ytick.labelsize": TICK_LABEL_FONT_SIZE,
})

u = np.logspace(np.log10(X_LIMITS[0]), np.log10(X_LIMITS[1]), N_SPEED_SAMPLES)
X_q = np.minimum(1.0, ((R0_M + u * DT_PM_S) / R_LOBE_M) ** 3)
u_sat = (R_LOBE_M - R0_M) / DT_PM_S
u_sat_lo = (R_LOBE_RANGE_M[0] - R0_M) / DT_PM_RANGE_S[1]
u_sat_hi = (R_LOBE_RANGE_M[1] - R0_M) / DT_PM_RANGE_S[0]

fig, ax = plt.subplots(figsize=FIGURE_SIZE, dpi=DPI)

for df_pt, color, style in BLH_CASES + DD2F_CASES:
    ax.plot(u, (1.0 - X_q) * df_pt, style, color=color, lw=LINE_WIDTH)

ax.axvspan(*U_MAX_BAND, color=BAND_COLOR, alpha=BAND_ALPHA, lw=0)
ax.annotate("merger relevant \n$u_{\\rm max}(0^-)$",
            xy=(np.sqrt(U_MAX_BAND[0] * U_MAX_BAND[1]), 0.30),
            ha="center", va="center", fontsize=ANNOTATION_FONT_SIZE, color="0.25")

ax.axhline(DFMIN_KHZ, color=DFMIN_COLOR, ls=DFMIN_STYLE, lw=DFMIN_WIDTH)
ax.annotate(r"$\delta f_{\rm min}$", xy=(2.7e5, DFMIN_KHZ + 0.018),
            ha="left", va="bottom", fontsize=12, color=DFMIN_COLOR)

ax.axvspan(u_sat_lo, u_sat_hi, color=GEOM_BAND_COLOR, alpha=GEOM_BAND_ALPHA, lw=0)
ax.axvline(u_sat, color=VLINE_COLOR, ls=VLINE_STYLE, lw=VLINE_WIDTH)
ax.annotate(r"$u_{\rm sat}$", xy=(u_sat * 1.25, 0.30),
            ha="left", va="center", fontsize=12, color=VLINE_COLOR)

for text, x, y, color, ha in TAGS:
    ax.annotate(text, xy=(x, y), ha=ha, va="center",
                fontsize=TAG_FONT_SIZE, color=color)
for lx, ly in LEADERS:
    ax.plot(lx, ly, color=LEADER_COLOR, lw=LEADER_WIDTH)

for text, x, y, color in FAMILY_LABELS:
    ax.annotate(text, xy=(x, y), ha="left", va="center",
                fontsize=FAMILY_FONT_SIZE, color=color)

ax.set_xscale("log")
ax.set_xlim(*X_LIMITS)
ax.set_ylim(*Y_LIMITS)
ax.set_yticks(Y_TICKS)
ax.set_xlabel(r"front speed $u(0^-)$  [m s$^{-1}$]")
ax.set_ylabel(r"$\Delta f_{\rm peak}=(1-X_q)\,\Delta f_{\rm PT}$  [kHz]")
ax.grid(True, which="major", axis="y", color=GRID_COLOR, lw=GRID_LINE_WIDTH)

fig.tight_layout(pad=0.3)
fig.savefig(OUTPUT_STEM + "f_peak.pdf")
fig.savefig(OUTPUT_STEM_2 + "f_peak.pdf")
plt.show()
print(f"wrote {OUTPUT_STEM}.pdf/.png")