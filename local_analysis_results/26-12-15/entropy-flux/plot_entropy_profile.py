# Tunable plotting parameters
FIGURE_SIZE = (8.0, 8.0)
DPI = 150
AXIS_LABEL_FONT_SIZE = 20
TICK_LABEL_FONT_SIZE = 17
ANNOTATION_FONT_SIZE = 17
LINE_WIDTH = 2.5
X_LIMITS_NM = (-300.0, 1500.0)
SYMLOG_LINTHRESH = 1.0
QM_COLOR = "tab:red"
NM_COLOR = "black"
TOTAL_COLOR = "tab:blue"
INTERFACE_STYLE = dict(color="gray", ls=":", lw=1.5)
OUTPUT = "local_analysis_results/26-12-15/entropy-flux/adiabatic_entropy_profile.png"

import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from RMFsolver import constants
d = np.load("local_analysis_results/26-12-15/entropy-flux/adiabatic_T0plus0p1_entropy.npz")
x_nm = d["x"] * constants.MeV_fm * 1e-6
JS, sB, JS0 = d["JS_over_jB"], d["s_over_nB"], float(d["JS_0minus_over_jB"])
fig, (a1, a2) = plt.subplots(2, 1, figsize=FIGURE_SIZE, sharex=True)
for ax in (a1, a2):
    ax.axvline(0, **INTERFACE_STYLE)
    ax.tick_params(labelsize=TICK_LABEL_FONT_SIZE)
a1.plot([X_LIMITS_NM[0], 0], [JS0, JS0], color=NM_COLOR, lw=LINE_WIDTH)
a1.plot(x_nm, JS, color=QM_COLOR, lw=LINE_WIDTH)
a1.set_yscale("symlog", linthresh=SYMLOG_LINTHRESH)
a1.set_ylabel(r"$J_S^x/j_B$", fontsize=AXIS_LABEL_FONT_SIZE)
a1.text(-280, -3, "nuclear\n" + rf"${JS0:.3f}$", color=NM_COLOR, fontsize=ANNOTATION_FONT_SIZE, va="top")
a1.text(40, JS[0], rf"$J_S^x(0^+)/j_B={JS[0]:.0f}$", color=QM_COLOR, fontsize=ANNOTATION_FONT_SIZE, va="center")
a1.text(700, 0.25, rf"quark $\to {JS[-1]:.2f}$", color=QM_COLOR, fontsize=ANNOTATION_FONT_SIZE)
a2.plot([X_LIMITS_NM[0], 0], [JS0, JS0], color=NM_COLOR, lw=LINE_WIDTH)
a2.plot(x_nm, sB, color=QM_COLOR, lw=LINE_WIDTH)
a2.text(-280, 0.4, "nuclear", color=NM_COLOR, fontsize=ANNOTATION_FONT_SIZE)
a2.text(700, 1.9, "quark", color=QM_COLOR, fontsize=ANNOTATION_FONT_SIZE)
a2.set_ylabel(r"$s/n_B$", fontsize=AXIS_LABEL_FONT_SIZE)
a2.set_xlabel(r"$x$ (nm)", fontsize=AXIS_LABEL_FONT_SIZE)
a2.set_xlim(*X_LIMITS_NM)
fig.tight_layout()
fig.savefig(OUTPUT, dpi=DPI)
