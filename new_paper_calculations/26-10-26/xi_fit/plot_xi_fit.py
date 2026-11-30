"""Overlay numerical (T0+=0.1 MeV) contours with full-analytical (T0+=0) contours at xi=-0.85 and the fitted xi."""
import os, sys, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
warnings.simplefilter("ignore")
sys.argv = [sys.argv[0]]
import fit_xi as F

# Tunable plotting parameters
FIGURE_SIZE = (8, 9.6)
DPI = 150
AXIS_LABEL_FONT_SIZE = 20
TICK_LABEL_FONT_SIZE = 17
LEGEND_FONT_SIZE = 16
TITLE_FONT_SIZE = 20
LINE_WIDTH = 2.2
LEVEL_COLORS = ["tab:blue", "tab:cyan", "tab:orange", "tab:brown", "tab:green", "tab:blue", "tab:purple"]
XI_FIT = float(F.report["T0p0"]["best_contour"])
X_LIMITS, Y_LIMITS = (1, 5.5), (0, 120)
LEGEND_LOCATION = "upper center"
LEGEND_ANCHOR = (0.5, -0.13)

for xi in (-0.85, -0.6, -0.5, XI_FIT, -0.45, -0.4, -0.3):
    print(f"xi={xi:+.3f}: contour RMS d_rho={F.contour_cost('T0p0', xi)[0]:.4f}, log-speed RMS={F.logspeed_cost('T0p0', xi)[0]:.3f}")

to_xy = lambda r: (1 + 4.5 * r * np.cos(F.theta), 120 * r * np.sin(F.theta))
fig, ax = plt.subplots(figsize=FIGURE_SIZE, dpi=DPI)
for rr, style, alpha in ((F.rho_num, "-", 1.0), (F.rho_an("T0p0", -0.85), ":", 0.6), (F.rho_an("T0p0", XI_FIT), "--", 1.0)):
    for k, color in enumerate(LEVEL_COLORS):
        x, y = to_xy(rr[:, k])
        ax.plot(x, y, style, color=color, lw=LINE_WIDTH, alpha=alpha)
ax.set(xlim=X_LIMITS, ylim=Y_LIMITS)
ax.set_xlabel(r"$n_B(0^-)/n_0$", fontsize=AXIS_LABEL_FONT_SIZE)
ax.set_ylabel(r"$T(0^-)$ [MeV]", fontsize=AXIS_LABEL_FONT_SIZE)
ax.set_title(r"Adiabatic $u(0^-)$: 50–5000 m/s", fontsize=TITLE_FONT_SIZE)
ax.tick_params(labelsize=TICK_LABEL_FONT_SIZE, direction="in", top=True, right=True)
handles = [Line2D([], [], color="k", ls="-", lw=LINE_WIDTH, label=r"Numerical, $T(0^+)=0.1$ MeV"),
           Line2D([], [], color="k", ls=":", lw=LINE_WIDTH, alpha=0.6, label=r"Full analytical, $T(0^+)=0$, $\xi=-0.85$"),
           Line2D([], [], color="k", ls="--", lw=LINE_WIDTH, label=rf"Full analytical, $T(0^+)=0$, $\xi={XI_FIT:.2f}$")]
ax.legend(handles=handles, fontsize=LEGEND_FONT_SIZE, loc=LEGEND_LOCATION, bbox_to_anchor=LEGEND_ANCHOR, frameon=False)
fig.tight_layout()
fig.savefig(HERE + "/xi_fit_contours.png")
print("saved", HERE + "/xi_fit_contours.png")
