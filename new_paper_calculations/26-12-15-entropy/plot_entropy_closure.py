# Tunable plotting parameters
FIGURE_SIZE = (15.0, 7.4)
DPI = 140
TITLE_FONT_SIZE = 22
AXIS_LABEL_FONT_SIZE = 22
TICK_LABEL_FONT_SIZE = 19
CONTOUR_LABEL_FONT_SIZE = 17
REGION_TEXT_FONT_SIZE = 19
LINE_WIDTH = 1.8
OLD_BOUNDARY_STYLE = dict(colors="0.35", linestyles="--", linewidths=1.4)
SPEED_LEVELS = (1., 10., 50., 100., 200., 500., 1000.)
SPEED_COLORS = ("#5b2a86", "#2b3f9e", '#192b84', '#0063b8', '#007155', '#7d841e', '#c86100')
T0PLUS_LEVELS = (5., 10., 20., 30., 40., 50., 60.)
T0PLUS_CMAP = "plasma"
BLUE_COLOR, ORANGE_COLOR, RED_COLOR = "#dceaf3", "#f4dcc8", "#f0c4c2"
X_LIMITS, Y_LIMITS = (1.0, 5.5), (0.0, 125.0)
EXAMPLE = (3.5, 10.0)
OUTPUT = "new_paper_calculations/26-12-15-entropy/entropy-closure-contour"

import json
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path.cwd()
D = ROOT / "new_paper_calculations/26-12-15-entropy"


def grid(path):
    R = json.load(open(path))["results"]
    nbs = np.array(sorted({round(r["nB_n0"], 6) for r in R})); Ts = np.array(sorted({r["T_0minus"] for r in R}))
    idx = {(round(r["nB_n0"], 6), r["T_0minus"]): r for r in R}
    return nbs, Ts, [[idx[(x, t)] for x in nbs] for t in Ts]


nbs, Ts, rows = grid(D / "entropy_closure_scan_recovered.json")
X, Y = np.meshgrid(nbs, Ts)
field = lambda f: np.array([[f(r) for r in row] for row in rows], float)
outcome = lambda name: field(lambda r: r["outcome"] == name)
U = field(lambda r: r.get("u_m_s", np.nan) if r.get("bvp_status") == "ok" else np.nan)
T0p = field(lambda r: r.get("T_0plus", np.nan))
# old T(0+) = 0.1 MeV construction: orange = interface unavailable at T(0+) = 0.1
_, _, old = grid(D / "interface_entropy_scan.json")
old_orange = np.array([[r["status"] != "ok" and not r["status"].startswith(("RuntimeError: No positive", "RuntimeError: Equilibrium"))
                        for r in row] for row in old], float)

fig, axes = plt.subplots(1, 2, figsize=FIGURE_SIZE, dpi=DPI, constrained_layout=True)
for ax in axes:
    for mask, col in ((outcome("no_endpoint"), BLUE_COLOR), (outcome("nm_stable"), RED_COLOR), (outcome("direct"), ORANGE_COLOR)):
        ax.contourf(X, Y, mask, levels=[0.5, 1.5], colors=[col], zorder=0)
    ax.contour(X, Y, old_orange, levels=[0.5], zorder=2, **OLD_BOUNDARY_STYLE)
    ax.plot(*EXAMPLE, "k*", ms=18, mec="white", zorder=6)
    ax.set(xlim=X_LIMITS, ylim=Y_LIMITS)
    ax.set_xlabel(r"Neutron matter $n_B$ [$n_0$]", fontsize=AXIS_LABEL_FONT_SIZE)
    ax.tick_params(labelsize=TICK_LABEL_FONT_SIZE, direction="in", top=True, right=True)
    ax.text(1.9, 15, "Quark matter\nnot favored", fontsize=REGION_TEXT_FONT_SIZE, ha="center", zorder=7)
    ax.text(1.5, 72, "NM\nstable", fontsize=REGION_TEXT_FONT_SIZE, ha="center", color="#a02622", zorder=7)
axes[0].set_ylabel("Neutron matter temperature [MeV]", fontsize=AXIS_LABEL_FONT_SIZE)
axes[0].set_title("Adiabatic speed [m/s], entropy-flux\ncontinuity at the interface", fontsize=TITLE_FONT_SIZE)
unres = field(lambda r: r["outcome"] == "front" and r.get("bvp_status") != "ok").astype(bool)
axes[0].plot(X[unres], Y[unres], "x", color="0.4", ms=5, mew=1.0, zorder=4)
cs = axes[0].contour(X, Y, U, levels=SPEED_LEVELS, colors=SPEED_COLORS, linewidths=LINE_WIDTH, zorder=3)
axes[0].clabel(cs, fmt="%g", fontsize=CONTOUR_LABEL_FONT_SIZE)
axes[1].set_title("Resulting interface temperature\n" + r"$T(0^+)$ [MeV]", fontsize=TITLE_FONT_SIZE)
cs = axes[1].contour(X, Y, T0p, levels=T0PLUS_LEVELS, cmap=T0PLUS_CMAP, linewidths=LINE_WIDTH, zorder=3)
axes[1].clabel(cs, fmt="%g", fontsize=CONTOUR_LABEL_FONT_SIZE)
for ax in axes:
    ax.text(4.9, 118, r"$udd$ direct", fontsize=REGION_TEXT_FONT_SIZE, ha="center", zorder=7)
fig.savefig(str(ROOT / OUTPUT) + ".png"); fig.savefig(str(ROOT / OUTPUT) + ".pdf")
