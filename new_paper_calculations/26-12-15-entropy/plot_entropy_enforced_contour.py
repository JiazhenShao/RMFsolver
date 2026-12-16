# Tunable plotting parameters
FIGURE_SIZE = (15.0, 7.4)
DPI = 140
TITLE_FONT_SIZE = 22
AXIS_LABEL_FONT_SIZE = 22
TICK_LABEL_FONT_SIZE = 19
CONTOUR_LABEL_FONT_SIZE = 17
REGION_TEXT_FONT_SIZE = 19
LINE_WIDTH = 1.8
ORIGINAL_LEVELS = (50., 100., 200., 500., 1000., 2000.)
ENFORCED_LEVELS = (10., 50., 100., 200., 500.)
LEVEL_COLORS = {1.: "#5b2a86", 10.: "#2b3f9e", 50.: '#192b84', 100.: '#0063b8', 200.: '#007155',
                500.: '#7d841e', 1000.: '#c86100', 2000.: '#b31a40'}
BLUE_COLOR, ORANGE_COLOR, ENTROPY_COLOR = "#dceaf3", "#f4dcc8", "#d9534f"
ENTROPY_ALPHA = 0.35
X_LIMITS, Y_LIMITS = (1.0, 5.5), (0.0, 125.0)
EXAMPLE = (3.5, 10.0)
OUTPUT = "new_paper_calculations/26-12-15-entropy/entropy-enforced-contour"

import json, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "new_paper_calculations/26-10-26/shared"))
from nonrel_plot import load_contour_data

R = json.load(open(ROOT / "new_paper_calculations/26-12-15-entropy/interface_entropy_scan.json"))["results"]
nbs = np.array(sorted({round(r["nB_n0"], 6) for r in R})); Ts = np.array(sorted({r["T_0minus"] for r in R}))
X, Y = np.meshgrid(nbs, Ts)
region = np.zeros(X.shape, int)  # 0 ok, 1 blue, 2 orange, 3 entropy-excluded
U = np.full(X.shape, np.nan)
for r in R:
    i, j = np.searchsorted(Ts, r["T_0minus"]), np.searchsorted(nbs, round(r["nB_n0"], 6))
    s = r["status"]
    if s.startswith("RuntimeError: No positive"):
        region[i, j] = 1
    elif s != "ok" and not s.startswith("RuntimeError: Equilibrium"):
        region[i, j] = 2
    elif s == "ok" and not r["global_ok"]:
        region[i, j] = 3
    elif s == "ok" and r.get("bvp_status") == "ok":
        U[i, j] = r["u_sat_m_s"]

d = load_contour_data(*(ROOT / p for p in ("new_paper_calculations/26-10-24/T0plus0p1-adiabatic-slow.npy",
    "new_paper_calculations/26-10-24/T0plus0p1-domain.npy",
    "new_paper_calculations/26-10-26/nonrel-contour-extension.npy")), 0.1)

fig, axes = plt.subplots(1, 2, figsize=FIGURE_SIZE, dpi=DPI, constrained_layout=True)
for ax, title in zip(axes, (r"As plotted, $T(0^+)=0.1$ MeV:" + "\n" + r"$J_S^x(0^+)<J_S^x(0^-)$ at every point", "Enforced, at saturation:\n" + r"$J_S^x(0^+)=J_S^x(0^-)$")):
    for k, col in ((1, BLUE_COLOR), (2, ORANGE_COLOR)):
        ax.contourf(X, Y, (region == k).astype(float), levels=[0.5, 1.5], colors=[col], zorder=0)
    ax.contourf(X, Y, (region == 3).astype(float), levels=[0.5, 1.5], colors=[ENTROPY_COLOR],
                alpha=ENTROPY_ALPHA, zorder=1)
    ax.contour(X, Y, (region == 3).astype(float), levels=[0.5], colors=[ENTROPY_COLOR], linewidths=1.2, zorder=1)
    ax.plot(*EXAMPLE, "k*", ms=18, mec="white", zorder=6)
    ax.set(xlim=X_LIMITS, ylim=Y_LIMITS)
    ax.set_title(title, fontsize=TITLE_FONT_SIZE)
    ax.set_xlabel(r"Neutron matter $n_B$ [$n_0$]", fontsize=AXIS_LABEL_FONT_SIZE)
    ax.tick_params(labelsize=TICK_LABEL_FONT_SIZE, direction="in", top=True, right=True)
    ax.text(1.9, 15, "Quark matter\nnot favored", fontsize=REGION_TEXT_FONT_SIZE, ha="center")
    ax.text(4.45, 113, "Direct conversion", fontsize=REGION_TEXT_FONT_SIZE, ha="center")
    ax.text(1.55, 72, r"$s/n_B(\infty)$" + "\n" + r"$<s/n_B(0^-)$", color="#a02622",
            fontsize=REGION_TEXT_FONT_SIZE - 2, ha="center", zorder=7)
axes[0].set_ylabel("Neutron matter temperature [MeV]", fontsize=AXIS_LABEL_FONT_SIZE)
cs = axes[0].contour(*d["body"], levels=ORIGINAL_LEVELS, colors=[LEVEL_COLORS[v] for v in ORIGINAL_LEVELS],
                     linewidths=LINE_WIDTH, zorder=3)
axes[0].clabel(cs, fmt="%g", fontsize=CONTOUR_LABEL_FONT_SIZE)
cs = axes[1].contour(X, Y, np.where(region == 0, U, np.nan), levels=ENFORCED_LEVELS,
                     colors=[LEVEL_COLORS[v] for v in ENFORCED_LEVELS], linewidths=LINE_WIDTH, zorder=3)
axes[1].clabel(cs, fmt="%g", fontsize=CONTOUR_LABEL_FONT_SIZE)
fig.savefig(ROOT / (OUTPUT + ".png")); fig.savefig(ROOT / (OUTPUT + ".pdf"))
