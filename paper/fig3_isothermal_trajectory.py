"""Fig. 3: isothermal trajectory in the (mu_B, mu_K) plane, n_B(0-) = 3 n_0, T = 10 MeV."""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
from scipy.optimize import brentq

from common import BAG, C_M_S, isothermal_example, output_path, pv
from profile_plots import BODY_FONT, BODY_FONT_SIZE_PT, NUMERICAL_COLOR, print_scale

# Tunable plotting parameters
FIGURE_WIDTH_IN = 3.42
AXES_LEFT_IN, AXES_BOTTOM_IN, AXES_TOP_MARGIN_IN, AXES_HEIGHT_IN = 0.55, 0.50, 0.08, 1.9
ANNOTATION_FONT_SIZE_PT = 10.4
ISOBAR_COLOR = "#202020"
ISOBAR_LINE_WIDTH = 1.6
PROFILE_LINE_WIDTH = 2.0
UPSTREAM_COLOR = "#1646d8"
X_LIMITS = (1170.0, 1235.0)
Y_LIMITS = (0.0, 45.0)
MINOR_TICK_STEP = 5.0
PAD_INCHES = 0.03
FONT_FIT_ITERATIONS = 6
MU_K_MAX = 60.0


def draw():
    front = isothermal_example()
    muB_inf, muB_0plus, muK_0plus = (float(front[k]) for k in ("muB_inf", "muB_0plus", "muK_0plus"))
    muK = np.linspace(0.0, MU_K_MAX, 301)
    muB = [brentq(lambda mu: pv.PQM(mu, k, BAG, 10.0, ms=0.0) - front["P_0minus"],
                  0.5 * muB_inf, 1.5 * muB_inf, xtol=1e-10) for k in muK]

    height = AXES_BOTTOM_IN + AXES_HEIGHT_IN + AXES_TOP_MARGIN_IN
    width = AXES_HEIGHT_IN * np.ptp(X_LIMITS) / np.ptp(Y_LIMITS)   # equal MeV scale on both axes
    with mpl.rc_context({"mathtext.fontset": "cm", "mathtext.rm": "serif",
                         "mathtext.it": "serif:italic", "mathtext.bf": "serif:bold"}):
        figure = plt.figure(figsize=(FIGURE_WIDTH_IN, height))
        axis = figure.add_axes([AXES_LEFT_IN / FIGURE_WIDTH_IN, AXES_BOTTOM_IN / height,
                                width / FIGURE_WIDTH_IN, AXES_HEIGHT_IN / height])
        axis.plot(muB, muK, color=ISOBAR_COLOR, linewidth=ISOBAR_LINE_WIDTH, linestyle="--",
                  label="Quark-matter isobar", zorder=1)
        axis.plot(front["muB"], front["muK"], color=NUMERICAL_COLOR, linewidth=PROFILE_LINE_WIDTH,
                  label="Numerical solution", zorder=3)
        axis.scatter(muB_0plus, muK_0plus, s=130, marker="*", color=NUMERICAL_COLOR,
                     edgecolor="black", linewidths=0.6, zorder=5, clip_on=False)
        axis.scatter(muB_inf, 0.0, s=40, marker="s", color=NUMERICAL_COLOR, zorder=5, clip_on=False)
        axis.scatter(front["muB_0minus"], 0.0, s=40, marker="o", color=UPSTREAM_COLOR, zorder=5,
                     clip_on=False)
        notes = [axis.annotate(text, point, xytext=offset, textcoords="offset points", ha=ha, va=va,
                               color=color)
                 for text, point, offset, ha, va, color in (
                     (r"$x=0^+$", (muB_0plus, muK_0plus), (-6, -6), "right", "top", NUMERICAL_COLOR),
                     (r"$x=\infty$", (muB_inf, 0.0), (-4, 5), "right", "bottom", NUMERICAL_COLOR),
                     (r"$x=0^-$", (front["muB_0minus"], 0.0), (-3, 6), "left", "bottom", UPSTREAM_COLOR))]
        axis.set(xlim=X_LIMITS, ylim=Y_LIMITS, xlabel=r"$\mu_B\ \mathrm{[MeV]}$",
                 ylabel=r"$\mu_K\ \mathrm{[MeV]}$")
        axis.set_aspect("equal", adjustable="box")
        axis.set_xticks(np.arange(1170, 1231, 10), [f"{x:g}" for x in np.arange(1170, 1231, 10)])
        axis.set_yticks(np.arange(0, 41, 10), ["", "10", "20", "30", "40"])
        axis.xaxis.set_minor_locator(MultipleLocator(MINOR_TICK_STEP))
        axis.yaxis.set_minor_locator(MultipleLocator(MINOR_TICK_STEP))
        axis.tick_params(which="both", direction="in", top=True, right=True, labelfontfamily=BODY_FONT)
        axis.tick_params(which="major", length=4)
        axis.tick_params(which="minor", length=2)
        axis.tick_params(axis="x", which="both", pad=5)
        legend = axis.legend(frameon=False, loc="upper right", bbox_to_anchor=(0.97, 0.97),
                             handlelength=1.8, labelspacing=0.4, borderaxespad=0.0)
        scale = 1.0
        for _ in range(FONT_FIT_ITERATIONS):
            for label in (axis.xaxis.label, axis.yaxis.label):
                label.set_fontsize(BODY_FONT_SIZE_PT * scale)
            axis.tick_params(labelsize=BODY_FONT_SIZE_PT * scale)
            for text in (*legend.get_texts(), *notes):
                text.set_fontsize(ANNOTATION_FONT_SIZE_PT * scale)
            scale = print_scale(figure, PAD_INCHES)
        path = output_path("isothermal_muB_muK_plane.pdf")
        figure.savefig(path, bbox_inches="tight", pad_inches=PAD_INCHES)
    print(f"y_K(0+) = {front['a_0plus']:.4f}, u(0-) = {front['u_0minus'] * C_M_S:.3f} m/s")
    print(f"wrote {path}")


if __name__ == "__main__":
    draw()
