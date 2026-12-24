"""Fig. 4: adiabatic trajectory in the (y_K, T) plane, n_B(0-) = 3.5 n_0, T(0-) = 10 MeV."""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from common import adiabatic_example, output_path
from profile_plots import BODY_FONT, BODY_FONT_SIZE_PT, NUMERICAL_COLOR, print_scale

# Tunable plotting parameters
FIGURE_SIZE = (6.2, 4.6)
FIGURE_DPI = 180                  # text extents, hence the tight layout, depend on it slightly
START_FONT_SIZE = 18.6            # legend and annotations; the other text is fitted to the page
ISOBAR_COLOR = "#202020"
ISOBAR_LINE_WIDTH = 2.6
PROFILE_LINE_WIDTH = 3.1
MARKER_SIZE = 99.0
STAR_SIZE = 330
X_LIMITS = (0.0, 0.65)
Y_LIMITS = (0.0, 44.0)
TICK_LABEL_PAD = 5.0
PAD_INCHES = 0.1
FONT_FIT_ITERATIONS = 6


def draw():
    front = adiabatic_example()
    y_K, T = np.asarray(front["a"]), np.asarray(front["T"])
    T_inf, muB_inf = float(front["T_inf"]), float(front["muB_inf"])
    # Quadratic equation of state: T^2/T_inf^2 + y_K^2/Y_adb^2 = 1 on the isobar.
    Y_adb = 9.0 * np.pi / np.sqrt(2.0) * T_inf / muB_inf
    grid = np.linspace(0.0, Y_adb, 300)

    with mpl.rc_context({"mathtext.fontset": "cm", "mathtext.rm": "serif",
                         "mathtext.it": "serif:italic", "mathtext.bf": "serif:bold"}):
        figure, axis = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI)
        axis.plot(grid, T_inf * np.sqrt(np.maximum(1 - (grid / Y_adb)**2, 0)), color=ISOBAR_COLOR,
                  linewidth=ISOBAR_LINE_WIDTH, linestyle="--", label="Analytic approximation")
        axis.plot(y_K, T, color=NUMERICAL_COLOR, linewidth=PROFILE_LINE_WIDTH, label="Numerical solution")
        axis.scatter(0.0, T_inf, s=MARKER_SIZE, marker="s", clip_on=False, color=NUMERICAL_COLOR, zorder=5)
        axis.scatter(y_K[0], T[0], s=STAR_SIZE, marker="*", clip_on=False, color=NUMERICAL_COLOR,
                     edgecolor="black", linewidths=1.0, zorder=6)
        axis.scatter(Y_adb, 0.0, s=MARKER_SIZE, facecolor="white", clip_on=False,
                     edgecolor=ISOBAR_COLOR, zorder=5)
        axis.annotate(r"$x = \infty$", (0.0, T_inf), xytext=(6, -22), textcoords="offset points",
                      fontsize=START_FONT_SIZE, color=NUMERICAL_COLOR)
        axis.annotate(r"$x = 0^+$", (y_K[0], T[0]), xytext=(-62, 10), textcoords="offset points",
                      fontsize=START_FONT_SIZE, color=NUMERICAL_COLOR)
        axis_values = [axis.annotate(text, (value, 0.0), xycoords=("data", "axes fraction"),
                                     xytext=(offset, -TICK_LABEL_PAD), textcoords="offset points",
                                     ha=ha, va="top", fontsize=START_FONT_SIZE, color=color,
                                     annotation_clip=False)
                       for text, value, offset, ha, color in (
                           (r"$Y_K^{\rm adb}$", Y_adb, 3, "left", ISOBAR_COLOR),
                           (r"$y_K(0^+)$", y_K[0], -3, "right", NUMERICAL_COLOR))]
        axis.set_xlabel(r"K-fraction $y_K$", fontsize=20.3, fontfamily=BODY_FONT)
        axis.set_ylabel(r"$T\ \mathrm{[MeV]}$", fontsize=20.3)
        axis.set(xlim=X_LIMITS, ylim=Y_LIMITS)
        axis.set_xticks(np.arange(7) / 10, ["0", "0.1", "0.2", "0.3", "", "", ""])
        axis.set_yticks(np.arange(0, 41, 10), ["", "10", "20", "30", "40"])
        axis.tick_params(direction="in", top=True, right=True, labelsize=START_FONT_SIZE,
                         labelfontfamily=BODY_FONT, length=3.5)
        axis.tick_params(axis="x", pad=TICK_LABEL_PAD)
        legend = axis.legend(frameon=False, fontsize=START_FONT_SIZE, loc="upper right",
                             bbox_to_anchor=(0.995, 0.995))
        figure.tight_layout()
        for _ in range(FONT_FIT_ITERATIONS):
            size = BODY_FONT_SIZE_PT * print_scale(figure, PAD_INCHES)
            for label in (axis.xaxis.label, axis.yaxis.label, *axis_values):
                label.set_fontsize(size)
            axis.tick_params(labelsize=size)
            for text in (*axis.texts, *legend.get_texts()):
                if text not in axis_values:
                    text.set_fontsize(max(text.get_fontsize(), size))
            figure.tight_layout()
        path = output_path("adiabatic_T_a_plane.pdf")
        figure.savefig(path, bbox_inches="tight", pad_inches=PAD_INCHES)
    print(f"T(inf) = {T_inf:.3f} MeV, Y_K^adb (analytic) = {Y_adb:.4f}, y_K(0+) = {y_K[0]:.4f}")
    print(f"wrote {path}")


if __name__ == "__main__":
    draw()
