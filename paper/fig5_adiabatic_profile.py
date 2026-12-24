"""Fig. 5: adiabatic boundary profile, n_B(0-) = 3.5 n_0, T(0-) = 10 MeV, T(0+) = 0.1 MeV."""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from common import C_M_S, N0, NM_PER_INVERSE_MEV, adiabatic_example, output_path
from profile_plots import BODY_FONT, BODY_FONT_SIZE_PT, print_scale

# Tunable plotting parameters
FIGURE_SIZE = (6.4, 6.6)
START_FONT_SIZE = 22
LINE_WIDTH = 2.1
AXIS_LINE_WIDTH = 0.8
X_LIMITS_NM = (-400.0, 600.0)
MARGINS = dict(left=0.15, right=0.97, bottom=0.10, top=0.87, hspace=0.38)
FLOW_COLOR = "#c000c0"
INTERFACE_LINE = dict(color="#888888", linewidth=0.7, linestyle=":", alpha=0.65)
PAD_INCHES = 0.06
FONT_FIT_ITERATIONS = 6
# field, scale, name, name position, axis label, y limits, y ticks, color
PANELS = (
    ("nB", 1 / N0, "Baryon density", (0.98, 0.30), r"$n_B/n_0$", (0, 7), (0, 3.5, 6), "#009900"),
    ("u", C_M_S, "Fluid speed", (0.98, 0.77), r"$u\ [\mathrm{m\,s^{-1}}]$", (0, 240), (0, 100, 200),
     "#c000c0"),
    ("a", 1.0, "K fraction", (0.98, 0.77), r"$y_K$", (0, 1.12), (0, 0.5, 1), "#0000ff"),
    ("T", 1.0, "Temperature", (0.98, 0.22), r"$T\ [\mathrm{MeV}]$", (0, 36), (0, 15, 30), "#c62828"),
)


def draw():
    front = adiabatic_example()
    x_nm = np.asarray(front["x"]) * NM_PER_INVERSE_MEV
    with mpl.rc_context({"font.family": "serif", "mathtext.fontset": "cm",
                         "axes.formatter.use_mathtext": True}):
        figure, axes = plt.subplots(4, 1, sharex=True, figsize=FIGURE_SIZE)
        figure.subplots_adjust(**MARGINS)
        for axis, (key, scale, name, position, label, limits, ticks, color) in zip(axes, PANELS):
            # The neutron matter ahead of the boundary is uniform.
            axis.plot([X_LIMITS_NM[0], 0.0], [front[key + "_0minus"] * scale] * 2, color=color,
                      linewidth=LINE_WIDTH)
            axis.plot(x_nm, np.asarray(front[key]) * scale, color=color, linewidth=LINE_WIDTH)
            axis.axvline(0.0, **INTERFACE_LINE)
            axis.set(xlim=X_LIMITS_NM, ylim=limits, xticks=np.arange(-400.0, 601.0, 200.0), yticks=ticks)
            axis.set_ylabel(label, fontsize=START_FONT_SIZE, labelpad=8)
            axis.text(*position, name, transform=axis.transAxes, ha="right", va="center",
                      fontsize=START_FONT_SIZE, color=color)
            axis.spines[["top", "right"]].set_visible(False)
            axis.spines[["left", "bottom"]].set_linewidth(AXIS_LINE_WIDTH)
            axis.tick_params(direction="out", length=3, width=0.7, pad=3, labelsize=START_FONT_SIZE,
                             labelfontfamily=BODY_FONT, labelbottom=axis is axes[-1])
            axis.annotate("", (1.025, 0.0), (0.98, 0.0), xycoords="axes fraction", annotation_clip=False,
                          arrowprops=dict(arrowstyle="-|>", color="black", lw=AXIS_LINE_WIDTH,
                                          mutation_scale=10))
        top = axes[0].get_xaxis_transform()
        for center, text in ((-200.0, "Neutron matter"), (300.0, "Quark matter")):
            axes[0].text(center, 1.18, text, transform=top, ha="center", va="bottom",
                         fontsize=START_FONT_SIZE, fontfamily="STIXGeneral", clip_on=False)
            axes[0].annotate("", (center + 90, 1.08), (center - 90, 1.08), xycoords=top,
                             annotation_clip=False,
                             arrowprops=dict(arrowstyle="->", color=FLOW_COLOR, lw=0.8, mutation_scale=10))
        axes[-1].set_xlabel(r"$x\ [\mathrm{nm}]$", fontsize=START_FONT_SIZE, labelpad=5)
        figure.align_ylabels(axes)
        for _ in range(FONT_FIT_ITERATIONS):
            size = BODY_FONT_SIZE_PT * print_scale(figure, PAD_INCHES)
            for label in (*(axis.yaxis.label for axis in axes), axes[-1].xaxis.label):
                label.set_fontsize(size)
            for axis in axes:
                axis.tick_params(labelsize=size)
        path = output_path("example_profile_adb.pdf")
        figure.savefig(path, bbox_inches="tight", pad_inches=PAD_INCHES)
    print(f"u(0-) = {front['u_0minus'] * C_M_S:.3f} m/s, y_K(0+) = {front['a_0plus']:.4f}")
    print(f"wrote {path}")


if __name__ == "__main__":
    draw()
