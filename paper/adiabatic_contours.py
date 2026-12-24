"""Figs. 7 and 9: adiabatic front speed over upstream density and temperature.

Drawn from the saved scan tables on 30 rays (T(0+) = 0.1 MeV); the analytic
curves are the T(0+) = 0, xi = 0 formula. scan.py recomputes any of the points.
"""
import matplotlib.pyplot as plt
from matplotlib.contour import ContourSet
import numpy as np

import contours
from common import table, to_physical

# Tunable plotting parameters
Y_LIMITS_MEV = (0.0, 125.0)
Y_TICKS_MEV = (0, 20, 40, 60, 80, 100, 120)
LABEL_TEMPERATURES_MEV = {50.0: 25.0, 100.0: 45.0, 200.0: 60.0, 500.0: 65.0, 1000.0: 75.0,
                          2000.0: 100.0, 5000.0: 95.0}
STABLE_TEXT_POSITION = (1.97, 13.5)
DIRECT_TEXT_POSITION = (4.34, 112.3)
COMPARISON_DIRECT_TEXT_POSITION = (4.35, 112.2)
COMPARISON_LABEL_ZORDER = 4
BOUNDARY_LINE = dict(color="white", linewidth=1.8, zorder=1)   # Fig. 9 only
TITLE = "Adiabatic speed [$\\mathrm{m\\,s^{-1}}$]"
EXAMPLE_STATE = (3.5, 10.0)          # upstream n_B/n_0 and T of the example in Figs. 4 and 5
EXAMPLE_MARKER = dict(marker="*", markersize=22, markerfacecolor="black", markeredgecolor="white",
                      markeredgewidth=1.2, zorder=7)
BOUNDARY_SAMPLES = 401


def boundary(theta, rho):
    fine = np.linspace(theta[0], theta[-1], BOUNDARY_SAMPLES)
    return to_physical(np.interp(fine, theta, rho), fine)


def draw(filename, comparison):
    data = table("adiabatic_numerical")
    with plt.rc_context({"mathtext.fontset": "cm"}):
        figure, axis = contours.new_axes(comparison)
        edges = [boundary(data[name + "_theta"], data[name + "_rho"]) for name in ("inner", "outer")]
        white = contours.shade_regions(axis, *edges, Y_LIMITS_MEV[1], STABLE_TEXT_POSITION,
                                       COMPARISON_DIRECT_TEXT_POSITION if comparison else DIRECT_TEXT_POSITION)
        axis.set(xlim=contours.X_LIMITS, ylim=Y_LIMITS_MEV)
        if comparison:
            for edge in edges:
                axis.plot(*edge, **BOUNDARY_LINE)
            analytic = table("adiabatic_analytic")
            curves = [[np.column_stack((x, T))] for x, T in zip(analytic["x"].T, analytic["T"].T)]
            ContourSet(axis, contours.LEVELS_M_S, curves, colors=contours.LEVEL_COLORS,
                       linestyles=contours.ANALYTICAL_LINE_STYLE, linewidths=contours.LINE_WIDTH,
                       zorder=contours.CONTOUR_ZORDER)
        # The last two columns are a narrow pair of points per ray that brackets 5000 m/s.
        for columns, chosen in ((slice(None, -2), slice(None, -1)), (slice(-2, None), slice(-1, None))):
            curves = axis.contour(*(data[key][:, columns] for key in ("x", "T", "speed")),
                                  levels=contours.LEVELS_M_S[chosen], colors=contours.LEVEL_COLORS[chosen],
                                  linestyles=contours.NUMERICAL_LINE_STYLE,
                                  linewidths=contours.LINE_WIDTH, zorder=contours.CONTOUR_ZORDER,
                                  corner_mask=not comparison)
            contours.label_contours(axis, curves, LABEL_TEMPERATURES_MEV.get, white)
        if comparison:
            for label in axis.texts:
                if label.get_bbox_patch() is not None:
                    label.set_zorder(COMPARISON_LABEL_ZORDER)
        else:
            axis.plot(*EXAMPLE_STATE, linestyle="none", clip_on=False, **EXAMPLE_MARKER)
        axis.set_yticks(Y_TICKS_MEV)
        contours.finish(figure, axis, TITLE, Y_LIMITS_MEV, comparison)
        contours.save(figure, filename)
