"""Figs. 6 and 8: isothermal front speed over upstream density and temperature.

Drawn from the saved scan tables: a polar mesh above 10 MeV and fixed-T rows
below. scan.py recomputes any or all of the points.
"""
import contours
from common import table

# Tunable plotting parameters
MESH_JOIN_MEV = 10.0
Y_LIMITS_MEV = (0.0, 100.0)
LABEL_TEMPERATURES_MEV = {50.0: 50.0, 100.0: 55.0, 200.0: 60.0, 500.0: 50.0, 1000.0: 25.0,
                          2000.0: 8.0, 5000.0: 4.0}
STABLE_TEXT_POSITION = (1.89, 19.9)
DIRECT_TEXT_POSITION = (4.18, 87.0)
TITLE = "Isothermal speed [$\\mathrm{m\\,s^{-1}}$]"


def draw(filename, comparison):
    polar, rows, edges = (table("isothermal_" + name) for name in ("polar", "rows", "boundaries"))
    T_max = Y_LIMITS_MEV[1]
    with contours.math_fonts():
        figure, axis = contours.new_axes(comparison)
        white = contours.shade_regions(axis, (edges["inner_x"], edges["inner_T"]),
                                       (edges["outer_x"], edges["outer_T"]), T_max,
                                       STABLE_TEXT_POSITION, DIRECT_TEXT_POSITION)
        axis.set(xlim=contours.X_LIMITS, ylim=Y_LIMITS_MEV)
        contours.draw_polar(axis, polar, polar["speed"], MESH_JOIN_MEV, T_max,
                            contours.NUMERICAL_LINE_STYLE, LABEL_TEMPERATURES_MEV, white)
        contours.draw_rows(axis, rows, rows["speed"], MESH_JOIN_MEV,
                           contours.NUMERICAL_LINE_STYLE, LABEL_TEMPERATURES_MEV, white)
        if comparison:
            contours.draw_polar(axis, polar, polar["analytic_speed"], MESH_JOIN_MEV, T_max,
                                contours.ANALYTICAL_LINE_STYLE)
            contours.draw_rows(axis, rows, rows["analytic_speed"], MESH_JOIN_MEV,
                               contours.ANALYTICAL_LINE_STYLE)
        contours.finish(figure, axis, TITLE, Y_LIMITS_MEV, comparison)
        contours.save(figure, filename)
