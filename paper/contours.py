"""Drawing code shared by the four speed-contour figures (Figs. 6-9)."""
import io

import contourpy
import matplotlib as mpl
import matplotlib.path as mpath
import matplotlib.pyplot as plt
from matplotlib.contour import ContourSet
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
from scipy.interpolate import PchipInterpolator

from common import output_path, to_physical

# Tunable plotting parameters
LEVELS_M_S = (50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0)
LEVEL_COLORS = ("#192b84", "#0063b8", "#007155", "#7d841e", "#c86100", "#b31a40", "#631b3d")
NUMERICAL_LINE_STYLE = "-"
ANALYTICAL_LINE_STYLE = "--"
LINE_WIDTH = 1.8
CONTOUR_ZORDER = 3
BODY_FONT = "cmr10"                  # Computer Modern Roman, the paper's body font
BODY_FONT_SIZE = 21.0732             # prints at 10 pt in the paper's 246 pt column
CONTOUR_LABEL_FONT_SIZE = 17
CONTOUR_LABEL_SPACING = 4
CONTOUR_LABEL_BOX = dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none", alpha=1.0)
CONTOUR_LABEL_ZORDER = 5
STABLE_REGION_COLOR = "#dceaf3"
DIRECT_REGION_COLOR = "#f4dcc8"
STABLE_REGION_TEXT = "Quark matter\nnot favored"
DIRECT_REGION_TEXT = "Direct conversion to\n$udd$ quark matter"
REGION_TEXT_COLOR = "0.10"
REGION_TEXT_ZORDER = 5
FIGURE_SIZE = (7.2, 7.2)
COMPARISON_FIGURE_SIZE = (7.2, 7.85)   # room for the legend under the title
FIGURE_DPI = 160
LAYOUT_DPI = 220                       # see save()
TITLE_PAD = 8
COMPARISON_TITLE_PAD = 54
X_LABEL = "Neutron matter $n_B$ [$n_0$]"
Y_LABEL = "Neutron matter temperature [MeV]"
X_LIMITS = (1.0, 5.5)
TICK_LENGTH = 4
TICK_WIDTH = 0.9
SPINE_LINE_WIDTH = 0.8
LEGEND_COLOR = "0.15"
DISPLAY_REFINEMENT = 8               # interpolated points per mesh interval, for smooth curves
MATH_FONTS = {"mathtext.fontset": "cm", "mathtext.rm": "serif",
              "mathtext.it": "serif:italic", "mathtext.bf": "serif:bold"}


def new_axes(comparison=False):
    figure, axis = plt.subplots(figsize=COMPARISON_FIGURE_SIZE if comparison else FIGURE_SIZE,
                                constrained_layout=True, dpi=FIGURE_DPI, facecolor="white")
    axis.set_facecolor("white")
    return figure, axis


def shade_regions(axis, inner, outer, T_max, stable_text_position, direct_text_position):
    """Shade the two excluded regions; return the white region between them as a clip path."""
    (x_in, T_in), (x_out, T_out) = inner, outer
    x0, x1 = X_LIMITS
    axis.fill(np.r_[x_in, x0, x_in[0]], np.r_[T_in, 0.0, 0.0], color=STABLE_REGION_COLOR, zorder=0)
    axis.fill(np.r_[x_out, x0, x1, x1, x_out[0]], np.r_[T_out, T_max, T_max, 0.0, 0.0],
              color=DIRECT_REGION_COLOR, zorder=0)
    for position, text in ((direct_text_position, DIRECT_REGION_TEXT),
                           (stable_text_position, STABLE_REGION_TEXT)):
        axis.text(*position, text, color=REGION_TEXT_COLOR, fontsize=BODY_FONT_SIZE,
                  fontfamily=BODY_FONT, ha="center", va="center", zorder=REGION_TEXT_ZORDER)
    return mpath.Path(np.column_stack((np.r_[x_in[0], x_in, x_out[::-1], x_out[0]],
                                       np.r_[0.0, T_in, T_out[::-1], 0.0])))


def refined_mesh(mesh, speed):
    """(x, T, log10 speed) refined along each ray or fixed-T row for display.

    log10(speed) is interpolated monotonically between neighbouring converged
    points only, so a failed point stays a hole and nothing is extrapolated.
    The interpolation variable, -ln(1-f) on rays and logit(f) on rows with f the
    fractional distance between the two boundaries, makes log(speed) nearly linear.
    """
    rows = "T_rows" in mesh
    f = mesh["fractions"]
    u = np.log(f / (1 - f)) if rows else -np.log1p(-f)
    fine_u = np.concatenate([np.linspace(a, b, DISPLAY_REFINEMENT + 1)[:-1]
                             for a, b in zip(u[:-1], u[1:])] + [u[-1:]])
    fine_f = 1 / (1 + np.exp(-fine_u)) if rows else -np.expm1(-fine_u)
    if rows:
        inner, outer = mesh["x_inner"][:, None], mesh["x_outer"][:, None]
        x = inner + fine_f * (outer - inner)
        T = np.broadcast_to(mesh["T_rows"][:, None], x.shape)
    else:
        inner, outer = mesh["rho_inner"][:, None], mesh["rho_outer"][:, None]
        x, T = to_physical(inner + fine_f * (outer - inner), mesh["theta"][:, None])
    fine = np.full(x.shape, np.nan)
    for i, row in enumerate(np.log10(speed)):
        good = np.flatnonzero(np.isfinite(row))
        for run in np.split(good, np.flatnonzero(np.diff(good) > 1) + 1):
            if len(run) >= 2:
                inside = (fine_u >= u[run[0]]) & (fine_u <= u[run[-1]])
                fine[i, inside] = PchipInterpolator(u[run], row[run])(fine_u[inside])
    return x, T, np.ma.masked_invalid(fine)


def point_at_temperature(segments, T):
    """Where the longest of the segments crosses temperature T (clipped to its range)."""
    segment = max(segments, key=len)
    T = float(np.clip(T, segment[:, 1].min(), segment[:, 1].max()))
    order = np.argsort(segment[:, 1])
    return float(np.interp(T, segment[order, 1], segment[order, 0])), T


def style_contour_labels(labels, clip_region, axis):
    """White boxes behind the labels, cut off at the shaded regions."""
    for label in labels:
        label.set_fontfamily(BODY_FONT)
        label.set_bbox(CONTOUR_LABEL_BOX)
        label.set_zorder(CONTOUR_LABEL_ZORDER)
        label.get_bbox_patch().set_clip_path(clip_region, axis.transData)


def label_contours(axis, contours, label_temperatures, clip_region, formats="%g", inline=True):
    """Label each level of a ContourSet at its chosen temperature; levels in m/s keys."""
    levels, positions = [], []
    for level, segments in zip(contours.levels, contours.allsegs):
        T = label_temperatures(level)
        segments = [s for s in segments if len(s) > 1]
        if T is not None and segments:
            levels.append(level)
            positions.append(point_at_temperature(segments, T))
    if levels:
        labels = axis.clabel(contours, levels, inline=inline, fmt=formats,
                             fontsize=CONTOUR_LABEL_FONT_SIZE, inline_spacing=CONTOUR_LABEL_SPACING,
                             manual=positions)
        style_contour_labels(labels, clip_region, axis)


def draw_polar(axis, mesh, speed, T_min, T_max, line_style, label_temperatures=None, clip_region=None):
    """Contours of a polar-mesh speed table above T_min."""
    log_levels = np.log10(LEVELS_M_S)
    contours = axis.contour(*refined_mesh(mesh, speed), levels=log_levels, colors=LEVEL_COLORS,
                            linestyles=line_style, linewidths=LINE_WIDTH, zorder=CONTOUR_ZORDER)
    contours.set_clip_path(Rectangle((X_LIMITS[0], T_min), np.ptp(X_LIMITS), T_max - T_min,
                                     transform=axis.transData))
    if label_temperatures:
        targets = {k: label_temperatures[v] for k, v in zip(log_levels, LEVELS_M_S)}
        label_contours(axis, contours, lambda k: targets[k] if targets[k] >= T_min else None,
                       clip_region, formats={k: f"{v:g}" for k, v in zip(log_levels, LEVELS_M_S)})


def draw_rows(axis, mesh, speed, T_max, line_style, label_temperatures=None, clip_region=None):
    """Contours of a fixed-T-row speed table below T_max, traced in log10(T)."""
    x, T, log_speed = refined_mesh(mesh, speed)
    generator = contourpy.contour_generator(x, np.log10(T), log_speed,
                                            line_type=contourpy.LineType.Separate)
    for level, color in zip(LEVELS_M_S, LEVEL_COLORS):
        segments = [np.column_stack([s[:, 0], 10**s[:, 1]])
                    for s in generator.lines(np.log10(level)) if len(s) > 1]
        for segment in segments:
            line, = axis.plot(*segment.T, color=color, linestyle=line_style, linewidth=LINE_WIDTH,
                              zorder=CONTOUR_ZORDER)
            line.set_clip_path(Rectangle((X_LIMITS[0], 0.0), np.ptp(X_LIMITS), T_max,
                                         transform=axis.transData))
        if label_temperatures and label_temperatures[level] < T_max:
            carrier = ContourSet(axis, [level], [[max(segments, key=len)]], colors=[color])
            label_contours(axis, carrier, label_temperatures.get, clip_region, inline=False)
            carrier.set_visible(False)


def finish(figure, axis, title, y_limits, comparison=False):
    axis.set(xlim=X_LIMITS, ylim=y_limits)
    axis.set_box_aspect(1.0)
    axis.set_title(title, fontsize=BODY_FONT_SIZE, fontfamily=BODY_FONT,
                   pad=COMPARISON_TITLE_PAD if comparison else TITLE_PAD)
    axis.set_xlabel(X_LABEL, fontsize=BODY_FONT_SIZE, fontfamily=BODY_FONT)
    axis.set_ylabel(Y_LABEL, fontsize=BODY_FONT_SIZE, fontfamily=BODY_FONT)
    axis.set_xticks((1, 2, 3, 4, 5))
    axis.tick_params(direction="in", top=True, right=True, length=TICK_LENGTH, width=TICK_WIDTH,
                     labelsize=BODY_FONT_SIZE, labelfontfamily=BODY_FONT)
    for spine in axis.spines.values():
        spine.set_linewidth(SPINE_LINE_WIDTH)
    if comparison:
        handles = [Line2D([], [], color=LEGEND_COLOR, linestyle=style, linewidth=LINE_WIDTH, label=label)
                   for label, style in (("Analytical", ANALYTICAL_LINE_STYLE),
                                        ("Numerical", NUMERICAL_LINE_STYLE))]
        axis.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2,
                    prop=dict(family=BODY_FONT, size=BODY_FONT_SIZE), frameon=False, borderaxespad=0.15,
                    handlelength=1.0, columnspacing=0.6, handletextpad=0.4)


def save(figure, filename):
    # The constrained layout moves slightly with every draw. The published files
    # were each the third save of their figure, so save twice before the real one.
    figure.savefig(io.BytesIO(), format="png", dpi=LAYOUT_DPI)
    figure.savefig(io.BytesIO(), format="pdf")
    path = output_path(filename)
    figure.savefig(path)
    print(f"wrote {path}")


def math_fonts():
    return mpl.rc_context(MATH_FONTS)
