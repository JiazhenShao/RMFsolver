# Tunable plotting parameters
# Manuscript font standard, shared by every contour figure: at 7.2 in, 13 pt contour labels; all other
# text (axis and tick labels, title, region names, legend) prints at the 10 pt body size in cmr10 (21.0732 pt);
# a font prints at size * 246 / (72 * figure width) pt in Main.tex
BASE_PATH = "new_paper_calculations/26-10-24/T0plus0p1-adiabatic-slow.npy"
DOMAIN_PATH = "new_paper_calculations/26-10-24/T0plus0p1-domain.npy"
EXTENSION_PATH = "new_paper_calculations/26-10-26/nonrel-contour-extension.npy"
T0PLUS_MEV = 0.1
ANALYTICAL_PATH = "new_paper_calculations/26-10-26/xi_fit/cached-xi-plus0.npy"
ANALYTICAL_CACHE_PATH = "new_paper_calculations/26-10-26/xi_fit/reusable_xi_cache.npy"
XI = 0.0   # every manuscript comparison uses xi = 0 (user, 2026-11-03)
ANALYTICAL_T0PLUS_MEV = 0.0
VELOCITY_CONTOUR_LEVELS_M_S = (50., 100., 200., 500., 1000., 2000., 5000.)
NUMERICAL_SPLIT_LEVEL_M_S = 5000.
VELOCITY_CONTOUR_COLORS = ("#1f77b4", "#17becf", "#ff7f0e", "#8c6d31", "#2ca02c", "#1f77b4", "#9467bd")
NUMERICAL_LINE_STYLE = "-"
FULL_ANALYTIC_LINE_STYLE = "--"
NUMERICAL_LINE_WIDTH = 1.8
FULL_ANALYTIC_LINE_WIDTH = 1.8
CONTOUR_ZORDER = 3
CONTOUR_CORNER_MASK = False
SHOW_COMPARISON_BANDS = False   # shade the numerical-analytical gap of each level
BAND_LEVELS_M_S = VELOCITY_CONTOUR_LEVELS_M_S   # levels that get a band when shown
BAND_ALPHA = 0.16
BAND_ZORDER = 1.5
BAND_EDGE_COLOR = "none"
BAND_LINE_WIDTH = 0.0
BAND_ANGLE_TOLERANCE = 1e-10
BANDED_CONTOUR_LABEL_FONT_SIZE = 13
BANDED_CONTOUR_LABEL_BACKGROUND_COLOR = "white"
BANDED_CONTOUR_LABEL_BACKGROUND_ALPHA = 0.85
BANDED_CONTOUR_LABEL_BACKGROUND_PAD = 0.12
BANDED_CONTOUR_LABEL_BACKGROUND_STYLE = "round"
BANDED_CONTOUR_LABEL_EDGE_COLOR = "none"
BANDED_CONTOUR_LABEL_EDGE_WIDTH = 0.0
BANDED_CONTOUR_LABEL_ZORDER = 4
# without bands, labels are boxed as in the numerical contour cell, above the dashed analytical curves
CONTOUR_LABEL_FACE_COLOR = "white"
CONTOUR_LABEL_EDGE_COLOR = "none"
CONTOUR_LABEL_BOX_STYLE = "square"
CONTOUR_LABEL_BOX_PADDING = .08
CONTOUR_LABEL_BACKGROUND_ALPHA = 1.
CONTOUR_LABEL_ZORDER = 4
CONTOUR_LABEL_FORMAT = "%g"
CONTOUR_LABEL_INLINE = True
CONTOUR_LABEL_INLINE_SPACING = 4
CONTOUR_LABEL_TEMPERATURES = {50.: 41., 100.: 46., 200.: 54., 500.: 62., 1000.: 73., 2000.: 81., 5000.: 89.}
BOUNDARY_INTERPOLATION_SAMPLES = 401
EXCLUDED_REGION_COLOR = "0.72"
EXCLUDED_REGION_ALPHA = 1.0
EXCLUDED_REGION_ZORDER = 0
BOUNDARY_COLOR = "white"
BOUNDARY_LINE_WIDTH = 1.8
BOUNDARY_ZORDER = 1
A_REGION_TEXT = "$udd$ quark\nmatter favored"
A_REGION_TEXT_POSITION = (4.55, 103.3)   # centre of the largest clearance in the gray region (2026-11-03)
INNER_REGION_TEXT = "Quark matter\nnot favored"
INNER_REGION_TEXT_POSITION = (1.97, 13.5)   # centre of the largest clearance in the gray region
REGION_TEXT_ALIGNMENT = 'center'
REGION_TEXT_VERTICAL_ALIGNMENT = 'center'
REGION_TEXT_COLOR = "0.10"
REGION_TEXT_FONT_SIZE = 21.0732
REGION_TEXT_FONT_FAMILY = "cmr10"   # Computer Modern Roman, the Main.tex body font
REGION_TEXT_ZORDER = 5
FIGURE_SIZE = (7.2, 8.8)
FIGURE_DPI = 160
EXPORT_DPI = 220
BACKGROUND_COLOR = "white"
CONSTRAINED_LAYOUT = True
FONT_FAMILY = "DejaVu Sans"
MATH_FONT_SET = "cm"
USE_TEX = False
X_LIMITS = (1., 5.5)
Y_LIMITS_MEV = (0., 115.)
X_SCALE = "linear"
Y_SCALE = "linear"
X_TICKS = (1., 2., 3., 4., 5.)
Y_TICKS_MEV = (0., 20., 40., 60., 80., 100.)
BOX_ASPECT = 1.
TITLE = 'Adiabatic comparison speed [$\\mathrm{m\\,s^{-1}}$]'
TITLE_FONT_SIZE = 21.0732
TITLE_PAD = 8
X_LABEL = "Nuclear baryon number density [$n_0$]"
Y_LABEL = "Nuclear phase temperature [MeV]"
AXIS_LABEL_FONT_SIZE = 21.0732
LABEL_FONT_FAMILY = "cmr10"   # Computer Modern Roman, the Main.tex body font
TICK_LABEL_FONT_SIZE = 21.0732
TICK_LABEL_FONT_FAMILY = "cmr10"   # Computer Modern Roman, the Main.tex body font
TICK_DIRECTION = "in"
TICKS_TOP = True
TICKS_RIGHT = True
TICK_LENGTH = 4.
TICK_WIDTH = .9
SPINE_LINE_WIDTH = .8
LEGEND_LOCATION = "outside lower center"
LEGEND_FONT_SIZE = 21.0732
LEGEND_FONT_FAMILY = "cmr10"   # Computer Modern Roman, the Main.tex body font
LEGEND_COLUMNS = 1
LEGEND_FRAME = False
LEGEND_HANDLE_LENGTH = 3.
NUMERICAL_LABEL = r"Full numerical, $T(0^+)=0.1\,\mathrm{MeV}$"
ANALYTICAL_LABEL = rf"Full analytical, $T(0^+)=0$, $\xi={XI:g}$"
SHOW_GRID = False
# Keep existing export names so manuscript includes update automatically.
OUTPUT_PATHS = (
    "local_analysis_results/All_Plots_new/T0plus0p1-three-method-comparison.png",
    "local_analysis_results/All_Plots_new/T0plus0p1-three-method-comparison.pdf",
    "Latex_writting/Hydrodynamical combustion/Plots/Contour-diff-meth-0.1.pdf",
    "Latex_writting/Hydrodynamical combustion/Plots/Contour-diff-meth-0.1-band.pdf",
)

from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt

ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "RMFsolver/phase_velocity.py").is_file())
sys.path.insert(0, str(ROOT / "new_paper_calculations/26-10-26/shared"))
from nonrel_plot import load_contour_data, boundary_curve, label_positions

saved_nonrel = load_contour_data(ROOT / BASE_PATH, ROOT / DOMAIN_PATH, ROOT / EXTENSION_PATH, T0PLUS_MEV)
assert saved_nonrel["model"] == "nonrelativistic_isobaric"
NR_GRID, NR_OUTER_STRIP = saved_nonrel["body"], saved_nonrel["outer"]
BOUNDARY, TRANSFORM = saved_nonrel["boundary"], saved_nonrel["transform"]

import hashlib
from matplotlib.lines import Line2D
from matplotlib.contour import ContourSet
from cold_plot import segments

analytical = np.load(ROOT / ANALYTICAL_PATH, allow_pickle=True).item()
assert analytical["complete"]   # xi = 0 is a cached estimate: direct checks at +0.07/+0.74 differ by <= 1.15e-4
assert set(analytical["methods"]) == {"analytic"}
assert analytical["xi"] == XI and analytical["physics"]["xi"] == XI
assert analytical["physics"]["T_0plus_MeV"] == ANALYTICAL_T0PLUS_MEV
assert analytical["physics"]["B14_MeV"] == saved_nonrel["calibration"]["B14_MeV"]
assert analytical["source_cache_sha256"] == hashlib.sha256((ROOT / ANALYTICAL_CACHE_PATH).read_bytes()).hexdigest()
transform = TRANSFORM
analytical_segments = [segments(analytical, "analytic", level) for level in VELOCITY_CONTOUR_LEVELS_M_S]
assert all(curves for curves in analytical_segments), "Missing analytical coverage; do not extrapolate"
inner_density, inner_temperature = boundary_curve(
    BOUNDARY["gap_curve_records_by_T0plus"][T0PLUS_MEV], TRANSFORM, BOUNDARY_INTERPOLATION_SAMPLES)
A_density, A_temperature = boundary_curve(BOUNDARY["A_curve_records"], TRANSFORM, BOUNDARY_INTERPOLATION_SAMPLES)

def comparison_band_polygon(first, second):
    # Clip actual contour polylines to shared ray coverage; never extrapolate.
    origin = np.array([transform["density_origin_over_n0"], 0.0])
    scale = np.array([transform["density_scale_over_n0"], transform["temperature_scale_MeV"]])
    paths = []
    for vertices in (first, second):
        vertices = np.asarray(vertices, dtype=float)
        if len(vertices) < 2 or not np.all(np.isfinite(vertices)):
            return None
        normalized = (vertices - origin) / scale
        angles = np.arctan2(normalized[:, 1], normalized[:, 0])
        if angles[-1] < angles[0]:
            vertices, angles = vertices[::-1], angles[::-1]
        if np.any(np.diff(angles) < -BAND_ANGLE_TOLERANCE):
            raise ValueError("Contour is not monotonic in the internal ray angle")
        paths.append((vertices, angles))
    lower = max(angles[0] for _, angles in paths)
    upper = min(angles[-1] for _, angles in paths)
    if upper - lower <= BAND_ANGLE_TOLERANCE:
        return None
    clipped = []
    for vertices, angles in paths:
        def endpoint(angle):
            match = np.flatnonzero(np.abs(angles - angle) <= BAND_ANGLE_TOLERANCE)
            if len(match):
                return vertices[match[0]]
            index = np.searchsorted(angles, angle)
            start = (vertices[index - 1] - origin) / scale
            delta = (vertices[index] - vertices[index - 1]) / scale
            direction = np.array([np.cos(angle), np.sin(angle)])
            fraction = ((direction[0] * start[1] - direction[1] * start[0]) /
                        (delta[0] * direction[1] - delta[1] * direction[0]))
            return vertices[index - 1] + fraction * (vertices[index] - vertices[index - 1])
        interior = (angles > lower + BAND_ANGLE_TOLERANCE) & (angles < upper - BAND_ANGLE_TOLERANCE)
        clipped.append(np.vstack((endpoint(lower), vertices[interior], endpoint(upper))))
    return np.vstack((clipped[0], clipped[1][::-1]))

def comparison_label_background(labels, show_bands):
    if show_bands:
        for label in labels:
            label.set_bbox(dict(facecolor=BANDED_CONTOUR_LABEL_BACKGROUND_COLOR,
                                alpha=BANDED_CONTOUR_LABEL_BACKGROUND_ALPHA,
                                edgecolor=BANDED_CONTOUR_LABEL_EDGE_COLOR,
                                linewidth=BANDED_CONTOUR_LABEL_EDGE_WIDTH,
                                boxstyle=f"{BANDED_CONTOUR_LABEL_BACKGROUND_STYLE},pad={BANDED_CONTOUR_LABEL_BACKGROUND_PAD}"))
            label.set_zorder(BANDED_CONTOUR_LABEL_ZORDER)
    else:
        for label in labels:
            label.set_bbox(dict(facecolor=CONTOUR_LABEL_FACE_COLOR, edgecolor=CONTOUR_LABEL_EDGE_COLOR,
                                boxstyle=f"{CONTOUR_LABEL_BOX_STYLE},pad={CONTOUR_LABEL_BOX_PADDING}",
                                alpha=CONTOUR_LABEL_BACKGROUND_ALPHA))
            label.set_zorder(CONTOUR_LABEL_ZORDER)

with plt.rc_context({"font.family": FONT_FAMILY, "mathtext.fontset": MATH_FONT_SET, "text.usetex": USE_TEX}):
    figure, axis = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI,
        constrained_layout=CONSTRAINED_LAYOUT, facecolor=BACKGROUND_COLOR)
    axis.set_facecolor(BACKGROUND_COLOR)
    axis.fill(np.r_[inner_density, X_LIMITS[0], inner_density[0]],
              np.r_[inner_temperature, Y_LIMITS_MEV[0], Y_LIMITS_MEV[0]],
              color=EXCLUDED_REGION_COLOR, alpha=EXCLUDED_REGION_ALPHA, zorder=EXCLUDED_REGION_ZORDER)
    axis.fill(np.r_[A_density, X_LIMITS[0], X_LIMITS[1], X_LIMITS[1], A_density[0]],
              np.r_[A_temperature, Y_LIMITS_MEV[1], Y_LIMITS_MEV[1], Y_LIMITS_MEV[0], Y_LIMITS_MEV[0]],
              color=EXCLUDED_REGION_COLOR, alpha=EXCLUDED_REGION_ALPHA, zorder=EXCLUDED_REGION_ZORDER)
    for x, y in ((inner_density, inner_temperature), (A_density, A_temperature)):
        axis.plot(x, y, color=BOUNDARY_COLOR, linewidth=BOUNDARY_LINE_WIDTH, zorder=BOUNDARY_ZORDER)
    analytical_contours = ContourSet(axis, VELOCITY_CONTOUR_LEVELS_M_S, analytical_segments,
        colors=VELOCITY_CONTOUR_COLORS, linestyles=FULL_ANALYTIC_LINE_STYLE,
        linewidths=FULL_ANALYTIC_LINE_WIDTH, zorder=CONTOUR_ZORDER)
    # The main grid stops below 5000 m/s; use its separately solved bracket strip.
    assert max(VELOCITY_CONTOUR_LEVELS_M_S) <= NUMERICAL_SPLIT_LEVEL_M_S, "Higher levels need new numerical coverage"
    numerical_contours = []
    for grid, selected in (
            (NR_GRID, [level for level in VELOCITY_CONTOUR_LEVELS_M_S if level < NUMERICAL_SPLIT_LEVEL_M_S]),
            (NR_OUTER_STRIP, [level for level in VELOCITY_CONTOUR_LEVELS_M_S if level == NUMERICAL_SPLIT_LEVEL_M_S])):
        if selected:
            colors = [VELOCITY_CONTOUR_COLORS[VELOCITY_CONTOUR_LEVELS_M_S.index(level)] for level in selected]
            numerical_contours.append(axis.contour(*grid, levels=selected,
                colors=colors, linestyles=NUMERICAL_LINE_STYLE, linewidths=NUMERICAL_LINE_WIDTH,
                corner_mask=CONTOUR_CORNER_MASK, zorder=CONTOUR_ZORDER))
    numerical_segments = {float(level): paths for contours in numerical_contours
                          for level, paths in zip(contours.levels, contours.allsegs)}
    # Fill only the common ray coverage, before inline labels cut the curves.
    band_patches = {}
    for level, analytic_paths, color in zip(
            VELOCITY_CONTOUR_LEVELS_M_S, analytical_segments, VELOCITY_CONTOUR_COLORS):
        if not SHOW_COMPARISON_BANDS or level not in BAND_LEVELS_M_S:
            continue
        for numeric_path in numerical_segments[level]:
            for analytic_path in analytic_paths:
                polygon = comparison_band_polygon(numeric_path, analytic_path)
                if polygon is not None:
                    patches = axis.fill(polygon[:, 0], polygon[:, 1], facecolor=color,
                        alpha=BAND_ALPHA, edgecolor=BAND_EDGE_COLOR, linewidth=BAND_LINE_WIDTH, zorder=BAND_ZORDER)
                    band_patches.setdefault(float(level), []).extend(patches)
    assert set(band_patches) == (set(BAND_LEVELS_M_S) if SHOW_COMPARISON_BANDS else set()), "A requested band is missing"
    for contours in numerical_contours:
        labels = axis.clabel(contours, inline=CONTOUR_LABEL_INLINE, fmt=CONTOUR_LABEL_FORMAT,
            fontsize=BANDED_CONTOUR_LABEL_FONT_SIZE, inline_spacing=CONTOUR_LABEL_INLINE_SPACING,
            manual=label_positions(contours, CONTOUR_LABEL_TEMPERATURES))
        comparison_label_background(labels, SHOW_COMPARISON_BANDS)
    axis.text(*A_REGION_TEXT_POSITION, A_REGION_TEXT, color=REGION_TEXT_COLOR,
        fontsize=REGION_TEXT_FONT_SIZE, zorder=REGION_TEXT_ZORDER, fontfamily=REGION_TEXT_FONT_FAMILY,
        ha=REGION_TEXT_ALIGNMENT, va=REGION_TEXT_VERTICAL_ALIGNMENT)
    axis.text(*INNER_REGION_TEXT_POSITION, INNER_REGION_TEXT, color=REGION_TEXT_COLOR,
        fontsize=REGION_TEXT_FONT_SIZE, zorder=REGION_TEXT_ZORDER, fontfamily=REGION_TEXT_FONT_FAMILY,
        ha=REGION_TEXT_ALIGNMENT, va=REGION_TEXT_VERTICAL_ALIGNMENT)
    axis.set(xlim=X_LIMITS, ylim=Y_LIMITS_MEV, xscale=X_SCALE, yscale=Y_SCALE,
             xticks=X_TICKS, yticks=Y_TICKS_MEV)
    axis.set_box_aspect(BOX_ASPECT)
    axis.set_xlabel(X_LABEL, fontsize=AXIS_LABEL_FONT_SIZE, fontfamily=LABEL_FONT_FAMILY)
    axis.set_ylabel(Y_LABEL, fontsize=AXIS_LABEL_FONT_SIZE, fontfamily=LABEL_FONT_FAMILY)
    axis.set_title(TITLE, fontsize=TITLE_FONT_SIZE, pad=TITLE_PAD, fontfamily=LABEL_FONT_FAMILY)
    axis.tick_params(direction=TICK_DIRECTION, top=TICKS_TOP, right=TICKS_RIGHT,
        length=TICK_LENGTH, width=TICK_WIDTH, labelsize=TICK_LABEL_FONT_SIZE,
        labelfontfamily=TICK_LABEL_FONT_FAMILY)
    axis.grid(SHOW_GRID)
    for spine in axis.spines.values():
        spine.set_linewidth(SPINE_LINE_WIDTH)
    handles = [Line2D([], [], color=REGION_TEXT_COLOR, linestyle=style, linewidth=width, label=label)
        for style, width, label in ((NUMERICAL_LINE_STYLE, NUMERICAL_LINE_WIDTH, NUMERICAL_LABEL),
                                   (FULL_ANALYTIC_LINE_STYLE, FULL_ANALYTIC_LINE_WIDTH, ANALYTICAL_LABEL))]
    figure.legend(handles=handles, loc=LEGEND_LOCATION, ncols=LEGEND_COLUMNS,
        prop={"family": LEGEND_FONT_FAMILY, "size": LEGEND_FONT_SIZE}, frameon=LEGEND_FRAME,
        handlelength=LEGEND_HANDLE_LENGTH)
    for output in OUTPUT_PATHS:
        path = ROOT / output
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=EXPORT_DPI, facecolor=BACKGROUND_COLOR)
        print(f"Saved {path.relative_to(ROOT)}")
    print(f"Full analytical xi={XI:+g}; numerical model: {saved_nonrel['model']}")
    print("Colored method-difference bands [m/s]:", sorted(band_patches))
    plt.show()
