# Tunable plotting parameters
# manuscript font standard, shared by every contour figure: at 7.2 in, 13 pt contour labels; all other
# text (axis and tick labels, title, region names, legend) prints at the 10 pt body size in cmr10 (21.0732 pt);
# a font prints at size * 246 / (72 * figure width) pt
ISO_LCMP_VELOCITY_CONTOUR_LEVELS_M_S = (50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0)
ISO_LCMP_VELOCITY_CONTOUR_COLORS = ('#1f77b4', '#17becf', '#ff7f0e', '#8c6d31', '#2ca02c', '#d62728', '#9467bd')
ISO_LCMP_VELOCITY_CONTOUR_LINE_STYLE = '-'
ISO_LCMP_VELOCITY_CONTOUR_LINE_WIDTH = 1.8
ISO_LCMP_CONTOUR_LABEL_FONT_SIZE = 13
ISO_LCMP_CONTOUR_LABEL_FORMAT = '%g'
ISO_LCMP_CONTOUR_LABEL_INLINE = True
ISO_LCMP_CONTOUR_LABEL_INLINE_SPACING = 4
ISO_LCMP_CONTOUR_LABEL_BACKGROUND_COLOR = 'white'
ISO_LCMP_CONTOUR_LABEL_BACKGROUND_PAD = 0.08
ISO_LCMP_CONTOUR_LABEL_BACKGROUND_STYLE = 'square'
ISO_LCMP_CONTOUR_LABEL_BACKGROUND_ALPHA = 1.0
ISO_LCMP_CONTOUR_LABEL_TEMPERATURES_MEV = {50.0: 50.0, 100.0: 55.0, 200.0: 60.0, 500.0: 55.0, 1000.0: 45.0, 2000.0: 30.0, 5000.0: 15.0}
ISO_LCMP_CONTOUR_ZORDER = 3
ISO_LCMP_EXCLUDED_REGION_COLOR = '0.72'
ISO_LCMP_EXCLUDED_REGION_ALPHA = 1.0
ISO_LCMP_EXCLUDED_REGION_ZORDER = 0
ISO_LCMP_OUTER_REGION_TEXT = '$udd$ quark\nmatter favored'
ISO_LCMP_OUTER_REGION_TEXT_POSITION = (4.17, 93.3)
ISO_LCMP_INNER_REGION_TEXT = 'Quark matter\nnot favored'
ISO_LCMP_INNER_REGION_TEXT_POSITION = (1.94, 12.8)
ISO_LCMP_REGION_TEXT_COLOR = '0.10'
ISO_LCMP_REGION_TEXT_FONT_SIZE = 21.0732
ISO_LCMP_REGION_TEXT_FONT_FAMILY = 'cmr10'
ISO_LCMP_REGION_TEXT_ALIGNMENT = 'center'
ISO_LCMP_REGION_TEXT_VERTICAL_ALIGNMENT = 'center'
ISO_LCMP_REGION_TEXT_ZORDER = 5
ISO_LCMP_FIGURE_SIZE = (7.2, 7.85)
ISO_LCMP_FIGURE_DPI = 160
ISO_LCMP_EXPORT_DPI = 220
ISO_LCMP_BACKGROUND_COLOR = 'white'
ISO_LCMP_CONSTRAINED_LAYOUT = True
ISO_LCMP_MATHTEXT_FONTSET = 'cm'
ISO_LCMP_MATHTEXT_ROMAN = 'serif'
ISO_LCMP_MATHTEXT_ITALIC = 'serif:italic'
ISO_LCMP_MATHTEXT_BOLD = 'serif:bold'
ISO_LCMP_X_LIMITS = (1.0, 5.5)
ISO_LCMP_Y_LIMITS_MEV = (0.0, 115.0)
ISO_LCMP_X_SCALE = 'linear'
ISO_LCMP_Y_SCALE = 'linear'
ISO_LCMP_BOX_ASPECT = 1.0
ISO_LCMP_TITLE = 'Isothermal speed [$\\mathrm{m\\,s^{-1}}$]'
ISO_LCMP_TITLE_FONT_SIZE = 21.0732
ISO_LCMP_TITLE_PAD = 54
ISO_LCMP_X_LABEL = 'Nuclear baryon number density [$n_0$]'
ISO_LCMP_Y_LABEL = 'Nuclear phase temperature [MeV]'
ISO_LCMP_AXIS_LABEL_FONT_SIZE = 21.0732
ISO_LCMP_LABEL_FONT_FAMILY = 'cmr10'
ISO_LCMP_TICK_LABEL_FONT_SIZE = 21.0732
ISO_LCMP_TICK_LABEL_FONT_FAMILY = 'cmr10'
ISO_LCMP_TICK_DIRECTION = 'in'
ISO_LCMP_TICKS_TOP = True
ISO_LCMP_TICKS_RIGHT = True
ISO_LCMP_TICK_LENGTH = 4
ISO_LCMP_TICK_WIDTH = 0.9
ISO_LCMP_SPINE_LINE_WIDTH = 0.8
ISO_LCMP_XI = 0.0   # every manuscript comparison uses xi = 0 (user, 2026-11-03)
ISO_LCMP_ANALYTICAL_LINE_STYLE = '--'
ISO_LCMP_NUMERICAL_LINE_STYLE = '-'
ISO_LCMP_ANALYTICAL_LEGEND_LABEL = 'Analytical, $\\xi={xi:g}$'
ISO_LCMP_LEGEND_FONT_SIZE = 21.0732
ISO_LCMP_LEGEND_FONT_FAMILY = 'cmr10'
ISO_LCMP_LEGEND_HANDLE_COLOR = '0.15'
ISO_LCMP_LEGEND_LOCATION = 'lower center'
ISO_LCMP_LEGEND_ANCHOR = (0.5, 1.0)
ISO_LCMP_LEGEND_COLUMNS = 2
ISO_LCMP_LEGEND_FRAME = False
ISO_LCMP_LEGEND_BORDER_AXES_PAD = 0.15
ISO_LCMP_LEGEND_HANDLE_LENGTH = 1.0
ISO_LCMP_LEGEND_COLUMN_SPACING = 0.6
ISO_LCMP_LEGEND_HANDLE_TEXT_PAD = 0.4
ISO_LCMP_HIGH_T_CLIP_MEV = 10.0   # polar mesh above, row mesh below
ISO_LCMP_RADIAL_UPSAMPLE = 8   # display-only PCHIP refinement along rays in -ln(1-f)
ISO_LCMP_LOW_T_UPSAMPLE = 8    # display-only PCHIP refinement along rows in logit(f)
ISO_LCMP_OUTPUT_PNG = "local_analysis_results/All_Plots_new/isothermal-analytic-numerical-linear.png"
ISO_LCMP_OUTPUT_PDF = "local_analysis_results/All_Plots_new/isothermal-analytic-numerical-linear.pdf"
ISO_LCMP_OUTPUT_LATEX_PDF = "Latex_writting/Hydrodynamical combustion/Plots/isothermal-analytic-numerical-linear.pdf"   # Fig. isothermal-contour-compare-linear

import matplotlib as mpl
import matplotlib.pyplot as plt

iso_lcmp_style = {name[len("ISO_LCMP_"):].lower(): value for name, value in list(globals().items())
                  if name.startswith("ISO_LCMP_")}
iso_lcmp_analytic = {panel: dict(iso_payloads[f"analytic_{panel}"], speed_m_s=iso_xi.retune(iso_xi_caches[panel], ISO_LCMP_XI))
                     for panel in ("highT", "lowT")}
iso_lcmp_figure, iso_lcmp_axis, iso_lcmp_rc = iso_plot.new_axes(iso_lcmp_style)
with mpl.rc_context(iso_lcmp_rc):
    iso_plot.draw_background(iso_lcmp_axis, iso_boundaries, iso_lcmp_style)
    for iso_payload, iso_line_style, iso_label in ((iso_payloads["numerical_highT"], ISO_LCMP_NUMERICAL_LINE_STYLE, True),
                                                   (iso_lcmp_analytic["highT"], ISO_LCMP_ANALYTICAL_LINE_STYLE, False)):
        iso_plot.draw_contours(iso_lcmp_axis, iso_payload, T_range=(ISO_LCMP_HIGH_T_CLIP_MEV, np.inf), style=iso_lcmp_style,
                               line_style=iso_line_style, label=iso_label, radial_upsample=ISO_LCMP_RADIAL_UPSAMPLE)
    for iso_payload, iso_line_style in ((iso_payloads["numerical_lowT"], ISO_LCMP_NUMERICAL_LINE_STYLE),
                                        (iso_lcmp_analytic["lowT"], ISO_LCMP_ANALYTICAL_LINE_STYLE)):
        iso_plot.draw_row_contours(iso_lcmp_axis, iso_payload, ISO_LCMP_VELOCITY_CONTOUR_LEVELS_M_S,
                                   ISO_LCMP_VELOCITY_CONTOUR_COLORS, iso_line_style, ISO_LCMP_VELOCITY_CONTOUR_LINE_WIDTH,
                                   ISO_LCMP_CONTOUR_ZORDER, T_range=(ISO_LCMP_Y_LIMITS_MEV[0], ISO_LCMP_HIGH_T_CLIP_MEV),
                                   x_limits=ISO_LCMP_X_LIMITS, radial_upsample=ISO_LCMP_LOW_T_UPSAMPLE)
    iso_plot.finish_axes(iso_lcmp_axis, iso_lcmp_style)
    iso_plot.method_legend(iso_lcmp_axis, [(ISO_LCMP_ANALYTICAL_LEGEND_LABEL.format(xi=ISO_LCMP_XI), ISO_LCMP_ANALYTICAL_LINE_STYLE),
                                           ("Numerical", ISO_LCMP_NUMERICAL_LINE_STYLE)],
                           font_size=ISO_LCMP_LEGEND_FONT_SIZE, font_family=ISO_LCMP_LEGEND_FONT_FAMILY,
                           location=ISO_LCMP_LEGEND_LOCATION, color=ISO_LCMP_LEGEND_HANDLE_COLOR,
                           line_width=ISO_LCMP_VELOCITY_CONTOUR_LINE_WIDTH, bbox_to_anchor=ISO_LCMP_LEGEND_ANCHOR,
                           ncols=ISO_LCMP_LEGEND_COLUMNS, frameon=ISO_LCMP_LEGEND_FRAME,
                           borderaxespad=ISO_LCMP_LEGEND_BORDER_AXES_PAD, handlelength=ISO_LCMP_LEGEND_HANDLE_LENGTH,
                           columnspacing=ISO_LCMP_LEGEND_COLUMN_SPACING, handletextpad=ISO_LCMP_LEGEND_HANDLE_TEXT_PAD)
    for iso_output, iso_dpi in ((ISO_LCMP_OUTPUT_PNG, ISO_LCMP_EXPORT_DPI), (ISO_LCMP_OUTPUT_PDF, None),
                                (ISO_LCMP_OUTPUT_LATEX_PDF, None)):
        (ISO_ROOT / iso_output).parent.mkdir(parents=True, exist_ok=True)
        iso_lcmp_figure.savefig(ISO_ROOT / iso_output, dpi=iso_dpi or "figure", facecolor=ISO_LCMP_BACKGROUND_COLOR)
        print(f"Saved {iso_output}")
    plt.show()