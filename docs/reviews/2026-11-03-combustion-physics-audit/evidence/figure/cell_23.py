# Tunable plotting parameters
# manuscript font standard, shared by every contour figure: at 7.2 in, 13 pt contour labels; all other
# text (axis and tick labels, title, region names, legend) prints at the 10 pt body size in cmr10 (21.0732 pt);
# a font prints at size * 246 / (72 * figure width) pt
ISO_LOGN_CONTOUR_LEVELS = (100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0, 100000.0, 300000.0, 1000000.0)
ISO_LOGN_CONTOUR_COLORS = ('#1f77b4', '#17becf', '#ff7f0e', '#8c6d31', '#2ca02c', '#e377c2', '#d62728', '#008b8b', '#9467bd')
ISO_LOGN_FIGURE_SIZE = (7.2, 6.2)
ISO_LOGN_FIGURE_DPI = 160
ISO_LOGN_EXPORT_DPI = 220
ISO_LOGN_CONSTRAINED_LAYOUT = True
ISO_LOGN_BACKGROUND_COLOR = 'white'
ISO_LOGN_FONT_FAMILY = 'DejaVu Sans'
ISO_LOGN_MATH_FONT_SET = 'cm'
ISO_LOGN_USE_TEX = False
ISO_LOGN_BOX_ASPECT = 0.82
ISO_LOGN_X_LIMITS = (2.2, 6.0)
ISO_LOGN_Y_LIMITS = (0.01, 10.0)
ISO_LOGN_X_SCALE = 'linear'
ISO_LOGN_Y_SCALE = 'log'
ISO_LOGN_X_TICKS = (3.0, 4.0, 5.0, 6.0)
ISO_LOGN_Y_TICKS = (0.01, 0.1, 1.0, 10.0)
ISO_LOGN_Y_TICK_LABELS = ('0.01', '0.1', '1', '10')
ISO_LOGN_TITLE = 'Isothermal numerical speed [$\\mathrm{m\\,s^{-1}}$]'
ISO_LOGN_TITLE_FONT_SIZE = 21.0732
ISO_LOGN_TITLE_PAD = 8
ISO_LOGN_X_LABEL = 'Nuclear baryon number density [$n_0$]'
ISO_LOGN_Y_LABEL = 'Nuclear phase temperature [MeV]'
ISO_LOGN_AXIS_LABEL_FONT_SIZE = 21.0732
ISO_LOGN_LABEL_FONT_FAMILY = 'cmr10'
ISO_LOGN_TICK_LABEL_FONT_SIZE = 21.0732
ISO_LOGN_TICK_LABEL_FONT_FAMILY = 'cmr10'
ISO_LOGN_TICK_DIRECTION = 'in'
ISO_LOGN_TICKS_TOP = True
ISO_LOGN_TICKS_RIGHT = True
ISO_LOGN_TICK_LENGTH = 4
ISO_LOGN_TICK_WIDTH = 0.9
ISO_LOGN_SPINE_LINE_WIDTH = 0.8
ISO_LOGN_ANALYTICAL_LINE_STYLE = '--'
ISO_LOGN_NUMERICAL_LINE_STYLE = '-'
ISO_LOGN_LINE_WIDTH = 1.8
ISO_LOGN_ANALYTICAL_ZORDER = 4
ISO_LOGN_NUMERICAL_ZORDER = 3
ISO_LOGN_LABEL_CURVES = True
ISO_LOGN_CONTOUR_LABEL_FONT_SIZE = 13
ISO_LOGN_CONTOUR_LABEL_INLINE = True
ISO_LOGN_CONTOUR_LABEL_INLINE_SPACING = 4
ISO_LOGN_CONTOUR_LABEL_BACKGROUND_COLOR = 'white'
ISO_LOGN_CONTOUR_LABEL_BACKGROUND_ALPHA = 1.0
ISO_LOGN_CONTOUR_LABEL_BACKGROUND_PAD = 0.08
ISO_LOGN_CONTOUR_LABEL_BACKGROUND_STYLE = 'square'
ISO_LOGN_CONTOUR_LABEL_EDGE_COLOR = 'none'
ISO_LOGN_CONTOUR_LABEL_ZORDER = 6
ISO_LOGN_LABEL_TEMPERATURES = {100.0: 5.0, 300.0: 2.0, 1000.0: 1.0, 3000.0: 0.5, 10000.0: 0.2, 30000.0: 0.1, 100000.0: 0.04, 300000.0: 0.02, 1000000.0: 0.016}
ISO_LOGN_EXCLUDED_REGION_COLOR = '0.72'
ISO_LOGN_EXCLUDED_REGION_ALPHA = 1.0
ISO_LOGN_EXCLUDED_REGION_ZORDER = 0
ISO_LOGN_INNER_REGION_TEXT = 'Quark matter not favored'
ISO_LOGN_INNER_REGION_POSITION = (2.55, 0.316)
ISO_LOGN_INNER_REGION_ROTATION = 90
ISO_LOGN_INNER_REGION_ALIGNMENT = 'center'
ISO_LOGN_INNER_REGION_VERTICAL_ALIGNMENT = 'center'
ISO_LOGN_OUTER_REGION_TEXT = '$udd$ quark matter favored'
ISO_LOGN_OUTER_REGION_POSITION = (5.65, 0.316)
ISO_LOGN_OUTER_REGION_ROTATION = 90
ISO_LOGN_OUTER_REGION_ALIGNMENT = 'center'
ISO_LOGN_OUTER_REGION_VERTICAL_ALIGNMENT = 'center'
ISO_LOGN_REGION_TEXT_COLOR = '0.12'
ISO_LOGN_REGION_TEXT_FONT_SIZE = 21.0732
ISO_LOGN_REGION_TEXT_FONT_FAMILY = 'cmr10'
ISO_LOGN_REGION_TEXT_ZORDER = 6
ISO_LOGN_LEGEND_LOCATION = 'upper left'
ISO_LOGN_LEGEND_FONT_SIZE = 21.0732
ISO_LOGN_LEGEND_HANDLE_LENGTH = 1.0
ISO_LOGN_LEGEND_BORDER_AXES_PAD = 0.25
ISO_LOGN_LEGEND_FRAME_ALPHA = 0.94
ISO_LOGN_LEGEND_FACE_COLOR = 'white'
ISO_LOGN_LEGEND_EDGE_COLOR = '0.8'
ISO_LOGN_LEGEND_HANDLE_COLOR = '0.15'
ISO_LOGN_SHOW_METHOD_LEGEND = False
ISO_LOGN_LEGEND_ANCHOR = None
ISO_LOGN_LEGEND_COLUMNS = 1
ISO_LOGN_LEGEND_FRAME = True
ISO_LOGN_LEGEND_COLUMN_SPACING = 2.0
ISO_LOGN_LEGEND_HANDLE_TEXT_PAD = 0.8
ISO_LOGN_LEGEND_FONT_FAMILY = 'cmr10'
ISO_LOGN_ANALYTICAL_LEGEND_LABEL = 'Analytical\n$\\xi={xi:g}$'
ISO_LOGN_SHOW_SPEED_LEGEND = False
ISO_LOGN_SPEED_LEGEND_LOCATION = 'lower left'
ISO_LOGN_SPEED_LEGEND_TITLE = '$u(0^-)$ [m s$^{-1}$]'
ISO_LOGN_SPEED_LEGEND_FONT_SIZE = 21.0732
ISO_LOGN_SPEED_LEGEND_COLUMNS = 2
ISO_LOGN_SPEED_LEGEND_ANCHOR = (0.005, 0.005)
ISO_LOGN_SPEED_LEGEND_HANDLE_LENGTH = 1.3
ISO_LOGN_SPEED_LEGEND_COLUMN_SPACING = 0.7
ISO_LOGN_SPEED_LEGEND_HANDLE_TEXT_PAD = 0.4
ISO_LOGN_SPEED_LEGEND_LABEL_SPACING = 0.3
ISO_LOGN_SPEED_LABELS = ('100', '300', '1k', '3k', '10k', '30k', '100k', '300k', '1M')
ISO_LOGN_SHOW_GRID = False
ISO_LOGN_UPSAMPLE = 8    # display-only PCHIP refinement along rows in logit(f)
ISO_LOGN_OUTPUT_PNG = "local_analysis_results/All_Plots_new/isothermal-numerical-contour-logT.png"
ISO_LOGN_OUTPUT_PDF = "local_analysis_results/All_Plots_new/isothermal-numerical-contour-logT.pdf"
ISO_LOGN_OUTPUT_LATEX_PDF = "Latex_writting/Hydrodynamical combustion/Plots/isothermal-numerical-contour-logT.pdf"   # Fig. speed-isothermal-log

import matplotlib.pyplot as plt

iso_logn_style = {name[len("ISO_LOGN_"):].lower(): value for name, value in list(globals().items()) if name.startswith("ISO_LOGN_")}
iso_logn_lines = {"numerical": iso_plot.contour_lines(*iso_plot.contour_arrays(iso_payloads["numerical_lowT"], ISO_LOGN_UPSAMPLE,
                                                                           "logit"), ISO_LOGN_CONTOUR_LEVELS, log_T=True)}
iso_logn_lines["analytic"] = {}
iso_logn_xi = None

with plt.rc_context({"font.family": ISO_LOGN_FONT_FAMILY, "mathtext.fontset": ISO_LOGN_MATH_FONT_SET, "text.usetex": ISO_LOGN_USE_TEX}):
    iso_logn_figure, iso_logn_axis = plt.subplots(figsize=ISO_LOGN_FIGURE_SIZE, dpi=ISO_LOGN_FIGURE_DPI,
                                        constrained_layout=ISO_LOGN_CONSTRAINED_LAYOUT, facecolor=ISO_LOGN_BACKGROUND_COLOR)
    iso_logn_axis.set_facecolor(ISO_LOGN_BACKGROUND_COLOR)
    iso_plot.draw_log_reference(iso_logn_axis, iso_boundaries, iso_logn_lines["numerical"], iso_logn_lines["analytic"], iso_logn_xi,
                                iso_logn_style)
    for iso_output, iso_dpi in ((ISO_LOGN_OUTPUT_PNG, ISO_LOGN_EXPORT_DPI), (ISO_LOGN_OUTPUT_PDF, None), (ISO_LOGN_OUTPUT_LATEX_PDF, None)):
        (ISO_ROOT / iso_output).parent.mkdir(parents=True, exist_ok=True)
        iso_logn_figure.savefig(ISO_ROOT / iso_output, dpi=iso_dpi or "figure", facecolor=ISO_LOGN_BACKGROUND_COLOR)
        print(f"Saved {iso_output}")
    plt.show()