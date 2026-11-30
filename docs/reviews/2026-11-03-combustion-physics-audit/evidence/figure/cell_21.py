# Tunable plotting parameters
# manuscript font standard, shared by every contour figure: at 7.2 in, 13 pt contour labels; all other
# text (axis and tick labels, title, region names, legend) prints at the 10 pt body size in cmr10 (21.0732 pt);
# a font prints at size * 246 / (72 * figure width) pt
ISO_LIN_VELOCITY_CONTOUR_LEVELS_M_S = (50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0)
ISO_LIN_VELOCITY_CONTOUR_COLORS = ('#1f77b4', '#17becf', '#ff7f0e', '#8c6d31', '#2ca02c', '#d62728', '#9467bd')
ISO_LIN_VELOCITY_CONTOUR_LINE_STYLE = '-'
ISO_LIN_VELOCITY_CONTOUR_LINE_WIDTH = 1.8
ISO_LIN_CONTOUR_LABEL_FONT_SIZE = 13
ISO_LIN_CONTOUR_LABEL_FORMAT = '%g'
ISO_LIN_CONTOUR_LABEL_INLINE = True
ISO_LIN_CONTOUR_LABEL_INLINE_SPACING = 4
ISO_LIN_CONTOUR_LABEL_BACKGROUND_COLOR = 'white'
ISO_LIN_CONTOUR_LABEL_BACKGROUND_PAD = 0.08
ISO_LIN_CONTOUR_LABEL_BACKGROUND_STYLE = 'square'
ISO_LIN_CONTOUR_LABEL_BACKGROUND_ALPHA = 1.0
ISO_LIN_CONTOUR_LABEL_TEMPERATURES_MEV = {50.0: 50.0, 100.0: 55.0, 200.0: 60.0, 500.0: 55.0, 1000.0: 45.0, 2000.0: 30.0, 5000.0: 15.0}
ISO_LIN_CONTOUR_ZORDER = 3
ISO_LIN_EXCLUDED_REGION_COLOR = '0.72'
ISO_LIN_EXCLUDED_REGION_ALPHA = 1.0
ISO_LIN_EXCLUDED_REGION_ZORDER = 0
ISO_LIN_OUTER_REGION_TEXT = '$udd$ quark\nmatter favored'
ISO_LIN_OUTER_REGION_TEXT_POSITION = (4.17, 93.3)
ISO_LIN_INNER_REGION_TEXT = 'Quark matter\nnot favored'
ISO_LIN_INNER_REGION_TEXT_POSITION = (1.94, 12.8)
ISO_LIN_REGION_TEXT_COLOR = '0.10'
ISO_LIN_REGION_TEXT_FONT_SIZE = 21.0732
ISO_LIN_REGION_TEXT_FONT_FAMILY = 'cmr10'
ISO_LIN_REGION_TEXT_ALIGNMENT = 'center'
ISO_LIN_REGION_TEXT_VERTICAL_ALIGNMENT = 'center'
ISO_LIN_REGION_TEXT_ZORDER = 5
ISO_LIN_FIGURE_SIZE = (7.2, 7.2)
ISO_LIN_FIGURE_DPI = 160
ISO_LIN_EXPORT_DPI = 220
ISO_LIN_BACKGROUND_COLOR = 'white'
ISO_LIN_CONSTRAINED_LAYOUT = True
ISO_LIN_MATHTEXT_FONTSET = 'cm'
ISO_LIN_MATHTEXT_ROMAN = 'serif'
ISO_LIN_MATHTEXT_ITALIC = 'serif:italic'
ISO_LIN_MATHTEXT_BOLD = 'serif:bold'
ISO_LIN_X_LIMITS = (1.0, 5.5)
ISO_LIN_Y_LIMITS_MEV = (0.0, 115.0)
ISO_LIN_X_SCALE = 'linear'
ISO_LIN_Y_SCALE = 'linear'
ISO_LIN_BOX_ASPECT = 1.0
ISO_LIN_TITLE = 'Isothermal numerical speed [$\\mathrm{m\\,s^{-1}}$]'
ISO_LIN_TITLE_FONT_SIZE = 21.0732
ISO_LIN_TITLE_PAD = 8
ISO_LIN_X_LABEL = 'Nuclear baryon number density [$n_0$]'
ISO_LIN_Y_LABEL = 'Nuclear phase temperature [MeV]'
ISO_LIN_AXIS_LABEL_FONT_SIZE = 21.0732
ISO_LIN_LABEL_FONT_FAMILY = 'cmr10'
ISO_LIN_TICK_LABEL_FONT_SIZE = 21.0732
ISO_LIN_TICK_LABEL_FONT_FAMILY = 'cmr10'
ISO_LIN_TICK_DIRECTION = 'in'
ISO_LIN_TICKS_TOP = True
ISO_LIN_TICKS_RIGHT = True
ISO_LIN_TICK_LENGTH = 4
ISO_LIN_TICK_WIDTH = 0.9
ISO_LIN_SPINE_LINE_WIDTH = 0.8
ISO_LIN_HIGH_T_CLIP_MEV = 10.0   # polar mesh above, row mesh below
ISO_LIN_RADIAL_UPSAMPLE = 8   # display-only PCHIP refinement along rays in -ln(1-f)
ISO_LIN_LOW_T_UPSAMPLE = 8    # display-only PCHIP refinement along rows in logit(f)
ISO_LIN_OUTPUT_PNG = "local_analysis_results/All_Plots_new/isothermal-numerical-contour.png"
ISO_LIN_OUTPUT_PDF = "local_analysis_results/All_Plots_new/isothermal-numerical-contour.pdf"
ISO_LIN_OUTPUT_LATEX_PDF = "Latex_writting/Hydrodynamical combustion/Plots/isothermal-numerical-contour.pdf"   # Fig. speed-isothermal-linear

import matplotlib as mpl
import matplotlib.pyplot as plt

iso_lin_style = {name[len("ISO_LIN_"):].lower(): value for name, value in list(globals().items())
                 if name.startswith("ISO_LIN_")}
iso_lin_figure, iso_lin_axis, iso_lin_rc = iso_plot.new_axes(iso_lin_style)
with mpl.rc_context(iso_lin_rc):
    iso_plot.draw_background(iso_lin_axis, iso_boundaries, iso_lin_style)
    iso_plot.draw_contours(iso_lin_axis, iso_payloads["numerical_highT"], T_range=(ISO_LIN_HIGH_T_CLIP_MEV, np.inf),
                           style=iso_lin_style, radial_upsample=ISO_LIN_RADIAL_UPSAMPLE)
    iso_plot.draw_row_contours(iso_lin_axis, iso_payloads["numerical_lowT"], ISO_LIN_VELOCITY_CONTOUR_LEVELS_M_S,
                               ISO_LIN_VELOCITY_CONTOUR_COLORS, ISO_LIN_VELOCITY_CONTOUR_LINE_STYLE,
                               ISO_LIN_VELOCITY_CONTOUR_LINE_WIDTH, ISO_LIN_CONTOUR_ZORDER,
                               T_range=(ISO_LIN_Y_LIMITS_MEV[0], ISO_LIN_HIGH_T_CLIP_MEV), x_limits=ISO_LIN_X_LIMITS,
                               radial_upsample=ISO_LIN_LOW_T_UPSAMPLE)
    iso_plot.finish_axes(iso_lin_axis, iso_lin_style)
    for iso_output, iso_dpi in ((ISO_LIN_OUTPUT_PNG, ISO_LIN_EXPORT_DPI), (ISO_LIN_OUTPUT_PDF, None),
                                (ISO_LIN_OUTPUT_LATEX_PDF, None)):
        (ISO_ROOT / iso_output).parent.mkdir(parents=True, exist_ok=True)
        iso_lin_figure.savefig(ISO_ROOT / iso_output, dpi=iso_dpi or "figure", facecolor=ISO_LIN_BACKGROUND_COLOR)
        print(f"Saved {iso_output}")
    plt.show()