"""Append a reusable notebook comparison; change XI_VALUES and rerun to tune."""
from pathlib import Path
import shutil
import nbformat
import matplotlib
matplotlib.use('module://matplotlib_inline.backend_inline')
from IPython.core.interactiveshell import InteractiveShell
from IPython.core.pylabtools import select_figure_formats
from IPython.utils.capture import capture_output
from matplotlib_inline.backend_inline import flush_figures

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
TAG='reusable-analytical-xi-tuning'
MARKDOWN=r'''## Fast reusable full-analytical $\xi$ tuning

The cache stores the EOS-dependent quantities once. Changing $\xi$ then uses exact algebraic rescaling at the saved states and smooth interpolation between them; it performs **no EOS or front solves**.
The known composition denominator is kept explicit rather than interpolated through its divergence.
The source hashes are checked when loading the cache, and unsupported states are not extrapolated.

The comparisons below target overlap near **100 m/s** with $\xi=+0.74$ and **200 m/s** with $\xi=+0.07$.
These move the agreement to lower speeds than the earlier 500 m/s calibration.
The higher-level disagreement grows as a result; this remains an effective calibration of the analytical approximation.
Analytical $T(0^+)=0$ and numerical $T(0^+)=0.1\,\mathrm{MeV}$ are unchanged.

**To tune again:** edit `XI_VALUES` at the top of the plotting cell and rerun that cell.
For automatic fitting, run `tune_xi_cached.py --anchor 100` or `--anchor 200`; for an arbitrary value, use `--xi 0.25`.
Both use `new_paper_calculations/26-10-26/xi_fit/reusable_xi_cache.npy` and do not call the EOS.
Direct validation of a newly chosen value is optional via `refine_xi_cache.py --xi VALUE`; those evaluations are saved for reuse too.'''

LOAD='''import sys
import time
sys.path.insert(0, str(ROOT / "new_paper_calculations/26-10-26/xi_fit"))
from xi_cache import load as load_xi_cache
from tune_xi_cached import calculate as cached_contours
cache_started = time.perf_counter()
xi_model = load_xi_cache()
print(f"Loaded {len(xi_model.rays)} cached rays in {time.perf_counter()-cache_started:.3f} seconds; no EOS calls.")'''

PLOT=r'''# Tunable plotting parameters
XI_VALUES = (+0.74, +0.07)
TARGET_LEVELS_M_S = (100., 200.)
FIGURE_SIZE = (14.4, 8.6)
FIGURE_DPI = 160
EXPORT_DPI = 220
EXPORT_FORMATS = ("png", "pdf")
OUTPUT_STEM = "local_analysis_results/26-10-26/adiabatic-cached-xi-100-200-comparison"
LAYOUT = "constrained"
BACKGROUND_COLOR = "white"
FONT_FAMILY = "DejaVu Sans"
MATH_FONTSET = "cm"
FIGURE_TITLE = "Full analytical: reusable xi calibration"
TITLE_FONT_SIZE = 18
PANEL_TITLE_FONT_SIZE = 17
PANEL_TITLE_PAD = 10
AXIS_LABEL_FONT_SIZE = 18
TICK_LABEL_FONT_SIZE = 16
LEGEND_FONT_SIZE = 14
LINE_WIDTH = 1.9
NUMERICAL_LINE_WIDTH = 1.5
ANALYTICAL_LINE_STYLE = ":"
NUMERICAL_LINE_STYLE = "-"
LINE_ALPHA = 1.
CONTOUR_ZORDER = 3
LEVELS_M_S = (50., 100., 200., 500., 1000., 2000., 5000.)
LEVEL_COLORS = ("#1f77b4", "#17becf", "#ff7f0e", "#8c6d31", "#2ca02c", "#1f77b4", "#9467bd")
LEVEL_LABEL_FORMAT = "g"
NUMERICAL_SPLIT_LEVEL_M_S = 5000.
X_LIMITS = (1., 5.5)
Y_LIMITS_MEV = (0., 115.)
X_TICKS = (1., 2., 3., 4., 5.)
Y_TICKS_MEV = (0., 20., 40., 60., 80., 100.)
BOX_ASPECT = 1.
X_LABEL = r"$n_B(0^-)/n_0$"
Y_LABEL = r"$T(0^-)$ [MeV]"
TICK_DIRECTION = "in"
TICKS_TOP = True
TICKS_RIGHT = True
TICK_LENGTH = 4
TICK_WIDTH = .9
SPINE_LINE_WIDTH = .8
GRID_ENABLED = False
LEVEL_LEGEND_LOCATION = "outside upper center"
LEVEL_LEGEND_COLUMNS = 7
METHOD_LEGEND_LOCATION = "outside lower center"
METHOD_LEGEND_COLUMNS = 2
LEGEND_FRAME_ON = False
LEGEND_HANDLE_LENGTH = 2.2
METHOD_LEGEND_COLOR = "0.15"
NUMERICAL_LABEL = r"Numerical, $T(0^+)=0.1\,\mathrm{MeV}$"
ANALYTICAL_LABEL = r"Full analytical, $T(0^+)=0$"

assert len(XI_VALUES) == len(TARGET_LEVELS_M_S)
tuning_started = time.perf_counter()
cached_results = [cached_contours(xi_model, value) for value in XI_VALUES]
assert all(result["complete"] for result in cached_results), "Cache lacks a bracket; no extrapolation is allowed"
print(f"Computed {len(cached_results)} contour sets in {time.perf_counter()-tuning_started:.3f} seconds; EOS calls: 0.")
with plt.rc_context({"font.family": FONT_FAMILY, "mathtext.fontset": MATH_FONTSET}):
    figure, axes = plt.subplots(1, len(XI_VALUES), figsize=FIGURE_SIZE, dpi=FIGURE_DPI,
        layout=LAYOUT, facecolor=BACKGROUND_COLOR, squeeze=False)
    for axis, xi_value, target, payload in zip(axes[0], XI_VALUES, TARGET_LEVELS_M_S, cached_results):
        axis.set_facecolor(BACKGROUND_COLOR)
        for grid, selected in ((NR_GRID, [v for v in LEVELS_M_S if v < NUMERICAL_SPLIT_LEVEL_M_S]),
                               (NR_OUTER_STRIP, [v for v in LEVELS_M_S if v == NUMERICAL_SPLIT_LEVEL_M_S])):
            axis.contour(*grid, levels=selected, colors=[LEVEL_COLORS[LEVELS_M_S.index(v)] for v in selected],
                linestyles=NUMERICAL_LINE_STYLE, linewidths=NUMERICAL_LINE_WIDTH, alpha=LINE_ALPHA, zorder=CONTOUR_ZORDER)
        for level, color in zip(LEVELS_M_S, LEVEL_COLORS):
            for curve in segments(payload, "analytic", level):
                axis.plot(curve[:,0], curve[:,1], color=color, linestyle=ANALYTICAL_LINE_STYLE,
                    linewidth=LINE_WIDTH, alpha=LINE_ALPHA, zorder=CONTOUR_ZORDER)
        axis.set(xlim=X_LIMITS, ylim=Y_LIMITS_MEV, xticks=X_TICKS, yticks=Y_TICKS_MEV)
        axis.set_box_aspect(BOX_ASPECT)
        axis.set_xlabel(X_LABEL, fontsize=AXIS_LABEL_FONT_SIZE)
        axis.set_ylabel(Y_LABEL, fontsize=AXIS_LABEL_FONT_SIZE)
        axis.set_title(rf"$\xi={xi_value:+g}$; overlap near ${target:g}\,\mathrm{{m\,s^{{-1}}}}$",
            fontsize=PANEL_TITLE_FONT_SIZE, pad=PANEL_TITLE_PAD)
        axis.tick_params(direction=TICK_DIRECTION, top=TICKS_TOP, right=TICKS_RIGHT,
            length=TICK_LENGTH, width=TICK_WIDTH, labelsize=TICK_LABEL_FONT_SIZE)
        axis.grid(GRID_ENABLED)
        for spine in axis.spines.values(): spine.set_linewidth(SPINE_LINE_WIDTH)
    level_handles = [Line2D([],[],color=color,linewidth=LINE_WIDTH,label=format(level,LEVEL_LABEL_FORMAT))
                     for level,color in zip(LEVELS_M_S,LEVEL_COLORS)]
    figure.legend(handles=level_handles,loc=LEVEL_LEGEND_LOCATION,ncols=LEVEL_LEGEND_COLUMNS,
        fontsize=LEGEND_FONT_SIZE,title=FIGURE_TITLE,title_fontsize=TITLE_FONT_SIZE,
        frameon=LEGEND_FRAME_ON,handlelength=LEGEND_HANDLE_LENGTH)
    method_handles = [Line2D([],[],color=METHOD_LEGEND_COLOR,linestyle=style,linewidth=width,label=label)
        for style,width,label in ((NUMERICAL_LINE_STYLE,NUMERICAL_LINE_WIDTH,NUMERICAL_LABEL),
                                   (ANALYTICAL_LINE_STYLE,LINE_WIDTH,ANALYTICAL_LABEL))]
    figure.legend(handles=method_handles,loc=METHOD_LEGEND_LOCATION,ncols=METHOD_LEGEND_COLUMNS,
        fontsize=LEGEND_FONT_SIZE,frameon=LEGEND_FRAME_ON,handlelength=LEGEND_HANDLE_LENGTH)
    for extension in EXPORT_FORMATS:
        figure.savefig((ROOT/OUTPUT_STEM).with_suffix("."+extension),dpi=EXPORT_DPI,facecolor=BACKGROUND_COLOR)
    plt.show()
'''

def main():
    path=ROOT/'26-10-26.ipynb';backup=HERE/'26-10-26.before-reusable-xi-cache.ipynb'
    if not backup.exists():shutil.copy2(path,backup)
    notebook=nbformat.read(path,as_version=4)
    old=[cell for cell in notebook.cells if TAG not in cell.metadata.get('tags',[])]
    new=[nbformat.v4.new_markdown_cell(MARKDOWN),nbformat.v4.new_code_cell(LOAD),nbformat.v4.new_code_cell(PLOT)]
    for cell in new:cell.metadata['tags']=[TAG]
    shell=InteractiveShell.instance();select_figure_formats(shell,{'png'})
    shell.execution_count=1+max(c.get('execution_count') or 0 for c in old)
    for index in (1,8):
        with capture_output(stdout=True,stderr=True,display=True):result=shell.run_cell(old[index].source,store_history=False)
        if result.error_before_exec or result.error_in_exec:raise result.error_before_exec or result.error_in_exec
    for cell in new:
        if cell.cell_type!='code':continue
        with capture_output(stdout=True,stderr=True,display=True) as captured:
            result=shell.run_cell(cell.source,store_history=True);flush_figures()
        if result.error_before_exec or result.error_in_exec:
            print(captured.stdout,captured.stderr);raise result.error_before_exec or result.error_in_exec
        cell.outputs=[]
        for name,value in (('stdout',captured.stdout),('stderr',captured.stderr)):
            if value:cell.outputs.append(nbformat.v4.new_output('stream',name=name,text=value))
        cell.outputs.extend(nbformat.v4.new_output('display_data',data=o.data,metadata=o.metadata) for o in captured.outputs)
        cell.execution_count=shell.execution_count-1
        print(captured.stdout,flush=True)
    notebook.cells=old+new;nbformat.validate(notebook);nbformat.write(notebook,path)
    assert nbformat.read(path,as_version=4).cells[:len(old)]==old
    print('Saved reusable tuning cells; previous cells preserved.')

if __name__=='__main__':main()
