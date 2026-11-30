"""Publication-independent audit plots; all x axes are physical distance."""
# Tunable plotting parameters
DETAIL_FIGURE_SIZE = (7.2, 35.0)
OVERVIEW_FIGURE_SIZE = (7.2, 42.0)
FIGURE_DPI = 180
MINIMUM_DISPLAY_WIDTH_PX = 640
BODY_TEXT_SIZE_PX = 20
TITLE_FONT_SIZE = 19
AXIS_LABEL_FONT_SIZE = 18
TICK_LABEL_FONT_SIZE = 17
LEGEND_FONT_SIZE = 17
LINE_WIDTH = 1.8
DIAGNOSTIC_LINE_WIDTH = 0.85
SIGN_MARKER_SIZE = 5
SIGN_MARKER_COLOR = 'black'
PRIMARY_COLOR = '#1763a6'
SECONDARY_COLOR = '#d85c22'
UNCERTAINTY_COLOR = '#808080'
CORE_COLOR = '#d8e8f2'
SHADE_ALPHA = 0.32
GRID_ALPHA = 0.25
MAIN_LINE_STYLE = '-'
COMPARISON_LINE_STYLE = '--'
REGION_LINE_STYLE = ':'
RELATIVE_LIMITS = (1e-12, 3)
GLOBAL_LIMITS = (1e-18, 1e-2)
PROFILE_LIMITS = (1e-12, 1.5)
EXPORT_FORMATS = ('png', 'pdf')
EXPORT_BOUNDING_BOX = None  # Keep the known width: text sizing includes embed scaling.
LAYOUT_PAD = 1.2
PANEL_VERTICAL_PAD = 2.0
OVERVIEW_LEGEND_COLUMNS = 2
LEGEND_LOCATION = "upper center"
LEGEND_ANCHOR = (0.5, -0.35)
LEGEND_FRAME = False
LEGEND_BORDER_PAD = 0
LEGEND_LABEL_SPACING = 0.3

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from audit_residuals import const

HERE = Path(__file__).resolve().parent
ROWS = json.loads((HERE/'summary.json').read_text())
FONT_VALIDATION = []


def positive(values):
    return np.maximum(np.abs(values), np.finfo(float).tiny)


def decorate(ax, data, title, ylabel, limits=None):
    x=data['x_m']
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(x[0],x[-1])
    if limits:
        ax.set_ylim(*limits)
    ax.set_title(title, fontsize=TITLE_FONT_SIZE)
    ax.set_xlabel('Distance from interface x [m]', fontsize=AXIS_LABEL_FONT_SIZE)
    ax.set_ylabel(ylabel, fontsize=AXIS_LABEL_FONT_SIZE)
    ax.tick_params(labelsize=TICK_LABEL_FONT_SIZE)
    ax.grid(alpha=GRID_ALPHA)
    core=data['core']
    if np.any(core):
        ax.axvspan(x[0], x[core][-1], color=CORE_COLOR, alpha=SHADE_ALPHA)
    tail=data['weak_tail']
    if np.any(tail):
        ax.axvline(x[tail][0],color=UNCERTAINTY_COLOR,linestyle=REGION_LINE_STYLE,linewidth=DIAGNOSTIC_LINE_WIDTH)


def line(ax,x,y,label,color,style=MAIN_LINE_STYLE,width=LINE_WIDTH):
    ax.plot(x,positive(y),label=label,color=color,linestyle=style,linewidth=width)


def save(fig,name):
    fig.tight_layout(pad=LAYOUT_PAD, h_pad=PANEL_VERTICAL_PAD)
    fig.canvas.draw()
    # Nominal text sizes at the minimum intended Markdown display width.
    minimum_font = min(TITLE_FONT_SIZE, AXIS_LABEL_FONT_SIZE, TICK_LABEL_FONT_SIZE, LEGEND_FONT_SIZE)
    displayed_font = minimum_font * MINIMUM_DISPLAY_WIDTH_PX / (72 * fig.get_figwidth())
    assert displayed_font >= BODY_TEXT_SIZE_PX
    FONT_VALIDATION.append(dict(figure=name, width_inches=fig.get_figwidth(),
        minimum_font_pt=minimum_font, minimum_display_width_px=MINIMUM_DISPLAY_WIDTH_PX,
        minimum_displayed_font_px=displayed_font, body_text_px=BODY_TEXT_SIZE_PX))
    for extension in EXPORT_FORMATS:
        fig.savefig(HERE/(name+'.'+extension),dpi=FIGURE_DPI,bbox_inches=EXPORT_BOUNDING_BOX)
    plt.close(fig)


def details(row):
    data=np.load(HERE/(row['id']+'-residuals.npz'))
    captured=np.load(HERE/(row['id']+'-curve.npz'))
    x=data['x_m']
    fig,panels=plt.subplots(6,1,figsize=DETAIL_FIGURE_SIZE)
    axes=panels.reshape(2,3)
    ax=axes[0,0]
    line(ax,x,data['nK']/captured['returned_nK'][0],r'$n_K/n_K(0^+)$',PRIMARY_COLOR)
    line(ax,x,data['jK']/row['jB'],r'$J_K/j_B$',SECONDARY_COLOR,COMPARISON_LINE_STYLE)
    decorate(ax,data,'Captured profile; direct EOS','Fraction',PROFILE_LIMITS)
    ax=axes[0,1]
    line(ax,x,-data['dnK_dx']/const.MeV_m,r'$-dn_K/dx$ (independent FD)',PRIMARY_COLOR)
    line(ax,x,-data['rhs_n']/const.MeV_m,r'$D_K^{-1}(J_K-j_B n_K/n_B)$',SECONDARY_COLOR,COMPARISON_LINE_STYLE)
    wrong=data['rhs_n']>0
    if np.any(wrong):
        ax.scatter(x[wrong],positive(data['rhs_n'][wrong]/const.MeV_m),s=SIGN_MARKER_SIZE,
                   color=SIGN_MARKER_COLOR,label='RHS has opposite sign')
    decorate(ax,data,'Constitutive equation\nTerm magnitudes',r'$\mathrm{MeV^3\,m^{-1}}$')
    ax=axes[0,2]
    line(ax,x,-data['dJK_dx']/const.MeV_m,r'$-dJ_K/dx$ (independent FD)',PRIMARY_COLOR)
    line(ax,x,-data['rhs_j']/const.MeV_m,r'$\Gamma_K$ (direct formula)',SECONDARY_COLOR,COMPARISON_LINE_STYLE)
    decorate(ax,data,'Reaction equation\nTerm magnitudes',r'$\mathrm{MeV^3\,m^{-1}}$')
    ax=axes[1,0]
    line(ax,x,data['global_n'],r'$|R_n|/\max|\mathrm{RHS}_n|$',PRIMARY_COLOR)
    line(ax,x,data['global_j'],r'$|R_J|/\max\Gamma_K$',SECONDARY_COLOR)
    line(ax,x,np.maximum(data['uncertainty_global_n'],data['uncertainty_global_j']),
         'FD stencil / step spread (max)',UNCERTAINTY_COLOR,COMPARISON_LINE_STYLE,DIAGNOSTIC_LINE_WIDTH)
    decorate(ax,data,'Global residual\nNormalized to peak RHS','Relative residual',GLOBAL_LIMITS)
    ax=axes[1,1]
    line(ax,x,data['local_n'],r'$R_n$: net-gradient scale',PRIMARY_COLOR)
    line(ax,x,data['local_j'],r'$R_J$: local reaction scale',SECONDARY_COLOR)
    line(ax,x,data['density_term_normalized'],r'$R_n$: sum of current terms',PRIMARY_COLOR,COMPARISON_LINE_STYLE,DIAGNOSTIC_LINE_WIDTH)
    line(ax,x,np.maximum(data['uncertainty_local_n'],data['uncertainty_local_j']),
         'FD stencil / step spread (max)',UNCERTAINTY_COLOR,REGION_LINE_STYLE,DIAGNOSTIC_LINE_WIDTH)
    decorate(ax,data,'Local residual\nDenominator floor: $10^{-14}$ of peak','Relative residual',RELATIVE_LIMITS)
    ax=axes[1,2]
    valid=data['gamma_direct']>0
    line(ax,x[valid],data['gamma_table'][valid]/data['gamma_direct'][valid]-1,'Rate spline / direct rate - 1',SECONDARY_COLOR)
    line(ax,x,data['local_j'],'Local reaction ODE residual',PRIMARY_COLOR,COMPARISON_LINE_STYLE)
    decorate(ax,data,'Rate interpolation\nversus ODE discrepancy','Absolute relative difference',RELATIVE_LIMITS)
    for ax in axes.flat:
        ax.legend(fontsize=LEGEND_FONT_SIZE, loc=LEGEND_LOCATION, bbox_to_anchor=LEGEND_ANCHOR,
                  frameon=LEGEND_FRAME, borderaxespad=LEGEND_BORDER_PAD, labelspacing=LEGEND_LABEL_SPACING)
    axes[0,0].set_title(f"T = {row['T']:.5g} MeV; nB(0−)/n0 = {row['density']:.6g}\n"
                 f"{row['method']}; shaded: a/a(0+) ≥ 0.01\n"
                 'Dotted line: μK = 2πT\nCaptured profile; direct EOS',fontsize=TITLE_FONT_SIZE)
    save(fig,row['id']+'-equations')


def overview():
    fig,axes=plt.subplots(8,1,figsize=OVERVIEW_FIGURE_SIZE)
    for row,ax in zip(ROWS,axes.flat):
        data=np.load(HERE/(row['id']+'-residuals.npz'))
        x=data['x_m']
        line(ax,x,data['local_n'],r'$R_n$ local',PRIMARY_COLOR)
        line(ax,x,data['local_j'],r'$R_J$ local',SECONDARY_COLOR)
        line(ax,x,data['global_n'],r'$R_n$ global',PRIMARY_COLOR,COMPARISON_LINE_STYLE)
        line(ax,x,data['global_j'],r'$R_J$ global',SECONDARY_COLOR,COMPARISON_LINE_STYLE)
        decorate(ax,data,f"T = {row['T']:.4g} MeV; nB(0−)/n0 = {row['density']:.4g}\n{row['method']}",
                 'Absolute normalized residual',RELATIVE_LIMITS)
        ax.legend(fontsize=LEGEND_FONT_SIZE, loc=LEGEND_LOCATION, bbox_to_anchor=LEGEND_ANCHOR,
                  frameon=LEGEND_FRAME, borderaxespad=LEGEND_BORDER_PAD, labelspacing=LEGEND_LABEL_SPACING,
                  ncol=OVERVIEW_LEGEND_COLUMNS)
    save(fig,'residual-overview')


def core_comparison():
    fig,panels=plt.subplots(6,1,figsize=DETAIL_FIGURE_SIZE)
    axes=panels.reshape(2,3)
    selected=[next(row for row in ROWS if row['id']==identity)
              for identity in ('note-cold-3p5','lowT-1-20')]
    for row,group in zip(selected,axes):
        data=np.load(HERE/(row['id']+'-residuals.npz'))
        core=data['core']
        x=data['x_m'][core]
        label=f"{row['method']}: T = {row['T']:.4g} MeV\nnB(0−)/n0 = {row['density']:.4g}"
        for ax,field,rhs,title in [(group[0],'dnK_dx','rhs_n','Constitutive equation'),
                                   (group[1],'dJK_dx','rhs_j','Reaction equation')]:
            line(ax,x,-data[field][core]/const.MeV_m,'Independent derivative',PRIMARY_COLOR)
            line(ax,x,-data[rhs][core]/const.MeV_m,'Direct physical RHS',SECONDARY_COLOR,COMPARISON_LINE_STYLE)
            decorate(ax,data,label+'\n'+title,r'$\mathrm{MeV^3\,m^{-1}}$')
            ax.set_xlim(x[0],x[-1])
        ax=group[2]
        line(ax,x,data['global_n'][core],r'$R_n$ global',PRIMARY_COLOR)
        line(ax,x,data['global_j'][core],r'$R_J$ global',SECONDARY_COLOR)
        line(ax,x,np.maximum(data['uncertainty_global_n'][core],data['uncertainty_global_j'][core]),
             'FD stencil / step spread',UNCERTAINTY_COLOR,COMPARISON_LINE_STYLE)
        decorate(ax,data,'Core only: a/a(0+) >= 0.01','Global normalized residual',GLOBAL_LIMITS)
        ax.set_xlim(x[0],x[-1])
        for ax in group:
            ax.legend(fontsize=LEGEND_FONT_SIZE, loc=LEGEND_LOCATION, bbox_to_anchor=LEGEND_ANCHOR,
                      frameon=LEGEND_FRAME, borderaxespad=LEGEND_BORDER_PAD, labelspacing=LEGEND_LABEL_SPACING)
    save(fig,'core-equations-comparison')


if __name__=='__main__':
    for row in ROWS:
        details(row)
    overview()
    core_comparison()
    (HERE/'font-validation.json').write_text(json.dumps(FONT_VALIDATION, indent=2)+'\n')
