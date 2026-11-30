import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
# Tunable plotting parameters
FIGURE_SIZE = (8.0, 9.0); DPI = 200
TITLE_FONT_SIZE = 18; AXIS_LABEL_FONT_SIZE = 18; TICK_LABEL_FONT_SIZE = 16; LEGEND_FONT_SIZE = 16
LINE_WIDTH = 2.0; MARKER_SIZE = 8
COLOR_MGA = '#eb6834'; COLOR_FIX = '#2a78d6'; COLOR_REF = '#888780'
T_PANEL_A = '1.0'
d = json.load(open('local_analysis_results/26-11-22/near-threshold/scan.json'))
fig, (axa, axb) = plt.subplots(2, 1, figsize=FIGURE_SIZE)
def ratios(v):
    lam = v['nN']/v['nQ']; cs2 = v['cs2']
    dn = np.array([r['dn'] for r in v['rows']]); Y = np.array([r['Y'] for r in v['rows']])
    Ymga = np.sqrt(4.5*cs2*dn); Yfix = np.sqrt(9*(1-lam)*cs2*dn)
    return lam, dn, Ymga/Y, Yfix/Y
lam, dn, rm, rf = ratios(d[T_PANEL_A])
axa.axhline(1, color=COLOR_REF, lw=1)
axa.semilogx(dn, rm, 'o-', color=COLOR_MGA, lw=LINE_WIDTH, ms=MARKER_SIZE, label=r'MGA Eq. (26): $\frac{9}{2}$')
axa.semilogx(dn, rf, 's-', color=COLOR_FIX, lw=LINE_WIDTH, ms=MARKER_SIZE, label=r'corrected: $9(1-\lambda_n)$')
axa.set_xlabel(r'$\Delta n_B/n_B^{\rm crit}$', fontsize=AXIS_LABEL_FONT_SIZE)
axa.set_ylabel(r'$u^{\rm LR}_{\rm iso}/u_{\rm iso}$ (exact $Y_K^{\rm iso}$)', fontsize=AXIS_LABEL_FONT_SIZE)
axa.set_title(rf'(a) $T={float(T_PANEL_A):g}$ MeV, $\lambda_n={lam:.3f}$', fontsize=TITLE_FONT_SIZE)
axa.set_ylim(0.95, 1.15); axa.legend(fontsize=LEGEND_FONT_SIZE, loc='upper left', frameon=False)
Ts = sorted(d, key=float); T = np.array([float(t) for t in Ts])
RM = np.array([ratios(d[t])[2][0] for t in Ts]); RF = np.array([ratios(d[t])[3][0] for t in Ts])
LAM = np.array([ratios(d[t])[0] for t in Ts])
axb.axhline(1, color=COLOR_REF, lw=1)
axb.semilogx(T, RM, 'o-', color=COLOR_MGA, lw=LINE_WIDTH, ms=MARKER_SIZE, label='MGA Eq. (26)')
axb.semilogx(T, RF, 's-', color=COLOR_FIX, lw=LINE_WIDTH, ms=MARKER_SIZE, label='corrected')
axb.set_xlabel(r'$T$ [MeV]', fontsize=AXIS_LABEL_FONT_SIZE)
axb.set_ylabel(r'$u^{\rm LR}_{\rm iso}/u_{\rm iso}$ at $\Delta n_B/n_B^{\rm crit}=10^{-5}$', fontsize=AXIS_LABEL_FONT_SIZE)
axb.set_title(r'(b) along the critical line', fontsize=TITLE_FONT_SIZE)
axb.set_ylim(0.9, 1.15); axb.legend(fontsize=LEGEND_FONT_SIZE, loc='lower left', frameon=False)
for ax in (axa, axb):
    ax.tick_params(labelsize=TICK_LABEL_FONT_SIZE); ax.grid(alpha=0.3)
fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(f'local_analysis_results/26-11-22/near-threshold/mga-vs-corrected.{ext}', dpi=DPI)
for t, l, a, b in zip(T, LAM, RM, RF): print(f'T={t:5g} lam_n={l:.4f} MGA/exact={a:.4f} corrected/exact={b:.5f}')
