"""Compare Y_K^iso closed forms with the exact free massless uds EOS (neutral, no electrons).

leading  : Y0^2 = 9 (muB(0-)/muB(inf) - 1) (1 + 3s)/(1 + 9s),   s = pi^2 T^2 / muB(inf)^2   [Eq. D13]
next     : Y^2  = 2 Y0^2 / (1 + sqrt(1 + 4 c Y0^2)),
           c    = (4 + 87s + 297s^2 - 243s^3 - 729s^4) / (54 (1 + 3s)^4)   (c = 2/27 at T = 0)
Coefficients from yiso_series.py in this folder.
mga      : Y^2  = (9/2) (muB(0-)/muB(0+) - 1) (2 muB(0+)^2 - muB(0+) muB(0-) + 3 pi^2 T^2)/(muB(0+)^2 + 9 pi^2 T^2)
           (MGA's expression with prefactor and typos corrected; muB(0+) from the exact pressure matching)
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Tunable plotting parameters
FIGURE_SIZE = (8.0, 10.0)
DPI = 200
AXIS_LABEL_FONT_SIZE = 20
TICK_LABEL_FONT_SIZE = 17
LEGEND_FONT_SIZE = 16
ANNOTATION_FONT_SIZE = 17
LINE_WIDTH = 2.5
EXACT_COLOR = "black"
TEMPERATURE_COLORS = {1.0: "#1f77b4", 30.0: "#d62728", 60.0: "#2ca02c"}
LEADING_STYLE = "--"
MGA_STYLE = ":"
TOP_PANEL_T = 30.0
Y_LIMITS_ERROR = (-0.005, 0.09)
GRID_ALPHA = 0.3
OUTPUT_STEM = "local_analysis_results/26-11-17/yiso-muK-comparison"

MU_INF = 1200.0  # MeV
pi = np.pi


def bisect(f, a, b, n=60):
    fa = f(a)
    for _ in range(n):
        m = 0.5 * (a + b)
        fm = f(m)
        if (fm > 0) == (fa > 0):
            a, fa = m, fm
        else:
            b = m
    return 0.5 * (a + b)


n_f = lambda m, T: m**3 / pi**2 + m * T**2
P_f = lambda m, T: m**4 / (4 * pi**2) + m**2 * T**2 / 2


def state(muB, muK, T):
    g = lambda ms: 2 * n_f(muB - 2 * ms - muK, T) - n_f(ms + muK, T) - n_f(ms, T)
    ms = bisect(g, -muB, muB)
    u, d, s = muB - 2 * ms - muK, ms + muK, ms
    P = sum(P_f(m, T) for m in (u, d, s))
    nB = sum(n_f(m, T) for m in (u, d, s)) / 3
    nK = (n_f(d, T) - n_f(s, T)) / 2
    return P, nB, nK, s


def exact_curve(T, npts=300):
    """Exact (gap, Y) along the isotherm-isobar, gap = muB(0-)/muB(inf) - 1."""
    P_eq = state(MU_INF, 0.0, T)[0]
    gaps, ys, mu0p = [0.0], [0.0], [MU_INF]
    for muK in np.linspace(0, 800, npts)[1:]:
        muB = bisect(lambda m: state(m, muK, T)[0] - P_eq, 500, 1600)
        _, nB, nK, ms = state(muB, muK, T)
        if ms < 0:
            break
        y = nK / nB
        gaps.append((muB + y * muK) / MU_INF - 1)
        ys.append(y)
        mu0p.append(muB)
    return np.array(gaps), np.array(ys), np.array(mu0p)


def leading(gap, T):
    s = pi**2 * T**2 / MU_INF**2
    return np.sqrt(9 * gap * (1 + 3 * s) / (1 + 9 * s))


def next_order(gap, T):
    s = pi**2 * T**2 / MU_INF**2
    c = (4 + 87 * s + 297 * s**2 - 243 * s**3 - 729 * s**4) / (54 * (1 + 3 * s) ** 4)
    Y0sq = leading(gap, T) ** 2
    return np.sqrt(2 * Y0sq / (1 + np.sqrt(1 + 4 * c * Y0sq)))


def mga_corrected(gap, mu0p, T):
    mum = MU_INF * (1 + gap)
    return np.sqrt(4.5 * (mum / mu0p - 1) * (2 * mu0p**2 - mu0p * mum + 3 * pi**2 * T**2)
                   / (mu0p**2 + 9 * pi**2 * T**2))


curves = {T: exact_curve(T) for T in TEMPERATURE_COLORS}

fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=FIGURE_SIZE, dpi=DPI)

gap, y, mu0p = curves[TOP_PANEL_T]
ax_top.plot(gap, y, color=EXACT_COLOR, lw=LINE_WIDTH, label="exact EOS")
ax_top.plot(gap, leading(gap, TOP_PANEL_T), LEADING_STYLE, color=EXACT_COLOR, lw=LINE_WIDTH,
            label=r"leading, $\mu_K\to0$ (D13)")
ax_top.plot(gap, mga_corrected(gap, mu0p, TOP_PANEL_T), MGA_STYLE, color=EXACT_COLOR, lw=LINE_WIDTH,
            label=r"MGA corrected, $\mu_B(0^+)$")
ax_top.set_xlabel(r"$\mu_B(0^-)/\mu_B(\infty)-1$", fontsize=AXIS_LABEL_FONT_SIZE)
ax_top.set_ylabel(r"$Y_K^{\rm iso}$", fontsize=AXIS_LABEL_FONT_SIZE)
ax_top.text(0.97, 0.06, rf"$T={TOP_PANEL_T:.0f}$ MeV", transform=ax_top.transAxes,
            ha="right", va="bottom", fontsize=ANNOTATION_FONT_SIZE)
ax_top.legend(fontsize=LEGEND_FONT_SIZE, loc="upper left", frameon=False)

for T, col in TEMPERATURE_COLORS.items():
    gap, y, mu0p = curves[T]
    m = y > 0.02
    ax_bot.plot(y[m], leading(gap[m], T) / y[m] - 1, LEADING_STYLE, color=col, lw=LINE_WIDTH,
                label=rf"$T={T:.0f}$ MeV")
    ax_bot.plot(y[m], mga_corrected(gap[m], mu0p[m], T) / y[m] - 1, MGA_STYLE, color=col, lw=LINE_WIDTH)
ax_bot.axhline(0, color="gray", lw=1)
ax_bot.set_ylim(*Y_LIMITS_ERROR)
ax_bot.set_xlim(0, 1)
ax_bot.set_xlabel(r"exact $Y_K^{\rm iso}$", fontsize=AXIS_LABEL_FONT_SIZE)
ax_bot.set_ylabel("relative error", fontsize=AXIS_LABEL_FONT_SIZE)
ax_bot.text(0.03, 0.95, "dashed: leading (D13)\ndotted: MGA corrected", transform=ax_bot.transAxes,
            ha="left", va="top", fontsize=ANNOTATION_FONT_SIZE)
ax_bot.legend(fontsize=LEGEND_FONT_SIZE, loc="center left", frameon=False)

for ax in (ax_top, ax_bot):
    ax.tick_params(labelsize=TICK_LABEL_FONT_SIZE)
    ax.grid(alpha=GRID_ALPHA)
fig.tight_layout()
fig.savefig(OUTPUT_STEM + ".pdf")
fig.savefig(OUTPUT_STEM + ".png")

for T in TEMPERATURE_COLORS:
    gap, y, mu0p = curves[T]
    for yt in (0.3, 0.6, 0.9, 0.99):
        g = np.interp(yt, y, gap)
        mp = np.interp(yt, y, mu0p)
        print(f"T={T:4.0f} Y={yt:.2f}  leading {leading(g, T)/yt-1:+.4f}  next {next_order(g, T)/yt-1:+.4f}"
              f"  MGA corrected {mga_corrected(g, mp, T)/yt-1:+.4f}")
