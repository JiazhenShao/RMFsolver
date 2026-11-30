"""Why the interface quark matter can sit at mu_B < mu_B^crit while g = mu_B + Y_K mu_K > mu_B^crit.

Quark side: the manuscript's exact neutral free-quark EOS, Eq. (QM-bag-EoS), at T = 0, with
mu_B = mu_u + mu_d + mu_s, mu_K = mu_d - mu_s, n_u = n_B, n_K = (n_d - n_s)/2. The bag constant
cancels: only P - P_crit enters.
Nuclear side: a linear toy, P_N - P_crit = n_B^crit (mu_B - mu_B^crit) with n_B^crit = lambda_n n_B^QM,crit,
so lambda_n can be dialled (MGA's lambda_n = 0.2 example and the QMC-RMF3 value 0.582).
Interface state: P_QM(mu_B, mu_K) = P_N and g_QM(mu_B, mu_K) = mu_B(0^-), solved exactly.
Leading order predicts mu_B^(+) - mu_B^crit = (2 lambda_n - 1) Delta^m mu_B.

Run: PYTHONPATH=local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64:. \
     ./bin/python3 local_analysis_results/26-11-29/quark-side-muB/make_figs.py
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import fsolve

# Tunable plotting parameters
OUT_DIR = Path(__file__).resolve().parent
MU_CRIT_MEV = 1200.0
HBARC_MEV_FM = 197.327
DELTA_M_MEV = 10.0                      # nuclear-side shift Delta^m mu_B = mu_B(0^-) - mu_B^crit
LAMBDA_PLANE_VALUES = (0.2, 0.582)      # MGA's small-lambda example, QMC-RMF3 at T <= 10 MeV
LAMBDA_QMC = 0.582
LAMBDA_SCAN_MARKERS = np.round(np.arange(0.1, 0.95, 0.1), 2)
FIGURE_SIZE = (7.6, 6.0)
FIGURE_DPI = 200
TITLE_FONT_SIZE = 18
AXIS_LABEL_FONT_SIZE = 18
TICK_LABEL_FONT_SIZE = 16
LEGEND_FONT_SIZE = 16
ANNOTATION_FONT_SIZE = 16
LINE_WIDTH = 2.6
REF_LINE_WIDTH = 1.4
MARKER_SIZE = 260
SCAN_MARKER_SIZE = 70
COLOR_ISOBAR = "#1f5fa8"                # quark isobar P_QM = P(0^-)
COLOR_GIBBS = "#d9822b"                 # equal-g curve g_QM = mu_B(0^-)
COLOR_STATE = "#b2182b"                 # interface state
COLOR_REF = "0.35"
COLOR_SHADE = "#1f5fa8"
SHADE_ALPHA = 0.08
FLAVOR_COLORS = {"u": "#4d4d4d", "d": "#1f5fa8", "s": "#d9822b"}
GRID_POINTS = 500
PLANE_X_LIMITS = (-12.0, 13.0)
PLANE_Y_LIMITS = (0.0, 100.0)
SCAN_X_LIMITS = (0.0, 1.0)
SCAN_Y_LIMITS = (-1.05, 2.05)
LADDER_Y_LIMITS = (355.0, 445.0)
LADDER_BAR_SCALE = 0.17
LADDER_MARKER_OFFSET = 0.32           # mean markers sit left of the flavor bars
# Plane figure: no legend (user, 2026-11-29); each curve is labeled next to itself in its own color,
# written parallel to the curve and centred at the given mu_B - mu_B^crit [MeV], per lambda_n.
PLANE_CURVE_LABEL_X = {
    0.2: {"isobar": -9.3, "gibbs": 5.5},
    0.582: {"isobar": -8.5, "gibbs": 6.3},
}
PLANE_CURVE_LABEL_OFFSET_POINTS = 7.0   # gap between a curve and its label, perpendicular to the curve
PLANE_CURVE_SLOPE_HALF_WINDOW = 6       # contour vertices on each side used for the local curve direction
PLANE_ISOBAR_LABEL = r"$P=P(0^-)$"
PLANE_GIBBS_LABEL = r"$g=\mu_B(0^-)$"
PLANE_FIGURE_SIZE = (7.6, 7.0)
# Horizontal alignment of each x tick label, per lambda_n, so that labels of nearby ticks do not overlap
PLANE_TICK_ALIGN = {
    0.2: {"crit": "right", "plus": "center", "inf": "left", "minus": "center"},
    0.582: {"crit": "right", "plus": "left", "inf": "left", "minus": "center"},
}
LEGEND_LOCATION_SCAN = "lower right"

RC = {"mathtext.fontset": "cm", "font.family": "serif", "font.serif": ["cmr10"],
      "axes.formatter.use_mathtext": True, "axes.unicode_minus": False}


def flavor_mus(muB, muK):
    """Neutral (n_u = (n_d + n_s)/2) flavor chemical potentials at T = 0, vectorized bisection on mu_u."""
    muB, muK = np.broadcast_arrays(np.asarray(muB, float), np.asarray(muK, float))
    lo, hi = np.zeros_like(muB), muB.copy()
    for _ in range(80):
        mu_u = 0.5 * (lo + hi)
        mu_d, mu_s = 0.5 * (muB - mu_u + muK), 0.5 * (muB - mu_u - muK)
        f = 2 * mu_u**3 - mu_d**3 - mu_s**3          # increasing in mu_u
        lo, hi = np.where(f < 0, mu_u, lo), np.where(f < 0, hi, mu_u)
    mu_u = 0.5 * (lo + hi)
    return mu_u, 0.5 * (muB - mu_u + muK), 0.5 * (muB - mu_u - muK)


def quark_state(muB, muK):
    mu_u, mu_d, mu_s = flavor_mus(muB, muK)
    P = (mu_u**4 + mu_d**4 + mu_s**4) / (4 * np.pi**2)
    nB = mu_u**3 / np.pi**2
    nK = (mu_d**3 - mu_s**3) / (2 * np.pi**2)
    return dict(mu_u=mu_u, mu_d=mu_d, mu_s=mu_s, P=P, nB=nB, nK=nK, Y=nK / nB, g=muB + nK / nB * muK,
                n_u=mu_u**3 / np.pi**2, n_d=mu_d**3 / np.pi**2, n_s=mu_s**3 / np.pi**2)


CRIT = quark_state(MU_CRIT_MEV, 0.0)
N_QM_CRIT, P_CRIT = float(CRIT["nB"]), float(CRIT["P"])


def interface(lam, delta=DELTA_M_MEV):
    """Exact interface state for the linear nuclear toy with n_B^crit = lam * n_B^QM,crit."""
    P_target = P_CRIT + lam * N_QM_CRIT * delta
    g_target = MU_CRIT_MEV + delta
    guess = (MU_CRIT_MEV + (2 * lam - 1) * delta, np.sqrt(12 * np.pi**2 * (1 - lam) * N_QM_CRIT * delta) / MU_CRIT_MEV)
    sol = fsolve(lambda v: [(quark_state(*v)["P"] - P_target) / (N_QM_CRIT * delta),
                            (quark_state(*v)["g"] - g_target) / delta], guess, xtol=1e-13)
    st = {k: float(v) for k, v in quark_state(*sol).items()}
    st.update(muB=float(sol[0]), muK=float(sol[1]), P_target=P_target, g_target=g_target)
    assert abs(st["P"] - P_target) < 1e-9 * P_target and abs(st["g"] - g_target) < 1e-9 * g_target
    return st


def label_along_curve(ax, contour_set, x_center, text, color):
    """Write text parallel to the longest piece of a one-level contour, just above it, centred at x_center."""
    seg = max(contour_set.allsegs[0], key=len)
    i = int(np.argmin(np.abs(seg[:, 0] - x_center)))
    lo, hi = max(i - PLANE_CURVE_SLOPE_HALF_WINDOW, 0), min(i + PLANE_CURVE_SLOPE_HALF_WINDOW, len(seg) - 1)
    dx, dy = seg[hi] - seg[lo]
    if dx < 0:
        dx, dy = -dx, -dy
    # The angle is given in data coordinates; transform_rotates_text converts it to the drawn slope.
    ax.text(seg[i, 0], seg[i, 1], text, color=color, fontsize=ANNOTATION_FONT_SIZE, ha="center", va="bottom",
            rotation=np.degrees(np.arctan2(dy, dx)), rotation_mode="anchor", transform_rotates_text=True,
            transform=ax.transData + mpl.transforms.ScaledTranslation(
                0.0, PLANE_CURVE_LABEL_OFFSET_POINTS / 72.0, ax.figure.dpi_scale_trans))


def plane_figure(lam):
    st = interface(lam)
    x = np.linspace(*PLANE_X_LIMITS, GRID_POINTS)
    y = np.linspace(*PLANE_Y_LIMITS, GRID_POINTS)
    X, Y = np.meshgrid(x, y)
    q = quark_state(MU_CRIT_MEV + X, Y)
    with mpl.rc_context(RC):
        fig, ax = plt.subplots(figsize=PLANE_FIGURE_SIZE, dpi=FIGURE_DPI)
        ax.axvspan(PLANE_X_LIMITS[0], 0.0, color=COLOR_SHADE, alpha=SHADE_ALPHA, lw=0)
        isobar = ax.contour(X, Y, q["P"] - st["P_target"], levels=[0.0], colors=COLOR_ISOBAR,
                            linewidths=LINE_WIDTH)
        gibbs = ax.contour(X, Y, q["g"] - st["g_target"], levels=[0.0], colors=COLOR_GIBBS, linewidths=LINE_WIDTH,
                           linestyles="--")
        xs = st["muB"] - MU_CRIT_MEV
        for xv, color in ((0.0, COLOR_REF), (DELTA_M_MEV, COLOR_REF), (xs, COLOR_STATE)):
            ax.axvline(xv, color=color, lw=REF_LINE_WIDTH, ls=":")
        ax.scatter(xs, st["muK"], s=MARKER_SIZE, marker="*", color=COLOR_STATE, edgecolor="black",
                   lw=0.8, zorder=6)
        # The isobar meets mu_K = 0 at the downstream equilibrium state x = infinity (uniform P and T across
        # a slow isothermal front); for neutral free quarks at mu_K = T = 0, P = mu_B^4/(108 pi^2).
        mu_inf = (108 * np.pi**2 * st["P_target"])**0.25
        x_inf = mu_inf - MU_CRIT_MEV
        # The x axis carries only mu_B^crit, mu_B(0^+), mu_B(infinity), mu_B(0^-): name over value, each in
        # the color of the line or curve it marks.
        ticks = {"crit": (0.0, r"$\mu_B^{\rm crit}$", MU_CRIT_MEV, COLOR_REF),
                 "plus": (xs, r"$\mu_B(0^+)$", st["muB"], COLOR_STATE),
                 "inf": (x_inf, r"$\mu_B(\infty)$", mu_inf, COLOR_ISOBAR),
                 "minus": (DELTA_M_MEV, r"$\mu_B(0^-)$", MU_CRIT_MEV + DELTA_M_MEV, COLOR_REF)}
        ax.set_xticks([t[0] for t in ticks.values()],
                      [f"{t[1]}\n{t[2]:.1f}" for t in ticks.values()])
        for (key, (_, _, _, color)), label in zip(ticks.items(), ax.get_xticklabels()):
            label.set_color(color)
            label.set_ha(PLANE_TICK_ALIGN[lam][key])
        ax.set_xlim(*PLANE_X_LIMITS)
        ax.set_ylim(*PLANE_Y_LIMITS)
        for contour_set, key, text, color in ((isobar, "isobar", PLANE_ISOBAR_LABEL, COLOR_ISOBAR),
                                              (gibbs, "gibbs", PLANE_GIBBS_LABEL, COLOR_GIBBS)):
            label_along_curve(ax, contour_set, PLANE_CURVE_LABEL_X[lam][key], text, color)
        ax.set_xlabel(r"$\mu_B$ [MeV]", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.set_ylabel(r"$\mu_K$ [MeV]", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.set_title(rf"Quark side, $\lambda_n={lam:g}$", fontsize=TITLE_FONT_SIZE)
        ax.tick_params(direction="in", top=True, right=True, labelsize=TICK_LABEL_FONT_SIZE)
        fig.tight_layout()
        stem = OUT_DIR / f"plane_lambda{lam:g}".replace(".", "p")
        for ext in (".png", ".pdf"):
            fig.savefig(str(stem) + ext)
        plt.close(fig)
    return st


def scan_figure():
    lam = np.linspace(*SCAN_X_LIMITS, 400)
    exact = [interface(l) for l in LAMBDA_SCAN_MARKERS]
    shift = np.array([(s["muB"] - MU_CRIT_MEV) / DELTA_M_MEV for s in exact])
    flav = np.array([s["Y"] * s["muK"] / DELTA_M_MEV for s in exact])
    with mpl.rc_context(RC):
        fig, ax = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI)
        ax.axvspan(0.0, 0.5, color=COLOR_SHADE, alpha=SHADE_ALPHA, lw=0)
        ax.axhline(0.0, color=COLOR_REF, lw=REF_LINE_WIDTH, ls=":")
        ax.plot(lam, np.ones_like(lam), color="black", lw=LINE_WIDTH)
        ax.text(0.02, 1.04, r"$g=\mu_B+Y_K\mu_K$", fontsize=ANNOTATION_FONT_SIZE, va="bottom")
        ax.plot(lam, 2 * (1 - lam), color=COLOR_GIBBS, lw=LINE_WIDTH, ls="--", label=r"$Y_K\mu_K$: $2(1-\lambda_n)$")
        ax.plot(lam, 2 * lam - 1, color=COLOR_ISOBAR, lw=LINE_WIDTH, label=r"$\mu_B$: $2\lambda_n-1$")
        ax.plot(lam, lam, color=COLOR_REF, lw=REF_LINE_WIDTH + 0.6, ls="-.",
                label=r"$\mu_B$ if $\mu_K$ term dropped: $\lambda_n$")
        ax.scatter(LAMBDA_SCAN_MARKERS, shift, s=SCAN_MARKER_SIZE, color=COLOR_ISOBAR, edgecolor="black",
                   zorder=5, label="exact, free quarks")
        ax.scatter(LAMBDA_SCAN_MARKERS, flav, s=SCAN_MARKER_SIZE, color=COLOR_GIBBS, edgecolor="black", zorder=5)
        ax.axvline(LAMBDA_QMC, color=COLOR_STATE, lw=REF_LINE_WIDTH, ls=":")
        ax.text(LAMBDA_QMC + 0.015, 1.88, "QMC-RMF3", color=COLOR_STATE, fontsize=ANNOTATION_FONT_SIZE)
        ax.text(0.03, 0.55, r"$\mu_B^{(+)}<\mu_B^{\rm crit}$", color=COLOR_ISOBAR, fontsize=ANNOTATION_FONT_SIZE)
        ax.set_xlim(*SCAN_X_LIMITS)
        ax.set_ylim(*SCAN_Y_LIMITS)
        ax.set_xlabel(r"$\lambda_n=n_B^{\rm crit}/n_B^{\rm QM,crit}$", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.set_ylabel(r"shift from $\mu_B^{\rm crit}$, in units of $\Delta^m\mu_B$", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.legend(loc=LEGEND_LOCATION_SCAN, fontsize=LEGEND_FONT_SIZE, frameon=False)
        ax.tick_params(direction="in", top=True, right=True, labelsize=TICK_LABEL_FONT_SIZE)
        fig.tight_layout()
        for ext in (".png", ".pdf"):
            fig.savefig(OUT_DIR / f"lambda_scan{ext}")
        plt.close(fig)
    return shift, flav


def ladder_figure():
    columns = [("critical\npoint", {k: float(v) for k, v in CRIT.items()} | dict(muB=MU_CRIT_MEV, muK=0.0))]
    columns += [(f"interface\n" + rf"$\lambda_n={l:g}$", interface(l)) for l in LAMBDA_PLANE_VALUES]
    with mpl.rc_context(RC):
        fig, ax = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI)
        ax.axhline(MU_CRIT_MEV / 3, color=COLOR_REF, lw=REF_LINE_WIDTH, ls=":")
        ax.text(0.0, MU_CRIT_MEV / 3 - 1.2, r"$\mu_B^{\rm crit}/3$", color=COLOR_REF,
                fontsize=ANNOTATION_FONT_SIZE, ha="center", va="top")
        ax.plot([-LADDER_BAR_SCALE, LADDER_BAR_SCALE], [MU_CRIT_MEV / 3] * 2, color="0.2", lw=5,
                solid_capstyle="butt")
        ax.text(0.0, MU_CRIT_MEV / 3 + 1.2, "u = d = s", color="0.2",
                fontsize=ANNOTATION_FONT_SIZE, ha="center", va="bottom")
        for i, (name, st) in enumerate(columns):
            if i == 0:
                continue
            for f in ("u", "d", "s"):
                half = LADDER_BAR_SCALE * st[f"n_{f}"] / st["nB"]
                mu = st[f"mu_{f}"]
                ax.plot([i - half, i + half], [mu, mu], color=FLAVOR_COLORS[f], lw=5, solid_capstyle="butt")
                if True:
                    ax.text(i + half + 0.03, mu, f, color=FLAVOR_COLORS[f], fontsize=ANNOTATION_FONT_SIZE,
                            va="center")
            if True:
                ax.scatter(i - LADDER_MARKER_OFFSET, st["muB"] / 3, marker="o", s=110, facecolor="white", edgecolor="black", lw=1.6,
                           zorder=5)
                ax.scatter(i - LADDER_MARKER_OFFSET, st["g"] / 3, marker="D", s=90, color="black", zorder=5)
        ax.scatter([], [], marker="o", s=110, facecolor="white", edgecolor="black", lw=1.6,
                   label=r"plain mean $\mu_B/3$")
        ax.scatter([], [], marker="D", s=90, color="black", label=r"density-weighted mean $g/3$")
        ax.legend(loc="upper left", fontsize=LEGEND_FONT_SIZE, frameon=False)
        ax.set_xticks(range(len(columns)), [c[0] for c in columns], fontsize=TICK_LABEL_FONT_SIZE)
        ax.set_xlim(-0.5, len(columns) - 0.45)
        ax.set_ylim(*LADDER_Y_LIMITS)
        ax.set_ylabel(r"quark chemical potential $\mu_f$ [MeV]", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.set_title(r"bar length $\propto n_f$;  $\Delta^m\mu_B=10$ MeV", fontsize=TITLE_FONT_SIZE)
        ax.tick_params(direction="in", right=True, labelsize=TICK_LABEL_FONT_SIZE)
        ax.tick_params(axis="x", length=0)
        fig.tight_layout()
        for ext in (".png", ".pdf"):
            fig.savefig(OUT_DIR / f"flavor_ladder{ext}")
        plt.close(fig)
    return columns


if __name__ == "__main__":
    for lam in LAMBDA_PLANE_VALUES:
        st = plane_figure(lam)
        print(f"lambda={lam}: muB+ - crit = {st['muB'] - MU_CRIT_MEV:+.4f} MeV (lin {(2*lam-1)*DELTA_M_MEV:+.2f}), "
              f"muK = {st['muK']:.3f} MeV, Y_K = {st['Y']:.4f}, Y mu_K = {st['Y']*st['muK']:.4f}, "
              f"g - crit = {st['g'] - MU_CRIT_MEV:.6f}, mu_u,d,s = {st['mu_u']:.3f}, {st['mu_d']:.3f}, {st['mu_s']:.3f}")
    shift, flav = scan_figure()
    print("scan exact shift/Delta:", np.round(shift, 4), "\n vs 2lam-1:", np.round(2 * LAMBDA_SCAN_MARKERS - 1, 4))
    ladder_figure()
    print("wrote", sorted(p.name for p in OUT_DIR.glob("*.p*")))
