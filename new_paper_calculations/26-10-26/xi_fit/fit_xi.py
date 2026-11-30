"""Fit xi so the full-analytical adiabatic contours best match the full numerical (T_0plus=0.1 MeV) contours.

Contour metric: for each of 30 rays and 7 levels, radial distance rho (plot-normalized:
nB/n0 = 1 + 4.5 rho cos(theta), T = 120 MeV rho sin(theta)) between analytic and numerical
level crossings. Also reports a pointwise log-speed fit. xi only rescales u by sqrt((1+xi0 a)/(1+xi a)).
"""
import os, sys, warnings
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../../.."))
LEVELS = np.array([50, 100, 200, 500, 1000, 2000, 5000.0])
warnings.simplefilter("ignore")

S = dict(np.load(HERE + "/analytic_ray_samples.npz"))
patched = HERE + "/analytic_ray_samples_patched.npz"
if os.path.exists(patched):
    S = dict(np.load(patched))
else:   # ray 0 (T=0): the upstream PNM solve fails at a few densities; use T=0.01 MeV there
    import RMFsolver.constants as const, RMFsolver.phase_velocity as pv
    for j in np.argwhere(np.isnan(S["u_T0p0"][0])).ravel():
        if j <= 5:
            continue
        f = 1 + 4.5 * S["rho"][0, j]
        for tag, T0p in (("T0p0", 0.0), ("T0p01", 0.1)):
            q = pv.analytic_velocity_adiabatic_slow(0.01, f * 0.16 * const.MeV_fm**3, 189.1565957288247, T_0plus=T0p, xi=-0.85)
            S["u_" + tag][0, j], S["a_" + tag][0, j] = (q["velocity_m_s"], q["a_0plus"]) if q["success"] else (np.inf, 1.0)
    np.savez(patched, **S)
theta, rho, xi0 = S["theta"], S["rho"], float(S["xi0"])

# Numerical reference: grid + extension points, sorted along each ray
nonrel = np.load(ROOT + "/new_paper_calculations/26-10-24/T0plus0p1-adiabatic-slow.npy", allow_pickle=True).item()
ext = np.load(ROOT + "/new_paper_calculations/26-10-26/nonrel-contour-extension.npy", allow_pickle=True).item()
gn, gT, gu = (np.asarray(nonrel[k], float)[..., 0] for k in
              ("nB_0minus_over_n0_grid", "T_0minus_MeV_grid", "numerical_outward_u_0minus_m_s_grid"))
num = []
for i in range(len(theta)):
    row = ext["rays"][i]
    pts = [(p["nB_0minus_over_n0"], p["T_0minus_MeV"], p["speed"])
           for p in [row["inner"], row["lower"], row["upper"], *row["accepted"]]]
    pts += list(zip(gn[i], gT[i], gu[i]))
    pts = np.array(sorted({(round(np.hypot((n - 1) / 4.5, T / 120), 12), u) for n, T, u in pts}))
    num.append(pts)


def crossings(r, u):
    """First rho where u crosses each level, log-linear interpolation; nan if absent."""
    out = np.full(len(LEVELS), np.nan)
    good = ~np.isnan(u)
    r, u = r[good], u[good]
    lu = np.log(np.clip(u, 1e-6, 1e30))
    for k, L in enumerate(LEVELS):
        idx = np.argwhere((u[:-1] < L) & (u[1:] >= L)).ravel()
        if len(idx):
            j = idx[0]
            if np.isinf(u[j + 1]):
                out[k] = r[j + 1]
            else:
                out[k] = r[j] + (np.log(L) - lu[j]) * (r[j + 1] - r[j]) / (lu[j + 1] - lu[j])
    return out


rho_num = np.array([crossings(p[:, 0], p[:, 1]) for p in num])


def analytic_u(tag, xi):
    u0, a = S["u_" + tag].copy(), S["a_" + tag]
    u0[:, :6][np.isnan(u0[:, :6])] = 0.0          # below the adiabatic-equilibrium threshold: no front
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(np.isfinite(u0) & (u0 > 0), u0 * np.sqrt((1 + xi0 * a) / (1 + xi * a)), u0)


def rho_an(tag, xi):
    u = analytic_u(tag, xi)
    return np.array([crossings(rho[i], u[i]) for i in range(len(theta))])


def contour_cost(tag, xi):
    d = rho_an(tag, xi) - rho_num
    return np.sqrt(np.nanmean(d**2)), np.isfinite(d).sum(), d


def logspeed_cost(tag, xi):
    u = analytic_u(tag, xi)
    res = []
    for i, p in enumerate(num):
        m = (p[:, 1] >= 50) & (p[:, 1] <= 5000)
        good = np.isfinite(u[i]) & (u[i] > 0)
        ua = np.exp(np.interp(p[m, 0], rho[i][good], np.log(u[i][good]), left=np.nan, right=np.nan))
        res += list(np.log(ua / p[m, 1]))
    res = np.array(res)
    return np.sqrt(np.nanmean(res**2)), np.nanmedian(res)


xis = np.round(np.arange(-1.0, 4.0001, 0.005), 4)
report = {}
for tag, label in (("T0p0", "analytic T(0+)=0 (as plotted)"), ("T0p01", "analytic T(0+)=0.1 MeV (matched)")):
    cc = np.array([contour_cost(tag, x)[0] for x in xis])
    lc = np.array([logspeed_cost(tag, x)[0] for x in xis])
    phys = xis < 1
    best_c, best_cp = xis[np.nanargmin(cc)], xis[phys][np.nanargmin(cc[phys])]
    best_l = xis[np.nanargmin(lc)]
    print(f"\n== {label}")
    print(f"contour RMS d_rho: xi=-0.85 -> {contour_cost(tag, -0.85)[0]:.4f}; best xi={best_c:+.3f} -> {np.nanmin(cc):.4f}"
          f"; best within -1<xi<1: {best_cp:+.3f} -> {np.nanmin(cc[phys]):.4f}")
    print(f"pointwise log-speed RMS: xi=-0.85 -> {logspeed_cost(tag, -0.85)[0]:.3f} (median {logspeed_cost(tag, -0.85)[1]:+.3f});"
          f" best xi={best_l:+.3f} -> {np.nanmin(lc):.3f} (median {logspeed_cost(tag, best_l)[1]:+.3f})")
    for xi in (-0.85, best_c):
        _, n, d = contour_cost(tag, xi)
        print(f"  xi={xi:+.3f}: pairs={n}; per-level mean signed d_rho (analytic - numerical, + = outside):")
        print("   " + "  ".join(f"{int(L)}:{np.nanmean(d[:, k]):+.4f}/{np.nanmax(np.abs(d[:, k])):.4f}" for k, L in enumerate(LEVELS)))
    report[tag] = dict(xis=xis, contour=cc, logspeed=lc, best_contour=best_c, best_logspeed=best_l)
np.savez(HERE + "/xi_fit_results.npz", rho_num=rho_num, theta=theta,
         **{f"{t}_{k}": v for t, r in report.items() for k, v in r.items()})
