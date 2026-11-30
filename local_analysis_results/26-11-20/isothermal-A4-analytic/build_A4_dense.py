"""Dense-grid (A4) isothermal analytical speed for smooth dashed contours.

Same physics as build_A4_analytic.py (quark side from Eq. (A4) only, a(0+) from
Eq. (23), lambda = nB(0-)/nB_A4(0+), leading-Landau D_K and gamma_K at muB(0+), xi = 0),
evaluated vectorized on fine (x, T) and (x, log T) grids. The PNM upstream state comes
from a bicubic spline of nm_table.npz in (x, ln T); it is validated against the exact
states stored on the contour meshes before anything is written.

Solve, per point: muB(inf) closed form from P_A4(mu, 0, T) = P0;
f(mu+) = P_A4(mu+, muK(mu+), T) - P0 with muK^2 from the ceiling, mu+ in (muB(0-)/2, muB(inf)).
f > 0 at both ends; its minimum (golden section) < 0 gives the physical root (bisection on the
upper bracket). No minimum below zero = no (A4) interface state (fold); a >= 1 = saturated.

muB(0+) is saved too: the figure cells stop the dashed curves where the dropped mu_K^2 T^2/4 term
exceeds a set fraction of the kept mu_B^2 mu_K^2/(12 pi^2) term, a ratio of 3 pi^2 T^2/muB(0+)^2.
a(0+) is saved for the second, high-density bound: the (A4) relation a(muK) crosses 1 at
muK/muB ~ 0.33, while the full EoS approaches 1 only near 0.56, so 1 - a (which enters the speed
as 1/sqrt(1 - a)) is off by a factor 2 at muK/muB = 0.30 and 16 at 0.33.

speed_error_estimate (2026-11-20, replaces both bounds by one smooth criterion): the leading
relative speed error from the next-order terms dropped in (A4), -mu_K^4/(32 pi^2) + mu_K^2 T^2/4
+ 19 pi^2 T^4/36 (the 4th-order EoS),
    eps = S * [ 3 pi^2 T^2/muB^2 + (3/4) muK^2/muB^2 + (1/2) (19 pi^2 T^4/36) / (nB (muB(0-) - muB(inf))) ],
    S = dln u/dln a = 1 + a^2/(a^2 + 2 eta) + a/(2 (1 - a)),
with the three brackets the relative shifts of a from the mu_K^2 T^2 term (nK), the mu_K^4 term (nK)
and the T^4 term (equilibrium muB, hence the Gibbs gap, a^2 ~ gap). A sum of positive smooth
terms, so eps = const is one curve with a continuous tangent. Against u_A4/u_full of the full
EoS (build_A4_validity.py) it is conservative: where eps <= 0.5 the true error is <= 0.29.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORKFLOW = ROOT / "new_paper_calculations/26-10-27/isothermal"
# Same SciPy runtime as All_Plots_new cell 20: the boundary-curve cache key includes the version.
sys.path[:0] = [str(ROOT / "local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64"),
                str(ROOT), str(WORKFLOW), str(WORKFLOW / "highT")]

import numpy as np  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402
from scipy.interpolate import RectBivariateSpline  # noqa: E402
import _iso_common as common  # noqa: E402
import build_boundary_curves  # noqa: E402
from RMFsolver import phase_velocity as pv  # noqa: E402

PI2 = np.pi**2
U = common.PHYSICS["B_one_forth"]**4
GAMMA_UNIT = pv._weak_rate_from_mu_q(1.0)["gamma"]          # gamma = GAMMA_UNIT * mu_q^5
XI = 0.0
GOLD = (np.sqrt(5) - 1) / 2


def nm_spline():
    t = np.load(HERE / "nm_table.npz")
    if np.isnan(t["P"]).any():
        raise RuntimeError("NM table has failed points")
    lnT = np.log(t["T"])
    return (RectBivariateSpline(t["x"], lnT, t["P"], kx=3, ky=3, s=0),
            RectBivariateSpline(t["x"], lnT, t["muB"], kx=3, ky=3, s=0))


def P_A4(mu, muK, T):
    return -U + mu**4/(108*PI2) + mu**2*muK**2/(12*PI2) + mu**2*T**2/6


def muK2(mup, mum, T):
    return (mum - mup)*(mup**2 + 9*PI2*T**2)/(4.5*(2*mup - mum))


def solve(P0, mum, T, iterations=90):
    """Vectorized (A4) interface state; returns dict of arrays (NaN where none)."""
    mu_inf = np.sqrt(-9*PI2*T**2 + np.sqrt(81*PI2**2*T**4 + 108*PI2*(P0 + U)))
    status = np.where(mu_inf >= mum, 1, 0)                 # 1 = stable neutron matter
    lo_mu = 0.5*mum
    mu_of = lambda s: mu_inf - s*(mu_inf - lo_mu)
    f = lambda s: P_A4(mu_of(s), np.sqrt(np.maximum(muK2(mu_of(s), mum, T), 0.0)), T) - P0
    a, b = np.zeros_like(T), np.full_like(T, 1 - 1e-12)
    for _ in range(iterations):
        c, d = b - GOLD*(b - a), a + GOLD*(b - a)
        left = f(c) < f(d)                                  # minimum lies in [a, d]
        a, b = np.where(left, a, c), np.where(left, d, b)
    s_min = 0.5*(a + b)
    status = np.where((status == 0) & (f(s_min) >= 0), 2, status)   # 2 = no interface state (fold)
    lo, hi = np.zeros_like(T), s_min.copy()                        # f(lo) > 0 > f(hi)
    for _ in range(iterations):
        mid = 0.5*(lo + hi)
        positive = f(mid) > 0
        lo, hi = np.where(positive, mid, lo), np.where(positive, hi, mid)
    mup = mu_of(0.5*(lo + hi))
    muK = np.sqrt(np.maximum(muK2(mup, mum, T), 0.0))
    nB = mup**3/(27*PI2) + mup*muK**2/(6*PI2) + mup*T**2/3
    y = (mup**2*muK/(6*PI2))/nB
    status = np.where((status == 0) & ~((y > 0) & (y < 1)), 3, status)  # 3 = a >= 1 (saturated)
    ok = status == 0
    return dict(status=status, ok=ok, mu_inf=mu_inf, muB_0plus=np.where(ok, mup, np.nan),
                muK_0plus=np.where(ok, muK, np.nan), a_0plus=np.where(ok, y, np.nan),
                nB_0plus=np.where(ok, nB, np.nan),
                P_residual=np.where(ok, (P_A4(mup, muK, T) - P0)/(P0 + U), np.nan),
                ceiling_residual=np.where(ok, (mup + y*muK - mum)/mum, np.nan))


def speed(P0, mum, nm, T):
    s = solve(P0, mum, T)
    mup, a = s["muB_0plus"], s["a_0plus"]
    qD = pv._TRANSPORT_QD_COEFF*(mup/3)
    D_K = 1.0/(pv._TRANSPORT_D_PREFACTOR*pv._TRANSPORT_H_CONST*T**(5/3)/qD**(2/3))
    gamma = GAMMA_UNIT*(mup/3)**5
    eta = 81*PI2*T**2/mup**2
    I2 = D_K*gamma*a**2*(a**2 + 2*eta)/4
    lam = nm/s["nB_0plus"]
    s["speed_m_s"] = common.C_M_S*np.sqrt(2*I2/(lam**2*(1 - a)*(1 + XI*a)))
    S = 1 + a**2/(a**2 + 2*eta) + a/(2*(1 - a))
    shift = (3*PI2*T**2/mup**2 + 0.75*s["muK_0plus"]**2/mup**2
             + 0.5*(19*PI2*T**4/36)/(s["nB_0plus"]*(mum - s["mu_inf"])))
    s["speed_error_estimate"] = S*shift
    return s


def validate(splP, splM):
    """Spline vs exact stored PNM states, and dense solver vs build_A4_analytic payload records."""
    report = {}
    for panel in ("highT", "lowT"):
        rec = [r for r in common.load(HERE / f"isothermal-{panel}-analytic-A4.npy")["records"].ravel()
               if r and "P_0minus" in r]
        x, T = (np.array([r[k] for r in rec]) for k in ("x", "T"))
        P0, mum, nm = (np.array([r[k] for r in rec]) for k in ("P_0minus", "muB_0minus", "nB_0minus"))
        Pi, mi = splP.ev(x, np.log(T)), splM.ev(x, np.log(T))
        exact = speed(P0, mum, nm, T)
        interp = speed(Pi, mi, x*common.N0_MEV3, T)
        old_ok = np.array([r["status"] == "accepted" for r in rec])
        old_v = np.array([r["speed_m_s"] for r in rec])
        both = old_ok & exact["ok"]
        report[panel] = dict(
            max_abs_dmu_MeV=float(np.max(np.abs(mi - mum))), max_rel_dP=float(np.max(np.abs(Pi/P0 - 1))),
            status_agreement=float(np.mean(old_ok == exact["ok"])),
            exact_vs_payload_speed_max_rel=float(np.max(np.abs(exact["speed_m_s"][both]/old_v[both] - 1))),
            interp_vs_exact_speed_median_rel=float(np.nanmedian(np.abs(interp["speed_m_s"]/exact["speed_m_s"] - 1))),
            interp_vs_exact_speed_p99_rel=float(np.nanpercentile(np.abs(interp["speed_m_s"]/exact["speed_m_s"] - 1), 99)))
    return report


def white_region_mask(X, T):
    b = build_boundary_curves.load(common.load(WORKFLOW / "highT/isothermal-highT-numerical.npy")["mesh"]["boundaries"])
    inner, outer = np.column_stack(b["inner"]), np.column_stack(b["outer"])
    poly = np.vstack([[inner[0, 0], -1.0], inner, outer[::-1], [outer[0, 0], -1.0]])
    return MplPath(poly).contains_points(np.column_stack([X.ravel(), T.ravel()])).reshape(X.shape)


def dense(splP, splM, x, T):
    X, TT = np.meshgrid(x, T, indexing="ij")
    P0, mum = splP.ev(X, np.log(TT)), splM.ev(X, np.log(TT))
    s = speed(P0, mum, X*common.N0_MEV3, TT)
    inside = white_region_mask(X, TT)
    v = np.where(inside & s["ok"], s["speed_m_s"], np.nan)
    return dict(x=X, T=TT, speed_m_s=v, status=np.where(inside, s["status"], -1),
                a_0plus=np.where(inside & s["ok"], s["a_0plus"], np.nan),
                muB_0plus=np.where(inside & s["ok"], s["muB_0plus"], np.nan),
                speed_error_estimate=np.where(inside & s["ok"], s["speed_error_estimate"], np.nan))


if __name__ == "__main__":
    splP, splM = nm_spline()
    rep = validate(splP, splM)
    for k, v in rep.items():
        print(k, {kk: (f"{vv:.2e}" if isinstance(vv, float) else vv) for kk, vv in v.items()})
    x = np.linspace(1.0, 5.5, 1801)
    grids = dict(linear=dense(splP, splM, x, np.linspace(0.01, 100.0, 1001)),
                 logT=dense(splP, splM, x, np.logspace(-2, 2, 1001)))
    for name, g in grids.items():
        st = g["status"]
        print(name, {lab: int((st == k).sum()) for k, lab in
                     ((-1, "outside"), (0, "front"), (1, "stable"), (2, "fold"), (3, "a>=1"))})
        np.savez_compressed(HERE / f"isothermal-A4-dense-{name}.npz", x=g["x"], T=g["T"],
                            speed_m_s=g["speed_m_s"], muB_0plus=g["muB_0plus"], a_0plus=g["a_0plus"],
                            speed_error_estimate=g["speed_error_estimate"], status=st, xi=XI,
                            note="(A4) analytic speed, Eq. (23) composition, xi=0; NaN outside the "
                                 "white region or where (A4) has no front")
