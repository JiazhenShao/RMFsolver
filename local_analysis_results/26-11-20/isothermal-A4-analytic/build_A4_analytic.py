"""Isothermal analytical contour payloads with every quark-matter quantity from the
manuscript's second-order EoS, Eq. (A4):

    P = -U + muB^4/(108 pi^2) + muB^2 muK^2/(12 pi^2) + muB^2 T^2/6,
    nB = dP/dmuB,  nK = dP/dmuK,  a = nK/nB.

Per mesh point (x = nB(0-)/n0, T), with the QMC-RMF3 PNM upstream state
(P_0minus, muB_0minus, nB_0minus) taken from the 2026-10-27 analytic payload
(the neutron-matter side is unchanged), solve

    P_A4(muB(0+), muK(0+), T) = P_0minus,
    muB(0-) = muB(0+) + a(0+) muK(0+),

which gives Eq. (23) of Main.tex,

    a^2 = 9 (muB(0-)/muB(0+) - 1) (2 muB(0+)^2 - muB(0+) muB(0-)) / (2 muB(0+)^2 + 18 pi^2 T^2).

Speed (Eq. speed_isothermal), xi = 0 for the stored speed:
    u^2 = 2 I2 / (lambda^2 (1-a)(1+xi a)),   I2 = D_K gamma_K a^2 (a^2 + 2 eta)/4,
    eta = 81 pi^2 T^2/muB(0+)^2,  lambda = nB(0-)/nB_A4(0+),
with leading-Landau D_K and gamma_K at muB(0+) (same helpers as RMFsolver).

Writes payloads with the same mesh/identity as the originals, so the
All_Plots_new comparison cells and _iso_xi.retune work unchanged.
"""
import copy
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
WORKFLOW = ROOT / "new_paper_calculations/26-10-27/isothermal"
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(WORKFLOW))
import _iso_common as common  # noqa: E402
from RMFsolver import phase_velocity as pv  # noqa: E402

PI2 = np.pi**2
U = common.PHYSICS["B_one_forth"]**4
XI_STORED = 0.0


def P_A4(muB, muK, T):
    return -U + muB**4/(108*PI2) + muB**2*muK**2/(12*PI2) + muB**2*T**2/6


def nB_A4(muB, muK, T):
    return muB**3/(27*PI2) + muB*muK**2/(6*PI2) + muB*T**2/3


def nK_A4(muB, muK, T):
    return muB**2*muK/(6*PI2)


def muK2_from_ceiling(mup, mum, T):
    """muK(0+)^2 from muB(0-) = muB(0+) + a muK with a = nK/nB of (A4)."""
    D = mum - mup
    return D*(mup**2 + 9*PI2*T**2)/(4.5*(2*mup - mum))


def bisect(f, lo, hi, n=200):
    flo = f(lo)
    for _ in range(n):
        mid = 0.5*(lo + hi)
        fm = f(mid)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
        if hi - lo < 1e-13*hi:
            break
    return 0.5*(lo + hi)


def solve_point(P0, mum, T):
    """Return dict of the (A4) interface state, or a status string."""
    # Equilibrated (muK = 0) quark matter at the same P, T: muB(inf).
    g = lambda m: P_A4(m, 0.0, T) - P0
    mu_inf = bisect(g, 1.0, 5.0*mum)
    if mu_inf >= mum:
        return "stable_neutron_matter"
    f = lambda m: P_A4(m, np.sqrt(muK2_from_ceiling(m, mum, T)), T) - P0
    # Physical root: largest muB(0+) below muB(inf); scan downward for the first sign change.
    grid = mu_inf - (mu_inf - 0.5*mum)*np.linspace(0.0, 1.0, 4001)[1:-1]**2
    vals = np.array([f(m) for m in grid])
    if not vals[0] > 0:
        return "no_bracket"
    idx = np.nonzero(vals < 0)[0]
    if idx.size == 0:
        return "no_root"
    i = idx[0]
    mup = bisect(f, grid[i], grid[i-1])
    muK = np.sqrt(muK2_from_ceiling(mup, mum, T))
    nB0 = nB_A4(mup, muK, T)
    a = nK_A4(mup, muK, T)/nB0
    a_eq23 = 3*np.sqrt((mum/mup - 1)*(2*mup**2 - mup*mum)/(2*mup**2 + 18*PI2*T**2))
    return dict(muB_0plus=mup, muK_0plus=muK, a_0plus=a, a_eq23=a_eq23, muB_inf=mu_inf,
                nB_0plus=nB0, nB_inf=nB_A4(mu_inf, 0.0, T),
                P_residual=f(mup)/max(abs(P0), U),
                ceiling_residual=(mup + a*muK - mum)/mum)


def evaluate(record):
    T, P0, mum, nm = (float(record[k]) for k in ("T", "P_0minus", "muB_0minus", "nB_0minus"))
    out = dict(method="analytic", x=record["x"], T=T, P_0minus=P0, muB_0minus=mum, nB_0minus=nm,
               accepted=False, status="unresolved", speed_m_s=np.nan, a_0plus=np.nan,
               old_speed_xi0_m_s=np.nan, old_a_0plus=float(record.get("a_0plus", np.nan)),
               eos_approximation="A4_second_order")
    old_lam, old_a, old_I2 = (float(record.get(k, np.nan)) for k in ("lambda_n", "a_0plus", "I2"))
    out["old_speed_xi0_m_s"] = common.C_M_S*np.sqrt(2*old_I2/(old_lam**2*(1 - old_a)))
    state = solve_point(P0, mum, T)
    if isinstance(state, str):
        return dict(out, status=state)
    a = state["a_0plus"]
    if not 0 < a < 1:
        return dict(out, status="composition_ceiling_saturated", **state)
    mup = state["muB_0plus"]
    diffusion = pv._analytic_leading_diffusion(mup, T)
    gamma = pv._weak_rate_from_mu_q(mup/3)["gamma"]
    eta = 81*PI2*T**2/mup**2
    I2 = diffusion["D_K"]*gamma*a**2*(a**2 + 2*eta)/4
    lam = nm/state["nB_0plus"]
    u = np.sqrt(2*I2/(lam**2*(1 - a)*(1 + XI_STORED*a)))
    return dict(out, **state, **diffusion, gamma_K=gamma, eta=eta, I2=I2, lambda_n=lam,
                lambda_n_inf=nm/state["nB_inf"], xi_used=XI_STORED, accepted=True,
                status="accepted", speed_m_s=float(u*common.C_M_S))


def build(panel):
    source = common.load(WORKFLOW / f"{panel}/isothermal-{panel}-analytic.npy")
    payload = copy.deepcopy(source)
    records = np.empty(source["records"].shape, dtype=object)
    for idx, record in np.ndenumerate(source["records"]):
        records[idx] = evaluate(record) if (record and record.get("accepted")) else record
    payload["records"] = records
    payload["status"] = np.vectorize(lambda r: r["status"] if r else "outside_panel", otypes=[object])(records)
    payload["speed_m_s"] = np.vectorize(lambda r: float(r["speed_m_s"]) if r and r.get("accepted") else np.nan,
                                        otypes=[float])(records)
    payload["path"] = str(OUT / f"isothermal-{panel}-analytic-A4.npy")
    payload["a4_note"] = ("Quark side from Eq. (A4) only; a(0+) from Eq. (23); lambda = nB(0-)/nB_A4(0+); "
                          "D_K, gamma_K at muB(0+); stored speed at xi = 0. Upstream PNM state copied from "
                          + str(WORKFLOW / f"{panel}/isothermal-{panel}-analytic.npy"))
    common.atomic_save(payload["path"], payload)
    return payload


def summarize(panel, payload):
    recs = [r for r in payload["records"].ravel() if r and r.get("accepted")]
    st = payload["status"].astype(str)
    print(f"[{panel}] statuses:", {s: int((st == s).sum()) for s in np.unique(st)})
    if not recs:
        return
    get = lambda k: np.array([r[k] for r in recs], dtype=float)
    ratio = get("speed_m_s")/get("old_speed_xi0_m_s")
    print(f"  A4/old speed (xi=0): median {np.median(ratio):.3f}, 5-95% [{np.percentile(ratio, 5):.3f}, "
          f"{np.percentile(ratio, 95):.3f}], min {ratio.min():.3f}, max {ratio.max():.3f}")
    print(f"  a(0+) A4/old: median {np.median(get('a_0plus')/get('old_a_0plus')):.3f}")
    print(f"  Eq.(23) vs nK/nB max rel diff {np.max(np.abs(get('a_eq23')/get('a_0plus') - 1)):.1e}; "
          f"max |P resid| {np.max(np.abs(get('P_residual'))):.1e}; "
          f"max |ceiling resid| {np.max(np.abs(get('ceiling_residual'))):.1e}")
    print(f"  lambda(0+)/lambda(inf) range [{np.min(get('lambda_n')/get('lambda_n_inf')):.4f}, "
          f"{np.max(get('lambda_n')/get('lambda_n_inf')):.4f}]")


if __name__ == "__main__":
    for panel in ("highT", "lowT"):
        summarize(panel, build(panel))
