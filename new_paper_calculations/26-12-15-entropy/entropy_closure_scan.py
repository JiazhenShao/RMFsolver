"""Adiabatic front speed with the interface fixed by entropy-flux continuity.

Fourth interface condition: J_S^x(0+) = J_S^x(0-), i.e. per unit baryon flux
  (h/nB - muB - muK)/T |_{0+} = (h/nB - mu_n)/T |_{0-} = s/nB(0-),
using conserved P, h/nB, jB and J_K(0+) = jB. The 0+ state is the point on the
fixed-(P, h/nB) quark adiabat, marched outward from equilibrium (muK = 0),
where J_S/jB falls to s/nB(0-). Outcomes per upstream (nB(0-), T(0-)):
  no_endpoint      cold equilibrated quark matter has h/nB >= upstream (no adiabat)
  nm_stable        s/nB(inf) < s/nB(0-): no admissible front at all
  direct           the adiabat reaches a = 1 (udd) with J_S >= target
  front            a(0+) in (0, 1); speed from solve_front_adiabatic_slow(a_0plus=...)
Usage: python entropy_closure_scan.py [--workers N] [--n-nb 91] [--n-t 51] [--points nb:T,...]
"""
# Tunable scan parameters
NB_RANGE_N0 = (1.0, 5.5)
T_RANGE_MEV = (0.0, 125.0)
T_FLOOR_MEV = 0.5
N0_FM3 = 0.16
COLD_TRANSITION_NB_OVER_N0 = 3.0
MUK_STEP_MEV = 2.0
BVP_TIMEOUT_S = 240
BVP_ATTEMPTS = (dict(), dict(n_mesh=600, tol_bvp=1e-5), dict(n_mesh=1200, tol_bvp=1e-4, kappa_factor=2.0))

import argparse, os, signal, sys, json, time, multiprocessing as mp
from pathlib import Path
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
rt = root / "local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64"
if sys.platform == "darwin" and rt.is_dir():
    sys.path.insert(0, str(rt))
import numpy as np
from scipy.optimize import brentq, root as mroot
from RMFsolver import constants, phase_velocity as pv

n0 = N0_FM3 * constants.MeV_fm**3
_cold = pv.muB_from_nB_physical(COLD_TRANSITION_NB_OVER_N0 * n0, 0.0)
BAG = float((pv.PQM(_cold, 0.0, 0.0, 0.0, ms=0.0) - pv.PNM(_cold, 0.0))**0.25)
C_M_S = constants.c / 100


class Adiabat:
    """Massless quark states at fixed P and h/nB, continued in muK."""
    def __init__(self, P, h_over_nB):
        self.P, self.hn, self.scale = P, h_over_nB, max(abs(P), BAG**4)
        self.nB_target = 4 * (P + BAG**4) / h_over_nB     # exact massless identity

    def eqs(self, v, muK):
        muB, T = np.exp(np.clip(v, -30, 20))
        st = pv._slow_quark_state(muB, muK, T, BAG, 0.0)
        return [(st["P"] - self.P) / self.scale, self.nB_target / st["nB"] - 1]

    def state(self, muK, guess):
        sol = mroot(self.eqs, np.log(guess), args=(muK,), tol=1e-12)
        if np.max(np.abs(self.eqs(sol.x, muK))) > 1e-10:
            raise RuntimeError(f"adiabat solve failed at muK={muK}")
        muB, T = np.exp(sol.x)
        return pv._slow_quark_state(muB, muK, T, BAG, 0.0)


def js(st):
    return (st["h"] / st["nB"] - st["muB"] - st["muK"]) / st["T"]


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def bvp_speed(T, nB, a):
    last = "none"
    for opts in BVP_ATTEMPTS:
        signal.signal(signal.SIGALRM, _alarm); signal.alarm(BVP_TIMEOUT_S)
        try:
            f = pv.solve_front_adiabatic_slow(T, nB, BAG, a_0plus=a, **opts)
            if f["success"] and np.isfinite(f.get("bvp_max_rms_residual", 0.0)):
                return "ok", f["u_0minus"] * C_M_S, f["T_0plus"], opts
            last = "failed: " + str(f.get("status"))
        except _Timeout:
            last = "timeout"
        except Exception as exc:
            last = f"error: {type(exc).__name__}: {exc}"
        finally:
            signal.alarm(0)
    return last, np.nan, np.nan, None


def interface(nB_n0, T0):
    up = pv._isothermal_upstream_nuclear_state(T0, nB_n0 * n0, pv.para.paraQMCRMF3, "PNM")
    nB = nB_n0 * n0
    hn = up["h_0minus"] / nB
    out = dict(nB_n0=nB_n0, T_0minus=T0, s_per_B_0minus=(hn - up["muB_0minus"]) / T0,
               h_over_nB=hn, mu_n=up["muB_0minus"])
    ad = Adiabat(up["P_0minus"], hn)
    cold = pv._slow_isobar_state(up["P_0minus"], 0.0, 0.0, BAG, 0.0)
    if cold["h"] / cold["nB"] >= hn:
        out["outcome"] = "no_endpoint"; return out, up
    g = lambda T: pv._slow_isobar_state(up["P_0minus"], 0.0, T, BAG, 0.0)["nB"] / ad.nB_target - 1
    hi = 2.0
    while g(hi) > 0:
        hi *= 1.5
    T_inf = brentq(g, 1e-9, hi, xtol=1e-12, rtol=1e-13)
    inf = pv._slow_isobar_state(up["P_0minus"], 0.0, T_inf, BAG, 0.0)
    target = out["s_per_B_0minus"]
    out.update(T_inf=T_inf, s_per_B_inf=js(inf))
    if js(inf) < target:
        out["outcome"] = "nm_stable"; return out, up
    prev, k = inf, 0.0
    while True:
        k_new = k + MUK_STEP_MEV
        try:
            st = ad.state(k_new, (prev["muB"], prev["T"]))
        except RuntimeError:
            st = None
        if st is None or st["T"] < 1e-4:            # adiabat ends at T = 0 with J_S -> -inf
            lo_k, lo = k, prev
            f = lambda kk: js(ad.state(kk, (lo["muB"], lo["T"]))) - target
            hi_k = k_new
            while True:                               # shrink to a solvable upper end
                try:
                    if f(hi_k) < 0:
                        break
                except RuntimeError:
                    pass
                hi_k = 0.5 * (lo_k + hi_k)
                if hi_k - lo_k < 1e-9:
                    raise RuntimeError("cannot bracket saturation near T = 0")
            break
        if st["a"] >= 1:
            fa = lambda kk: ad.state(kk, (prev["muB"], prev["T"]))["a"] - 1
            k1 = brentq(fa, k, k_new, xtol=1e-10)
            s1 = ad.state(k1, (prev["muB"], prev["T"]))
            if js(s1) >= target:
                out.update(outcome="direct", T_udd=s1["T"], JS_udd=js(s1)); return out, up
            lo_k, lo, hi_k = k, prev, k1
            break
        if js(st) < target:
            lo_k, lo, hi_k = k, prev, k_new
            break
        prev, k = st, k_new
    f = lambda kk: js(ad.state(kk, (lo["muB"], lo["T"]))) - target
    ks = brentq(f, lo_k, hi_k, xtol=1e-12, rtol=1e-13)
    sat = ad.state(ks, (lo["muB"], lo["T"]))
    out.update(outcome="front", muK_0plus=ks, a_0plus=sat["a"], T_0plus=sat["T"],
               muB_0plus=sat["muB"], affinity=up["muB_0minus"] - sat["muB"] - ks)
    return out, up


def point(args):
    nB_n0, T0 = args
    try:
        out, up = interface(nB_n0, T0)
        if out["outcome"] == "front":
            st, u, T0p, opts = bvp_speed(T0, nB_n0 * n0, out["a_0plus"])
            out.update(bvp_status=st, u_m_s=u, bvp_opts=opts, bvp_T_0plus=T0p)
    except Exception as exc:
        out = dict(nB_n0=nB_n0, T_0minus=T0, outcome="error", message=f"{type(exc).__name__}: {exc}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(os.environ.get("RCOMP_CPUS", "1")))
    ap.add_argument("--n-nb", type=int, default=91)
    ap.add_argument("--n-t", type=int, default=51)
    ap.add_argument("--points", default=None)
    ap.add_argument("--out", default="entropy_closure_scan.json")
    a = ap.parse_args()
    if a.points:
        grid = [tuple(map(float, s.split(":"))) for s in a.points.split(",")]
    else:
        Ts = np.linspace(*T_RANGE_MEV, a.n_t); Ts[0] = T_FLOOR_MEV
        grid = [(float(x), float(t)) for t in Ts for x in np.linspace(*NB_RANGE_N0, a.n_nb)]
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers) as pool:
        res = []
        for i, r in enumerate(pool.imap_unordered(point, grid, chunksize=1)):
            res.append(r)
            if i % 200 == 0:
                print(f"{i+1}/{len(grid)} {time.time()-t0:.0f}s", flush=True)
    json.dump(dict(bag=BAG, closure="entropy_flux_continuity", results=res), open(a.out, "w"), indent=1, default=str)
    print("done", len(res), f"{time.time()-t0:.0f}s")
