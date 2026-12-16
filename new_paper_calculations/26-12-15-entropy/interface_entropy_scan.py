"""Interface second law J_S(0-) <= J_S(0+) over the adiabatic contour domain.

For each upstream (nB(0-), T(0-)) on the adiabat (fixed P, h/nB):
  JS_minus = s/nB(0-) = (h/nB - mu_n)/T(0-)             [per unit baryon flux]
  JS_plus(state) = (h/nB - muB - muK)/T                  [J_K(0+) = j_B]
Reports JS_plus at the plotted T(0+) and the largest admissible interface
(muK, a, T) where JS_plus = JS_minus (saturation), plus s/nB(inf).
Usage: python interface_entropy_scan.py [--workers N] [--n-nb 46] [--n-t 26] [--out FILE]
"""
# Tunable scan parameters
T_0PLUS_MEV = 0.1
NB_RANGE_N0 = (1.0, 5.5)
T_RANGE_MEV = (0.0, 125.0)
N0_FM3 = 0.16
COLD_TRANSITION_NB_OVER_N0 = 3.0
BVP_AT_SATURATION = True
BVP_TIMEOUT_S = 240

import argparse, os, signal, sys, json, time, multiprocessing as mp
from pathlib import Path
here = Path(__file__).resolve().parent
root = here.parents[1]
sys.path.insert(0, str(root))
rt = root / "local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64"
if sys.platform == "darwin" and rt.is_dir():
    sys.path.insert(0, str(rt))
import numpy as np
from scipy.optimize import brentq
from RMFsolver import constants, phase_velocity as pv

n0 = N0_FM3 * constants.MeV_fm**3
_cold = pv.muB_from_nB_physical(COLD_TRANSITION_NB_OVER_N0 * n0, 0.0)
BAG = float((pv.PQM(_cold, 0.0, 0.0, 0.0, ms=0.0) - pv.PNM(_cold, 0.0))**0.25)


class Path_(pv._SlowFrontPath):
    def _tabulate(self):  # interface/equilibrium states only; no diffusion table
        pass


def js_plus(st):
    return (st["h"] / st["nB"] - st["muB"] - st["muK"]) / st["T"]


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def bvp_speed(T, nB, a):
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(BVP_TIMEOUT_S)
    try:
        f = pv.solve_front_adiabatic_slow(T, nB, BAG, a_0plus=a)
        ok = bool(f["success"])
        return ("ok" if ok else "failed: " + str(f.get("status"))), float(f.get("u_0minus", np.nan))
    except _Timeout:
        return "timeout", np.nan
    except Exception as exc:
        return f"error: {type(exc).__name__}", np.nan
    finally:
        signal.alarm(0)


def point(args):
    nB_n0, T0 = args
    out = dict(nB_n0=nB_n0, T_0minus=T0, status="ok")
    try:
        up = pv._isothermal_upstream_nuclear_state(T0, nB_n0 * n0, pv.para.paraQMCRMF3, "PNM")
        P, h, nB, mun = up["P_0minus"], up["h_0minus"], nB_n0 * n0, up["muB_0minus"]
        out["s_per_B_0minus"] = (h / nB - mun) / T0 if T0 > 0 else 0.0
        path = Path_("adiabatic", P, h / nB, T0, BAG, 0.0, None, T_0PLUS_MEV, 1e-6)
        inf, itf = path.inf, path.interface
        out.update(T_inf=inf["T"], s_per_B_inf=js_plus(inf), a_0plus=itf["a"],
                   muK_0plus=itf["muK"], JS_0plus=js_plus(itf),
                   affinity=mun - itf["muB"] - itf["muK"])
        target = out["s_per_B_0minus"]
        out["global_ok"] = bool(out["s_per_B_inf"] >= target)
        out["interface_ok_at_T0plus"] = bool(out["JS_0plus"] >= target)
        if out["global_ok"]:
            g = lambda k: js_plus(path.at_imbalance(k)) - target
            hi = itf["muK"]
            if g(hi) >= 0:
                k = hi
            else:
                lo = min(1e-6, 1e-6 * hi)
                k = brentq(g, lo, hi, xtol=1e-12, rtol=1e-12)
            st = path.at_imbalance(k)
            out.update(muK_sat=k, a_sat=st["a"], T_sat=st["T"],
                       affinity_sat=mun - st["muB"] - st["muK"])
            if BVP_AT_SATURATION and st["a"] < 1:
                out["bvp_status"], u = bvp_speed(T0, nB, st["a"])
                out["u_sat_m_s"] = u * constants.c / 100 if np.isfinite(u) and out["bvp_status"] == "ok" else np.nan
    except Exception as exc:
        out["status"] = f"{type(exc).__name__}: {exc}"
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(os.environ.get("RCOMP_CPUS", "1")))
    ap.add_argument("--n-nb", type=int, default=46)
    ap.add_argument("--n-t", type=int, default=26)
    ap.add_argument("--points", type=str, default=None, help="nb:T,nb:T for spot checks")
    ap.add_argument("--out", default="interface_entropy_scan.json")
    a = ap.parse_args()
    if a.points:
        grid = [tuple(map(float, s.split(":"))) for s in a.points.split(",")]
    else:
        nbs = np.linspace(*NB_RANGE_N0, a.n_nb)
        Ts = np.linspace(*T_RANGE_MEV, a.n_t); Ts[0] = 0.5  # T(0-)=0 has s/nB = 0
        grid = [(float(x), float(t)) for t in Ts for x in nbs]
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers) as pool:
        res = []
        for i, r in enumerate(pool.imap_unordered(point, grid, chunksize=1)):
            res.append(r)
            if i % 50 == 0:
                print(f"{i+1}/{len(grid)} {time.time()-t0:.0f}s", flush=True)
    json.dump(dict(bag=BAG, T_0plus=T_0PLUS_MEV, results=res), open(a.out, "w"), indent=1)
    print("done", len(res), f"{time.time()-t0:.0f}s")
