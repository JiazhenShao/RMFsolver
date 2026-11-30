"""Smooth validity measure for the dashed (A4) isothermal contours.

ratio = u_A4 / u_full at the same upstream state (x = nB(0-)/n0, T), where both use the
identical analytic recipe (Gibbs ceiling muB(0-) = muB(0+) + a muK(0+), pressure match,
lambda = nB(0-)/nB(0+), leading-Landau D_K and gamma_K at muB(0+), cubic closed I2, xi = 0)
and differ only in the quark EoS: Eq. (A4) versus the full massless EoS of RMFsolver.
|ratio - 1| is the speed error caused by truncating the EoS; it captures the mu_K^2 T^2 and
T^4 terms at high T and the 1 - a failure near the udd limit in one smooth function, so its
level set (the dotted bound) has a continuous tangent.

Computed on a (x, log T) grid (full-EoS roots in parallel). The figure uses the smooth
speed_error_estimate of build_A4_dense.py (a symmetric |ratio - 1| bound has two branches,
ratio = 1 -/+ t, that meet in a corner); this script is its cross-check.
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SCIPY_RUNTIME = ROOT / "local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64"
sys.path[:0] = [str(SCIPY_RUNTIME), str(ROOT), str(HERE)]

import numpy as np  # noqa: E402

X = np.linspace(1.0, 5.5, 361)
LOG10T = np.linspace(-2.0, 2.0, 241)
B = 189.1565957288247
C_M_S = 299792458.0


def _init():
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = "1"
    sys.path[:0] = [str(SCIPY_RUNTIME), str(ROOT), str(HERE)]
    import warnings
    warnings.filterwarnings("ignore")


def full_speed(args):
    """Full-EoS analytic speed [m/s] (NaN if no interior front), same recipe as the (A4) one."""
    P0, mum, nm, T = args
    from RMFsolver import phase_velocity as pv
    try:
        if pv._slow_isobar_state(P0, 0.0, T, B, 0.0)["muB"] >= mum:
            return np.nan
        c = pv._solve_a_0plus_max(mum, P0, T, B)
        if c["status"] != "interior":
            return np.nan
        a, muB, muK = float(c["a_0plus_max"]), float(c["muB_0plus"]), float(c["muK_0plus"])
        nB0 = pv._slow_quark_state(muB, muK, T, B, 0.0)["nB"]
        D_K = pv._analytic_leading_diffusion(muB, T)["D_K"]
        gamma = pv._weak_rate_from_mu_q(muB / 3)["gamma"]
        eta = 81 * np.pi**2 * T**2 / muB**2
        I2 = D_K * gamma * a**2 * (a**2 + 2 * eta) / 4
        lam = nm / nB0
        return float(C_M_S * np.sqrt(2 * I2 / (lam**2 * (1 - a))))
    except Exception:
        return np.nan


def main(workers=10):
    import build_A4_dense as dense
    splP, splM = dense.nm_spline()
    Xg, Tg = np.meshgrid(X, 10**LOG10T, indexing="ij")
    inside = dense.white_region_mask(Xg, Tg)
    P0, mum = splP.ev(Xg, np.log(Tg)), splM.ev(Xg, np.log(Tg))
    nm = Xg * dense.common.N0_MEV3
    u_a4 = dense.speed(P0, mum, nm, Tg)["speed_m_s"]
    todo = np.flatnonzero(inside.ravel() & np.isfinite(u_a4.ravel()))
    start = time.time()
    items = [(float(P0.flat[i]), float(mum.flat[i]), float(nm.flat[i]), float(Tg.flat[i])) for i in todo]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_init) as pool:
        values = list(pool.map(full_speed, items, chunksize=64))
    u_full = np.full(Xg.size, np.nan)
    u_full[todo] = values
    u_full = u_full.reshape(Xg.shape)
    ratio = u_a4 / u_full
    print(f"{len(items)} full-EoS points in {time.time() - start:.0f} s; "
          f"full-EoS failures {int(np.isnan(u_full.ravel()[todo]).sum())}")
    np.savez_compressed(HERE / "isothermal-A4-validity-coarse.npz", x=Xg, T=Tg, u_A4=u_a4, u_full=u_full,
                        ratio=ratio)

    est = dense.speed(P0, mum, nm, Tg)["speed_error_estimate"]
    finite = np.isfinite(ratio) & np.isfinite(est)
    for t in (0.2, 0.5):
        inside_est = finite & (est <= t)
        print(f"eps <= {t}: true |u_A4/u_full - 1| max {np.max(np.abs(ratio[inside_est] - 1)):.2f}, "
              f"p95 {np.percentile(np.abs(ratio[inside_est] - 1), 95):.2f}")

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
