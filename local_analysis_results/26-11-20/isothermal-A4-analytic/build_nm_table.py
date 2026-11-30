"""QMC-RMF3 PNM upstream state P(x, T), muB(x, T) on a tensor grid, for spline interpolation
of the dense (A4) analytical speed. Same helper as the contour payloads."""
import os, sys, time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "nm_table.npz"
N0 = 1229360.5098323745
X = np.round(np.arange(1.0, 5.5001, 0.05), 10)
T = np.unique(np.concatenate([np.logspace(-2, 1, 31), np.arange(10.0, 100.001, 2.5)]))


def _init():
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = "1"
    sys.path.insert(0, str(ROOT))
    import warnings; warnings.filterwarnings("ignore")


def solve(args):
    x, t = args
    from RMFsolver import phase_velocity as pv, RMFparameter as para
    try:
        s = pv._isothermal_upstream_nuclear_state(t, x*N0, para.paraQMCRMF3, "PNM")
        return float(s["P_0minus"]), float(s["muB_0minus"])
    except Exception:
        return np.nan, np.nan


if __name__ == "__main__":
    items = [(x, t) for x in X for t in T]
    start = time.time()
    with ProcessPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv) > 1 else 8,
                             mp_context=multiprocessing.get_context("spawn"), initializer=_init) as pool:
        out = np.array(list(pool.map(solve, items, chunksize=8)))
    P, mu = out[:, 0].reshape(len(X), len(T)), out[:, 1].reshape(len(X), len(T))
    np.savez(OUT, x=X, T=T, P=P, muB=mu, N0=N0)
    print(f"{len(items)} solves in {time.time()-start:.0f} s; failures {int(np.isnan(P).sum())}")
