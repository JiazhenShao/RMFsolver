import os, sys
import time, warnings
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64")
sys.path.insert(0, HERE)
warnings.simplefilter("ignore")
import numpy as np
from RMFsolver import phase_velocity as pv, constants as const
from cold_iso import path_for, direct_derivs, n0, B14, T, c

def run(x, **kw):
    t = time.perf_counter()
    an = pv.analytic_velocity_isothermal_slow(T, x * n0, B14, xi=-0.85, interface_closure="gibbs")
    r = pv.solve_front_isothermal_slow(T, x * n0, B14, jB_guess=an["jB"], interface_closure="gibbs", **kw)
    u = r['u_0minus'] * c if r["success"] else np.nan
    return r, u, time.perf_counter() - t

# (A) Correct the tail derivative in the cached path, keep everything else default.
for x in (3.05, 3.5, 4.8):
    r, _, _ = run(x)
    p = path_for(r)
    gd, _ = direct_derivs(p)
    old = p.drate_dr
    p.drate_dr = gd
    r2, u2, dt = run(x)
    p.drate_dr = old
    print(f"(A) nB={x}: corrected drate_dr -> success={r2['success']} u={u2:.4g} ({dt:.1f}s) {r2['message'][:60]}")

# (B) Resolve the inner layer: much finer initial mesh, default derivative.
for x in (3.05, 3.5):
    for n_mesh, max_nodes in ((3000, 200000), (30000, 400000)):
        r, u, dt = run(x, n_mesh=n_mesh, max_nodes=max_nodes)
        print(f"(B) nB={x} n_mesh={n_mesh}: success={r['success']} u={u:.4g} ({dt:.1f}s) {r['message'][:60]}")
