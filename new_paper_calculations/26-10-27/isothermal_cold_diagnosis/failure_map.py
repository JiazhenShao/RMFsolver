"""Default solve_front_isothermal_slow over T x nB: outcome, failure mode, scale ratio."""
import os, sys
import time, warnings, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64")
warnings.simplefilter("ignore")
import numpy as np
from RMFsolver import phase_velocity as pv, constants as const
n0 = 1229360.5098323745; B14 = 189.1565957288247; c = const.c_km * 1e3
rows = []
for T in (10., 3., 1., 0.3, 0.1, 0.03, 0.01):
    for x in (3.05, 3.2, 3.5, 4.0, 4.8):
        t = time.perf_counter()
        an = pv.analytic_velocity_isothermal_slow(T, x * n0, B14, xi=-0.85, interface_closure="gibbs")
        if not an["success"] or not an.get("front_exists"):
            print(f"T={T:6g} nB={x}: analytic status {an['status']}", flush=True)
            continue
        r = pv.solve_front_isothermal_slow(T, x * n0, B14, jB_guess=an["jB"], interface_closure="gibbs")
        dt = time.perf_counter() - t
        muK0 = r.get("muK_0plus", np.nan)
        ratio = muK0 * np.sqrt(3) / (2 * np.pi * T)
        u = r["u_0minus"] * c if r["success"] else np.nan
        print(f"T={T:6g} nB={x}: ok={r['success']!s:5} u={u:9.4g} an={an['velocity_m_s']:9.4g} a0+={an['a_0plus']:.3f} "
              f"muK0+={muK0:7.2f} scale_ratio={ratio:9.3g} t={dt:5.1f}s | {r['message'][:55]}", flush=True)
        rows.append(dict(T=T, nB=x, ok=bool(r["success"]), u=u, u_an=an["velocity_m_s"], ratio=ratio,
                         msg=r["message"], t=dt, nodes=r.get("bvp_nodes", None)))
json.dump(rows, open(os.path.join(HERE, "failure_map.json"), "w"), indent=1, default=str)
