import os, sys
import time, warnings
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64")
sys.path.insert(0, HERE)
warnings.simplefilter("ignore")
import numpy as np
from RMFsolver import phase_velocity as pv
from cold_iso import path_for, direct_derivs, n0, B14, T, c
x = 3.05
an = pv.analytic_velocity_isothermal_slow(T, x * n0, B14, xi=-0.85, interface_closure="gibbs")
kw = dict(jB_guess=an["jB"], n_mesh=3000, max_nodes=200000, return_profile=True, interface_closure="gibbs")
base = pv.solve_front_isothermal_slow(T, x * n0, B14, **kw)
p = path_for(base)
gd, _ = direct_derivs(p)
old = p.drate_dr
results = {"table (+0.5%)": base}
for label, value in (("direct", gd), ("2x direct (like the 99% error)", 2 * gd)):
    p.drate_dr = value
    results[label] = pv.solve_front_isothermal_slow(T, x * n0, B14, **kw)
p.drate_dr = old
for label, r in results.items():
    print(f"{label:32s} success={r['success']} u={r['u_0minus']*c if r['success'] else np.nan:.6g} m/s", flush=True)
r = base
a, s = np.asarray(r["a"]), np.asarray(r["s_coord"])
half = s[np.argmax(a - r["a_inf"] < 0.5 * (a[0] - r["a_inf"]))]
print(f"a falls to half its interface excess at s = {half:.2e}; default first mesh interval = 3.4e-4; nodes used = {len(s)}")
