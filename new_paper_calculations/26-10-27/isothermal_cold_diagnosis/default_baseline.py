"""Exact default-mode outputs at reference states; rerun after the fix and compare bit for bit."""
import os, sys, json, warnings
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64")
warnings.simplefilter("ignore")
import numpy as np
from RMFsolver import phase_velocity as pv
n0 = 1229360.5098323745; B14 = 189.1565957288247
cases = {
    "iso_T10_3.5": lambda: pv.solve_front_isothermal_slow(10.0, 3.5 * n0, B14, return_profile=True, interface_closure="gibbs"),
    "iso_T0.03_3.05": lambda: pv.solve_front_isothermal_slow(0.03, 3.05 * n0, B14, return_profile=True, interface_closure="gibbs"),
    "iso_test_state": lambda: pv.solve_front_isothermal_slow(10.0, 3 * 0.16 * 197.32696**3, 180.0, a_0plus=0.6,
                                                             n_mesh=120, return_profile=True),
    "adi_example_profile": lambda: pv.solve_front_adiabatic_slow(0.1, 3.5 * n0, B14, T_0plus=0.1,
                                                                 jB_guess=None, return_profile=True),
    "adi_T50_3.5_rtol5e-7": lambda: pv.solve_front_adiabatic_slow(50.0, 3.5 * n0, B14, T_0plus=0.1,
                                                                  path_rtol=5e-7, return_profile=True),
}
out = {}
for name, run in cases.items():
    r = run()
    out[name] = dict(success=bool(r["success"]), message=r["message"],
                     jB=float(r.get("jB", np.nan)).hex(), nodes=r.get("bvp_nodes"),
                     a_sum=float(np.sum(r["a"])).hex() if r["success"] else None)
    print(name, r["success"], r.get("jB"), r.get("bvp_nodes"), flush=True)
target = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "default_baseline_before.json")
json.dump(out, open(target, "w"), indent=1)
