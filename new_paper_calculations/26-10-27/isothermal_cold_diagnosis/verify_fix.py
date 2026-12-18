"""Post-fix verification: 35-state map with initial_guess_mode='auto' against the
pre-fix default map, and tolerance independence at representative cold states."""
import os, sys, json, time, warnings
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64")
warnings.simplefilter("ignore")
import numpy as np
from RMFsolver import phase_velocity as pv, constants as const
n0 = 1229360.5098323745; B14 = 189.1565957288247; c = const.c_km * 1e3
before = json.load(open(os.path.join(HERE, "failure_map.json")))
rows = []
for old in before:
    T, x = old["T"], old["nB"]
    t = time.perf_counter()
    r = pv.solve_front_isothermal_slow(T, x * n0, B14, initial_guess_mode="auto", interface_closure="gibbs")
    dt = time.perf_counter() - t
    u = r["u_0minus"] * c if r["success"] else np.nan
    agree = abs(u / old["u"] - 1) if old["ok"] and r["success"] else np.nan
    rows.append(dict(T=T, nB=x, ok_before=old["ok"], ok=bool(r["success"]), u=u, method=r["solution_method"],
                     used=r.get("initial_guess_used"), nodes=r.get("bvp_nodes"), t=dt, rel_vs_default=agree,
                     closure=r.get("closure_error_max"), conservation=max(r.get("conservation_errors", {"x": np.nan}).values())))
    print(f"T={T:6g} nB={x:4}: before={old['ok']!s:5} now={r['success']!s:5} {r['solution_method']:11s} "
          f"init={r.get('initial_guess_used')!s:8s} u={u:10.6g} nodes={r.get('bvp_nodes')!s:6s} {dt:5.1f}s "
          f"rel_vs_default={agree:.1e}", flush=True)
print(f"\nconverged {sum(r['ok'] for r in rows)}/{len(rows)}; max |rel| vs default where both converge: "
      f"{np.nanmax([r['rel_vs_default'] for r in rows]):.2e}; max time {max(r['t'] for r in rows):.1f}s", flush=True)
json.dump(rows, open(os.path.join(HERE, "verify_fix_map.json"), "w"), indent=1, default=float)

print("\nIndependence (auto mode):", flush=True)
for T, x in ((0.01, 3.05), (0.01, 3.5), (0.01, 4.8), (0.1, 3.5)):
    base = pv.solve_front_isothermal_slow(T, x * n0, B14, initial_guess_mode="auto", interface_closure="gibbs")
    for changed in (dict(n_mesh=600), dict(tol_bvp=2e-5), dict(tail_eps=1e-9), dict(path_rtol=2e-7),
                    dict(kappa_factor=2.0)):
        r = pv.solve_front_isothermal_slow(T, x * n0, B14, initial_guess_mode="auto", interface_closure="gibbs", **changed)
        rel = abs(r["jB"] / base["jB"] - 1) if r["success"] and base["success"] else np.nan
        print(f"  T={T} nB={x} {changed}: ok={r['success']} {r['solution_method']} rel change {rel:.1e}", flush=True)
