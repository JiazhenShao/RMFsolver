"""solve_bvp iteration log for failing cold states, and the rate spline near equilibrium."""
import sys, io, contextlib, warnings
sys.path.insert(0, "local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64")
warnings.simplefilter("ignore")
import numpy as np
from RMFsolver import phase_velocity as pv
n0 = 1229360.5098323745; B14 = 189.1565957288247; T = 0.01
for x in (3.05, 3.5):
    an = pv.analytic_velocity_isothermal_slow(T, x * n0, B14, xi=-0.85, interface_closure="gibbs")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = pv.solve_front_isothermal_slow(T, x * n0, B14, jB_guess=an["jB"], verb=True, interface_closure="gibbs")
    print(f"===== nB={x} n0, T={T}: {r['message']}")
    lines = [l for l in buf.getvalue().splitlines() if l.strip()]
    print("\n".join(lines[:40]))
    # Rate spline between equilibrium and the first table nodes
    p = pv._slow_front_path("isothermal", float(r["P_0minus"]), float(r["h_0minus"] / r["nB_0minus"]),
                            T, B14, 0.0, float(r["a_0plus"]), None, 1e-6)
    z_nodes = p.rate.x
    print(f"table: {len(z_nodes)} nodes; first z nodes {z_nodes[:4]}")
    print(f"linear (muK < 2 pi T) region ends near muK/muK0 = {2*np.pi*T/p.interface['muK']:.2e}")
    zs = np.concatenate([np.geomspace(1e-9, z_nodes[1], 12), [0.5 * (z_nodes[1] + z_nodes[2])]])
    for z in zs:
        w = float(p.coordinate(np.array([z]))[0])
        st = p.point(w)
        exact = pv._exact_kaon_transport_rate(st["muB"], st["muK"], T)["Gamma_K"]
        print(f"  z={z:9.3e} muK={st['muK']:9.3e} MeV  spline/exact = {float(p.rate(z))/exact:12.5g}  "
              f"spline slope sign {np.sign(float(p.rate(z, 1))):+.0f}")
