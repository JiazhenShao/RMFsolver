"""Prototype of the proposed fix, without editing the solver: replace the module's
_thermal_compact_mesh (inside this process only) by the default mesh plus log-spaced
nodes around the predicted layer, and pass the advection-free layer profile as the guess."""
import os, sys, time, warnings
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64")
warnings.simplefilter("ignore")
import numpy as np
from RMFsolver import phase_velocity as pv, constants as const
n0 = 1229360.5098323745; B14 = 189.1565957288247; c = const.c_km * 1e3
original_mesh = pv._thermal_compact_mesh

def layer_setup(T, x_n0):
    an = pv.analytic_velocity_isothermal_slow(T, x_n0 * n0, B14, xi=-0.85, interface_closure="gibbs")
    p = pv._slow_front_path("isothermal", float(an["P_0minus"]), float(an["h_0minus"] / an["nB_0minus"]),
                            T, B14, 0.0, float(an["a_0plus"]), None, 1e-6)
    F = p.rate.antiderivative(); G = lambda z: np.maximum(F(z) - F(0), 0)
    a_m, a_inf, a_p = 1.0, p.inf["a"], p.interface["a"]          # PNM upstream
    jB = np.sqrt(2 * p.r_scale * G(1)) / (a_m - a_p)
    z = np.geomspace(1e-16, 1, 4000)
    f = p.r_scale / np.sqrt(2 * p.r_scale * G(z))
    xz = np.concatenate([np.cumsum((0.5 * (f[1:] + f[:-1]) * np.diff(z))[::-1])[::-1], [0.]])
    A, B = jB * p.da_dr, p.drate_dr
    lam = (-A + np.sqrt(A * A + 4 * B)) / 2
    s_half = -np.expm1(-lam * np.interp(0.5, z, xz))
    s = np.unique(np.concatenate([[0.], np.geomspace(1e-14, 0.5, 8000), np.linspace(0.5, 1 - 1e-8, 2000)]))
    xs = -np.log1p(-s) / lam
    zg = np.interp(-xs, -xz, z)
    far = xs > xz[0]
    zg[far] = z[0] * np.exp(-lam * (xs[far] - xz[0]))
    jK = jB * p.fraction(zg) + np.sqrt(2 * p.r_scale * G(zg))
    guess = dict(model="slow_front_v1", closure="isothermal", ms=0.0, s=s, r_fraction=zg,
                 current_excess_fraction=(jK - jB * a_inf) / (jB * (a_m - a_inf)), jB=jB)
    return an, s_half, guess

def layer_mesh(s_half, per_decade=40):
    def mesh(n_mesh, tail_eps):
        base = original_mesh(n_mesh, tail_eps)
        lo, hi = 1e-3 * s_half, max(30 * s_half, 1e-2)
        extra = np.geomspace(lo, hi, int(per_decade * np.log10(hi / lo)) + 1)
        return np.unique(np.concatenate([base, extra[extra < base[-1]]]))
    return mesh

cases = [(0.01, 3.05), (0.01, 3.5), (0.01, 4.0), (0.01, 4.8), (3.0, 4.8), (0.1, 3.5), (1.0, 4.8)]
for T, x_n0 in cases:
    an, s_half, guess = layer_setup(T, x_n0)
    pv._thermal_compact_mesh = layer_mesh(s_half)
    t = time.perf_counter()
    try:
        r = pv.solve_front_isothermal_slow(T, x_n0 * n0, B14, continuation_guess=guess, max_nodes=400000, interface_closure="gibbs")
    finally:
        pv._thermal_compact_mesh = original_mesh
    dt = time.perf_counter() - t
    u = r["u_0minus"] * c if r["success"] else np.nan
    print(f"T={T:5g} nB={x_n0}: s_half={s_half:.2e} success={r['success']} u={u:.6g} m/s "
          f"(analytic {an['velocity_m_s']:.4g}) nodes={r.get('bvp_nodes', '-')} {dt:.1f}s {r['message'][:50]}", flush=True)
