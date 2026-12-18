"""Prototype: backward shooting from the downstream equilibrium along the decaying eigenvector.
Integrating x -> 0 from the tail follows the unique decaying solution (off-manifold errors decay
in reverse x). One scalar root in jB enforces J_K(0+) = jB*a(0-). Advection is included exactly.
The shooting profile then seeds solve_bvp on a layer-clustered mesh for the solver's own acceptance checks."""
import os, sys, time, warnings
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64")
sys.path.insert(0, HERE)
warnings.simplefilter("ignore")
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from RMFsolver import phase_velocity as pv, constants as const
from cold_iso import direct_derivs
import cold_iso
n0 = 1229360.5098323745; B14 = 189.1565957288247; c = const.c_km * 1e3
original_mesh = pv._thermal_compact_mesh

def setup(T, x_n0):
    an = pv.analytic_velocity_isothermal_slow(T, x_n0 * n0, B14, xi=-0.85, interface_closure="gibbs")
    p = pv._slow_front_path("isothermal", float(an["P_0minus"]), float(an["h_0minus"] / an["nB_0minus"]),
                            T, B14, 0.0, float(an["a_0plus"]), None, 1e-6)
    return an, p

def shoot(p, T, jB, gd, ad, dense=False):
    """Integrate in y = -x from the tail; return mismatch J_K(0+)/(jB*a(0-)) - 1 (PNM a(0-)=1)."""
    a_inf, rs = p.inf["a"], p.r_scale
    A, B = jB * ad, gd
    lam = 2 * B / (np.sqrt(A * A + 4 * B) + A)
    z0 = 1e-10
    J0 = (jB * ad + lam) * z0 * rs                     # excess current on the decaying eigenvector
    Jscale = jB * (1 - a_inf)
    def rhs(y, v):
        z = min(max(v[0], 0.0), 1.0)
        return [-(jB * (float(p.fraction(z)) - a_inf) - v[1] * Jscale) / rs, float(p.rate(z)) / Jscale]
    hit = lambda y, v: v[0] - 1.0
    hit.terminal, hit.direction = True, 1
    stall = lambda y, v: v[0] - 0.5 * z0               # fell back toward equilibrium: flux too large
    stall.terminal, stall.direction = True, -1
    sol = solve_ivp(rhs, (0, 200 / lam), [z0, J0 / Jscale], method="LSODA", events=(hit, stall),
                    rtol=1e-10, atol=[1e-14, 1e-14], dense_output=dense)
    if sol.t_events[0].size:
        return sol.y_events[0][0][1] * Jscale / jB - 1.0, sol, lam
    return (np.inf if sol.t_events[1].size else -np.inf), sol, lam

def solve_case(T, x_n0):
    an, p = setup(T, x_n0)
    cold_iso.T = T
    gd, ad = direct_derivs(p)
    f = lambda lj: shoot(p, T, np.exp(lj), gd, ad)[0]
    grid = np.log(an["jB"]) + np.linspace(np.log(0.2), np.log(3), 25)
    vals = [f(g) for g in grid]
    k = next((i for i in range(len(grid) - 1) if np.sign(vals[i]) != np.sign(vals[i + 1])
              and np.isfinite(vals[i]) | np.isfinite(vals[i + 1])), None)
    if k is None:
        return an, p, None, vals
    lj = brentq(lambda g: np.clip(f(g), -1e3, 1e3), grid[k], grid[k + 1], xtol=1e-12)
    return an, p, np.exp(lj), vals

for T, x_n0 in [(0.01, 3.05), (0.01, 3.5), (0.01, 4.0), (0.01, 4.8), (0.1, 3.5), (1.0, 4.8)]:
    t = time.perf_counter()
    an, p, jB, vals = solve_case(T, x_n0)
    if jB is None:
        print(f"T={T} nB={x_n0}: no bracket; mismatch signs {np.sign(vals)}", flush=True)
        continue
    u_shoot = jB / (x_n0 * n0) * c
    t_shoot = time.perf_counter() - t
    # Polish with the solver: shooting profile as guess, mesh clustered at the layer.
    cold_iso.T = T
    gd, ad = direct_derivs(p)
    _, sol, _ = shoot(p, T, jB, gd, ad, dense=True)
    Y = sol.t_events[0][0]
    yy = np.concatenate([np.linspace(0, Y, 20001)])
    zz, JJ = sol.sol(yy)
    xx = Y - yy                                          # physical x from the interface
    A = jB * p.da_dr; lam_t = 2 * p.drate_dr / (np.sqrt(A * A + 4 * p.drate_dr) + A)   # solver's mapping
    s_prof = -np.expm1(-lam_t * xx)
    order = np.argsort(s_prof)
    s_prof, zz, JJ = s_prof[order], np.clip(zz[order], 0, 1), JJ[order]
    s_half = np.interp(0.5, zz[::-1], s_prof[::-1])
    s = np.unique(np.concatenate([s_prof, [0.], np.linspace(s_prof[-1], 1 - 1e-8, 400)[1:]]))
    zg = np.interp(s, s_prof, zz)
    Jg = np.interp(s, s_prof, JJ)
    far = s > s_prof[-1]
    zg[far] = zz[-1] * ((1 - s[far]) / (1 - s_prof[-1]))
    Jg[far] = JJ[-1] * ((1 - s[far]) / (1 - s_prof[-1]))
    guess = dict(model="slow_front_v1", closure="isothermal", ms=0.0, s=s, r_fraction=zg,
                 current_excess_fraction=Jg, jB=jB)
    def mesh(n_mesh, tail_eps, s_half=s_half):
        base = original_mesh(n_mesh, tail_eps)
        lo, hi = 1e-3 * s_half, max(30 * s_half, 1e-2)
        extra = np.geomspace(lo, hi, int(40 * np.log10(hi / lo)) + 1)
        return np.unique(np.concatenate([base, extra[extra < base[-1]]]))
    pv._thermal_compact_mesh = mesh
    t = time.perf_counter()
    try:
        r = pv.solve_front_isothermal_slow(T, x_n0 * n0, B14, continuation_guess=guess, max_nodes=400000, interface_closure="gibbs")
    finally:
        pv._thermal_compact_mesh = original_mesh
    u_bvp = r["u_0minus"] * c if r["success"] else np.nan
    print(f"T={T} nB={x_n0}: shooting u={u_shoot:.6g} m/s ({t_shoot:.1f}s); analytic {an['velocity_m_s']:.4g}; "
          f"BVP polish success={r['success']} u={u_bvp:.6g} nodes={r.get('bvp_nodes','-')} "
          f"({time.perf_counter()-t:.1f}s) {r['message'][:45]}", flush=True)
