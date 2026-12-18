"""Hypothesis test: the cold failure is the initial guess. Build an advection-free
profile r_xx = Gamma(r) on the solver's own EOS path (first integral, no BVP),
pass it through the public continuation_guess input, change nothing else."""
import sys, time, warnings
sys.path.insert(0, "local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64")
warnings.simplefilter("ignore")
import numpy as np
from RMFsolver import phase_velocity as pv, constants as const
n0 = 1229360.5098323745; B14 = 189.1565957288247; T = 0.01; c = const.c_km * 1e3
nm = const.MeV_fm * 1e-6

def layer_profile(x_n0):
    an = pv.analytic_velocity_isothermal_slow(T, x_n0 * n0, B14, xi=-0.85, interface_closure="gibbs")
    r0 = pv.solve_front_isothermal_slow(T, x_n0 * n0, B14, jB_guess=an["jB"], interface_closure="gibbs")   # fails; gives endpoints
    p = pv._slow_front_path("isothermal", float(r0["P_0minus"]), float(r0["h_0minus"] / r0["nB_0minus"]),
                            T, B14, 0.0, float(r0["a_0plus"]), None, 1e-6)
    F = p.rate.antiderivative()
    G = lambda z: F(z) - F(0)
    cs = np.sqrt(2 * p.r_scale * G(1))
    a_m, a_inf, a_p = r0["a_0minus"], p.inf["a"], p.interface["a"]
    jB = cs / (a_m - a_p)                       # advection-free flux consistent with J_K(0+)
    z = np.geomspace(1e-16, 1, 4000)
    integrand = p.r_scale / np.sqrt(2 * p.r_scale * G(z))
    xz = np.concatenate([np.cumsum((0.5 * (integrand[1:] + integrand[:-1]) * np.diff(z))[::-1])[::-1], [0.]])
    A, B = jB * p.da_dr, p.drate_dr
    lam = (-A + np.sqrt(A * A + 4 * B)) / 2
    return an, p, jB, lam, z, xz, a_m, a_inf

for x_n0 in (3.05, 3.5, 4.8):
    an, p, jB, lam, z, xz, a_m, a_inf = layer_profile(x_n0)
    s_of = lambda xx: -np.expm1(-lam * xx)
    zc = 2 * np.pi * T / p.interface["muK"]          # linear-rate crossover
    print(f"\nnB={x_n0} n0, T={T} MeV: advection-free jB guess -> {jB/r0n if (r0n:=x_n0*n0) else 0:.3e} = {jB/(x_n0*n0)*c:.4g} m/s "
          f"(analytic {an['velocity_m_s']:.4g})", flush=True)
    print(f"  tail length 1/lambda = {1/lam*nm:.4g} nm", flush=True)
    for frac in (0.5, 0.1, 1e-2, zc, 1e-6):
        xx = np.interp(frac, z, xz)
        print(f"  r/r(0+) = {frac:8.2e}{' (linear crossover)' if frac == zc else '':19s}: x = {xx*nm:10.4g} nm, s = {s_of(xx):.3e}", flush=True)
    default = pv._thermal_compact_mesh(300, 1e-8)
    xh = np.interp(0.5, z, xz)
    print(f"  default 300-node mesh: {np.sum(default < s_of(xh))} node(s) inside the half-point; first interval {default[1]:.2e}", flush=True)
    # continuation guess on a fine s grid clustered at the interface
    s = np.unique(np.concatenate([[0.], np.geomspace(1e-12, 0.5, 6000), np.linspace(0.5, 1 - 1e-8, 2000)]))
    xs = -np.log1p(-s) / lam
    zg = np.interp(-xs, -xz, z)
    beyond = xs > xz[0]
    zg[beyond] = z[0] * np.exp(-lam * (xs[beyond] - xz[0]))
    jK = jB * p.fraction(zg) + np.sqrt(2 * p.r_scale * np.maximum(p.rate.antiderivative()(zg) - p.rate.antiderivative()(0), 0))
    guess = dict(model="slow_front_v1", closure="isothermal", ms=0.0, s=s, r_fraction=zg,
                 current_excess_fraction=(jK - jB * a_inf) / (jB * (a_m - a_inf)), jB=jB)
    for n_mesh in (300, 3000):
        t = time.perf_counter()
        r = pv.solve_front_isothermal_slow(T, x_n0 * n0, B14, continuation_guess=guess,
                                           n_mesh=n_mesh, max_nodes=400000, return_profile=True, interface_closure="gibbs")
        dt = time.perf_counter() - t
        u = r["u_0minus"] * c if r["success"] else np.nan
        print(f"  layer guess, n_mesh={n_mesh}: success={r['success']} u={u:.6g} m/s nodes={len(r['s_coord']) if r['success'] else '-'} "
              f"({dt:.1f}s) {r['message'][:60]}", flush=True)
        if r["success"]:
            break
