"""Quark mean free path 3*D_K (manuscript eq:LTE_condition) vs the conversion-layer width and the tail length."""
import os, sys, json, warnings
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64")
warnings.simplefilter("ignore")
import numpy as np
from RMFsolver import phase_velocity as pv, constants as const
n0 = 1229360.5098323745; B14 = 189.1565957288247; nm = const.MeV_fm * 1e-6
rows = json.load(open(os.path.join(HERE, "failure_map.json")))
for row in rows:
    T, x = row["T"], row["nB"]
    an = pv.analytic_velocity_isothermal_slow(T, x * n0, B14, xi=-0.85, interface_closure="gibbs")
    p = pv._slow_front_path("isothermal", float(an["P_0minus"]), float(an["h_0minus"] / an["nB_0minus"]),
                            T, B14, 0.0, float(an["a_0plus"]), None, 1e-6)
    F = p.rate.antiderivative(); G = lambda z: F(z) - F(0)
    jB = np.sqrt(2 * p.r_scale * G(1)) / (1 - p.interface["a"])
    z = np.geomspace(1e-16, 1, 4000)
    f = p.r_scale / np.sqrt(2 * p.r_scale * G(z))
    xz = np.concatenate([np.cumsum((0.5 * (f[1:] + f[:-1]) * np.diff(z))[::-1])[::-1], [0.]])
    A, B = jB * p.da_dr, p.drate_dr
    lam = (-A + np.sqrt(A * A + 4 * B)) / 2
    x_half = np.interp(0.5, z, xz)
    # mean free path at both ends of the layer (isothermal: D_K varies only through muB)
    mfp = [3 / pv._microphysics_from_quark_state_energy(st["muB"], T)["invD"] for st in (p.interface, p.inf)]
    print(f"T={T:6g} nB={x:4}: solver ok={row['ok']!s:5} mfp={mfp[0]*nm:9.3g} nm  layer={x_half*nm:9.3g} nm  "
          f"tail={1/lam*nm:9.3g} nm  mfp/layer={mfp[0]/x_half:8.3g}  mfp/tail={mfp[0]*lam:8.2g}  "
          f"(mfp varies {abs(mfp[1]/mfp[0]-1):.1%} across layer)", flush=True)
