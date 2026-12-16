# Entropy flux and production on the isothermal slow front, and the affinity-ceiling closure.
T_MEV = 10.0
NB_0MINUS_OVER_N0 = 3.0
N0_FM3 = 0.16
COLD_TRANSITION_NB_OVER_N0 = 3.0
import sys
from pathlib import Path
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64"))
import numpy as np
from scipy.optimize import brentq
from RMFsolver import constants, phase_velocity as pv
n0 = N0_FM3 * constants.MeV_fm**3
cold = pv.muB_from_nB_physical(COLD_TRANSITION_NB_OVER_N0 * n0, 0.0)
bag = float((pv.PQM(cold, 0, 0, 0, ms=0.0) - pv.PNM(cold, 0.0))**0.25)
C = constants.c / 100
nB0 = NB_0MINUS_OVER_N0 * n0

def run(**kw):
    f = pv.solve_front_isothermal_slow(T_MEV, nB0, bag, return_profile=True, initial_guess_mode="auto", **kw)
    assert f["success"], f.get("message")
    return f

def entropy(f, label):
    jB, T = f["jB"], T_MEV
    x, u, h, nB, nK, muB, muK, jK, GK = (np.asarray(f[k]) for k in ("x","u","h","nB","nK","muB","muK","jK","Gamma_K"))
    E = h[-1] * u[-1]                     # q(inf) = 0, E conserved (q = E - h u inside)
    JS = (E - muB * jB - muK * jK) / T
    nuK = jK - nK * u
    sigma = (muK * GK - nuK * np.gradient(muK, x)) / T
    mun = f["muB_0minus"]
    JS0 = (E - mun * jB) / T
    print(f"--- {label}: a(0+)={f['a_0plus']:.5f}  u(0-)={f['u_0minus']*C:.4f} m/s")
    print(f"  interface: JS/jB 0- = {JS0/jB:.5f}, 0+ = {JS[0]/jB:.5f}, jump = {(JS[0]-JS0)/jB:+.5f}"
          f"  [= (mu_n - muB - muK)/T = {(mun-muB[0]-muK[0])/T:+.5f}]")
    print(f"  bulk: min sigma/max sigma = {sigma.min()/sigma.max():.2e}, JS monotone: {np.all(np.diff(JS) >= -1e-12*abs(JS).max())},"
          f" numeric vs analytic dJS/dx (rel, median) = {np.median(np.abs(np.gradient(JS, x)[5:-5]-sigma[5:-5]))/sigma.max():.1e}")
    print(f"  JS/jB(inf) = {JS[-1]/jB:.5f}  s/nB(inf) = {(h[-1]-muB[-1]*nB[-1]-muK[-1]*nK[-1])/T/nB[-1]:.5f}")
    print(f"  isobar: max |P/P0-1| = {np.ptp(np.asarray(f['P']))/f['P'][0]:.1e}, dmuK/dx * dnK/dx >= 0 everywhere: {np.all(np.gradient(muK,x)*np.gradient(nK,x) >= -1e-30)}")

g = run(a_0plus=np.nan)                     # current closure: g(0+) = g(0-)
entropy(g, "g-matching ceiling (current)")
P0, mun = g["P_0minus"], g["muB_0minus"]
aff = lambda k: (lambda s: s["muB"] + s["muK"] - mun)(pv._slow_isobar_state(P0, k, T_MEV, bag, 0.0))
k = brentq(aff, 1e-8, g["muK_0plus"], xtol=1e-12)
a_aff = pv._slow_isobar_state(P0, k, T_MEV, bag, 0.0)["a"]
f = run(a_0plus=a_aff)
entropy(f, "affinity ceiling mu_n = muB + muK (zero interface production)")
