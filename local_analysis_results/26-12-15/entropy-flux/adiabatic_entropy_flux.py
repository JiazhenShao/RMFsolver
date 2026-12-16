# Entropy flux J_S^x = (E - muB*JB - muK*JK)/T along the nonrelativistic adiabatic slow front.
T_0MINUS_MEV = 10.0
NB_0MINUS_OVER_N0 = 3.5
COLD_TRANSITION_NB_OVER_N0 = 3.0
T_0PLUS_MEV = 0.1
N0_FM3 = 0.16
SCIPY_RUNTIME = "local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64"
import sys, json
from pathlib import Path
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / SCIPY_RUNTIME))
import numpy as np
from RMFsolver import constants, phase_velocity as pv

n0 = N0_FM3 * constants.MeV_fm**3
cold_muB = pv.muB_from_nB_physical(COLD_TRANSITION_NB_OVER_N0 * n0, 0.0)
bag = float((pv.PQM(cold_muB, 0.0, 0.0, 0.0, ms=0.0) - pv.PNM(cold_muB, 0.0))**0.25)
f = pv.solve_front_adiabatic_slow(T_0MINUS_MEV, NB_0MINUS_OVER_N0 * n0, bag, T_0plus=T_0PLUS_MEV,
        return_profile=True, tail_eps=1e-8, n_mesh=300, tol_bvp=1e-5, path_rtol=1e-6)
assert f["success"], f.get("message")
print("bag", bag, "u_0minus m/s", f["velocity_m_s"] if "velocity_m_s" in f else f["u_0minus"]*constants.c if hasattr(constants,'c') else f["u_0minus"])
print("a_0plus", f["a_0plus"], "T_inf", f["T_inf"])
jB = f["jB"]
x, u, h, nB, nK = (np.asarray(f[k]) for k in ("x", "u", "h", "nB", "nK"))
muB, muK, T, jK, GK = (np.asarray(f[k]) for k in ("muB", "muK", "T", "jK", "Gamma_K"))
E = h * u                         # no heat flux in the adiabatic closure
JS = (E - muB * jB - muK * jK) / T
s = (h - muB * nB - muK * nK) / T  # Euler
nuK = jK - nK * u
# upstream neutron matter: JB = JK = jB, so muB*JB + muK*JK = mu_n*jB
h0, n0m, mun0, T0 = (f[k + "_0minus"] for k in ("h", "nB", "muB", "T"))
JS_0minus = (h0 / n0m * jB - mun0 * jB) / T0
s_per_B_0minus = (h0 / n0m - mun0) / T0
print("x units sample", x[:3], x[-1])
print("check E conserved:", np.ptp(E) / E[0], " jB-check:", np.ptp(u * nB) / jB)
print("J_S/jB at 0-:", JS_0minus / jB, "(= s/nB(0-) =", s_per_B_0minus, ")")
print("J_S/jB at 0+:", JS[0] / jB)
print("J_S/jB at inf:", JS[-1] / jB, " s/nB(inf):", s[-1] / nB[-1])
print("h/nB 0-, 0+:", h0 / n0m, h[0] / nB[0])
print("muB(0-)=mu_n:", mun0, " muB(0+)+muK(0+):", muB[0] + muK[0], " g(0+)=muB+a muK:", muB[0] + f["a_0plus"] * muK[0])
# bulk second law
dJS = np.gradient(JS, x)
sigma = muK * GK / T - nuK * np.gradient(muK / T, x)
print("bulk: min dJS/dx / max|dJS/dx|:", dJS.min() / np.abs(dJS).max(), " monotone:", np.all(np.diff(JS) >= -1e-12 * np.abs(JS).max()))
mid = slice(5, -5)
print("bulk: rel diff numerical vs analytic production (median):", np.median(np.abs(dJS[mid] - sigma[mid]) / np.abs(sigma[mid]).max()))
# entropy-current pieces at 0+
print("0+: s u/jB =", s[0] * u[0] / jB, "  -muK nuK/(T jB) =", -muK[0] * nuK[0] / (T[0] * jB))
np.savez(ROOT / "local_analysis_results/26-12-15/entropy-flux/adiabatic_T0plus0p1_entropy.npz",
         x=x, JS_over_jB=JS / jB, s_over_nB=s / nB, T=T, muK=muK, a=nK / nB, JS_0minus_over_jB=JS_0minus / jB)
