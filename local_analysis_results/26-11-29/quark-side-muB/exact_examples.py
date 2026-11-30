import warnings, numpy as np
warnings.filterwarnings("ignore")
import RMFsolver.phase_velocity as pv, RMFsolver.RMFparameter as para, RMFsolver.constants as c
hc3 = c.MeV_fm**3; n0 = 0.16 * hc3; PARA = para.paraQMCRMF3

def delta(T, B, nB):
    up = pv._isothermal_upstream_nuclear_state(T, nB, PARA, "PNM")
    eq = pv._slow_isobar_state(up["P_0minus"], 0.0, T, B, 0.0)
    return eq["muB"] - up["muB_0minus"], up, eq

def crit(T, B, lo=0.3, hi=8.0):
    flo = delta(T, B, lo*n0)[0]
    assert flo > 0 > delta(T, B, hi*n0)[0]
    for _ in range(50):
        mid = 0.5*(lo+hi); fm = delta(T, B, mid*n0)[0]
        if fm > 0: lo = mid
        else: hi = mid
    _, up, eq = delta(T, B, 0.5*(lo+hi)*n0)
    return up["muB_0minus"], up["nB_0minus"], eq["nB"]

for T, B in ((70.0, 189.1565957288247), (0.1, 220.0), (0.1, 189.1565957288247)):
    mu_c, nN, nQ = crit(T, B)
    lam = nN / nQ
    print(f"\n=== T = {T} MeV, B^1/4 = {B:.3f} MeV: mu_crit = {mu_c:.3f} MeV, n_crit^NM = {nN/n0:.4f} n0, "
          f"n_crit^QM = {nQ/n0:.4f} n0, lambda_n = {lam:.4f}")
    print(" nB(0-)/n0   muB(0-)   muB(0+)   muB(inf)   muK(0+)   y_K(0+)   muB(0+)-crit  muB(0-)-crit  g-muB(0-)  (2lam-1)*Dm")
    for f in (1.002, 1.01, 1.03, 1.1, 1.2):
        r = pv.analytic_velocity_isothermal_slow(T, f*nN, B)
        if r.get("status") not in (None,) and "muB_0plus" not in r:
            print(f"{f*nN/n0:9.4f}  {r.get('status')}: {r.get('message')}"); continue
        Dm = r["muB_0minus"] - mu_c
        g = r["muB_0plus"] + r["a_0plus"]*r["muK_0plus"]
        print(f"{f*nN/n0:9.4f}  {r['muB_0minus']:9.3f} {r['muB_0plus']:9.3f} {r['muB_inf']:9.3f} {r['muK_0plus']:9.3f} "
              f"{r['a_0plus']:8.4f}   {r['muB_0plus']-mu_c:+10.3f}   {Dm:+10.3f}   {g-r['muB_0minus']:+.1e}   {(2*lam-1)*Dm:+9.3f}  [{r.get('status')}]")
