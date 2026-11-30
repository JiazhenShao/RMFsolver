"""Near-threshold isothermal ceiling: exact EOS vs MGA (9/2) vs corrected 9(1-lambda_n).

Y^2 / (c_s^2 dn/n_c) is 4.5 in MGA's formula and 9(1-lambda_n) in the corrected one.
"""
import json, sys, time
import numpy as np
from RMFsolver import phase_velocity as pv, RMFparameter as para, SQMsolver as sq

B14 = 189.1566
n0 = para.paraQMCRMF3[-3]

def nm(nB, T):
    return pv._validated_pnm_state_from_nB(nB, T)

def qm_mu_eq(P, T):
    muB, muK = pv._solve_interface_0plus_from_local_a_and_Pi(1e-10, P, 0.0, B14, T)
    return muB

def resid(nB, T):
    s = nm(nB, T)
    return s['muB_0minus'] - qm_mu_eq(s['P_0minus'], T), s

def ncrit(T, lo=1.5, hi=4.0):
    flo, _ = resid(lo*n0, T); fhi, _ = resid(hi*n0, T)
    assert flo < 0 < fhi, (T, flo, fhi)
    for _ in range(45):
        mid = 0.5*(lo+hi)
        f, _ = resid(mid*n0, T)
        if f < 0: lo = mid
        else: hi = mid
    return 0.5*(lo+hi)*n0

out = {}
Ts = [float(x) for x in sys.argv[1:]] or [0.1, 1.0, 3.0, 10.0, 30.0]
dns = np.logspace(-5, -1, 9)
for T in Ts:
    t0 = time.time()
    nc = ncrit(T)
    sc = nm(nc, T)
    h = 1e-4*nc
    a, b = nm(nc-h, T), nm(nc+h, T)
    cs2 = (b['P_0minus']-a['P_0minus'])/(b['e_0minus']-a['e_0minus'])
    muQ = qm_mu_eq(sc['P_0minus'], T)
    nQ = sq._quark_uds_state(muQ, 0.0, T)['nB'] if 'nB' in sq._quark_uds_state(muQ, 0.0, T) else None
    rows = []
    for d in dns:
        s = nm(nc*(1+d), T)
        r = pv._solve_a_0plus_max(s['muB_0minus'], s['P_0minus'], T, B14)
        Y = r['a_0plus_max']
        nplus = None
        rows.append(dict(dn=float(d), Y=float(Y), status=r['status'],
                         muB_0plus=float(r['muB_0plus']), muK_0plus=float(r['muK_0plus'])))
    out[T] = dict(ncrit_over_n0=nc/n0, cs2=cs2, muB_crit=sc['muB_0minus'], muQ=muQ,
                  nQ=nQ, nN=sc['nB_0minus'], rows=rows)
    print(T, nc/n0, cs2, nQ and sc['nB_0minus']/nQ, f"{time.time()-t0:.0f}s", flush=True)
json.dump(out, open(__file__.replace('scan.py', 'scan.json'), 'w'), indent=1, default=str)
