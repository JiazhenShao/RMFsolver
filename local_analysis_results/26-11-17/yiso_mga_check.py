"""Test MGA's Y_K^iso form against the exact massless EOS, with mu+ = muB(0+) or muB(inf)."""
import numpy as np, importlib.util
spec = importlib.util.spec_from_file_location("cmp", "local_analysis_results/26-11-17/yiso_compare_plot.py")
src = open(spec.origin).read().split("curves = {")[0]
ns = {}; exec(src, ns)
state, bisect, MU = ns["state"], ns["bisect"], ns["MU_INF"]; pi = np.pi
def mga(mm, mp, T, pref):          # pref*(mm/mp-1)*(2mp^2 - mp*mm + 3pi^2T^2)/(mp^2+9pi^2T^2)
    return np.sqrt(pref*(mm/mp-1)*(2*mp**2 - mp*mm + 3*pi**2*T**2)/(mp**2 + 9*pi**2*T**2))
def d13(mm, mp, T, pref=9):
    return np.sqrt(pref*(mm/mp-1)*(mp**2 + 3*pi**2*T**2)/(mp**2 + 9*pi**2*T**2))
for T in (1.0, 30.0, 60.0):
    Peq = state(MU, 0.0, T)[0]
    for yt in (0.3, 0.6, 0.9, 0.99):
        def at(muK):
            muB = bisect(lambda m: state(m, muK, T)[0] - Peq, 500, 1600)
            _, nB, nK, _ = state(muB, muK, T); return muB, nK/nB
        muK = bisect(lambda k: at(k)[1] - yt, 1e-6, 800)
        mu0p, y = at(muK); mum = mu0p + y*muK
        e = lambda v: f"{v/y-1:+.3f}"
        print(f"T={T:3.0f} Y={y:.2f} | mu+=muB(0+): MGA9 {e(mga(mum,mu0p,T,9))} MGA9/2 {e(mga(mum,mu0p,T,4.5))} D13(9/2) {e(d13(mum,mu0p,T,4.5))}"
              f" | mu+=muB(inf): MGA9 {e(mga(mum,MU,T,9))} D13 {e(d13(mum,MU,T))}")
