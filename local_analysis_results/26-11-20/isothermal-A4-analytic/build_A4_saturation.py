"""(A4) saturation line a(0+) = 1 for the isothermal comparison figures (2026-11-23).

build_A4_dense.py stores a(0+) only where (A4) has a front (status 0), so the line where the
(A4) composition reaches a = 1 cannot be contoured from it. This repeats the same root search
(build_A4_dense.solve) on the same grids but keeps a(0+) unmasked wherever the interface state
exists (status 0 or 3: a < 1 or a >= 1), so a = 1 is a smooth contour. NaN outside the white
region, where (A4) has no interface state (fold, status 2), or where neutron matter is stable.
"""
import numpy as np
from build_A4_dense import GOLD, HERE, PI2, U, P_A4, muK2, nm_spline, solve, white_region_mask


def unmasked_a(P0, mum, T, iterations=90):
    status = solve(P0, mum, T, iterations)["status"]
    mu_inf = np.sqrt(-9*PI2*T**2 + np.sqrt(81*PI2**2*T**4 + 108*PI2*(P0 + U)))
    lo_mu = 0.5*mum
    mu_of = lambda s: mu_inf - s*(mu_inf - lo_mu)
    f = lambda s: P_A4(mu_of(s), np.sqrt(np.maximum(muK2(mu_of(s), mum, T), 0.0)), T) - P0
    a, b = np.zeros_like(T), np.full_like(T, 1 - 1e-12)
    for _ in range(iterations):
        c, d = b - GOLD*(b - a), a + GOLD*(b - a)
        left = f(c) < f(d)
        a, b = np.where(left, a, c), np.where(left, d, b)
    lo, hi = np.zeros_like(T), 0.5*(a + b)
    for _ in range(iterations):
        mid = 0.5*(lo + hi)
        positive = f(mid) > 0
        lo, hi = np.where(positive, mid, lo), np.where(positive, hi, mid)
    mup = mu_of(0.5*(lo + hi))
    muK = np.sqrt(np.maximum(muK2(mup, mum, T), 0.0))
    nB = mup**3/(27*PI2) + mup*muK**2/(6*PI2) + mup*T**2/3
    return status, (mup**2*muK/(6*PI2))/nB


if __name__ == "__main__":
    splP, splM = nm_spline()
    x = np.linspace(1.0, 5.5, 1801)
    for name, T in (("linear", np.linspace(0.01, 100.0, 1001)), ("logT", np.logspace(-2, 2, 1001))):
        X, TT = np.meshgrid(x, T, indexing="ij")
        P0, mum = splP.ev(X, np.log(TT)), splM.ev(X, np.log(TT))
        status, a = unmasked_a(P0, mum, TT)
        keep = np.isin(status, (0, 3)) & white_region_mask(X, TT)
        a = np.where(keep, a, np.nan)
        stored = np.load(HERE / f"isothermal-A4-dense-{name}.npz")["a_0plus"]
        both = np.isfinite(stored)
        assert np.max(np.abs(a[both] - stored[both])) < 1e-9, "must reproduce build_A4_dense a(0+)"
        assert np.all(a[keep & (status == 3)] >= 1) and np.all(a[keep & (status == 0)] < 1)
        print(name, "a>=1 points:", int((keep & (status == 3)).sum()), "max |da| vs stored:",
              float(np.max(np.abs(a[both] - stored[both]))))
        np.savez_compressed(HERE / f"isothermal-A4-saturation-{name}.npz", x=X, T=TT, a_0plus_unmasked=a,
                            note="(A4) a(0+) incl. a >= 1, xi-independent; contour at 1 = analytical A = 1 line")
