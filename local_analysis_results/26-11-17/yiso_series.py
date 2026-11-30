"""Next-order series for Y_K^iso in mu_K (free massless uds quarks, neutral, no electrons).
Units: mu_B(inf) = 1, t = T/mu_B(inf). Everything is polynomial, so truncate instead of sp.series."""
import sympy as sp
k, t, q, d = sp.symbols('k t q d')
pi = sp.pi
def trunc(expr, var, order):
    p = sp.Poly(sp.expand(expr), var)
    return sum(c*var**m[0] for m, c in zip(p.monoms(), p.coeffs()) if m[0] <= order)
n = lambda m: m**3/pi**2 + m*t**2
P = lambda m: m**4/(4*pi**2) + m**2*t**2/2
muB = 1 + d
mu_u, mu_d, mu_s = muB/3 - 2*q/3, muB/3 + k/2 + q/3, muB/3 - k/2 + q/3
# neutrality to O(k^4): q = q2 k^2 + q4 k^4 (d is itself O(k^2))
d2, d4, q2, q4 = sp.symbols('d2 d4 q2 q4')
D = d2*k**2 + d4*k**4; Q = q2*k**2 + q4*k**4
neut = trunc((2*n(mu_u) - n(mu_d) - n(mu_s)).subs({q: Q, d: D}), k, 4)
Ptot = trunc((P(mu_u) + P(mu_d) + P(mu_s)).subs({q: Q, d: D}), k, 4)
P0 = (3*P(sp.Rational(1, 3)))
sol = sp.solve([neut.coeff(k, 2), (Ptot - P0).coeff(k, 2)], [q2, d2], dict=True)[0]
sol = {s_: sp.factor(v) for s_, v in sol.items()}
eq4 = [sp.expand(e.subs(sol)) for e in (neut.coeff(k, 4), (Ptot - P0).coeff(k, 4))]
sol4 = sp.linsolve(eq4, [q4, d4]); (q4v, d4v), = sol4
sol.update({q4: sp.factor(q4v), d4: sp.factor(d4v)})
print("solved neutrality/isobar", flush=True)
# densities along the isobar
nK = trunc(((n(mu_d) - n(mu_s))/2).subs({q: Q, d: D}).subs(sol), k, 3)
nB = trunc(((n(mu_u) + n(mu_d) + n(mu_s))/3).subs({q: Q, d: D}).subs(sol), k, 2)
nK1, nK3, nB0, nB2 = nK.coeff(k, 1), nK.coeff(k, 3), nB.coeff(k, 0), nB.coeff(k, 2)
a1 = sp.cancel(nK1/nB0); a3 = sp.cancel(nK3/nB0 - nK1*nB2/nB0**2)    # y = a1 k + a3 k^3
dmu = trunc(D.subs(sol) + (a1*k + a3*k**3)*k, k, 4)                      # mu_avg(0+) - mu_B(inf)
Y = sp.Symbol('Y')
dmuY = trunc(sp.expand(dmu.subs(k, Y/a1 - a3*Y**3/a1**4)), Y, 4)
b2 = sp.factor(sp.cancel(dmuY.coeff(Y, 2))); b4 = sp.factor(sp.cancel(dmuY.coeff(Y, 4)))
print("a1 =", sp.factor(a1)); print("a3 =", sp.factor(a3))
print("b2 =", b2); print("b4 =", b4); print("b4/b2 =", sp.factor(sp.cancel(b4/b2)))
print("b4/b2 at t=0:", sp.nsimplify(sp.cancel((b4/b2).subs(t, 0))))
