---
summary: The second law across the flavor-conserving interface is the affinity mu_n >= mu_u + 2 mu_d; it caps a(0+) at 0.0064 and the T drop at 3.14 MeV (3n0, 10 MeV), and the code's isothermal ceiling violates it by 33 MeV/baryon.
status: open-question
updated: 2026-12-18
tags: [physics, closure, entropy, interface, bound]
---

# Second law across the deconfinement interface

Question (2026-10-20): the entanglement entropy of quarks bound in a neutron is "released" at deconfinement. Where does it go, and does that bound the temperature drop across $x=0$?
Not yet signed off by the user. The isothermal consequence below challenges the existing ceiling in [[isothermal-maximum-speed]].

## Where the entropy goes

No fixed amount of entanglement entropy is released.
Each confined quark's color state is maximally mixed ($\ln3$), but the deconfined medium is also a global color singlet, so each quark's color stays maximally mixed there too.
Cold neutron matter and cold quark matter are both pure ground states with zero thermodynamic entropy.
What deconfinement releases is free energy, the affinity of $n\to u+2d$.
Thermalization (Kaufman 2016; ETH) turns it into thermal entropy at the conserved energy.
At $3n_0$ and $T(0^-)=10$ MeV, the whole front (interface plus weak layer) produces only $s/n_B(\infty)-s/n_B(0^-)=0.5123-0.2656=0.247$ per baryon, which is below $\ln3=1.099$.
The Kharzeev–Levin "entanglement becomes Boltzmann entropy" picture (DIS, $S=\ln xG$) concerns a hard probe with abundant energy; it does not carry over to a slow, energy-limited front.

## The inequality

The first-order entropy current gives, to leading order in $u$, $T\,J_s=E-\sum_a\mu_aJ_a$, using total fluxes, so the result is frame-independent and includes any heat flux.
The interface conserves the baryon flux $j$, the $K$ flux (neutrons carry $K=1$ per baryon, so $J_K=j$) and the energy flux $E$. The second law $J_s(0^+)\ge J_s(0^-)$ then reads

$$
\frac{h/n_B-\mu_B(0^+)-\mu_K(0^+)}{T(0^+)}\;\ge\;\frac{h/n_B-\mu_n(0^-)}{T(0^-)}=\frac{s}{n_B}(0^-),
$$

with $\mu_B+\mu_K=\mu_u+2\mu_d$.
The left side equals $s/n_B(0^+)-\mu_K(1-a)/T(0^+)$. The second term is the entropy carried by the strangeness diffusion current $j(1-a)$.
Dropping it, i.e. requiring only $s(0^+)\ge s(0^-)$, gives a much weaker bound.

⚠ **Why not just $s/n_B(0^+)\ge s/n_B(0^-)$, i.e. $(h/n_B-\mu_B-a\mu_K)/T$?** That form was proposed on 2026-10-20 because $0^+$ carries strangeness. That strangeness is already counted: it is $a$, and it lowers $\mu_u+2\mu_d$. The extra $-\mu_K(1-a)/T$ is the entropy flux of the diffusion current that delivered it.
Wolfram, steady slow layer with conserved $j$, $E$, $P$, and $(n_Ku+\nu_K)'=-\Gamma_K$:

$$
(su)'=\frac{\mu_K(\Gamma_K+\nu_K')}{T},\qquad
\Big(su-\frac{\mu_K\nu_K}{T}\Big)'=\frac{\mu_K\Gamma_K}{T}-\nu_K\Big(\frac{\mu_K}{T}\Big)'\ge0 .
$$

Only the second current has a sign-definite divergence.
Using $su$ at the interface would count the free energy $\mu_K(1-a)$ of $d\to s$ twice: once at the interface and once in the bulk weak source.
The $s$-only bound is correct only if the strangeness is made inside the microscopic layer ($\nu_K(0^+)=0$), which contradicts the model's K-current matching. The two forms agree at $a(0^+)=0$ and $a(0^+)=1$.

⚠ If $T(0^+)=T(0^-)$, the condition reduces to the interface affinity $\mu_n(0^-)\ge\mu_u(0^+)+2\mu_d(0^+)$. It is **not** the bulk Gibbs balance $\mu_n=\mu_B+a\mu_K$.

## Energy-conserving front: bound on the temperature drop

The state at $0^+$ lies on the conserved $(P,h/n_B)$ trajectory. In the quadratic EOS (Wolfram-verified), with $x=a/A$, the left side is $\sqrt2\pi(A-x)/\sqrt{1-x^2}$ and $s/n_B(\infty)=\sqrt2\pi A$, so

$$
1-\frac{a(0^+)}{A^2}\;\ge\;\frac{s/n_B(0^-)}{s/n_B(\infty)}\sqrt{1-\frac{a(0^+)^2}{A^2}} .
$$

Exact EOS, $3n_0$, $T(0^-)=10$ MeV, $A=0.1152$:

| bound | $a(0^+)$ max | $T(0^+)$ min | max drop $T(0^-)-T(0^+)$ |
|---|---|---|---|
| affinity (correct) | 0.006407 (quadratic: 0.006406) | 6.857 MeV | 3.143 MeV |
| thermal $s$ only (naive) | 0.0985 | 3.56 MeV | 6.44 MeV |

Energy conservation alone gives $T(0^+)\le T(\infty)=6.868$ MeV, so the interface drop is pinned to $3.132\le\Delta T\le3.143$ MeV.
The interface must be nearly strange-equilibrated ($a(0^+)\lesssim A^2$), so the formal maximization of $a(0^+)$ toward $A$ in [[analytic-front-speed]] is excluded long before the [[lte-composition-bound]] applies.

## Isothermal model: the existing ceiling destroys entropy

`_solve_a_0plus_max` imposes $\mu_n(0^-)=\mu_B(0^+)+a\,\mu_K(0^+)$. At that root the interface entropy production is exactly $-j(1-a)\mu_K/T<0$.
At $3n_0$ and $T=10$ MeV the code returns $a=0.1461$ with affinity $-33.18$ MeV per baryon. The affinity ceiling is $a=0.01075$.
Quadratic forms, with $\delta=\mu_n-\mu_B(0^+)|_{a=0}=2.834$ MeV: the affinity ceiling is $a\simeq9\delta/(2\mu_B)=0.0107$ and the code's ceiling is $3\sqrt{\delta/\mu_B}=0.146$, both matching the solver.
Because the speed rises with $a(0^+)$, isothermal maximum speeds built on the code ceiling are overestimates. The Gibbs ceiling stayed the code default until [v4.11.0] (2026-12-18); it is now `interface_closure="gibbs"`, and the affinity ceiling is the default.

## Numerical check on the adiabatic BVP (2026-12-15)

LB's Main.tex comment (2026-12) derives the same inequality from $\partial_\mu J_S^\mu\ge0$ with $J_S^x=(E-\mu_BJ_B-\mu_KJ_K)/T$. With no heat flux, $J_S^x=su-\mu_K\nu_K/T$, the sign-definite current above.
It was evaluated on `solve_front_adiabatic_slow` for the manuscript example ($3.5n_0$, $T(0^-)=10$ MeV, $T(0^+)=0.1$ MeV, $a(0^+)=0.5152$, 189.39 m/s).

| quantity | value |
|---|---|
| $J_S^x/j_B$ at $0^-$ $(=s/n_B)$ | 0.2370 |
| $J_S^x/j_B$ at $0^+$ | $-722.2$ ($su$ part 0.0071, diffusion part $-722.2$) |
| $J_S^x/j_B$ at $\infty$ $(=s/n_B)$ | 2.321 |
| $\mu_n(0^-)-[\mu_B+\mu_K](0^+)$ | $-74.6$ MeV |

The bulk law holds: $J_S^x$ rises monotonically for $x>0$, and $dJ_S^x/dx$ matches $\mu_K\Gamma_K/T-\nu_K(\mu_K/T)'$ to $2\times10^{-8}$. The global bound $J_S(\infty)\ge J_S(0^-)$ also holds.
The interface law fails by $\Delta(J_S/j_B)=-722$. It also fails for the $T(0^+)=5$ MeV profile ($-14.3$) and for the isothermal $g$-matched example ($-3.32=-33.18\,\mathrm{MeV}/T$).
So every current example's interface closure ($T(0^+)$ prescribed, or $g(0^+)=g(0^-)$) produces entropy-destroying interfaces. The fault is the closure, not the BVP.
Files: `local_analysis_results/26-12-15/entropy-flux/` (script, npz, figure).

## Enforced over the adiabatic contour domain (2026-12-15)

`new_paper_calculations/26-12-15-entropy/` scans the manuscript domain ($1$–$5.5\,n_0$, $0.5$–$125$ MeV, 91×51 points). It needs only interface thermodynamics, plus one BVP per point at the saturated interface.

- At the plotted $T(0^+)=0.1$ MeV the interface law fails at all 2454 points with a front; the smallest deficit is $\Delta(J_S/j_B)=-2.7$. The whole published adiabatic contour violates it.
- 224 points fail even the global law $s/n_B(\infty)\ge s/n_B(0^-)$. At fixed $P$ and $h/n_B$ that is the true stability test, so nuclear matter is stable there. The band hugs the "quark matter not favored" region: thin below 30 MeV (near $2.9n_0$), widening to 62–88 MeV at $1n_0$. The published 50/100/200 m/s contours run through it. The existing blue boundary ($T(\infty)=0$) is not the stability boundary.
- Elsewhere, saturating $J_S(0^+)=J_S(0^-)$ fixes the largest admissible $a(0^+)$ and the smallest $T(0^+)$. BVP speeds there run from $10^{-3}$ to 631 m/s (2127 solved, 103 failures near the orange boundary). The $3.5n_0$, 10 MeV example falls from 189 to 31 m/s, with $a(0^+)=0.242$ and $T(0^+)=28.5$ MeV. At $3n_0$, 10 MeV, $a(0^+)=0.00641$ reproduces the bound above.
- Caveat: the orange "direct conversion" region was kept from the $T(0^+)=0.1$ MeV construction. Under the entropy law its edge should be where $udd$ at the same $(P,h/n_B)$ has $s/n_B\ge s/n_B(0^-)$; that has not been computed.

## Isothermal: bulk production is always positive (2026-12-16)

At constant $T$ and $P$, with $E$, $j_B$ conserved and $J_K'=-\Gamma_K$, Gibbs–Duhem $n_B\mu_B'=-n_K\mu_K'$ gives

$$
T\,\frac{dJ_S^x}{dx}=\mu_K\Gamma_K-\nu_K\mu_K' = \mu_K\Gamma_K + D_K\,n_K'\,\mu_K' \ge 0,
$$

because $\Gamma_K$ has the sign of $\mu_K$, and $\partial\mu_K/\partial n_K|_{P,T}>0$ by thermodynamic stability. The heat flux $q=E-hu$ produces nothing in the $\kappa_{\rm th}\to\infty$ limit.
So the only possible violation is the interface jump, $\Delta J_S/j_B=[\mu_n(0^-)-\mu_B(0^+)-\mu_K(0^+)]/T$.
The numerical check is on `solve_front_isothermal_slow` at $3n_0$ and 10 MeV, with $J_S$ referenced to $E=hu(\infty)$.

| closure | $a(0^+)$ | $\Delta J_S/j_B$ | $u(0^-)$ |
|---|---|---|---|
| $g(0^+)=g(0^-)$ (current code and manuscript) | 0.1461 | $-3.318$ | 16.99 m/s |
| affinity, $\mu_n=\mu_B+\mu_K$ (zero interface production) | 0.01075 | 0 | 1.066 m/s |

In both rows the bulk $\sigma\ge0$ holds and $dJ_S/dx$ matches the formula to $5\times10^{-7}$. Pressure is constant to $3\times10^{-12}$.
Script: `local_analysis_results/26-12-15/entropy-flux/isothermal_entropy_flux.py`. Both contours were rescanned with second-law closures on 2026-12-16: [[second-law-contours]].
Since [v4.11.0] (2026-12-18) the second law is the solvers' default closure, and the analytic isothermal speed uses it too; the leading-order ceiling $Y_K^{\rm iso,SL}\simeq(Y_K^{\rm iso,Gibbs})^2/2$ is in [[isothermal-maximum-speed]].

## Checks

The Euler $s/n_B$ matches `SQMsolver.entropyQM` along the trajectory to $2.3\times10^{-6}$. The quadratic closed forms match the exact numbers above. The isothermal affinity at the code root equals $-(1-a)\mu_K$ to $10^{-15}$.
Files: `local_analysis_results/26-10-20/deconfinement-quench/second_law_bound.py` and `.json`. See also [[deconfinement-quench-temperature]] and [[interface-closure]].

## Caveats

Slow-front $O(u^2)$ terms are dropped. The result assumes LTE at $0^\pm$ and massless quarks with no electrons.
The argument assumes $K$ is conserved through the layer, which is the model's own K-current matching. Weak reactions inside a microscopic layer are negligible.
