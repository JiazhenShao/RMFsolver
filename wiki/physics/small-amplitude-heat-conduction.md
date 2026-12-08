---
summary: For interface modes (1/f ~ 1 ms) isothermal is the correct small-amplitude limit — conduction over the distance the boundary moves per period, (u/f)^2/chi_th, beats 1/f below Delta n_B/n_crit ~ 2e-4 / 1e-5 / 6e-7 at T = 0.1 / 1 / 10 MeV; L_conv^2/chi < 1/f is NOT the criterion.
status: current
updated: 2026-12-08
tags: [physics, transport, thermal-conductivity, small-amplitude, isothermal, adiabatic, interface-modes]
---

# Small-amplitude limit: heat conduction picks isothermal

Worked out with the user 2026-12-07/08 and written into `Latex_writting/Main.tex` (body Sec. IV B 1, `sec:adiabatic-small-amplitude-estimate`; derivations in Appendix F). Extends [[near-threshold-front-speed]], whose adiabatic threshold this argument makes irrelevant for small oscillations.

## Conclusion

An interface mode reverses the boundary after $1/f\sim1$ ms, during which the boundary moves $u/f$. Conduction covers that distance in $(u/f)^2/\chi_{\rm th}$. The boundary stays isothermal when

$$
\frac{(u/f)^2}{\chi_{\rm th}}\ll\frac1f\quad\Longleftrightarrow\quad u\ll\sqrt{\chi_{\rm th}f}\approx0.3\,{\rm m/s}\,(0.4/\alpha_s)^{1/2}(1\,{\rm MeV}/T)^{1/2}(f/{\rm kHz})^{1/2}.
$$

Energy bookkeeping behind it: per period the boundary converts a slab $u/f$ and absorbs latent heat $L=T\Delta(s/n_B)$ per baryon (here both sides are at $T$, so $T\Delta s$ *is* the right quantity); the heat comes from a slab $\sqrt{\chi_{\rm th}/f}$, giving $\Delta T/T\sim[\Delta(s/n_B)/(s/n_B)]\,u/\sqrt{\chi_{\rm th}f}$.

With $u=u_{\rm iso}\propto\sqrt{\Delta n_B}$ the ratio of times is $\Delta n_B/\Delta n_\times$, so **isothermal holds as $\Delta n_B\to0$ at every $T$** ($\alpha_s=0.4$, $f=1$ kHz):

| $T$ [MeV] | $\chi_{\rm th}$ [m²/s] | $\sqrt{\chi_{\rm th}/f}$ | $\sqrt{\chi_{\rm th}f}$ [m/s] | $\Delta n_\times/n_B^{\rm crit}$ | adiabatic threshold |
|---|---|---|---|---|---|
| 0.1 | $1.0\times10^{-3}$ | 1.0 mm | 1.0 | $2.5\times10^{-4}$ | $5.3\times10^{-7}$ |
| 1 | $9.4\times10^{-5}$ | 0.31 mm | 0.31 | $1.2\times10^{-5}$ | $5.3\times10^{-5}$ |
| 10 | $8.7\times10^{-6}$ | 0.09 mm | 0.09 | $6\times10^{-7}$ | $5.3\times10^{-3}$ |

For $T\lesssim0.3$ MeV the whole adiabatic threshold region lies inside the isothermal range. At $T\gtrsim3$ MeV the adiabatic branch above its second-law edge is self-consistent ($u_{\rm adb}\ge2.7$ m/s $\gg\sqrt{\chi f}$); between $\Delta n_\times$ and that edge neither steady limit applies (conduction-limited, Stefan-like, $u\sim\sqrt{\chi f}$ and decaying).

## ⚠ The tempting wrong criterion

$t_\kappa=L_{\rm conv}^2/\chi_{\rm th}\ll1/f$ only says the temperature is uniform across the conversion layer, i.e. $T(0^+)\approx T(0^-)$. It does **not** make the boundary isothermal: a steady planar front with any $\kappa_{\rm th}$ still has $h/n_B(-\infty)=h/n_B(+\infty)$, and with continuous $T$ at $x=0$ Eq. (F5) is unchanged (threshold moves to $2.4\times10^{-4}T^2$, it does not vanish). The latent heat has to come from *outside* the layer, over the slab $u/f$, which at 10 MeV and $\Delta n_B/n_B^{\rm crit}=10^{-3}$ is 3.8 mm against $L_{\rm conv}=0.35\,\mu$m. This cost two rounds of reversals in the 2026-12-07 session; a plot of $t_\kappa$ vs 1 ms was made and then dropped as the argument.

For reference, $t_\kappa\propto T^{-8/3}$ (because $L_{\rm conv}^2\propto T^{-11/3}$, $\chi\propto T^{-1}$), crossing 1 ms at $T=0.16$ MeV; $t_\kappa/t_{\rm weak}=D_K/\chi_{\rm th}=2.3,\,12,\,56$ at $T=10,1,0.1$ MeV, so heat diffuses more slowly than flavor. Using the low-$T$ cubic-regime length $L_{\rm new}$ shortens $t_\kappa$ at finite amplitude but not as $\Delta n_B\to0$.

## Thermal diffusivity

HP93 Eqs. (61)–(62) ([[heiselberg-pethick-1993]], [[quark-transport]]): $\kappa=\tfrac13v_F^2c_v\tau_\kappa$, so $\chi_{\rm th}=\kappa_{\rm th}/c_v=\tau_\kappa/3$ ($v_F=c$), and for $T\ll q_D$

$$
\frac1{\tau_\kappa}=\frac{4\zeta(3)}{\pi^2}\alpha_sT,\qquad \tau_\kappa\approx\frac{405\,{\rm fm}/c}{\alpha_s\,T/{\rm MeV}},\qquad \chi_{\rm th}\approx\frac{4.0\times10^{-5}\,{\rm m^2/s}}{\alpha_s\,T/{\rm MeV}},
$$

independent of $\mu_q$. The full $I_\kappa$ (`_ikappa_quadrature`) shortens $\tau_\kappa$ by 2% / 8% / 16% at 0.1 / 1 / 10 MeV ($\mu_q=394$ MeV). Quark side only; nuclear-side conduction would widen the isothermal range.

## Adiabatic compression path does not change Eq. (F5)

User question: should $\Delta\mu_B\leftrightarrow\Delta n_B$ use fixed $s/n_B$ rather than fixed $T$? Symbolic check (sympy; the Wolfram kernel was unlicensed) with the quark EoS (A4) exact and the general degenerate nuclear EoS $P_N=P_N(\mu,0)+\tfrac12a(\mu)T^2+O(T^4)$, terms through $(\mu-\mu_0)^3$, $(\mu-\mu_0)^2T^2$, $T^4$:

- $(Y_K^{\rm adb})^2=\frac{9}{\mu_B^{\rm crit}}\big[(1-\lambda_n)\frac{\Delta P}{n_B^{\rm crit}}-T\big(\frac12\frac{9\pi^2T}{\mu_B^{\rm crit}}-\frac{s(0^-)}{n_B(0^-)}\big)\big]$ exactly at leading order; the adiabatic heating $\Delta T$ drops out.
- $\Delta\mu_B=\Delta P/n_B^{\rm crit}$ at this order (the $s\,dT$ term is $O(T^2\Delta n_B)$).
- $(c_{s,S}^2-c_{s,T}^2)/c_{s,T}^2\propto T^2$ ($\approx2.5\times10^{-5}(T/{\rm MeV})^2$ at $3n_0$); cold $c_s^2=0.41$ serves both.

So Eqs. (F5), (33) and their numbers stand; only two justification sentences in F 2 ("$dP=n_B\,d\mu_B$ at fixed temperature", "$d\varepsilon\simeq\mu_B\,dn_B$") should say that the path enters at higher order. Not yet applied to Main.tex.

## Interpretation of the second line of Eq. (F5)

$\tfrac12T\cdot9\pi^2T/\mu_B=\mu_B^{\rm QM}(T{=}0,P_{\rm crit}(T))-\mu_B^{\rm crit}(T)$, from $\partial\mu_B/\partial T|_P=-s/n_B$; it is a chemical-potential (Gibbs) difference, numerically equal to the heat to warm quark matter $0\to T$ only because $s\propto T$. The whole bracket is the deficit of the nuclear $h/n_B$ below the cheapest quark state at that pressure (cold, $\mu_K=0$). The threshold is the condition that $Y_K^{\rm adb}$ be real, not an inequality from $h_B$ conservation. The manuscript's former "latent heat" sentences were removed on 2026-12-07 because the adiabatic boundary never does the isothermal conversion they described.

Evidence: `local_analysis_results/26-12-07/` (`speed_vs_conduction.py`, `thermal_time_vs_imode*.py` and figures, not in the paper); sympy scripts were session scratch.
