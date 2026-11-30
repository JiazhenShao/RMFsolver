---
summary: Near threshold u_iso^2 carries 9(1-lambda_n) c_s^2 dn/n_c, not MGA's 9/2 (his u is 10% high at 3n0); adiabatic fronts need a different, higher threshold, give u ~ dn^(7/12), and violate the second law within ~1e-4 (T/MeV)^2 of it.
status: open-question
updated: 2026-11-22
tags: [physics, analytic, front-speed, isothermal, adiabatic, threshold, oscillations]
---

# Front speed just above the conversion threshold

Checked 2026-11-20 for MGA's draft paragraph in `Main.tex` ("Please check my calculation below!", after `eq:A-iso`) and his question after `eq:adiabatic_speed_scaling`. Not yet signed off by the user. Everything here works within the paper's ceilings: the Gibbs ceiling for isothermal fronts and $T(0^+)=0$ for adiabatic ones. [[interface-second-law]] disputes both.

Notation: $\lambda_n\equiv n_B(0^-)/n_B^{(+)}$ (the paper's `\Bratio`), $n_B(0^-)=n_B^{\rm crit}+\Delta n_B$; all relations are exact until a single final truncation at first order in $\Delta n_B/n_B^{\rm crit}$ and lowest order in $T/\mu_B$. Also $c_s^2=dP/d\varepsilon|_T$ of neutron matter, $\Delta P\simeq c_s^2\mu_B\Delta n_B$.

The density-to-chemical-potential conversion in step (iv) of `Latex_writting/Main.tex` is now explicit (2026-11-22).
At fixed temperature, $dP=n_B\,d\mu_B$ exactly, while $d\varepsilon\simeq\mu_B\,dn_B$ neglects the thermal energy contribution at leading low-temperature order; fixed temperature alone does not justify the latter relation.
Thus $c_s^2\simeq(n_B/\mu_B)(\partial\mu_B/\partial n_B)_T$, and a Taylor expansion of the upstream nuclear state gives

$$
\delta\mu_B+\Delta\mu_B
=\mu_B(0^-)-\mu_B^{\mathrm{crit}}
\simeq\left.\frac{\partial\mu_B}{\partial n_B}\right|_{T,\mathrm{crit}}\Delta n_B
\simeq c_s^2\mu_B^{\mathrm{crit}}\frac{\Delta n_B}{n_B^{\mathrm{crit}}}.
$$

## Isothermal: MGA's Eq. is off by $2(1-\lambda_n)$

The quark-side $\mu_B^{(+)}$ also rises with pressure, so the driving term is $\Delta P(1/n_N-1/n_Q)$:

$$
\mu_B(0^-)-\mu_B(\infty)=(1-\lambda_n)\frac{\Delta P}{n_B^{\rm crit}},\qquad
\mu_B(0^-)-\mu_B(0^+)=2[\mu_B(0^-)-\mu_B(\infty)],
$$

so $(Y_K^{\rm iso})^2\simeq9(1-\lambda_n)c_s^2\,\Delta n_B/n_B^{\rm crit}$. MGA's $729\pi^2/2$ follows from holding $\mu_B^{(+)}=\mu_B^{\rm crit}$ fixed. In the thermal-rate limit:

$$
u_{\rm iso}^2\simeq729\pi^2\frac{D_K\gamma_KT^2}{(\mu_B^{\rm crit})^2}c_s^2
\Big(\frac{n_B(0^+)}{n_B^{\rm crit}}\Big)^2\Big(1-\frac{n_B^{\rm crit}}{n_B(0^+)}\Big)\frac{\Delta n_B}{n_B^{\rm crit}} .
$$

With Landau-only $D_K$, at $\mu_B=1200$ MeV and $T=1$ MeV, MGA's coefficient is $47.3\,\alpha_s^{-5/6}$ m/s, which is $101.6$ m/s at $\alpha_s=0.4$. His "100 m/s" therefore assumes $\alpha_s=0.4$ without saying so. The corrected coefficient is $143.7\sqrt{1-\lambda_n}\,(0.4/\alpha_s)^{5/6}$ m/s. The exponents $(\mu_B/1200)^{11/6}(T/{\rm MeV})^{1/6}$ are right.

The oscillation estimate $\beta=0.559\,(1\,\mu{\rm m}/\Delta r)^{1/2}(1\,{\rm kHz}/f)\cdots$ becomes $0.79\sqrt{1-\lambda_n}\approx0.51$. The thermal term dominates only while $\Delta n_B/n_B^{\rm crit}\ll18\pi^2T^2/[(1-\lambda_n)c_s^2\mu_B^2]$, about $10^{-4}$ at 1 MeV. Above that, $u\propto\Delta n_B$.

Exact-EOS check (2026-11-22, `local_analysis_results/26-11-22/near-threshold/`): `_solve_a_0plus_max` on the bisected critical line gives $Y^2/(c_s^2\Delta n_B/n_B^{\rm crit})=3.7634$ at 1 MeV against $9(1-\lambda_n)=3.7636$. $\lambda_n=0.582$ from 0.1 to 10 MeV, 0.562 at 30 MeV and 0.468 at 50 MeV. MGA's speed is 9.35% high up to 20 MeV. The corrected formula is within 0.2% up to 10 MeV and 1.8% at 30 MeV, where the dropped $O(T^2/\mu_B^2)$ terms grow.

Cold $3n_0$ inputs (QMC-RMF3, $B^{1/4}=189.1566$ MeV): $\mu_B=1181.25$ MeV, $\lambda_n=0.585$, and $c_s^2=0.408$ at $T=1$ MeV.

## Adiabatic: well defined, but a different threshold

The slow-front Hugoniot keeps $P$ and $w\equiv h/n_B$ fixed. Cold quark matter has $w=\mu_B+y_K\mu_K$, so the $T(0^+)=0$ ceiling is the Gibbs-ceiling algebra with $\mu_N\to w_N$ and $T_Q=0$:

$$
(Y_K^{\rm adb})^2\simeq\frac{9[w_N-\mu_Q^{\rm cold}(P_N)]}{\mu_B},\qquad
T^2(\infty)=\frac{2\mu_B^2}{81\pi^2}(Y_K^{\rm adb})^2 .
$$

This agrees with `eq:A-adb` and with JS's hidden $(3/\sqrt2)\sqrt{w/\mu_B^{(+)}-1}$. $Y_K^{\rm adb}\to0$ exactly when $T(\infty)\to0$.

- **Threshold location.** Write the entropy per baryon as $s/n_B=cT$, so $w_N=\mu_N+c_NT^2$ and $\mu_Q(P,T)=\mu_Q^{\rm cold}-\tfrac12c_QT^2$. At the isothermal critical point, $w_N-\mu_Q^{\rm cold}=(c_N-c_Q/2)T^2$. With $c_N=0.0270$ and $c_Q=9\pi^2/\mu_B=0.0752$ MeV$^{-1}$, this is $-0.0106\,T^2$ MeV, which is negative. So at $n_B^{\rm crit}(T)$ the radicand of `eq:A-adb` is negative and no adiabatic front exists. JS's comment says $Y_K^{\rm adb}$ "can be non-zero" there; the sign says there is no real solution at all. The adiabatic threshold sits higher, by $\delta n_B/n_B^{\rm crit}=5.3\times10^{-5}(T/{\rm MeV})^2$. Quark matter's larger heat capacity makes conversion endothermic.
- **Speed near threshold.** Linearizing about $n_B^{\rm adb,crit}$ gives the same $(Y_K^{\rm adb})^2\simeq9(1-\lambda_n)c_s^2\Delta n_B/n_B^{\rm crit}$. The square bracket in `eq:speed_modified` becomes $24/7$, and the $82$ m/s formula reproduces exactly ($81.8\,\alpha_s^{-5/6}$). The result is
  $$u_{\rm adb}\simeq(632\ {\rm m/s})\Big(\frac{0.4}{\alpha_s}\Big)^{5/6}\Big(\frac{\mu_B}{1200}\Big)^2\frac{1}{\lambda_n}\Big[(1-\lambda_n)c_s^2\frac{\Delta n_B}{n_B^{\rm crit}}\Big]^{7/12}.$$
  There is no explicit $T$: near threshold the layer is cold ($T\le T(\infty)\propto Y$), and $D_K\propto T^{-5/3}$ turns $Y^4$ into $Y^{7/3}$.
- **⚠ Second law.** Far-field fluxes carry no heat or K diffusion, so total entropy production is $j[s/n_B(\infty)-s/n_B(0^-)]$, independent of $\kappa_{\rm th}$. This requires $c_QT(\infty)\ge c_NT(0^-)$, which means $Y_K^{\rm adb}\ge c_NT/(\sqrt2\pi)=0.0061\,T/{\rm MeV}$. That bound lies $2.4\times10^{-5}(T/{\rm MeV})^2$ in $\Delta n_B/n_B^{\rm crit}$ above the adiabatic threshold. Planar steady fronts closer to threshold than this are unphysical, whatever the conductivity. The $T(0^+)=0$ interface already destroys entropy ([[interface-second-law]]).

## Consequence for interface-mode oscillations

$\Delta r\sim\mu$m gives $\Delta n_B/n_B^{\rm crit}\sim10^{-10}$, deep inside the region where the adiabatic planar front fails. Whether a small oscillation is isothermal is set by heat diffusion over the oscillation period across the converted shell, not by the planar Hugoniot. The isothermal formula, with the star acting as a heat bath, is the relevant one. Thermal conduction is the right fix, as JS suggested, but because the far field is open to heat exchange, not because $Y_K^{\rm adb}\ne0$ at threshold.

Scripts: `/private/tmp/.../scratchpad/chk.py`, `adb.py` (session scratch, not kept). Related: [[isothermal-maximum-speed]], [[analytic-front-speed]], [[deconfinement-quench-temperature]], [[adiabatic-positive-temperature-limit]].
