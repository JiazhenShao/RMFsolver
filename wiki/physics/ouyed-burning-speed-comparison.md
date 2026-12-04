---
summary: Ouyed-group 0.001–0.04c burning speeds come from ud-quark fuel (deconfinement assumed, so no weak bottleneck at a phase boundary) plus an unresolved, cutoff-regulated front; with their own D and tau the reaction-diffusion speed is ~30 m/s, as in our paper.
status: current
updated: 2026-12-04
tags: [physics, literature, front-speed, referee-prep, ouyed]
---

# Why Ouyed et al. get burning speeds $10^3$–$10^5$ times ours

**Conclusion.** The two calculations agree on the microphysics. With Ouyed's own diffusion coefficient and weak timescale, the reaction-diffusion speed is $\sqrt{D/\tau}\approx30$ m/s, the same order as our 100–1000 m/s. Two things cause the gap:

1. **They solve a different problem.** Their fuel is two-flavor $(u,d)$ quark matter: "the neutrons are taken to be already dissolved into a u,d fluid". This assumes away the step that limits our speed. Under our conditions, $P_{\beta}<P<P_{\text{2-flav}}$, neutron matter cannot deconfine until strangeness has diffused back to the phase boundary. If deconfinement to $udd$ matter is allowed, conversion no longer needs weak interactions at the boundary. That is the "direct conversion to $udd$ quark matter" region of our contour plots, where our own speed diverges as $y_K^{\rm iso}\to1$.
2. **Their front is not resolved, and a cutoff sets its speed.** Their rate law makes $s$ production autocatalytic ($\Gamma\propto p_F(s)^2$), which needs an ad hoc floor $p_{Fs}\gtrsim0.1$ MeV "to avoid … superluminous diffusion speeds". Their grid spacing, $\Delta x=0.05$ cm (Paper I) and $0.0125$ cm (Paper II), is about $10^4$ times the physical reaction-diffusion length. A toy front with their rate law, cutoff and $D$ (below) gives $0.013c$ and $0.0055c$ on those two grids, inside their reported ranges. On a converged grid the same toy front gives $2.4\times10^4$ m/s, and that value grows without bound as the cutoff goes to zero.

Neither of their stated reasons for beating earlier estimates applies to us. Both reasons are "(i) considering the fluid and combustion speeds as equivalent, and (ii) linearization of … $n_d-n_s$ in the rate" (Paper I, Sec. I). We solve the jump conditions with $u(0^-)\neq u(0^+)$, and we keep the full cubic rate, Eq. `cubic_rate` of Main.tex.

## The papers

| | Paper I: Niebergal, Ouyed, Jaikumar, PRC 82, 062801 (2010), arXiv:1008.4806 (`Niebergal:2010ds` in reflist) | Paper II: A. Ouyed, R. Ouyed, Jaikumar, PLB 777, 184 (2018), arXiv:1706.05438 (not in reflist) |
|---|---|---|
| Fuel → ash | cold $(u,d)$ → $(u,d,s)$, Witten hypothesis | $(u,d)$ → $(u,d,s)$ at $T=20$ MeV, $Y_L\ge0.2$, trapped $\nu$ |
| Speed | $0.002$–$0.04c$ for $1.7$–$5.3\,n_0$ | $0.001$–$0.008c$, "bounded by the lepton fraction to less than ∼0.01c" |
| $D$ | Eq. (8): $D\simeq0.1\,(\mu/300\,{\rm MeV})^{2/3}(T/10\,{\rm MeV})^{-5/3}$ cm$^2$/s (HP93) | same |
| Nonleptonic rate | Eq. (17): $\Gamma_5\propto p_F^2(u)\,p_F(d)\,p_F^2(s)\,\Delta\mu[\Delta\mu^2+(4\pi T)^2]$ (Anand et al. 1997) | same |
| Grid | $\Delta x=0.05$ (units unstated), explicit, $\Delta t/\Delta x<0.3$ | 48000 zones over 600 cm, $\Delta x=0.0125$ cm, $c\,\Delta t/\Delta x=0.4$ |
| Front width | "∼1 cm" with hydro, "∼10 cm" for pure reaction-diffusion | "∼1 cm" |
| Convergence study | none reported | none reported |

Neither paper states the bag constant, so it cannot be checked whether $(u,d)$ matter is actually favored over neutron matter at their densities.

## Same microphysics, different width

For a reaction-diffusion front, speed is roughly width divided by weak time: $u\sim L/\tau$, with $L\sim\sqrt{D\tau}$. With their $D\approx0.1$ cm$^2$/s and $\tau\sim10^{-8}$ s:

$$L=\sqrt{D\tau}\approx3\times10^{-5}\ {\rm cm}=0.3\,\mu{\rm m},\qquad u=\sqrt{D/\tau}\approx30\ {\rm m/s}.$$

Our Eq. `conversion-thickness` gives $L_{\rm conv}\approx0.2\,\mu{\rm m}/\alpha_s^{5/6}\approx0.4\,\mu$m at $T=10$ MeV and $\alpha_s=0.4$. Our Eq. `isothermal_speed_scaling` gives about $10^2$ m/s. Paper II quotes the same estimate itself, "$l\sim\sqrt{D\tau}=10^{-5}$ cm–$10^{-4}$ cm", and calls it "various orders of magnitude lower than the numerically calculated length ∼1 cm". Paper II also gives the diffusive contribution to its own interface speed as $v_D\sim D/l\approx0.1$ cm/s.

Because $L/\tau$ is the speed, a 1 cm front with $\tau\sim$ ns must move at $\sim10^{-2}c$. The whole gap is therefore the question of why their front is $10^4$ times wider. Paper II attributes the width to advection: "fluid velocities transport the u and d quarks through a centimeter for ∼$10^{-8}$ s". That is $L=v\tau$, a restatement of the speed rather than an independent cause. The pure reaction-diffusion run with no flow has a 10 cm front, and Paper I says flow "ends up effectively opposing the interface's progression". So the large speed is already present before any hydrodynamics.

## Why ud fuel removes our bottleneck

- **Our problem.** The phase boundary is first order. Quark matter at $0^+$ must satisfy $y_K(0^+)\le y_K^{\rm iso}$ to be favored over the incoming neutron matter. Strangeness made at $x>0$ must diffuse upstream against the inflow, and this caps the Péclet number $uL/D$ at order unity. That cap is the bottleneck.
- **Their problem.** There is no phase boundary. $(u,d)\to(u,d,s)$ is chemical relaxation inside one bag-model phase, and nothing forces strangeness to reach any particular point.
- **Bulk decay.** Physically, $(u,d)$ matter decays in bulk on the weak timescale wherever it sits. In the full collision integral the Pauli factor is $(1-f_s)=1$ when $n_s=0$, so the rate is largest there, not zero ([[unequal-flavor-weak-rate]]).
- **Where their front comes from.** A front exists in their model only because the near-equilibrium degenerate formula, Eq. (17), carries $p_F^2(s)$. That factor makes the rate vanish without seed strange quarks. The paper says "a minimum number of s quarks must be present" and imposes the 0.1 MeV floor by hand.

## Toy check of the numerics

Scripts: `new_paper_calculations/26-12-04-ouyed-comparison/ouyed_toy_{front,converge,kpp}.py`.

The toy model is a single field $\phi=n_s/n_s^{\rm final}$ obeying

$$\partial_t\phi=D\,\partial_x^2\phi+\frac{3}{t_b}\,\phi^{2/3}(1-\phi)\,\Theta(\phi-\phi_{\rm thr}).$$

Here $\phi^{2/3}$ is their $p_F^2(s)$ at fixed $\Delta\mu$. The threshold is $\phi_{\rm thr}=(0.1/300)^3$, $D=0.1$ cm$^2$/s, and $t_b=2.7\times10^{-10}$ s is the burn time from their Eq. (17) at $T=0$, $\mu\approx300$–$400$ MeV. The model has no hydrodynamics and no temperature evolution, so it shows mechanism and order of magnitude only.

| Grid | Front speed |
|---|---|
| $\Delta x=0.05$ cm (Paper I) | $4.0\times10^6$ m/s $=0.013c$ |
| $\Delta x=0.0125$ cm (Paper II) | $1.7\times10^6$ m/s $=0.0055c$ |
| $\Delta x=10^{-3}$, $10^{-4}$ cm | $0.95\times10^{-3}c$, $1.5\times10^{-4}c$ |
| resolved, $\Delta x\le\tfrac12\sqrt{D/r}$ | $2.4\times10^4$ m/s ($p_{\rm cut}=0.1$ MeV); $7.5\times10^3$ m/s ($p_{\rm cut}=1$ MeV) |
| no cutoff, $\Delta x=0.05$ cm | edge moves one cell per step, $3c$ |

- **Coarse grids.** Each cell ignites only after its neighbor has burned, so the speed is $\sim\Delta x/t_b$, independent of $D$.
- **Resolved grid.** The front is pulled at the cutoff with $r=3/(t_b\phi_{\rm thr}^{1/3})$. Its speed approaches $2\sqrt{Dr}\propto p_{\rm cut}^{-1/2}$.
- **Time step.** It must resolve $1/r\approx3\times10^{-14}$ s. At intermediate $\Delta x$ the toy speed also depends on $\Delta t$, which is a further sign that the cutoff edge controls it.

⚠ The toy model reproduces neither paper. Paper II's lower speeds come with trapped neutrinos and different physics, so the Paper I to Paper II drop is only suggestive of a $\Delta x$ dependence. The falsifiable prediction is that their speed falls when $\Delta x$ is refined or when the $p_{Fs}$ floor is raised. Burn-UD would be needed to test it.

## Jump-condition agreement does not validate their speed

Paper I, App. A, solves mass and momentum jumps for $v_1,v_2$. It takes $T_2$ "from simulations without hydrodynamics" in place of the energy jump, and reports agreement within 2%. For a deflagration the Rankine–Hugoniot conditions leave the speed free, since a Rayleigh line exists for every mass flux; this is our [[interface-closure]] problem. The 2% agreement shows that the code conserves mass and momentum given its own downstream state. It does not show that the burning rate is right.

## Short answer for a referee or talk

> Refs. [Niebergal 2010; Ouyed 2018] start from deconfined two-flavor quark matter, so the conversion step that requires weak interactions at a first-order phase boundary — the one that limits our speed — is assumed already complete; this corresponds to the region $P>P_{\text{2-flav}}$ that we exclude. With the same diffusion coefficient and weak rate, the reaction–diffusion length and speed are $\sqrt{D\tau}\sim0.3\,\mu$m and $\sqrt{D/\tau}\sim30$ m/s, consistent with our results; their centimeter-wide fronts are $10^4$ times wider than this length and are not resolved by their grids.

A manuscript sentence could follow the existing $P_{\text{2-flav}}$/detonation sentence in the Introduction, citing Paper II as well. That is an author decision and has not been made.

## Sources

- Paper I, arXiv:1008.4806 v1, text read in full on 2026-12-04: Sec. I, II (Eqs. 5, 8, 17, the cutoff), III, App. A.
- Paper II, arXiv:1706.05438: Sec. 2.1 (the $\sqrt{D\tau}$ quote, $v_D\sim D/l$), Sec. 3 (grid), conclusions.
- Not read: Ouyed, Niebergal, Jaikumar, arXiv:1304.8048 (review), and `Ouyed:2022toz` (Universe 2022).
