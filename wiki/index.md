---
summary: Catalog of every wiki page. Read this first; drill down from here.
status: current
updated: 2026-12-04
tags: [meta, index]
---

# Index

The nuclear→quark combustion front project. **This is the only page loaded by default** — everything else is fetched on demand from here. Conventions live in [[SCHEMA]]; chronology in [[log]].

## Start here

- [[diffusion-limited-front]] — the baseline physical model: a slow planar front selected by quark-side reaction and diffusion. **Read first for project physics.**
- [[interface-closure]] — the central problem: four unknowns, three conservation laws, and the closure hierarchy. **Read first.**
- [[combustion-paper]] — the paper, its files, house conventions, and what still blocks submission.
- [[conclusions-section]] — Main.tex Conclusions rewritten 2026-11-09: mechanism, at most 100–1000 m/s for $T\gtrsim1$ MeV, instantaneous merger conversion unjustified, caveats (a)–(e); verbatim LaTeX, kept/dropped bullets and open author decisions.
- [[notebook-renames]] — season-named notebooks became date-named on 2026-10-02; read it to decode old names in [[log]] and `docs/`.

## Physics

| Page | What it settles |
|---|---|
| [[diffusion-limited-front]] | Physical regime, assumptions, fluxes, variables and boundary conditions |
| [[analytic-front-speed]] | Adiabatic composition ceiling A_ad, constant-background speed estimate, and shared layer thickness now introduced under isothermal flow |
| [[isothermal-analytic-front-speed]] | Fixed-$T$ speed, local-fraction current jump, and separately verified chemical-potential/density drifts along the saved isobar |
| [[isothermal-maximum-speed]] | Static-isobar ceiling and speed scaling; second-law ceiling (default since v4.11.0) is $(Y_K^{\rm iso,Gibbs})^2/2$ to leading order, analytic speed 0.063× Gibbs at $3n_0$, 10 MeV; the Gibbs Taylor ceiling's claimed 1% accuracy fails for 113/292 targets, reaching 8.48% |
| [[near-threshold-front-speed]] | Small-$\Delta n_B$ speeds: isothermal needs $9(1-\lambda)c_s^2$, with the density-to-chemical-potential Taylor expansion and low-$T$ assumption now explicit; adiabatic threshold is higher, $u\propto\Delta n_B^{7/12}$, second law fails near it |
| [[small-amplitude-heat-conduction]] | For interface modes isothermal is the correct small-amplitude limit: conduction over the slab $u/f$ beats $1/f$ below $\Delta n_B/n_B^{\rm crit}\sim10^{-5}$ at 1 MeV; $L_{\rm conv}^2/\chi$ is not the criterion; adiabatic compression path leaves Eq. (F5) unchanged |
| [[front-speed-phenomenology]] | Fixed-$T(0^+)$ numerical contour, zero-speed boundary, and tail-dominated $z(t)$ evolution |
| [[quark-matter-eos]] | Neutral bag-model EOS, verified exact free-gas citation, former non-neutral basis and quadratic analytic limit |
| [[bag-model-thermal-gluons]] | Appendix A cites Madsen and Buballa reviews for thermal gluons; combustion precedents, effective-model exceptions and distinction from interaction corrections |
| [[charge-neutral-quark-eos]] | Appendix A density representation, neutral quartic expansion and consistent density derivatives |
| [[composition-constraint-plot-audit]] | Neutral and revised simple PI plots match; exact a=1 endpoints are 669.01 and 344.13 MeV at mu_B=1200 MeV |
| [[strangeness-reaction-diffusion]] | Live solver uses the approximate Madsen rate with (mu_B/3)^5 and alpha_s=0.4; prior mu_u^5 speed comparisons are historical; no NLO rate correction |
| [[unequal-flavor-weak-rate]] | General massless collision integral and neutral T=0 checks: full/Eq. (23) rate is 0.932 at a=0.146 and 0.359 at a=0.9 |
| [[massless-finite-temperature-weak-rate]] | Exact cold/T-squared derivation, 192-state grid, isothermal sensitivity, and 2026-10-15 collaborator CSVs for 60 freshly calculated states |
| [[adiabatic-weak-rate-sensitivity]] | Conserved cold-interface trajectories: universal ratios audited with six independent dimensional integrations, 153 upstream states, diffusion weighting and hot-slice limits |
| [[ouyed-burning-speed-comparison]] | Ouyed-group $0.001$–$0.04c$ speeds: $ud$-quark fuel removes our phase-boundary bottleneck, and their unresolved, cutoff-regulated fronts set the speed ($\Delta x/t_b$ in a toy check); same $D,\tau$ give $\sqrt{D/\tau}\approx30$ m/s; referee/talk answer |
| [[interface-closure]] | Why a fourth relation is needed and which one is authoritative |
| [[thermal-transparent-closure]] | The baseline $T(0^+)=T(0^-)$ — and why "adiabatic" is the wrong word |
| [[lte-composition-bound]] | $\beta_{\rm LTE}=5u(0^-)\lambda_n$, the exact-local-isobar correction, the coefficient trap |
| [[interface-temperature-jump]] | The signed observable $\Delta T=T(0^-)-T_{\rm LTE}(0^+)$ and its payload contract |
| [[deconfinement-quench-temperature]] | Thermalizing newly deconfined matter adds entropy, not energy: n->udd at 3n0, T(0^-)=10 MeV lacks 150 MeV/baryon; full conversion cools 10->6.87 MeV (unsigned) |
| [[interface-second-law]] | Second law at the flavor-conserving interface is $\mu_n\ge\mu_u+2\mu_d$: caps $a(0^+)$ at 0.0064 and the drop at 3.14 MeV; code isothermal ceiling and the adiabatic BVP examples violate it ($J_S^x/j_B$ falls $0.237\to-722$ at $0^+$ for the 0.1 MeV example); enforced, the global law also excludes a band beside the blue region and speeds cap at 631 m/s (unsigned) |
| [[entropy-flux-interface-closure]] | Adiabatic closure $J_S(0^+)=J_S(0^-)$ instead of $T(0^+)=0.1$ MeV: fastest second-law-allowed front; speeds median 0.086 of the published contour (189 to 31 m/s at the example), $T(0^+)$ 5–60 MeV, NM-stable band, direct-$udd$ edge moves out at high $T$ (proposed) |
| [[adiabatic-second-law-analytic-speed]] | v4.12.0: in the quadratic model the second-law $y_K(0^+)$ is closed form ($(Y_K^{\rm adb})^2$ for cold upstream); at $\xi=0$ analytic/numerical median 1.35, semi-analytic 0.993 on 690 points, $\xi_{\rm eff}\approx0$ except next to the $udd$ edge; model $udd$ edge at $5.06n_0$ vs $5.30n_0$ |
| [[quark-transport]] | HP93 coefficients — and why $\kappa_{\rm th}$ and $D_K$ do **not** share a relaxation time |
| [[thermal-limits]] | Current (+---) convention, invariant physical fluxes, and Eckart coefficient 5/2 versus Fourier's 3/2 |
| [[thermal-limit-ordering]] | Isothermal subsection now isolates pressure and expands in velocity; former Appendix D proof is commented out; finite heat flow survives infinite conductivity |
| [[kapitza-resistance]] | The honest gap: $G_{\rm int}$ has no dense-matter literature value |

## Solvers

| Page | What it settles |
|---|---|
| [[phase-velocity-overview]] | Solver APIs, separate isobaric and moving-flux BVPs, units and editing restriction; revised rate metadata preserves legacy compatibility |
| [[slow-front-solvers]] | Isobaric numerical APIs with precomputed EOS paths; isothermal auto mode adds shooting-assisted collocation and a validated shooting fallback, with method-specific diagnostics |
| [[isothermal-slow-cold-failure]] | Historical/default cold failure: the compact mesh misses the conversion layer; auto mode resolves mapped cases and dense-rate checks show negligible speed sensitivity at tested states |
| [[isothermal-slow-cold-fix-plan]] | Superseded plan for the cold slow isothermal fix (backward shooting seeding a layer-clustered mesh); implemented as the shooting initializer |
| [[isothermal-slow-shooting-initializer]] | Independent review: 35 solver successes, one NaN collocation RMS recovered by retry, negligible dense-rate speed shifts, and an unresolved 5.2n0 tight-IVP event failure; use method-aware validation |
| [[analytic-slow-front-solvers]] | Three static analytical APIs; corrected second-order adiabatic heat matching removes the leading-density sqrt(3) ceiling error, with unchanged closed integral and verified benchmarks |
| [[adiabatic-analytic-error-budget]] | Corrected full-analytical adiabatic speed matches the manuscript; its 10–47% excess over semi splits into Landau-only D_K, cubic rate, ellipse and quadratic-ceiling factors; effective contour-fit xi = -0.46 |
| [[adiabatic-500-contour-calibration]] | Use xi=-0.40 to anchor the 500 m/s contour; 61 directly solved rays give lower-level overestimates and 1000–2000 m/s underestimates, with an executed dotted/solid notebook comparison |
| [[reusable-adiabatic-xi-cache]] | Retune full analytical in under a second without EOS calls; xi=+0.74 anchors 100 m/s and +0.07 anchors 200 m/s, with saved cache, direct validation and notebook comparisons |
| [[analytic-slow-front-audit]] | Historical moving-flux analytical audit and the decisions implemented by the separate slow analytical APIs |
| [[pnm-density-state-recovery]] | Direct fixed-density upstream PNM recovery replaces the analytical isothermal solver's broad chemical-potential scan |
| [[unmax-degeneracy]] | Older physical-$n_K$ comparison solver: at $T(0^+)=0$, `jB` is a non-Lipschitz continuum and `success=True` proves nothing; distinct from the new integral-field cold treatment |
| [[adiabatic-positive-temperature-limit]] | Fixed massless branch has one positive-temperature limiting speed with a cube-root deficit; exact-zero waiting ambiguity belongs to the ODE, while analytical/current-integral formulas restrict the solution class |
| [[unmax-low-temperature]] | Older physical-$n_K$ comparison solver: the `logT`→$T^2$ fix (landed) and density-resolution limit (open); the new integral-field formulation is documented separately |
| [[thermal-conducting]] | $T$ as a propagated field; $a(0^+)$ becomes an output; six debugging facts |
| [[known-issues]] | Completed numerical-isothermal failure audit, edge recovery and current bounds, cold quadrature, finite-$m_s$ cost, GIL-bound cells, and bisection asymmetry |

## Methods

- [[isothermal-xi-fit]] — Best single isothermal $\xi$: $-0.57$ below 10 MeV (contours nearly coincide), $+0.74$ at 8–100 MeV (still off at 100–1000 m/s); the $\xi$ each contour needs falls with speed and is panel-independent above ~1000 m/s; the manuscript draws $\xi=0$ since 2026-11-03.
- [[isothermal-xi-temperature-strips]] — Strip-fitted isothermal $\xi$ rises monotonically with $T$: $-0.63$ at 0.01 MeV, $-0.43$ at 3–10 MeV, $-0.18$ at 10–20 MeV, above $+1$ beyond 60 MeV; speed sets $\xi$ below 10 MeV, temperature above.
- [[isothermal-contours-polar-and-row-meshes]] — Isothermal contours recomputed at [v4.9.6]: polar mesh 8–100 MeV (numerical 2282/2291) and log-T row mesh 0.01–10 MeV (1310/1400); verified placement/seam/tolerance, xi cache for retuning, analytic/numerical 1.2–6.7x at high T but 1.0–1.6x at low T; high-T contour crowding at the udd boundary is physical ($v\sqrt{1-a}$ falls to 26 m/s); analytic-recipe choice pending.
- [[nonrelativistic-isothermal-contours]] — Superseded target-search plan; replaced by the polar and row meshes, keeping its method-aware acceptance rules.
- [[nonrelativistic-adiabatic-contour]] — 540 base points plus 209 extensions through 5000 m/s; publication and meeting full analytical xi=+0.07, meeting semi-analytical xi=-0.85, with bands and full-EOS gray regions; `26-10-26.md` verifies 21.17--44.05% lower speeds than the historical reference, with microphysics changes included.
- [[cold-adiabatic-analytical-contours]] — Corrected exact-cold analytical scan: 61 rays and all seven levels through 5000 m/s; notebook and combined plotting data refreshed with method-specific provenance, preserving semi-analytical and numerical results.
- [[notebook-trajectory-figures]] — Figures 4-5 use the 3.5 n0 adiabatic example at T(0+)=0.1 MeV as in the speed plots (MGA, 2026-11-09), giving a(0+)=0.5152 and 189.39 m/s; cold-3n0 bag calibration, disconnected interface pieces and the isothermal example are retained.
- [[fixed-interface-analytical-contours]] — Historical fixed 0.1 MeV comparison, xi=-0.5: 734/734 per method and all 30 semi-analytical 5000 m/s brackets; publication display superseded by the October 26 nonrelativistic comparison, data preserved.
- [[analytical-xi-minus0p85-cluster]] — original `26-10-02.ipynb` comparison and local recovery: connected adiabatic analytical contours and supported 2000 m/s band; seven-level isothermal baseline has 297 accepted/25 outside-window targets, warm numerical curves and 58 cold numerical dots.
- [[isothermal-high-speed-contours]] — `26-10-02.ipynb` calculates all 14 analytical log-temperature levels locally (644 targets), compares saved numerical curves/dots, and resumes pointwise checkpoints; persistent isolated SciPy fixes the macOS import failure, with separate target and per-evaluation progress.
- [[isothermal-notebook-cold-points]] — Six cold 500/2000 m/s roots plus one 10000 m/s root: 65 numerical dots total; bounded 50000/500000 m/s attempts and a tighter cold check remain explicitly unresolved, with reproducible notebook code and checkpoints.
- [[isothermal-mfp-overlay]] — `26-10-14.ipynb`: core criterion at fraction 1e-4 has 33 validated roots spanning 0.515 keV–0.172 MeV, with stable-NM/unit-composition shading down to 1e-4 MeV; not a sharp LTE cutoff.
- [[adiabatic-xi-diagnostics]] — Measured profile xi approaches -1 at high speeds; it fixes semi-analytical speeds to within 0.1%, while full analytical retains composition and integral errors. Best single constant over 50-2000 m/s is xi≈-0.86 (basin -0.845 to -0.89), so -0.85 is already optimal.
- [[steady-front-bvp]] — the physical-$n_K,J_K$ moving-flux BVPs, eigenvalues, EOS reconstruction and compactification, distinguished from the new isobaric integral-field formulation.
- [[isothermal-contour-cluster]] — Piecewise-angular 600-cell isothermal domain, analytical workflow, numerical shell continuation, and failed-cell-only normalized-BVP repair.
- [[isothermal-targeted-shots]] — Latest bounded follow-up: 20 designated targets, a persistent 120-call ceiling, numerical midpoint connectivity checks, and per-target plots.
- [[isothermal-cold-numerical-probes]] — Full BVP solutions at 0.01 MeV recovered at three near-coexistence densities with a layer-resolved initial guess; one tighter check passes, higher-density robustness remains unresolved.
- [[isothermal-log-temperature-contours]] — Downloaded cold run: only 13/427 targets accepted; analytical-proposal timeouts, unconditional continuation and two-density retry termination identified. Includes analytical-envelope comparison and recommendation against an unchanged rerun.
- [[isothermal-contour-repair]] — Predecessor adaptive repair: preserves 362 baseline successes, supplies numerical roots/profiles for the bounded follow-up, and defines contour connectivity by angular adjacency.
- [[two-block-contour-scans]] — the adaptive mesh every contour uses, the 80 MeV seam, and why blocks are never concatenated.
- [[second-law-contours]] — 2026-12-16 numerical contours with second-law interface closures: isothermal speeds 0.22 (high $T$) and 0.094 (low $T$) of $g$ matching on unchanged edges; adiabatic about 0.08 of $T(0^+)=0.1$ MeV between new edges with a neutron-matter-stable band; 2026-12-18 recovery: all adiabatic points accepted and verified to $\le4\times10^{-8}$ above 1000 m/s, 4 isothermal $f=0.9999$ points past the collocation node wall; traps: dead pool workers, thin-band edges, off-branch PNM seeds, isothermal node wall; 2026-12-18 extension: adiabatic panel to 170 MeV, the direct-$udd$ edge meets $1n_0$ at 160.11 MeV (nucleons-only hadronic side: a model statement near the QCD crossover)
- [[second-law-manuscript-figures]] — both sets kept side by side since 2026-12-19: Gibbs/$T(0^+)$ contour PDFs under the original names, second-law PDFs under `*-second-law.pdf` (same rule for `local_analysis_results/All_Plots_new/` copies); Main.tex picks the set; Gibbs Fig. 9 is the owner's 2026-12-03 version (recovered from Orca checkpoint `bd5adc1e`); second-law cells copy the Gibbs cells with 26-12-16 levels, adiabatic axis to 170 MeV, label moves listed; traps: stale `phase_velocity.py` hashes on boundary curves and $\xi$ caches; second-law Fig. 9 dashed closed-form curves stop at the model's own edges (no 2000/5000 m/s)

## Paper

- [[combustion-physics-audit-2026-11-03]] — Referee response and residual plots: positive-temperature cold-limit verification versus exact-zero waiting family, isothermal core accuracy with local cold-tail defects, diagnostic provenance and limited future manuscript fixes.
- [[group-meeting-2026-10-16]] — `26-10-14.md` follows the eight October 8 checklist items and adds the exact-baseline Eq. (35) ceiling comparison, with embedded figures and speaking notes.
- [[combustion-paper]] — active `Latex_writting/Main.tex` build, October 26 REVTeX/subcaption clipping repair, earlier reference repairs, and historical manuscript notes.
- [[manuscript-figure-standard]] — Body-size image text except 17 pt (8 pt printed) contour labels with boxes clipped off the shading; current contours use a dark cool-to-hot palette (MGA, 2026-11-08) and distinct cool/warm excluded regions, with square isothermal log panels extending to 100 MeV; scaling guidance and historical settings.
- [[gw-observables-section]] — settled notation, taiji geometry, the six calibrated cases, recurring citation error.
- [[supernova-quark-oscillations]] — Mathews/Rupp/Boccioli DNP 2026 supernova core oscillations need rapid conversion; laminar fronts move only ~m per ms oscillation.

## Sources

- [[heiselberg-pethick-1993]] — the transport paper everything rests on. Paywalled; local PDF only.

## Open questions

1. $G_{\rm int}$ for a sharp nuclear–quark interface — no literature value ([[kapitza-resistance]]).
2. The older physical-$n_K$ comparison solver's ~8% BVP-vs-reference systematic, seen plateau-free and unexplained ([[unmax-degeneracy]]).
3. Whether the conduction result licenses the "$a(0^+)$ is determined" claim — gated on seed/mesh/schedule independence tests ([[thermal-conducting]]).
4. Reconciling the $3\,\mathrm{Le}$ coefficient generalisation with the corrected HP93 reading ([[lte-composition-bound]]).
5. Whether the relativistic $\gamma_v^2$ factor belongs in every K-diffusion BVP and jump equation ([[diffusion-limited-front]]).
6. Propagating the validated local weak-rate corrections into finite-temperature front solutions; I2-level speed estimates now exist (−3% to −40% for the numerical rate, partly offset by NLO), but no BVP re-solve has measured them ([[massless-finite-temperature-weak-rate]], [[strangeness-reaction-diffusion]]).
7. Predicting the state-dependent diffusive-flux shape parameter $\xi$ without an existing BVP profile; measured values explain the semi-analytical error ([[adiabatic-xi-diagnostics]]).
8. Replacing the prescribed $T(0^+)=5$ MeV slice with a physical thermal interface closure ([[front-speed-phenomenology]]).
9. Which change retired the 196/202/228 m/s reference triple, and what $X_q$ should be recomputed with — the three analytic entry points now differ by up to 30% ([[phase-velocity-overview]], [[gw-observables-section]]).

## Not in this vault

Live code (`RMFsolver/`), notebooks, cluster payloads and LaTeX sources stay in `NSM_related/`. This wiki records *conclusions*; the repo holds the artifacts. Design-history specs remain at `docs/superpowers/specs/` — treat them as archaeology, and prefer this wiki where the two disagree.
