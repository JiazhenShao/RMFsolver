---
summary: Entropy-flux continuity J_S(0+)=J_S(0-) as the adiabatic fourth interface condition replaces T(0+)=0.1 MeV; it is the fastest second-law-allowed interface, and it lowers speeds to a median 0.086 of the published contour (example 189 to 31 m/s) while moving T(0+) to 5-60 MeV.
status: open-question
updated: 2026-12-17
tags: [physics, closure, entropy, interface, adiabatic, contour]
---

# Entropy-flux continuity as the adiabatic interface closure

Proposed by JS on 2026-12-15, building on LB's Main.tex comment and [[interface-second-law]]. It has not yet been adopted in the manuscript.
The production contour on the published mesh rule, with solver support (`interface_closure="second_law"`), is in [[second-law-contours]] (2026-12-16). It supersedes the grid numbers below where they differ.
The adiabatic BVP conserves $P$, $h/n_B$, $j_B$, and $J_K(0^+)=j_B$. That leaves one interface unknown; see [[interface-closure]]. The current contour fixes it with $T(0^+)=0.1$ MeV, and that choice violates the second law at every point.
Instead, impose

$$
\frac{h/n_B-\mu_B-\mu_K}{T}\Big|_{0^+}=\frac{s}{n_B}\Big|_{0^-}.
$$

The BVP speed rises monotonically with $a(0^+)$, and $J_S(0^+)$ falls as $a(0^+)$ rises along the adiabat. Equality is therefore the **largest speed the second law allows**, a reversible interface.
Checked at $3.5n_0$, 10 MeV: $a(0^+)=\{0.25,0.5,0.75,1,1.1\}\times a_{\rm sat}$ give 6.8, 14.1, 22.1, 31.1 and 35.0 m/s.

## Results on the manuscript domain (91×51 grid, cold-$3n_0$ bag, massless quarks)

| outcome | points | meaning |
|---|---|---|
| front | 2752 (2714 solved) | $0<a(0^+)<1$ from saturation |
| quark matter not favored | 802 | no positive-$T$ equilibrated endpoint (old blue region) |
| neutron matter stable | 224 | $s/n_B(\infty)<s/n_B(0^-)$: a band beside the blue region, 62–88 MeV at $1n_0$, thin near $2.9n_0$ below 30 MeV |
| direct $udd$ | 863 | the adiabat reaches $a=1$ with $J_S\ge J_S(0^-)$ |

- Speeds run from $10^{-3}$ to about $2.6\times10^3$ m/s. Over the 1821 points shared with the published contour, the ratio new/old has median 0.086, 10–90% range 0.020–0.17, and maximum 0.20.
- Examples: at $3.5n_0$, 10 MeV, 189 becomes 31 m/s; at $4.5n_0$, 0.5 MeV, 961 becomes 191 m/s; at $2n_0$, 80 MeV, 411 becomes 13 m/s.
- $T(0^+)$ becomes an output of 5–60 MeV. A cold upstream heats: at $T(0^-)=0.5$ MeV, $T(0^+)\approx18$–33 MeV. $T(0^+)>T(0^-)$ at 624 of 2752 points.
- The direct-conversion edge moves out at high $T$: the region between the old orange edge and about 125 MeV at low density now holds ordinary fronts. Below about 60 MeV the edge barely moves ($5.25n_0$).
- Speeds climb steeply as $a(0^+)\to1$ at that edge. The 500 and 1000 m/s contours hug it, and 38 points with $a(0^+)\ge0.85$ remain unsolved.

⚠ BVP failures near $a(0^+)\to1$ ("maximum number of mesh nodes") are numerical, not physical. Continuation in $a(0^+)$ with `continuation_state` (not `continuation`) and `n_mesh=1000`, `max_nodes=400000` recovered 168 of 206. One recovered point, $3.65n_0$ at 115 MeV with $a=0.996$, gives 2593 m/s against 666 m/s at its neighbor. Treat speeds above about 1000 m/s as unverified.

## Files

`new_paper_calculations/26-12-15-entropy/`:

- `entropy_closure_scan.py`: own adiabat continuation in $\mu_K$, then `solve_front_adiabatic_slow(a_0plus=...)`.
- `recover_failures.py`: the continuation recovery above.
- Results: `entropy_closure_scan_recovered.json`.
- Figure: `entropy-closure-contour.png` and `.pdf`. The dashed line on it is the old $T(0^+)=0.1$ MeV orange edge.

The earlier `interface_entropy_scan.py` gives the $T(0^+)=0.1$ MeV violation map. No solver source changed.

## Open

- Whether a reversible interface is physical, or whether the interface microphysics (see [[kapitza-resistance]], [[interface-temperature-jump]]) produces entropy that lowers $a(0^+)$ further. Equality is an upper bound on speed, not a prediction.
- The isothermal analogue is the affinity ceiling $\mu_n(0^-)=\mu_B(0^+)+\mu_K(0^+)$ in [[interface-second-law]]. It was rescanned on 2026-12-16; see [[second-law-contours]].
