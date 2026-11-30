# Isothermal contours (2026-10-27 production)

Numerical speeds from `solve_front_isothermal_slow(initial_guess_mode="auto")` and analytical speeds from `analytic_velocity_isothermal_slow`, `RMFsolver` [v4.9.6]: massless quarks, QMC-RMF3 pure neutron matter, $\alpha_s=0.4$, revised Madsen rate, non-relativistic equations.
Above 10 MeV the points lie on a polar mesh between the two gray boundaries; below 10 MeV on 40 logarithmic temperature rows.
No point is evaluated inside a gray region, failed points stay holes, and contours are refined for display only.
The payloads live in `new_paper_calculations/26-10-27/isothermal/`; these cells call no solver.
Each figure cell writes PNG/PDF to `local_analysis_results/All_Plots_new/` and the PDF included by `Latex_writting/Main.tex` to `Latex_writting/Hydrodynamical combustion/Plots/`, so recompiling the manuscript picks up any change made here.