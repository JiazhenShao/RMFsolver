# Matched current-solver boundary profiles

Both four-panel figures use fresh calls to `solve_front_adiabatic_slow` and `solve_front_isothermal_slow`, with T(0-) = 10 MeV, nB(0-) = 3 n0, U_bag^(1/4) = 180 MeV, a(0+) = 0.538, massless quarks and QMCRMF3 pure neutron matter. The interface fraction is prescribed in both cases, not independently maximized. The current microphysics uses the approximate modified Madsen rate with (muB/3)^5 and alpha_s = 0.4, not the exact phase-space rate.

Run the next cell to recompute both profiles. The plotting cells also run from the saved CSV files, but reject them if the solver sources or data hashes have changed. The older trajectory calculations are retained separately below.