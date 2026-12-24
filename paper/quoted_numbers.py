"""Recompute the numbers quoted in the paper's text: python paper/quoted_numbers.py

Each line shows the printed value, the value computed here, and where it
appears. Numbers the paper takes from other work are not listed.
"""
import numpy as np
from scipy.special import gamma, zeta

from common import (C_M_S, N0, NM_PER_INVERSE_MEV, adiabatic_example, calibrated_bag,
                    isothermal_example, table)

ALPHA_S = 0.4
G_F, THETA_C = 1.16637e-11, np.radians(13.02)   # MeV^-2; Cabibbo angle
MU_B, T = 1200.0, 10.0                          # MeV, reference state of the scaling formulas
PEAK_FREQUENCY_HZ = 2500.0                      # dominant postmerger frequency (cited)
KM_PER_UM = 1e-9

H_D = gamma(8 / 3) * zeta(5 / 3) * (2 * np.pi)**(2 / 3) / 6
Q_D_OVER_MU_B = np.sqrt(4 * np.pi * ALPHA_S * 3 / (18 * np.pi**2))


def gamma_K(muB):
    """Rate coefficient gamma_K of the analytic approximation, MeV."""
    return 128 / (3**8 * 5 * np.pi**3) * (G_F * np.sin(THETA_C) * np.cos(THETA_C))**2 * muB**5


def D_K(muB, T):
    """Landau-damping term of the diffusion coefficient, MeV^-1."""
    return np.pi / (24 * ALPHA_S**2) * (Q_D_OVER_MU_B * muB)**(2 / 3) / (H_D * T**(5 / 3))


def debye_over_landau(T_over_muB):
    return np.pi**3 / (12 * H_D) * (T_over_muB / Q_D_OVER_MU_B)**(1 / 3)


def temperature_at_ratio(ratio):
    return MU_B * Q_D_OVER_MU_B * (ratio * 12 * H_D / np.pi**3)**3


def interface_mode_coefficient(T=1.0, frequency_hz=1000.0, amplitude_um=1.0):
    """u_iso/v_osc for c_s = 1, n_crit = n_0, dn_B/dr = n_0/km, lambda_n = 1/2."""
    relative_compression = amplitude_um * KM_PER_UM
    u = np.sqrt(27 * relative_compression * D_K(MU_B, T) * gamma_K(MU_B) * MU_B * T**2 / N0)
    return u * C_M_S / (2 * np.pi * frequency_hz * amplitude_um * 1e-6)


def main():
    adiabatic, isothermal = adiabatic_example(), isothermal_example()
    edges = table("isothermal_boundaries")
    transport = np.sqrt(D_K(MU_B, T) * gamma_K(MU_B))
    length = np.sqrt(D_K(MU_B, T) / gamma_K(MU_B)) * NM_PER_INVERSE_MEV
    y_mid = 9 * np.pi * T / MU_B
    adiabatic_prefactor = np.sqrt(9 * np.pi**(7 / 3) / (4 * np.sqrt(2) * H_D * ALPHA_S**(5 / 3))
                                  * gamma_K(MU_B) / MU_B * 24 / 7)
    rows = (
        ("U_bag^(1/4) [MeV]", "189.1566", f"{calibrated_bag():.4f}", "App. A, Sec. V"),
        ("u(0-) [m/s], adiabatic example", "189", f"{adiabatic['u_0minus'] * C_M_S:.2f}", "Sec. V A, Fig. 5"),
        ("y_K(0+), adiabatic example", "0.52", f"{adiabatic['a_0plus']:.4f}", "Sec. V A"),
        ("y_K(0+), isothermal example", "0.15", f"{isothermal['a_0plus']:.4f}", "Fig. 3 caption"),
        ("udd edge / transition density, T = 0", "about 2", f"{edges['outer_x'][0] / edges['inner_x'][0]:.2f}",
         "Sec. II A, Fig. 6"),
        ("isothermal speed prefactor [m/s]", "210", f"{transport / np.sqrt(2) * C_M_S:.1f}", "Eq. (23)"),
        ("adiabatic speed prefactor [m/s]", "180", f"{adiabatic_prefactor * C_M_S:.1f}", "Eq. (33)"),
        ("T [MeV] where y_K^mid = 1", "40", f"{T / y_mid:.1f}", "Eq. (25)"),
        ("L_far [nm]", "430", f"{length / y_mid:.0f}", "Eq. (26); see note"),
        ("L_near y_K(0+) [nm]", "140", f"{np.sqrt(2) * length:.0f}", "Eq. (28)"),
        ("isothermality bound [m/s]", "100",
         f"{np.pi**2 / (12 * zeta(3) * ALPHA_S * T * 100 / NM_PER_INVERSE_MEV) * C_M_S:.0f}",
         "Eq. (31)"),
        ("u_iso/v_osc coefficient", "1.7", f"{interface_mode_coefficient():.2f}", "Eq. (34)"),
        ("h_D", "1.81", f"{H_D:.4f}", "App. B, Eq. (B4)"),
        ("Debye/Landau ratio over (T/mu_B)^(1/3)", "about 2", f"{debye_over_landau(1.0):.2f}",
         "App. B, Eq. (B4)"),
        ("T [MeV] where Debye = Landau", "120", f"{temperature_at_ratio(1.0):.0f}", "App. B, Eq. (B4)"),
        ("T [MeV] where Debye = Landau/2", "15", f"{temperature_at_ratio(0.5):.1f}", "App. B, Eq. (B4)"),
        ("tau_hydro = 1/f_peak [ms]", "0.4", f"{1e3 / PEAK_FREQUENCY_HZ:.1f}", "Sec. VI"),
    )
    print(f"{'quantity':40s}{'paper':>10s}{'here':>11s}   where")
    for name, printed, computed, where in rows:
        print(f"{name:40s}{printed:>10s}{computed:>11s}   {where}")
    print("\nNote: Eq. (26) prints 430 nm, but the formula in its first line gives 406 nm.")


if __name__ == "__main__":
    main()
