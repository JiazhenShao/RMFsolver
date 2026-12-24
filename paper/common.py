"""Shared settings for the scripts that reproduce the paper's figures and numbers.

The paper uses the interface conditions that maximize the front speed in its
own framework: chemical-potential matching for the isothermal front
(interface_closure="gibbs") and T(0+) = 0.1 MeV for the adiabatic front
(interface_closure="prescribed"). Neither is the package default, so every
script here passes them explicitly.
"""
from pathlib import Path

import numpy as np

from RMFsolver import constants, phase_velocity as pv

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUTPUT = HERE / "output"

N0 = 0.16 * constants.MeV_fm**3      # n_0 = 0.16 fm^-3 in MeV^3
BAG = 189.1565957288247              # U_bag^(1/4) in MeV: T = 0 transition at 3 n_0
T_0PLUS = 0.1                        # MeV, adiabatic interface temperature in the paper
C_M_S = constants.c_SI
NM_PER_INVERSE_MEV = constants.MeV_fm * 1e-6

# Polar coordinates of the scan meshes:
# (n_B/n_0 - 1)/4.5 = rho cos(theta), T/(120 MeV) = rho sin(theta).
X_ORIGIN, X_SCALE, T_SCALE = 1.0, 4.5, 120.0


def to_physical(rho, theta):
    """Polar (rho, theta) -> (n_B(0-)/n_0, T(0-) in MeV)."""
    return X_ORIGIN + X_SCALE * rho * np.cos(theta), T_SCALE * rho * np.sin(theta)


def to_polar(x, T):
    across, up = (x - X_ORIGIN) / X_SCALE, T / T_SCALE
    return np.hypot(across, up), np.arctan2(up, across)


def table(name):
    """One of the saved scan tables in paper/data, as a dict of arrays."""
    with np.load(DATA / f"{name}.npz") as data:
        return {key: data[key] for key in data.files}


def output_path(filename):
    OUTPUT.mkdir(exist_ok=True)
    return OUTPUT / filename


def calibrated_bag():
    """U_bag^(1/4) that puts the T = 0 nuclear-quark transition at n_B = 3 n_0."""
    muB = pv.muB_from_nB_physical(3.0 * N0, 0.0)
    return float((pv.PQM(muB, 0.0, 0.0, 0.0, ms=0.0) - pv.PNM(muB, 0.0))**0.25)


def _checked(front):
    if not front.get("success"):
        raise RuntimeError(f"front solve failed: {front.get('status')}: {front.get('message')}")
    return front


def adiabatic_example():
    """Figs. 4 and 5: n_B(0-) = 3.5 n_0, T(0-) = 10 MeV, T(0+) = 0.1 MeV."""
    return _checked(pv.solve_front_adiabatic_slow(
        10.0, 3.5 * N0, BAG, T_0plus=T_0PLUS, interface_closure="prescribed",
        tol_bvp=1e-5, return_profile=True))


def isothermal_example():
    """Fig. 3: n_B(0-) = 3 n_0, T = 10 MeV, chemical-potential matching."""
    return _checked(pv.solve_front_isothermal_slow(
        10.0, 3.0 * N0, BAG, interface_closure="gibbs",
        tol_bvp=1e-5, return_profile=True))
