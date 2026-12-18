# Tunable profile-generation parameters
T_0MINUS_MEV = 10.0
NB_0MINUS_OVER_N0 = 3.0
ADIABATIC_NB_0MINUS_OVER_N0 = 3.5
COLD_TRANSITION_NB_OVER_N0 = 3.0
T_0PLUS_MEV = 5.0
ISOTHERMAL_INTERFACE = "chemical_potential_matching"
ISOBAR_MUK_MAX_MEV = 60.0
ISOBAR_SAMPLES = 301
MS_MEV = 0.0
N0_FM3 = 0.16
NM_TYPE = "PNM"
TAIL_EPS = 1.0e-8
N_MESH = 300
TOL_BVP = 1.0e-5
MAX_NODES = 50000
PATH_RTOL = 1.0e-6
OUTPUT_DIRECTORY = "local_analysis_results/All_Plots_new"
SCIPY_RUNTIME = "local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64"

import hashlib
import importlib
import json
from pathlib import Path
import sys
import time

ROOT = Path.cwd()
if not (ROOT / "RMFsolver/phase_velocity.py").is_file():
    raise RuntimeError("Run this cell from the NSM_related project root")
runtime_path = ROOT / SCIPY_RUNTIME
if "scipy" not in sys.modules and runtime_path.is_dir():
    sys.path.insert(0, str(runtime_path))
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import brentq
from RMFsolver import constants, phase_velocity

# Reload the live API rather than reusing an earlier notebook import.
phase_velocity = importlib.reload(phase_velocity)
n0_mev3 = N0_FM3 * constants.MeV_fm**3
cold_muB = phase_velocity.muB_from_nB_physical(COLD_TRANSITION_NB_OVER_N0 * n0_mev3, 0.0)
cold_pressure = phase_velocity.PNM(cold_muB, 0.0)
U_BAG_ONE_FOURTH_MEV = float((phase_velocity.PQM(cold_muB, 0.0, 0.0, 0.0, ms=MS_MEV)
                            - cold_pressure)**0.25)
controls = dict(tail_eps=TAIL_EPS, n_mesh=N_MESH, tol_bvp=TOL_BVP,
                max_nodes=MAX_NODES, path_rtol=PATH_RTOL)
common = dict(B_one_forth=U_BAG_ONE_FOURTH_MEV,
              ms=MS_MEV, NM_type=NM_TYPE, return_profile=True, **controls)
output_directory = ROOT / OUTPUT_DIRECTORY
output_directory.mkdir(parents=True, exist_ok=True)
metadata = {
    "inputs": {"T_0minus_MeV": T_0MINUS_MEV, "nB_0minus_over_n0": NB_0MINUS_OVER_N0,
               "adiabatic_nB_0minus_over_n0": ADIABATIC_NB_0MINUS_OVER_N0,
               "U_bag_one_fourth_MeV": U_BAG_ONE_FOURTH_MEV,
               "cold_transition_nB_over_n0": COLD_TRANSITION_NB_OVER_N0,
               "T_0plus_adiabatic_MeV": T_0PLUS_MEV, "isothermal_interface": ISOTHERMAL_INTERFACE,
               "ms_MeV": MS_MEV, "n0_fm3": N0_FM3, "NM_type": NM_TYPE,
               "RMF_parameter": "paraQMCRMF3"},
    "controls": controls,
    "cold_calibration": {"muB_MeV": float(cold_muB), "pressure_MeV4": float(cold_pressure),
                         "relative_pressure_residual": float(phase_velocity.PQM(
                             cold_muB, 0.0, U_BAG_ONE_FOURTH_MEV, 0.0, ms=MS_MEV) / cold_pressure - 1)},
    "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in (ROOT / "RMFsolver").glob("*.py")},
    "runtime": {"python": sys.version, "scipy": scipy.__version__, "scipy_path": scipy.__file__},
    "results": {},
}
matched_profiles = {}
for closure, solver in (("adiabatic", phase_velocity.solve_front_adiabatic_slow),
                        ("isothermal", phase_velocity.solve_front_isothermal_slow)):
    started = time.perf_counter()
    # NaN selects the solver's isothermal chemical-potential matching ceiling.
    interface = (dict(T_0plus=T_0PLUS_MEV) if closure == "adiabatic"
                 else dict(a_0plus=np.nan, interface_closure="gibbs"))   # published Gibbs ceiling; v4.11.0 default is second_law
    density_ratio = ADIABATIC_NB_0MINUS_OVER_N0 if closure == "adiabatic" else NB_0MINUS_OVER_N0
    front = solver(T_0MINUS_MEV, nB_0minus=density_ratio * n0_mev3, **common, **interface)
    if not front.get("success"):
        raise RuntimeError(f"{closure}: {front.get('status')}: {front.get('message')}")
    if (front["hydrodynamic_model"] != "nonrelativistic_isobaric"
            or front["rate_approximation"] != "madsen_muB_over_3" or front["alpha_s"] != 0.4):
        raise RuntimeError("Unexpected hydrodynamics or microphysics; review this example")
    matched_profiles[closure] = front
    fields = ("x", "a", "u", "P", "e", "h", "nB", "nK", "muB", "muK", "T", "Gamma_K", "jK", "dnK_dx")
    profile = pd.DataFrame({key: front[key] for key in fields})
    profile["D"] = front["D_K"]
    upstream = {key: float(front.get(key + "_0minus", np.nan)) for key in fields}
    upstream.update(x=0.0, D=np.nan, jK=front["jB"] * front["a_0minus"])
    table = pd.concat([pd.DataFrame([upstream]), profile], ignore_index=True)
    endpoint_tag = f"T0plus{T_0PLUS_MEV:g}" if closure == "adiabatic" else "muMatched"
    density_tag = f"{density_ratio:g}".replace(".", "p")
    csv_path = output_directory / f"{closure}_slow_T10_nB{density_tag}n0_cold3n0_{endpoint_tag}.csv"
    table.to_csv(csv_path, index=False)
    np.savez_compressed(csv_path.with_suffix(".npz"),
                        **{key: value for key, value in front.items() if isinstance(value, np.ndarray)})
    scalar_keys = ("success", "status", "hydrodynamic_model", "rate_approximation", "alpha_s",
                   "jB", "u_0minus", "u_0plus", "u_inf", "T_0plus", "T_inf", "muB_inf", "a_0plus",
                   "bvp_nodes", "bvp_max_rms_residual", "closure_error_max",
                   "constitutive_residual_norm", "reaction_residual_norm",
                   "diffusion_integral_residual_norm", "conservation_errors")
    summary = {key: front[key] for key in scalar_keys}
    summary.update(solver=solver.__name__, nB_0minus_over_n0=density_ratio,
                   csv=str(csv_path.relative_to(ROOT)),
                   csv_sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest(),
                   elapsed_seconds=time.perf_counter() - started,
                   boundary_residuals=front["boundary_residuals"].tolist(),
                   last_x_nm=float(front["x"][-1] * constants.MeV_fm * 1e-6),
                   last_a=float(front["a"][-1]),
                   u_0minus_m_s=float(front["u_0minus"] * constants.c_SI))
    metadata["results"][closure] = summary
    print(f"{closure}: {solver.__name__}, u(0-) = {front['u_0minus'] * constants.c_SI:.6f} m/s; "
          f"T(0+) = {front['T_0plus']:.6f} MeV; T(inf) = {front['T_inf']:.6f} MeV")
    print(f"  conservation error = {max(front['conservation_errors'].values()):.2e}; "
          f"BVP residual = {front['bvp_max_rms_residual']:.2e}; "
          f"{len(profile)} samples through {summary['last_x_nm']:.2f} nm")
    print(f"  saved {csv_path.relative_to(ROOT)}", flush=True)

front = matched_profiles["isothermal"]
muK_isobar = np.linspace(0.0, ISOBAR_MUK_MAX_MEV, ISOBAR_SAMPLES)
muB_isobar = np.array([brentq(
    lambda muB: phase_velocity.PQM(muB, muK, U_BAG_ONE_FOURTH_MEV, T_0MINUS_MEV, ms=MS_MEV)
    - front["P_0minus"], 0.5 * front["muB_inf"], 1.5 * front["muB_inf"], xtol=1e-10)
    for muK in muK_isobar])
np.savez_compressed(output_directory / "isothermal_mu_plane_plot_data.npz",
    muB_isobar=muB_isobar, muK_isobar=muK_isobar,
    muB_profile=front["muB"], muK_profile=front["muK"],
    muB_0plus=front["muB_0plus"], muK_0plus=front["muK_0plus"],
    muB_inf=front["muB_inf"], muK_inf=0.0, muB_0minus=front["muB_0minus"],
    T_0minus=T_0MINUS_MEV, nB_0minus_over_n0=NB_0MINUS_OVER_N0,
    B_one_forth=U_BAG_ONE_FOURTH_MEV)  # Legacy bag key retained for the plotting reader.

(output_directory / "matched_boundary_profiles.json").write_text(json.dumps(metadata, indent=2) + "\n")
print("Both profiles use the approximate modified Madsen rate, (muB/3)^5, and alpha_s = 0.4.")
