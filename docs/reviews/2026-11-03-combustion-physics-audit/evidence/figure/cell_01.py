# Tunable profile-generation parameters
T_0MINUS_MEV = 10.0
NB_0MINUS_OVER_N0 = 3.0
U_BAG_ONE_FOURTH_MEV = 180.0
A_0PLUS = 0.538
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
from RMFsolver import constants, phase_velocity

# Reload the live API rather than reusing an earlier notebook import.
phase_velocity = importlib.reload(phase_velocity)
n0_mev3 = N0_FM3 * constants.MeV_fm**3
controls = dict(tail_eps=TAIL_EPS, n_mesh=N_MESH, tol_bvp=TOL_BVP,
                max_nodes=MAX_NODES, path_rtol=PATH_RTOL)
common = dict(nB_0minus=NB_0MINUS_OVER_N0 * n0_mev3,
              B_one_forth=U_BAG_ONE_FOURTH_MEV, a_0plus=A_0PLUS,
              ms=MS_MEV, NM_type=NM_TYPE, return_profile=True, **controls)
output_directory = ROOT / OUTPUT_DIRECTORY
output_directory.mkdir(parents=True, exist_ok=True)
metadata = {
    "inputs": {"T_0minus_MeV": T_0MINUS_MEV, "nB_0minus_over_n0": NB_0MINUS_OVER_N0,
               "U_bag_one_fourth_MeV": U_BAG_ONE_FOURTH_MEV, "a_0plus": A_0PLUS,
               "ms_MeV": MS_MEV, "n0_fm3": N0_FM3, "NM_type": NM_TYPE,
               "RMF_parameter": "paraQMCRMF3"},
    "controls": controls,
    "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in (ROOT / "RMFsolver").glob("*.py")},
    "runtime": {"python": sys.version, "scipy": scipy.__version__, "scipy_path": scipy.__file__},
    "results": {},
}
matched_profiles = {}
for closure, solver in (("adiabatic", phase_velocity.solve_front_adiabatic_slow),
                        ("isothermal", phase_velocity.solve_front_isothermal_slow)):
    started = time.perf_counter()
    front = solver(T_0MINUS_MEV, **common)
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
    csv_path = output_directory / f"{closure}_slow_T10_nB3n0_Ubag180_a0p538.csv"
    table.to_csv(csv_path, index=False)
    np.savez_compressed(csv_path.with_suffix(".npz"),
                        **{key: value for key, value in front.items() if isinstance(value, np.ndarray)})
    scalar_keys = ("success", "status", "hydrodynamic_model", "rate_approximation", "alpha_s",
                   "jB", "u_0minus", "u_0plus", "u_inf", "T_0plus", "T_inf", "a_0plus",
                   "bvp_nodes", "bvp_max_rms_residual", "closure_error_max",
                   "constitutive_residual_norm", "reaction_residual_norm",
                   "diffusion_integral_residual_norm", "conservation_errors")
    summary = {key: front[key] for key in scalar_keys}
    summary.update(solver=solver.__name__, csv=str(csv_path.relative_to(ROOT)),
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

(output_directory / "matched_boundary_profiles.json").write_text(json.dumps(metadata, indent=2) + "\n")
print("Both profiles use the approximate modified Madsen rate, (muB/3)^5, and alpha_s = 0.4.")
