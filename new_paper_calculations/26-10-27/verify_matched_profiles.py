"""Check the displayed examples against tighter spatial and tail controls."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64"))
import numpy as np
from scipy.interpolate import PchipInterpolator
from RMFsolver import constants, phase_velocity

directory = ROOT / "local_analysis_results/All_Plots_new"
metadata = json.loads((directory / "matched_boundary_profiles.json").read_text())
report = {}
for closure in ("adiabatic", "isothermal"):
    base = metadata["results"][closure]
    controls = dict(metadata["controls"], n_mesh=600, tol_bvp=1e-6, tail_eps=1e-9)
    inputs = metadata["inputs"]
    interface = dict(T_0plus=inputs["T_0plus_adiabatic_MeV"]) if closure == "adiabatic" else dict(a_0plus=np.nan)
    refined = getattr(phase_velocity, "solve_front_" + closure + "_slow")(
        inputs["T_0minus_MeV"], base["nB_0minus_over_n0"] * inputs["n0_fm3"] * constants.MeV_fm**3,
        inputs["U_bag_one_fourth_MeV"], **interface,
        return_profile=True, **controls)
    assert refined["success"], refined["message"]
    flux_change = abs(refined["jB"] / base["jB"] - 1)
    assert flux_change < 1e-5, (closure, flux_change)
    profile = np.genfromtxt(ROOT / base["csv"], delimiter=",", names=True)[1:]
    x_nm = profile["x"] * constants.MeV_fm * 1e-6
    visible = x_nm <= 6000.0
    interpolated = PchipInterpolator(refined["x"], refined["a"])(profile["x"][visible])
    composition_difference = float(np.max(np.abs(interpolated - profile["a"][visible])))
    assert composition_difference < 1e-5, (closure, composition_difference)
    sample = np.linspace(0, len(profile) - 1, 9, dtype=int)
    for index in sample:
        row = profile[index]
        micro = phase_velocity._exact_kaon_transport_rate(row["muB"], row["muK"], row["T"])
        np.testing.assert_allclose(row["Gamma_K"], micro["Gamma_K"], rtol=1e-10)
        transport = phase_velocity._microphysics_from_quark_state_energy(row["muB"], row["T"])
        np.testing.assert_allclose(1 / row["D"], transport["invD"], rtol=1e-10)
    report[closure] = {
        "controls": controls, "success": refined["success"],
        "relative_flux_change": flux_change,
        "max_visible_composition_difference": composition_difference,
        "conservation_errors": refined["conservation_errors"],
        "bvp_max_rms_residual": refined["bvp_max_rms_residual"],
        "microphysics_samples_checked": len(sample),
    }
    print(closure, json.dumps(report[closure]), flush=True)
(directory / "matched_boundary_profiles_validation.json").write_text(json.dumps(report, indent=2) + "\n")
