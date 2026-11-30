"""Compare integer interface temperatures for a denser adiabatic example."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64"))
from RMFsolver import constants, phase_velocity

metadata = json.loads((ROOT / "local_analysis_results/All_Plots_new/matched_boundary_profiles.json").read_text())
rows = []
for temperature in (2.0, 3.0, 4.0, 5.0):
    front = phase_velocity.solve_front_adiabatic_slow(
        10.0, 3.5 * 0.16 * constants.MeV_fm**3,
        metadata["inputs"]["U_bag_one_fourth_MeV"], T_0plus=temperature,
        return_profile=False, **metadata["controls"])
    if not front["success"]:
        raise RuntimeError(front["message"])
    row = {"nB_0minus_over_n0": 3.5, "T_0plus_MeV": temperature,
           "a_0plus": front["a_0plus"], "T_inf_MeV": front["T_inf"],
           "speed_m_s": front["u_0minus"] * constants.c_SI,
           "conservation_errors": front["conservation_errors"]}
    rows.append(row)
    print(json.dumps(row), flush=True)
(ROOT / "local_analysis_results/All_Plots_new/adiabatic_example_density_scan.json").write_text(
    json.dumps({"U_bag_one_fourth_MeV": metadata["inputs"]["U_bag_one_fourth_MeV"],
                "T_0minus_MeV": 10.0, "rows": rows}, indent=2) + "\n")
