"""Check numerical claims and explicitly exclude nonfinite collocation diagnostics."""
import json

import numpy as np

from check_limit import OUT, snapshot

data = json.loads((OUT / "limit-results.json").read_text())
seeds = json.loads((OUT / "tight-seeds.json").read_text())
checks = []
for case in data["cases"]:
    warm = [v for v in case["temperatures"] if v["T_0plus"] > 0]
    assert all(v["derivative"] < 0 for v in case["temperatures"])
    assert np.all(np.diff([v["speed_m_s"] for v in warm]) > 0)
    assert all(v["speed_m_s"] < case["cold"]["speed_m_s"] for v in warm)
    assert all(v["endpoint_invD"] > 0 and not v["endpoint_D_is_infinite"] for v in warm)
    assert all(v["T_0plus"] == v["endpoint_T_used"] for v in warm)
    cold = case["temperatures"][-1]
    assert cold["endpoint_invD"] == 0 and cold["endpoint_D_is_infinite"]
    small = [v for v in warm if 1e-12 <= v["T_0plus"] <= 1e-6]
    exponent = float(np.polyfit(np.log([v["T_0plus"] for v in small]),
                                np.log([v["relative_deficit"] for v in small]), 1)[0])
    assert abs(exponent-1/3) < 1e-3
    table_error = max(abs(v["relative_to_default"]) for v in case["table_refinements"] if v["success"])
    assert table_error < 2e-8
    integration_error = max(abs(v["relative_to_default_scalar"]) for v in case["scalar_checks"])
    assert integration_error < 1e-8
    fresh = [v for v in seeds["checks"] if v["T_0minus"] == case["T_0minus"]]
    assert len(fresh) == 3 and all(v["clean_collocation_check"] for v in fresh)
    spread = float(np.ptp([v["jB"] for v in fresh])/np.mean([v["jB"] for v in fresh]))
    assert spread < 1e-9
    assert all(max(v["conservation_errors"].values()) < 1e-8 for v in fresh)
    assert all(max(v[k] for k in ["constitutive_residual_norm", "reaction_residual_norm",
                                 "diffusion_integral_residual_norm"]) < 5e-7 for v in fresh)
    invalid = [v for v in case["bvp_checks"] if not np.isfinite(v["bvp_max_rms_residual"])]
    assert len(invalid) == 3 and all(v["refinement"] == "tight_mesh" for v in invalid)
    checks.append(dict(T_0minus=case["T_0minus"], density_over_n0=case["density_over_n0"],
        cold_speed_m_s=case["cold"]["speed_m_s"], fitted_deficit_exponent=exponent,
        path_refinement_max_relative_change=table_error,
        scalar_refinement_max_relative_change=integration_error,
        clean_tight_seed_relative_spread=spread,
        clean_tight_bvp_max_relative_to_scalar=max(abs(v["relative_to_scalar"]) for v in fresh),
        clean_tight_bvp_max_rms=max(v["bvp_max_rms_residual"] for v in fresh),
        clean_tight_max_conservation_error=max(max(v["conservation_errors"].values()) for v in fresh),
        nonfinite_rms_trials_excluded=len(invalid)))
unchanged = snapshot() == data["source_hashes_before"]
assert unchanged and data["protected_files_unchanged"] and seeds["protected_files_unchanged"]
summary = dict(verification_passed=True, protected_files_unchanged=unchanged,
               clean_tight_seed_checks=len(seeds["checks"]), cases=checks)
(OUT / "verification.json").write_text(json.dumps(summary, indent=2)+"\n")
print(json.dumps(summary, indent=2))
