"""Repeat tight seeds with the default tail, rejecting nonfinite BVP diagnostics.

The more extreme tail_eps=1e-10/tol_bvp=1e-7 trials in check_limit.py produced
finite physical residuals but NaN collocation RMS diagnostics. They remain saved
as qualified evidence, not clean collocation convergence checks.
"""
import json
import time

import numpy as np

from check_limit import OUT, BAG, N0, OPTIONS, compact, pv, snapshot

if __name__ == "__main__":
    baseline = json.loads((OUT / "limit-results.json").read_text())
    result = dict(settings=dict(OPTIONS, n_mesh=1000, tol_bvp=1e-7), checks=[])
    for case in baseline["cases"]:
        reference = next(row for row in case["temperatures"] if row["T_0plus"] == 1e-12)
        for factor in (0.1, 1.0, 10.0):
            started = time.monotonic()
            solved = pv.solve_front_adiabatic_slow(case["T_0minus"], case["density_over_n0"]*N0,
                BAG, T_0plus=1e-12, jB_guess=factor*reference["jB"], **result["settings"])
            row = dict(compact(solved), T_0minus=case["T_0minus"],
                density_over_n0=case["density_over_n0"], seed_factor=factor,
                relative_to_scalar=solved.get("jB", np.nan)/reference["jB"]-1,
                elapsed_seconds=time.monotonic()-started,
                conservation_errors=solved.get("conservation_errors", {}),
                bvp_status=solved.get("bvp_status"), solution_method=solved.get("solution_method"))
            row["clean_collocation_check"] = bool(solved["success"] and
                np.isfinite(row["bvp_max_rms_residual"]) and
                row["bvp_max_rms_residual"] <= result["settings"]["tol_bvp"])
            result["checks"].append(row)
            print(row, flush=True)
            (OUT / "tight-seeds.json").write_text(json.dumps(result, indent=2)+"\n")
    result["protected_files_unchanged"] = snapshot() == baseline["source_hashes_before"]
    (OUT / "tight-seeds.json").write_text(json.dumps(result, indent=2)+"\n")
