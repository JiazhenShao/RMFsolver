"""Golden values captured from v4.11.0 (e965520a) before the v4.12.0 edits."""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
_rt = ROOT / "local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64"
if sys.platform == "darwin" and _rt.is_dir():
    sys.path.insert(0, str(_rt))
sys.path.insert(0, str(ROOT))
from RMFsolver import phase_velocity as pv
from RMFsolver import constants as const
N0 = 0.16 * const.MeV_fm**3
BAG = 189.1565957288247
out = {}
t = time.time()
for T0p in (0.1, 0.0, 5.0):
    a = pv.analytic_velocity_adiabatic_slow(10.0, 3.5 * N0, BAG, T_0plus=T0p)
    s = pv.semi_analytic_velocity_adiabatic_slow(10.0, 3.5 * N0, BAG, T_0plus=T0p)
    out[f"analytic_T{T0p}"] = {k: a[k] for k in ("u_0minus", "a_0plus", "I2", "A_adb", "success")}
    out[f"semi_T{T0p}"] = {k: s[k] for k in ("u_0minus", "a_0plus", "I2", "success")}
print("analytic+semi", time.time() - t)
t = time.time()
for nb, T in ((3.5, 10.0), (3.0, 10.0)):
    f = pv.solve_front_adiabatic_slow(T, nb * N0, BAG)
    out[f"bvp_{nb}_{T}"] = {k: f[k] for k in ("u_0minus", "a_0plus", "T_0plus", "jB", "path_nodes",
                                               "entropy_flux_jump_per_baryon", "success")}
print("bvp", time.time() - t)
def conv(x):
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    raise TypeError(type(x))
Path(sys.argv[1]).write_text(json.dumps(out, indent=1, default=conv))
print(json.dumps(out, indent=1, default=conv))
