"""Sample the full-analytical adiabatic speed (xi=-0.85) finely along the 30 numerical contour rays.

Writes analytic_ray_samples.npz: per ray, rho samples with u and a at T_0plus = 0 and 0.1 MeV.
xi enters only through (1 + xi*a), so any other xi follows by rescaling. Read-only on project data.
"""
import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "1"
import sys, time, warnings
import numpy as np
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
HERE = os.path.dirname(os.path.abspath(__file__))
B, XI0, N_SAMPLES = 189.1565957288247, -0.85, 90


def point(args):
    warnings.simplefilter("ignore")
    import RMFsolver.constants as const
    import RMFsolver.phase_velocity as pv
    T0, f = args
    out = []
    for T0plus in (0.0, 0.1):
        q = pv.analytic_velocity_adiabatic_slow(T0, f * 0.16 * const.MeV_fm**3, B, T_0plus=T0plus, xi=XI0)
        if q["success"] and q["front_exists"]:
            out += [q["velocity_m_s"], q["a_0plus"]]
        elif q["success"]:                       # no front: zero speed
            out += [0.0, 0.0]
        else:                                    # a >= 1 or no equilibrium beyond the hot edge: above all levels
            out += [np.inf, 1.0] if "0 < a_0plus < 1" in q["message"] or "denominator" in q["message"] else [np.nan, np.nan]
    return out


if __name__ == "__main__":
    nonrel = np.load(ROOT + "/new_paper_calculations/26-10-24/T0plus0p1-adiabatic-slow.npy", allow_pickle=True).item()
    ext = np.load(ROOT + "/new_paper_calculations/26-10-26/nonrel-contour-extension.npy", allow_pickle=True).item()
    theta = np.asarray(nonrel["contour_theta_axis_rad"], float)
    rho_out = np.asarray(nonrel["ray_rho_outer_boundary_grid"], float).reshape(len(theta), -1)[:, 0]
    rows = [ext["rays"][i] for i in range(len(theta))]
    to_rho = lambda p: np.hypot((p["nB_0minus_over_n0"] - 1) / 4.5, p["T_0minus_MeV"] / 120)
    rho_in = np.array([to_rho(r["inner"]) for r in rows])
    rho = np.array([np.linspace(0.97 * a, b, N_SAMPLES) for a, b in zip(rho_in, rho_out)])
    jobs = [(120 * r * np.sin(t), 1 + 4.5 * r * np.cos(t)) for t, rr in zip(theta, rho) for r in rr]
    t0 = time.time()
    with ProcessPoolExecutor(8) as pool:
        res = np.array(list(pool.map(point, jobs, chunksize=8)), float).reshape(len(theta), N_SAMPLES, 4)
    np.savez(HERE + "/analytic_ray_samples.npz", theta=theta, rho=rho, u_T0p0=res[..., 0], a_T0p0=res[..., 1],
             u_T0p01=res[..., 2], a_T0p01=res[..., 3], xi0=XI0)
    print(f"{len(jobs)} states in {time.time() - t0:.0f} s; nan count {np.isnan(res).sum()}")
