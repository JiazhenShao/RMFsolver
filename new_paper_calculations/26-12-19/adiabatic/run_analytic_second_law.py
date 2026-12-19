"""Adiabatic analytic and semi-analytic speeds at the second-law interface (v4.12.0).

Evaluates, at every accepted point of the 2026-12-16/18 numerical second-law payload
(new_paper_calculations/26-12-16/adiabatic/adiabatic-second-law.npy, 690 points):

  analytic  analytic_velocity_adiabatic_slow(T, nB, bag)            closed-form y_K(0+)
  semi      semi_analytic_velocity_adiabatic_slow(T, nB, bag)       full-EOS interface

both at xi = 0 (the manuscript choice). I2, lambda_n and a_0plus are stored, so any
xi is an exact rescale: u(xi) = u(0) / sqrt(1 + xi a_0plus).

It also bisects the closed-form model edges (blue: no endpoint, inner: s/nB(inf) =
s/nB(0-) in the model, outer: model direct udd) on the 30 mesh rays and 91 dense rays,
with the polar transform, window and coarse/bisection settings of
26-12-16/adiabatic/run_adiabatic_second_law.py. The semi-analytic edges are the
numerical ones (same _adiabatic_second_law_path), so they are not recomputed.

One process per task (ray of points, or ray of edges), at most --workers at once, and a
pickle checkpoint after each point; a rerun resumes. Usage:

  python run_analytic_second_law.py [--workers N] [--smoke K] [--no-edges]
"""
import argparse
import os
import pickle
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
_runtime = ROOT / "local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64"
if sys.platform == "darwin" and _runtime.is_dir():
    sys.path.insert(0, str(_runtime))
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import multiprocessing as mp  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402
from RMFsolver import phase_velocity as pv  # noqa: E402

NUMERICAL = ROOT / "new_paper_calculations/26-12-16/adiabatic/adiabatic-second-law.npy"
N0_MEV3 = 1229360.5098323745
POLAR = dict(x_origin=1.0, x_scale=4.5, T_scale=120.0)
WINDOW = dict(x_max=6.0, T_max=200.0)
PHYSICS = dict(B_one_forth=189.1565957288247, ms=0.0, NM_type="PNM")
COARSE_SAMPLES = 64
BISECTION_STEPS = 40
DENSE_RAYS = 91
PATH_RTOL_LADDER = (1e-6, 2e-7, 1e-7, 1e-8)
ORDER = {"no_endpoint": 0, "nm_stable": 1, "interior": 2, "direct_udd": 3}
SEED_EXTENSION = ((35., 25., -3.), (40., 30., -3.))   # as in 26-12-16 run_adiabatic_second_law.py
SEED_FAILURE = "no two physical seeds agreed"
FIELDS = ("status", "second_law_outcome", "a_0plus", "T_0plus", "T_inf", "muB_0plus", "muK_0plus",
          "nB_inf", "lambda_n", "I2", "u_0minus", "velocity_m_s", "s_per_B_0minus",
          "s_per_B_inf", "s_per_B_inf_equilibrium", "entropy_flux_jump_per_baryon",
          "A_adb", "D_K_0plus", "Gamma_K_0plus", "path_nodes", "message")


def with_seed_extension(function, *args, **kwargs):
    """Retry once with two extra RMF starts on the cold two-seed PNM failure (as 26-12-16)."""
    result = function(*args, **kwargs)
    if SEED_FAILURE not in str(result.get("message", "")):
        return result
    original = pv._PNM_BRANCH_SEEDS
    try:
        pv._PNM_BRANCH_SEEDS = original + SEED_EXTENSION
        return function(*args, **kwargs)
    finally:
        pv._PNM_BRANCH_SEEDS = original


def to_physical(rho, theta):
    x = POLAR["x_origin"] + POLAR["x_scale"] * rho * np.cos(theta)
    if theta == np.pi / 2:
        x = POLAR["x_origin"]
    return float(x), float(POLAR["T_scale"] * rho * np.sin(theta))


def pick(result):
    out = {}
    for key in FIELDS:
        value = result.get(key, np.nan)
        out[key] = value if isinstance(value, str) else float(value)
    out["success"] = bool(result.get("success", False))
    return out


def evaluate_point(x, T):
    nB = x * N0_MEV3
    t0 = time.time()
    analytic = with_seed_extension(pv.analytic_velocity_adiabatic_slow, T, nB, PHYSICS["B_one_forth"])
    t1 = time.time()
    semi, attempts = None, []
    for rtol in PATH_RTOL_LADDER:
        semi = with_seed_extension(pv.semi_analytic_velocity_adiabatic_slow, T, nB,
                                   PHYSICS["B_one_forth"], path_rtol=rtol)
        attempts.append((rtol, semi["status"], str(semi.get("message", ""))[:80]))
        if semi["success"] or semi["status"] in ORDER:
            break
    t2 = time.time()
    a, s = pick(analytic), pick(semi)
    a["runtime_s"], s["runtime_s"] = t1 - t0, t2 - t1
    s["path_rtol"], s["attempts"] = attempts[-1][0], attempts
    return a, s


def _dump(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(obj))
    tmp.replace(path)


def _load(path):
    return pickle.loads(path.read_bytes()) if path.exists() else None


def run_point_task(task, path):
    """Points of one ray; checkpoint after each."""
    state = _load(path) or {"done": {}}
    for rec in task["records"]:
        key = (rec["i"], rec["j"])
        if key in state["done"]:
            continue
        try:
            a, s = evaluate_point(rec["x"], rec["T"])
        except Exception as exc:  # recorded, never fatal for the ray
            a = s = {"status": "error: " + str(exc)[:120], "success": False}
        state["done"][key] = dict(i=rec["i"], j=rec["j"], x=rec["x"], T=rec["T"],
                                  analytic=a, semi=s)
        _dump(path, state)


def classify_model(x, T):
    f = with_seed_extension(pv.analytic_velocity_adiabatic_slow, T, x * N0_MEV3, PHYSICS["B_one_forth"])
    if f["success"] and f["front_exists"]:
        return "interior"
    if f["status"] in ORDER:
        return f["status"]
    return "error: " + str(f.get("message", f["status"]))[:60]


def model_edges(theta):
    """Closed-form-model edges along one ray: separate bisection of 'rank >= k' (k = 1, 2, 3)."""
    c, s = np.cos(theta), np.sin(theta)
    limits = [WINDOW["T_max"] / POLAR["T_scale"] / s if s > 1e-12 else np.inf,
              (WINDOW["x_max"] - POLAR["x_origin"]) / POLAR["x_scale"] / c if c > 1e-12 else np.inf]
    rho_max = float(min(limits))
    rhos = np.linspace(rho_max / COARSE_SAMPLES, rho_max, COARSE_SAMPLES)
    labels = []
    for rho in rhos:
        try:
            labels.append(classify_model(*to_physical(rho, theta)))
        except (RuntimeError, ValueError, FloatingPointError) as exc:
            labels.append("error: " + str(exc)[:60])
    ranks = [ORDER.get(label, -1) for label in labels]

    def threshold_edge(k):
        for idx in range(1, len(rhos)):
            if ranks[idx] >= k and 0 <= ranks[idx - 1] < k:
                lo, hi = rhos[idx - 1], rhos[idx]
                for _ in range(BISECTION_STEPS):
                    mid = 0.5 * (lo + hi)
                    try:
                        r = ORDER.get(classify_model(*to_physical(mid, theta)), -1)
                    except (RuntimeError, ValueError, FloatingPointError):
                        r = -1
                    if r >= k:
                        hi = mid
                    else:
                        lo = mid
                return 0.5 * (lo + hi)
        return np.nan

    out = dict(theta=float(theta), rho_max=rho_max, coarse_rho=rhos, coarse_labels=labels,
               rho_blue=threshold_edge(1), rho_inner=threshold_edge(2), rho_outer=threshold_edge(3))
    for name in ("inner", "outer", "blue"):
        rho = out["rho_" + name]
        out["x_" + name], out["T_" + name] = to_physical(rho, theta) if np.isfinite(rho) else (np.nan, np.nan)
    return out


def run_edge_task(task, path):
    if path.exists():
        return
    _dump(path, [model_edges(theta) for theta in task["thetas"]])


def _worker(kind, task, path):
    (run_point_task if kind == "points" else run_edge_task)(task, path)


def run_processes(jobs, workers):
    """At most `workers` processes alive; a dead process is reported, and a rerun resumes it."""
    pending, running, dead = list(jobs), [], []
    while pending or running:
        while pending and len(running) < workers:
            job = pending.pop(0)
            proc = mp.Process(target=_worker, args=job)
            proc.start()
            running.append((proc, job))
        time.sleep(0.5)
        for proc, job in list(running):
            if not proc.is_alive():
                proc.join()
                running.remove((proc, job))
                if proc.exitcode != 0:
                    dead.append((str(job[2]), proc.exitcode))
                    print(f"process for {job[2].name} exited {proc.exitcode}", flush=True)
    return dead


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=int(os.environ.get("RCOMP_CPUS", "4")))
    parser.add_argument("--smoke", type=int, default=0, help="time K spread points only, no edges")
    parser.add_argument("--no-edges", action="store_true")
    args = parser.parse_args()
    t0 = time.time()
    numerical = np.load(NUMERICAL, allow_pickle=True).item()
    records = [r for r in numerical["records"] if r["status"] == "accepted"]
    print(f"{len(records)} accepted numerical points; scipy {scipy.__version__}", flush=True)

    if args.smoke:
        speeds = np.array([r["speed_m_s"] for r in records])
        picks = np.argsort(speeds)[np.linspace(0, len(records) - 1, args.smoke).astype(int)]
        for k in picks:
            r = records[k]
            a, s = evaluate_point(r["x"], r["T"])
            print(f"({r['i']},{r['j']}) x={r['x']:.3f} T={r['T']:.2f}  num {r['speed_m_s']:.4g} m/s "
                  f"a {r['a_0plus']:.5f} | analytic {a['velocity_m_s']:.4g} a {a['a_0plus']:.5f} "
                  f"{a['runtime_s']:.2f}s | semi {s['velocity_m_s']:.4g} a {s['a_0plus']:.8f} "
                  f"{s['runtime_s']:.2f}s rtol {s['path_rtol']:g}", flush=True)
        print(f"smoke total {time.time() - t0:.1f}s", flush=True)
        return

    out = HERE / "rays"
    out.mkdir(exist_ok=True)
    jobs = []
    by_ray = {}
    for r in records:
        by_ray.setdefault(r["i"], []).append(dict(i=r["i"], j=r["j"], x=r["x"], T=r["T"]))
    for i, recs in sorted(by_ray.items()):
        jobs.append(("points", dict(records=recs), out / f"points-ray{i:02d}.pkl"))
    if not args.no_edges:
        mesh = [e["theta"] for e in numerical["edges"]]
        dense = list(np.linspace(0.0, np.pi / 2, DENSE_RAYS))
        for k, theta in enumerate(mesh):
            jobs.append(("edges", dict(thetas=[theta]), out / f"edges-mesh{k:02d}.pkl"))
        for k in range(0, DENSE_RAYS, 4):
            jobs.append(("edges", dict(thetas=dense[k:k + 4]), out / f"edges-dense{k:02d}.pkl"))
    dead = run_processes(jobs, args.workers)
    print(f"tasks finished in {time.time() - t0:.0f}s; dead processes: {dead}", flush=True)

    done = {}
    for i in by_ray:
        done.update((_load(out / f"points-ray{i:02d}.pkl") or {"done": {}})["done"])
    shape = numerical["status"].shape
    identity = dict(script="adiabatic/run_analytic_second_law.py", numerical_payload=str(NUMERICAL.relative_to(ROOT)),
                    numerical_identity=numerical["identity"], physics=PHYSICS, polar=POLAR, window=WINDOW,
                    xi=0.0, path_rtol_ladder=PATH_RTOL_LADDER, coarse_samples=COARSE_SAMPLES,
                    bisection_steps=BISECTION_STEPS,
                    versions=dict(numpy=np.__version__, scipy=scipy.__version__, python=sys.version))
    for method in ("analytic", "semi"):
        grids = {key: np.full(shape, np.nan) for key in FIELDS if key not in ("status", "second_law_outcome", "message")}
        status = np.full(shape, "missing", dtype=object)
        recs = []
        for (i, j), rec in sorted(done.items()):
            res = rec[method]
            status[i, j] = res["status"]
            for key in grids:
                value = res.get(key, np.nan)
                grids[key][i, j] = value if np.isscalar(value) and not isinstance(value, str) else np.nan
            recs.append(dict(i=i, j=j, x=rec["x"], T=rec["T"], **res))
        payload = dict(identity=dict(identity, method=method), created_unix=time.time(),
                       runtime_s=time.time() - t0, records=recs, status=status,
                       x=numerical["x"], T=numerical["T"], **grids)
        if method == "analytic" and not args.no_edges:
            payload["edges"] = sum((_load(out / f"edges-mesh{k:02d}.pkl") or [] for k in range(len(mesh))), [])
            payload["dense_edges"] = sum((_load(out / f"edges-dense{k:02d}.pkl") or []
                                          for k in range(0, DENSE_RAYS, 4)), [])
        np.save(HERE / f"adiabatic-second-law-{method}.npy", payload, allow_pickle=True)
        ok = sum(1 for r in recs if r.get("success"))
        print(f"{method}: {ok}/{len(recs)} success", flush=True)
    print(f"total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
