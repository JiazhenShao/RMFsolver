"""Numerical adiabatic contour with the second-law interface closure.

Interface: J_S(0+) = J_S(0-) on the fixed-(P, h/nB) quark adiabat
(`solve_front_adiabatic_slow(interface_closure="second_law")`, RMFsolver v4.10.0),
replacing the prescribed T(0+) = 0.1 MeV of the 26-10-24 contour.

Mesh rule as in 26-10-24: polar X = (nB/n0 - 1)/4.5 = rho cos(theta),
Y = T(0-)/120 MeV = rho sin(theta); 30 rays uniform in theta over [0, 90 deg];
the 18 radial fractions of the 26-10-24 grid, plus 0.005 (inner, as the
26-10-26 extension's inner point) and 0.93/0.97/0.99/0.997 (steep rise as
a(0+) -> 1, the extension's outer role). The fractions run between the
second-law edges of each ray:
  inner: no front -> front   (s/nB(inf) = s/nB(0-); the T(inf) = 0 edge is recorded too)
  outer: front -> direct_udd (udd matter on the adiabat reaches J_S = s/nB(0-))
Same physics as 26-10-24: massless quarks, QMC-RMF3 PNM, B^(1/4) = 189.1565957288247 MeV.

Usage (from this folder or anywhere):
  python run_adiabatic_second_law.py [--workers N] [--smoke] [--boundary-rays 91]
Outputs: adiabatic-second-law.npy (+ profiles/ i_j.npz), or smoke/.

Robustness (after the 2026-12-16 jshaopc run lost ray 1 to a dead pool worker
and deadlocked): every ray runs in its own process and checkpoints rays/ray_ii.pkl
after each point. A rerun resumes finished and partial rays. A point whose
process dies is recorded as worker_died and the ray resumes after it. The
edges are cached in edges-cache.pkl, keyed on the solver source and edge settings.
"""
# Tunable run parameters
THETA_DEG = tuple(float(v) for v in __import__("numpy").linspace(0.0, 90.0, 30))
FRACTIONS = (0.005, 0.02, 0.06, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
             0.55, 0.60, 0.66, 0.72, 0.78, 0.84, 0.86, 0.93, 0.97, 0.99, 0.997)
POLAR = dict(x_origin=1.0, x_scale=4.5, T_scale=120.0)
# 2026-12-18 (extend_highT.py): T_max 160 -> 200 and 125 -> 170. The outer edge meets the
# 1 n0 axis at 160.11 MeV, just above the old 160 MeV search ceiling.
WINDOW = dict(x_max=6.0, T_max=200.0)          # boundary search window
PANEL = dict(x_max=5.5, T_max=170.0)           # figure window; points beyond are outside_panel
PHYSICS = dict(B_one_forth=189.1565957288247, ms=0.0, NM_type="PNM")
N0_MEV3 = 1229360.5098323745
COARSE_SAMPLES = 64
EDGE_ALGORITHM = "rank-threshold bisection v2"   # part of the edge-cache key
BISECTION_STEPS = 40
POINT_TIMEOUT_S = 600
SOLVER = dict(tail_eps=1e-8, n_mesh=300, tol_bvp=1e-4, max_nodes=50000, path_rtol=1e-6)
BIG_MESH = dict(n_mesh=1000, max_nodes=400000)
LADDER_STEPS = 8                               # a(0+) steps from the previous ray point to the target
C_M_S = 299792458.0
PROFILE_FIELDS = ("x", "a", "nK", "jK", "nB", "u", "h", "muB", "muK", "T", "Gamma_K", "D_K")

import argparse
import hashlib
import pickle
import multiprocessing as mp
import os
import signal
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

import numpy as np  # noqa: E402
import scipy  # noqa: E402
from RMFsolver import phase_velocity as pv  # noqa: E402


def to_physical(rho, theta):
    x = POLAR["x_origin"] + POLAR["x_scale"] * rho * np.cos(theta)
    if theta == np.pi / 2:
        x = POLAR["x_origin"]
    return float(x), float(POLAR["T_scale"] * rho * np.sin(theta))


SEED_EXTENSION = ((35., 25., -3.), (40., 30., -3.))   # as in 26-10-24/_slow_front_adapter.py
SEED_FAILURE = "no two physical seeds agreed"
TABLE_FAILURE = "Slow-front EOS/diffusion table did not converge"
TABLE_LADDER = (0.5, 0.2, 0.1)                           # path_rtol factors, as in 26-10-24


def with_seed_extension(function, *args, **kwargs):
    """Call; on the cold PNM two-seed failure retry once with two nearby RMF starts.

    The established low-field seed can be the only converged start at a cold
    density (26-10-24 point (0,14)). The strict two-start agreement and residual
    checks stay; the module setting is restored even on exceptions.
    """
    try:
        result = function(*args, **kwargs)
        failed = isinstance(result, dict) and SEED_FAILURE in str(result.get("message", ""))
    except RuntimeError as exc:
        if SEED_FAILURE not in str(exc):
            raise
        failed = True
    if not failed:
        return result
    original = pv._PNM_BRANCH_SEEDS
    try:
        pv._PNM_BRANCH_SEEDS = original + SEED_EXTENSION
        return function(*args, **kwargs)
    finally:
        pv._PNM_BRANCH_SEEDS = original


def classify(x, T):
    return with_seed_extension(_classify, x, T)


def _classify(x, T):
    """Second-law outcome at an upstream state, without the BVP."""
    up = pv._isothermal_upstream_nuclear_state(T, x * N0_MEV3, pv.para.paraQMCRMF3, "PNM")
    h_over_nB = up["h_0minus"] / (x * N0_MEV3)
    s0 = (h_over_nB - up["muB_0minus"]) / T if T > 0 else 0.0
    law = pv._adiabatic_second_law_interface(up["P_0minus"], h_over_nB, s0, up["a_0minus"],
                                             PHYSICS["B_one_forth"], PHYSICS["ms"])
    return law["status"], law


ORDER = {"no_endpoint": 0, "nm_stable": 1, "interior": 2, "direct_udd": 3}


def ray_edges(theta):
    """Edges along one ray: coarse scan of outcomes, then bisection of each transition."""
    c, s = np.cos(theta), np.sin(theta)
    limits = [WINDOW["T_max"] / POLAR["T_scale"] / s if s > 1e-12 else np.inf,
              (WINDOW["x_max"] - POLAR["x_origin"]) / POLAR["x_scale"] / c if c > 1e-12 else np.inf]
    rho_max = float(min(limits))
    rhos = np.linspace(rho_max / COARSE_SAMPLES, rho_max, COARSE_SAMPLES)
    labels = []
    for rho in rhos:
        try:
            labels.append(classify(*to_physical(rho, theta))[0])
        except (RuntimeError, ValueError, FloatingPointError) as exc:
            labels.append("error: " + str(exc)[:60])
    # Coarse transitions are kept for diagnostics only. Each edge is a separate bisection of
    # "outcome rank >= k" (k = 1 blue, 2 inner, 3 outer): the neutron-matter-stable band can be
    # thinner than the coarse spacing, and bisecting a coarse no_endpoint -> interior pair as one
    # transition converges to the blue edge, not the inner one (2026-12-16, rays 6-11).
    transitions = [dict(rho=0.5 * (rhos[i] + rhos[i + 1]), inner_label=labels[i], outer_label=labels[i + 1])
                   for i in range(len(rhos) - 1) if labels[i] != labels[i + 1]]
    ranks = [ORDER.get(label, -1) for label in labels]

    def threshold_edge(k):
        for idx in range(1, len(rhos)):
            if ranks[idx] >= k and 0 <= ranks[idx - 1] < k:
                lo, hi = rhos[idx - 1], rhos[idx]
                for _ in range(BISECTION_STEPS):
                    mid = 0.5 * (lo + hi)
                    try:
                        r = ORDER.get(classify(*to_physical(mid, theta))[0], -1)
                    except (RuntimeError, ValueError, FloatingPointError):
                        r = -1
                    if r >= k:
                        hi = mid
                    else:
                        lo = mid
                return 0.5 * (lo + hi)
        return np.nan

    rho_blue, rho_in, rho_out = threshold_edge(1), threshold_edge(2), threshold_edge(3)
    out = dict(theta=float(theta), rho_max=rho_max, coarse_rho=rhos, coarse_labels=labels,
               transitions=transitions, rho_inner=rho_in, rho_outer=rho_out, rho_blue=rho_blue,
               outer_is_window=False, monotone=all(ORDER.get(l, -1) >= ORDER.get(k, -1)
                                                   for k, l in zip(labels, labels[1:])))
    if np.isfinite(rho_in) and not np.isfinite(rho_out):
        out.update(rho_outer=rho_max, outer_is_window=True)
    for name in ("inner", "outer", "blue"):
        rho = out["rho_" + name]
        out["x_" + name], out["T_" + name] = to_physical(rho, theta) if np.isfinite(rho) else (np.nan, np.nan)
    return out


class _Timeout(BaseException):
    """BaseException, so `except Exception` blocks inside the solver cannot swallow the alarm."""


def _alarm(signum, frame):
    raise _Timeout()


def acceptance(f, tol_bvp):
    """'' when the solver result passes the physical validation, else the reason."""
    if not f.get("success"):
        return f.get("status", "failure") + ": " + str(f.get("message", ""))[:80]
    u, a = f.get("u_0minus", np.nan), f.get("a_0plus", np.nan)
    if not (np.isfinite(u) and u > 0 and 0 < a < 1):
        return "nonphysical speed or composition"
    finite_le = lambda v, tol: bool(np.all(np.isfinite(v)) and np.all(np.asarray(v) <= tol))
    if not (finite_le([f.get("closure_error_max", np.nan)], 1e-8)
            and finite_le(list(f.get("conservation_errors", {}).values()), 1e-8)
            and finite_le(np.abs(np.asarray(f.get("boundary_residuals", [np.nan]))), 1e-7)
            and finite_le([f.get(k, np.nan) for k in ("constitutive_residual_norm", "reaction_residual_norm",
                                                       "diffusion_integral_residual_norm")],
                          max(5 * tol_bvp, 1e-7))
            and finite_le([abs(f.get("entropy_flux_jump_per_baryon", np.nan))], 1e-8)):
        return "direct physical validation"
    if f.get("bvp_status") != 0 or not finite_le([f.get("bvp_max_rms_residual", np.nan)], tol_bvp):
        return "collocation status or nonfinite RMS"
    return ""


def solve_point(x, T, previous, a_previous=np.nan):
    """Attempts: plain; continuation from the previous ray point; big mesh; a(0+) ladder."""
    nB = x * N0_MEV3
    tried = []

    def call(label, **kw):
        settings = dict(SOLVER, **kw)
        base_rtol = settings["path_rtol"]
        for factor in (1.0,) + TABLE_LADDER:
            settings["path_rtol"] = base_rtol * factor
            f = with_seed_extension(pv.solve_front_adiabatic_slow, T, nB, PHYSICS["B_one_forth"],
                                    ms=PHYSICS["ms"], NM_type=PHYSICS["NM_type"],
                                    interface_closure="second_law", return_profile=True,
                                    return_continuation=True, **settings)
            if f.get("message") != TABLE_FAILURE:
                break
        reason = acceptance(f, settings["tol_bvp"])
        tried.append((label + ("" if factor == 1.0 else f"/path_rtol*{factor:g}"), reason))
        return f, reason

    f, reason = call("plain")
    if f.get("status") in ("no_endpoint", "nm_stable", "direct_udd"):
        return f, tried
    if reason and previous is not None:
        f, reason = call("continuation", continuation_guess=previous)
    if reason:
        f, reason = call("big_mesh", continuation_guess=previous, **BIG_MESH)
    if reason:
        # a(0+) ladder with the prescribed closure, then the second-law solve seeded by it.
        a_target = classify(x, T)[1].get("a_0plus", np.nan)
        cont = previous
        if np.isfinite(a_target):
            # Climb in a(0+) at this upstream state, from the previous ray point's
            # a(0+) (or 0.8 a_target) to the target, each step seeding the next.
            start = a_previous if np.isfinite(a_previous) and a_previous < a_target else 0.8 * a_target
            for a_step in np.linspace(start, a_target, LADDER_STEPS + 1)[:-1]:
                g = with_seed_extension(pv.solve_front_adiabatic_slow, T, nB, PHYSICS["B_one_forth"],
                                        a_0plus=float(a_step), continuation_guess=cont,
                                        return_continuation=True, **dict(SOLVER, **BIG_MESH))
                if g.get("success"):
                    cont = g["continuation_state"]
            if cont is not None:
                f, reason = call("ladder", continuation_guess=cont, **BIG_MESH)
    return f, tried


def _write_state(path, state):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(state, fh)
    os.replace(tmp, path)


def _read_state(path):
    if not path.is_file():
        return None
    with open(path, "rb") as fh:
        return pickle.load(fh)


def run_ray(args, path=None):
    """Solve one ray outward. With a checkpoint path, resume from it and write it after each point."""
    i, theta, rho_in, rho_out, fractions = args
    key = _task_key(args)
    state = _read_state(path) if path is not None else None
    if state is None or state.get("task_key") != key:   # a checkpoint of other edges is never resumed
        state = dict(records=[], profiles={}, previous=None, a_previous=np.nan, in_progress=None, done=False,
                     task_key=key)
    records, profiles = state["records"], state["profiles"]
    previous, a_previous = state["previous"], state["a_previous"]
    if state["in_progress"] is not None and state["in_progress"] == len(records):
        # The previous process died while solving this point (memory or a crash in compiled code).
        j = state["in_progress"]
        rho = rho_in + fractions[j] * (rho_out - rho_in)
        x, T = to_physical(rho, theta)
        records.append(dict(i=i, j=j, x=x, T=T, fraction=float(fractions[j]), status="worker_died",
                            speed_m_s=np.nan))
    for j, frac in enumerate(fractions):
        if j < len(records):
            continue
        if path is not None:
            state.update(in_progress=j)
            _write_state(path, state)
        rho = rho_in + frac * (rho_out - rho_in)
        x, T = to_physical(rho, theta)
        rec = dict(i=i, j=j, x=x, T=T, fraction=float(frac), status="pending", speed_m_s=np.nan)
        if not (np.isfinite(rho) and x <= PANEL["x_max"] + 1e-12 and T <= PANEL["T_max"] + 1e-12):
            rec["status"] = "outside_panel" if np.isfinite(rho) else "no_front_ray"
            records.append(rec)
            continue
        started = time.perf_counter()
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(POINT_TIMEOUT_S)
        try:
            f, tried = solve_point(x, T, previous, a_previous)
            reason = tried[-1][1] if tried else "no attempt"
            if f.get("status") in ("no_endpoint", "nm_stable", "direct_udd"):
                rec["status"] = "region_" + f["status"]
            elif reason:
                rec.update(status="unresolved", reason=reason)
            else:
                rec.update(status="accepted", speed_m_s=float(f["u_0minus"]) * C_M_S)
                previous, a_previous = f["continuation_state"], float(f["a_0plus"])
                s = np.asarray(f["s_coord"], float)
                grid = np.linspace(s[0], s[-1], 256)
                profiles[(i, j)] = {k: np.interp(grid, s, np.asarray(f[k], float)) for k in PROFILE_FIELDS}
                profiles[(i, j)]["jB"] = float(f["jB"])
            for key in ("a_0plus", "T_0plus", "T_inf", "muB_0plus", "muK_0plus", "nB_0plus", "muB_0minus",
                        "jB", "u_0minus", "bvp_nodes", "bvp_max_rms_residual", "closure_error_max",
                        "entropy_flux_jump_per_baryon", "entropy_flux_per_baryon_0minus",
                        "s_per_B_inf_equilibrium"):
                value = f.get(key, np.nan)
                rec[key] = float(value) if np.isscalar(value) and value is not None else np.nan
            rec["attempts"] = tried
        except _Timeout:
            rec.update(status="timeout")
        except (RuntimeError, ValueError, FloatingPointError, MemoryError) as exc:
            rec.update(status="unresolved", reason=f"{type(exc).__name__}: {exc}"[:120])
        finally:
            signal.alarm(0)
        rec["runtime_s"] = time.perf_counter() - started
        records.append(rec)
        if path is not None:
            state.update(records=records, profiles=profiles, previous=previous, a_previous=a_previous,
                         in_progress=None)
            _write_state(path, state)
    if path is not None:
        state.update(done=True, previous=None)
        _write_state(path, state)
    return i, records, profiles


def _task_key(task):
    i, theta, rho_in, rho_out, fractions = task
    solver = hashlib.sha256((ROOT / "RMFsolver/phase_velocity.py").read_bytes()).hexdigest()
    return (int(i), round(float(theta), 12), round(float(rho_in), 12), round(float(rho_out), 12),
            tuple(float(f) for f in fractions), solver)


def _ray_process(task, path):
    signal.signal(signal.SIGALRM, _alarm)
    run_ray(task, path)


def run_rays(tasks, ckpt_dir, workers, t0):
    """One process per ray, at most `workers` at a time; a dead process is restarted from its checkpoint."""
    ctx = mp.get_context("fork")
    pending, running, deaths, done = list(tasks), {}, {}, 0
    while pending or running:
        while pending and len(running) < workers:
            task = pending.pop(0)
            path = ckpt_dir / f"ray_{task[0]:02d}.pkl"
            state = _read_state(path)
            if state is not None and state["done"] and state.get("task_key") == _task_key(task):
                done += 1
                print(f"ray {task[0]} already done ({done}/{len(tasks)})", flush=True)
                continue
            proc = ctx.Process(target=_ray_process, args=(task, path))
            proc.start()
            running[task[0]] = (proc, task, path)
        time.sleep(1.0)
        for i, (proc, task, path) in list(running.items()):
            if proc.exitcode is None:
                continue
            proc.join()
            del running[i]
            state = _read_state(path)
            if state is not None and state["done"]:
                done += 1
                print(f"ray {i} done ({done}/{len(tasks)}) {time.time()-t0:.0f}s: "
                      f"{sum(r['status'] == 'accepted' for r in state['records'])} accepted", flush=True)
                continue
            deaths[i] = deaths.get(i, 0) + 1
            where = None if state is None else state["in_progress"]
            print(f"ray {i} process died (exit {proc.exitcode}) at point {where}; "
                  f"restart {deaths[i]}", flush=True)
            if deaths[i] <= len(task[4]):
                pending.insert(0, task)
    states = [_read_state(ckpt_dir / f"ray_{t[0]:02d}.pkl") for t in tasks]
    return [(t[0], s["records"], s["profiles"]) for t, s in zip(tasks, states) if s is not None]


def _edges_key(theta_values):
    src = (ROOT / "RMFsolver/phase_velocity.py").read_bytes()
    settings = repr((EDGE_ALGORITHM, POLAR, WINDOW, PHYSICS, COARSE_SAMPLES, BISECTION_STEPS,
                     [round(float(t), 12) for t in theta_values]))
    return hashlib.sha256(src + settings.encode()).hexdigest()


def cached_edges(pool, theta_values, cache_path):
    """ray_edges for each angle, reused from cache_path when the solver and edge settings match."""
    key = _edges_key(theta_values)
    cache = _read_state(cache_path) or {}
    if key not in cache:
        cache[key] = pool.map(ray_edges, list(theta_values), chunksize=1)
        _write_state(cache_path, cache)
    return cache[key]


def identity():
    files = sorted((ROOT / "RMFsolver").glob("*.py")) + [Path(__file__).resolve()]
    return dict(sources={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                versions=dict(numpy=np.__version__, scipy=scipy.__version__, python=sys.version),
                physics=PHYSICS, polar=POLAR, solver=SOLVER, big_mesh=BIG_MESH, ladder_steps=LADDER_STEPS,
                interface_closure="second_law", fractions=FRACTIONS, theta_deg=THETA_DEG)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(os.environ.get("RCOMP_CPUS", "4")))
    ap.add_argument("--ray-workers", type=int, default=None,
                    help="concurrent ray processes (default --workers); each may hold a 400k-node BVP")
    ap.add_argument("--smoke", action="store_true", help="rays 0, 10, 20, 29 into smoke/")
    ap.add_argument("--boundary-rays", type=int, default=91, help="extra rays for dense edge curves")
    a = ap.parse_args()
    out_dir = HERE / ("smoke" if a.smoke else "")
    (out_dir / "profiles").mkdir(parents=True, exist_ok=True)
    theta = np.radians(THETA_DEG)
    ray_ids = [0, 10, 20, 29] if a.smoke else list(range(len(theta)))
    t0 = time.time()
    ctx = mp.get_context("fork")
    with ctx.Pool(a.workers) as pool:
        edges = cached_edges(pool, [theta[i] for i in ray_ids], out_dir / "edges-cache.pkl")
        print(f"edges done {time.time()-t0:.0f}s", flush=True)
        dense_theta = np.linspace(0.0, np.pi / 2, a.boundary_rays if not a.smoke else 7)
        dense = cached_edges(pool, dense_theta, out_dir / "edges-cache.pkl")
        print(f"dense edges done {time.time()-t0:.0f}s", flush=True)
    tasks = [(i, theta[i], e["rho_inner"], e["rho_outer"], FRACTIONS) for i, e in zip(ray_ids, edges)]
    (out_dir / "rays").mkdir(exist_ok=True)
    records, profiles = [], {}
    for i, recs, profs in run_rays(tasks, out_dir / "rays", a.ray_workers or a.workers, t0):
        records += recs
        profiles.update(profs)
    for (i, j), prof in profiles.items():
        np.savez_compressed(out_dir / "profiles" / f"{i}_{j}.npz", **prof)
    shape = (len(theta), len(FRACTIONS))
    grids = {k: np.full(shape, np.nan) for k in ("x", "T", "speed_m_s", "a_0plus", "T_0plus", "T_inf",
                                                  "entropy_flux_jump_per_baryon")}
    status = np.full(shape, "not_run", dtype=object)
    for r in records:
        for k in grids:
            grids[k][r["i"], r["j"]] = r.get(k, np.nan)
        status[r["i"], r["j"]] = r["status"]
    payload = dict(identity=identity(), created_unix=time.time(), runtime_s=time.time() - t0,
                   theta=theta, fractions=np.asarray(FRACTIONS), ray_ids=ray_ids, edges=edges,
                   dense_edges=dense, records=records, status=status, **grids)
    np.save(out_dir / "adiabatic-second-law.npy", payload, allow_pickle=True)
    print("done", f"{time.time()-t0:.0f}s", dict(zip(*np.unique(status.astype(str), return_counts=True))))


if __name__ == "__main__":
    main()
