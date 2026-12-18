"""Recover the low-T isothermal second-law points the 2026-12-16 run left unresolved.

The 7 failures sit at T(0-) <= 0.03 MeV and f >= 0.9998, next to the udd edge, where the
layer is so thin that the standard attempts and the repair variants of _iso_evaluate fail.
Per row, one process:
  1. The accepted ray neighbour (the point just below the first failure on the row) is
     re-solved with the production settings, returning its continuation_state.
  2. At each failed point: the second-law solve from that continuation on n_mesh=1000,
     max_nodes=400000 (initial_guess_mode="auto" keeps the adapted mesh); if it fails, an
     adaptive a(0+) continuation ladder with prescribed a(0+) (interface_closure="gibbs" with
     a finite a_0plus is the plain prescribed interface), uniform in log(1 - a(0+)) from
     the neighbour's a(0+) to the second-law a(0+), each converged step seeding the next and
     a failed step halving the step; the second-law solve is then seeded by the last step.
  3. Acceptance is _iso_evaluate.numerical_acceptance at the production tol_bvp, and the
     record carries the same fields as the production records, so it merges in place.

Checkpoint after every point (lowT/recovery/row_ii.pkl); a rerun resumes.
Usage (from anywhere): python recover_failures.py [--workers 3] [--mem-gb 4.5] [--rows 0 1]
Output: lowT/recovery/isothermal-lowT-recovery.npy and lowT/recovery/profiles/i_j.npz.
"""
# Tunable run parameters
BIG_MESH = dict(n_mesh=1000, max_nodes=400000)
LADDER = dict(initial_steps=16, grow=1.3, max_failures=10)
POINT_TIMEOUT_S = 4 * 3600
SHOOTING_PATH_RTOL = (2e-7, 1e-7, 5e-8, 2e-8, 1e-8)   # --shooting-points: tables tried in order

import argparse
import multiprocessing as mp
import pickle
import os
import resource
import signal
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
_runtime = ROOT / "local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64"
if sys.platform == "darwin" and _runtime.is_dir():
    sys.path.insert(0, str(_runtime))
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
from RMFsolver import phase_velocity as pv  # noqa: E402
import _iso_common as common  # noqa: E402
import _iso_evaluate as ev  # noqa: E402

PAYLOAD = HERE / "isothermal-lowT-numerical.npy"
OUT = HERE / "recovery"
FAILED = ("unresolved", "timeout")


class _Timeout(BaseException):
    """BaseException, so `except Exception` blocks inside the solver cannot swallow the alarm."""


def _alarm(signum, frame):
    raise _Timeout()


def solve(x, T, **kw):
    """Isothermal slow solve with the production settings overridden by kw, walking the
    production path_rtol ladder on the EOS/diffusion-table failure."""
    settings = dict(common.NUMERICAL, **kw)
    base = settings.pop("path_rtol")
    for factor in (1.0,) + ev.TABLE_LADDER:
        try:
            f = pv.solve_front_isothermal_slow(T, x * common.N0_MEV3, common.PHYSICS["B_one_forth"],
                                               return_profile=True, return_continuation=True,
                                               path_rtol=base * factor, **settings)
        except (RuntimeError, ValueError, FloatingPointError) as exc:
            f = dict(success=False, message=str(exc))
        if f.get("message") != ev.TABLE_FAILURE:
            break
    f["path_rtol_used"] = base * factor
    return f


def ladder(x, T, cont, a_start, a_target):
    log_now, log_target = np.log1p(-a_start), np.log1p(-a_target)
    step = (log_target - log_now) / LADDER["initial_steps"]
    steps, failures = [], 0
    while log_now > log_target + 1e-13 and failures <= LADDER["max_failures"]:
        log_next = max(log_now + step, log_target)
        a_step = float(-np.expm1(log_next))
        g = solve(x, T, a_0plus=a_step, interface_closure="gibbs", continuation_guess=cont, **BIG_MESH)
        ok = bool(g.get("success"))
        steps.append((a_step, ok, g.get("bvp_nodes")))
        print(f"    a {a_step:.9f} {'ok' if ok else 'fail'} nodes {g.get('bvp_nodes')}", flush=True)
        if ok:
            cont, log_now, step = g["continuation_state"], log_next, step * LADDER["grow"]
        else:
            step, failures = 0.5 * step, failures + 1
    return cont, dict(a_start=float(a_start), a_target=float(a_target),
                      reached=bool(log_now <= log_target + 1e-13), steps=steps)


def advance(x, T, cont, a_prev):
    """Second-law solve at (x, T) from a neighbour's continuation; the adaptive ladder if it fails."""
    info = dict(attempts=[])
    g = solve(x, T, continuation_guess=cont, **BIG_MESH)
    reason = ev.numerical_acceptance(g, common.NUMERICAL["tol_bvp"])
    info["attempts"].append(("continuation", reason))
    if reason:
        a_target = float(g.get("a_0plus", np.nan))
        if not np.isfinite(a_target):
            raise RuntimeError("second-law a(0+) not reported: " + str(g.get("message")))
        lad_cont, info["ladder"] = ladder(x, T, cont, a_prev, a_target)
        g = solve(x, T, continuation_guess=lad_cont, **BIG_MESH)
        reason = ev.numerical_acceptance(g, common.NUMERICAL["tol_bvp"])
        info["attempts"].append(("adaptive_ladder", reason))
    return g, reason, info


def record_from(x, T, f, extra):
    record = ev._base("numerical", x, T)
    ev._copy(record, f, ev.ENDPOINTS + ev.NUMERICAL_FIELDS + ("a_0plus",))
    record.update(status="accepted", accepted=True, message=f.get("message", ""),
                  speed_m_s=float(f["u_0minus"]) * common.C_M_S,
                  conservation_max=float(max(f["conservation_errors"].values())),
                  n_mesh_used=BIG_MESH["n_mesh"], path_rtol_used=f["path_rtol_used"], **extra)
    ev._profile_integrals(record, f)
    return record


def run_row(i, path):
    payload = common.load(PAYLOAD)
    mesh, status = payload["mesh"], payload["status"].astype(str)
    failed = [int(j) for j in np.flatnonzero(np.isin(status[i], FAILED))]
    state = pickle.load(open(path, "rb")) if path.is_file() else dict(i=i, results={}, done=False)
    # The neighbour is re-solved with the settings that accepted it (a repair variant where the
    # production record names one, each also with the 600-node retry of _iso_evaluate), then the
    # other documented variants. If none reproduces it, the next accepted point down the row
    # becomes the neighbour and the skipped points are crossed by continuation as stepping stones.
    cont, a_prev, j_nb = None, np.nan, failed[0] - 1
    while cont is None and j_nb >= failed[0] - 3:
        x_nb, T = float(mesh["x"][i, j_nb]), float(mesh["T"][i, j_nb])
        stored = payload["records"][i, j_nb]
        variants = [dict(stored.get("repair_variant") or {})] + [dict(v) for v in ev.REPAIR_VARIANTS]
        for variant in variants + [dict(v, n_mesh=600) for v in variants]:
            f = solve(x_nb, T, **variant)
            reason = ev.numerical_acceptance(f, variant.get("tol_bvp", common.NUMERICAL["tol_bvp"]))
            if not reason:
                break
        print(f"row {i} neighbour j {j_nb} {variant}: {reason or 'accepted'} "
              f"{f.get('u_0minus', np.nan) * common.C_M_S:.6g} m/s (stored {payload['speed_m_s'][i, j_nb]:.6g})",
              flush=True)
        if not reason:
            cont, a_prev = f["continuation_state"], float(f["a_0plus"])
        else:
            j_nb -= 1
    for j in range(j_nb + 1, failed[0]):   # stepping stones, not recorded
        if cont is None:
            break
        try:
            g, reason, _ = advance(float(mesh["x"][i, j]), T, cont, a_prev)
        except (RuntimeError, ValueError, FloatingPointError, MemoryError) as exc:
            g, reason = {}, f"{type(exc).__name__}: {exc}"
        print(f"row {i} stepping stone j {j}: {reason or 'accepted'} "
              f"{g.get('u_0minus', np.nan) * common.C_M_S:.6g} m/s (stored {payload['speed_m_s'][i, j]:.6g})", flush=True)
        cont, a_prev = (g["continuation_state"], float(g["a_0plus"])) if not reason else (None, np.nan)
    for j in failed:
        if j in state["results"]:
            r = state["results"][j]
            if r["record"]["accepted"]:
                cont, a_prev = r["continuation_state"], r["record"]["a_0plus"]
            continue
        x = float(mesh["x"][i, j])
        started = time.perf_counter()
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(POINT_TIMEOUT_S)
        info, record, profile, new_cont = dict(attempts=[]), None, None, None
        try:
            if cont is None:
                raise RuntimeError("no accepted neighbour continuation")
            g, reason, info = advance(x, T, cont, a_prev)
            if not reason:
                record = record_from(x, T, g, dict(
                    recovery="2026-12-18 continuation ladder", recovery_attempts=info["attempts"]))
                profile = ev._resampled_profile(g)
                new_cont = g["continuation_state"]
            else:
                record = dict(ev._base("numerical", x, T), message=reason, rejection=reason,
                              recovery_attempts=info["attempts"])
        except _Timeout:
            record = dict(ev._base("numerical", x, T), status="timeout", message=f"exceeded {POINT_TIMEOUT_S} s")
        except (RuntimeError, ValueError, FloatingPointError, MemoryError) as exc:
            record = dict(ev._base("numerical", x, T), message=f"{type(exc).__name__}: {exc}"[:160])
        finally:
            signal.alarm(0)
        record["wall_s"] = time.perf_counter() - started
        state["results"][j] = dict(record=record, profile=profile, info=info, continuation_state=new_cont)
        with open(path.with_suffix(".tmp"), "wb") as fh:
            pickle.dump(state, fh)
        os.replace(path.with_suffix(".tmp"), path)
        print(f"row {i} j {j}: {record['status']} {record['speed_m_s']:.6g} m/s {record['wall_s']:.0f}s", flush=True)
        if record["accepted"]:
            cont, a_prev = new_cont, record["a_0plus"]
        else:
            cont, a_prev = None, np.nan
    state["done"] = True
    with open(path.with_suffix(".tmp"), "wb") as fh:
        pickle.dump(state, fh)
    os.replace(path.with_suffix(".tmp"), path)


def shooting_points(points, out):
    """Fallback for points beyond the collocation node budget: backward shooting from the
    equilibrium tail (initial_guess_mode="shooting", no continuation) with tighter EOS/diffusion
    tables, accepted only under the production rules (shot flux reproducible to 1e-6, mismatch
    <= 1e-8, direct physical validation). Next to a(0+) ~ 0.9986 at T(0-) <= 0.03 MeV, collocation
    needs ~4x the nodes for every 7% drop in 1 - a(0+) and exceeds max_nodes=400000 near 0.9983."""
    payload = common.load(PAYLOAD)
    mesh = payload["mesh"]
    (out / "rows").mkdir(parents=True, exist_ok=True)
    for i, j in points:
        x, T = float(mesh["x"][i, j]), float(mesh["T"][i, j])
        path = out / "rows" / f"row_{i:02d}.pkl"
        state = pickle.load(open(path, "rb")) if path.is_file() else dict(i=i, results={}, done=True)
        started, tried, record, profile = time.perf_counter(), [], None, None
        for path_rtol in SHOOTING_PATH_RTOL:
            g = solve(x, T, initial_guess_mode="shooting", path_rtol=path_rtol, **BIG_MESH)
            reason = ev.numerical_acceptance(g, common.NUMERICAL["tol_bvp"])
            tried.append(dict(path_rtol=path_rtol, reason=reason, solution_method=g.get("solution_method"),
                              speed_m_s=float(g.get("u_0minus", np.nan)) * common.C_M_S,
                              shooting_flux_change=g.get("shooting_flux_change", np.nan)))
            print(f"point ({i},{j}) shooting path_rtol {path_rtol:g}: {reason or 'accepted'} "
                  f"{tried[-1]['speed_m_s']:.7g} m/s", flush=True)
            if not reason:
                record = record_from(x, T, g, dict(recovery="2026-12-18 shooting, tighter tables",
                                                   recovery_attempts=tried, initial_guess_mode="shooting"))
                profile = ev._resampled_profile(g)
                break
        if record is None:
            record = dict(ev._base("numerical", x, T), message=tried[-1]["reason"], rejection=tried[-1]["reason"],
                          recovery_attempts=tried)
        record["wall_s"] = time.perf_counter() - started
        state["results"][j] = dict(record=record, profile=profile, info=dict(attempts=tried), continuation_state=None)
        with open(path.with_suffix(".tmp"), "wb") as fh:
            pickle.dump(state, fh)
        os.replace(path.with_suffix(".tmp"), path)


def _row_process(i, path, mem_gb):
    if mem_gb > 0:
        limit = int(mem_gb * 2**30)
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    run_row(i, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--mem-gb", type=float, default=4.5)
    ap.add_argument("--rows", type=int, nargs="*", default=None)
    ap.add_argument("--out", default="recovery", help="output folder under lowT/")
    ap.add_argument("--shooting-points", nargs="+", metavar="I,J", default=None,
                    help="only the shooting fallback at these points")
    a = ap.parse_args()
    global OUT
    OUT = HERE / a.out
    if a.shooting_points:
        shooting_points([tuple(int(k) for k in p.split(",")) for p in a.shooting_points], OUT)
        return
    payload = common.load(PAYLOAD)
    status = payload["status"].astype(str)
    rows = a.rows if a.rows else sorted({int(i) for i in np.argwhere(np.isin(status, FAILED))[:, 0]})
    (OUT / "rows").mkdir(parents=True, exist_ok=True)
    ctx, t0 = mp.get_context("fork"), time.time()
    pending, running, deaths = list(rows), {}, {}
    while pending or running:
        while pending and len(running) < a.workers:
            i = pending.pop(0)
            path = OUT / "rows" / f"row_{i:02d}.pkl"
            if path.is_file() and pickle.load(open(path, "rb")).get("done"):
                continue
            proc = ctx.Process(target=_row_process, args=(i, path, a.mem_gb))
            proc.start()
            running[i] = (proc, path)
        time.sleep(2.0)
        for i, (proc, path) in list(running.items()):
            if proc.exitcode is None:
                continue
            proc.join()
            del running[i]
            if path.is_file() and pickle.load(open(path, "rb")).get("done"):
                print(f"row {i} done {time.time() - t0:.0f}s", flush=True)
                continue
            deaths[i] = deaths.get(i, 0) + 1
            print(f"row {i} process died (exit {proc.exitcode}); restart {deaths[i]}", flush=True)
            if deaths[i] <= 2:
                pending.insert(0, i)
    results = {}
    (OUT / "profiles").mkdir(exist_ok=True)
    for i in rows:
        path = OUT / "rows" / f"row_{i:02d}.pkl"
        if not path.is_file():
            continue
        for j, r in pickle.load(open(path, "rb"))["results"].items():
            results[(i, j)] = dict(record=r["record"], info=r["info"])
            if r["profile"] is not None:
                np.savez(OUT / "profiles" / f"{i}_{j}.npz", **r["profile"])
    np.save(OUT / "isothermal-lowT-recovery.npy",
            dict(created_unix=time.time(), runtime_s=time.time() - t0, identity=common.identity(),
                 settings=dict(big_mesh=BIG_MESH, ladder=LADDER), rows=rows, results=results), allow_pickle=True)
    print("results:", {k: (v["record"]["status"], round(v["record"]["speed_m_s"], 1)) for k, v in results.items()})
    print("done", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
