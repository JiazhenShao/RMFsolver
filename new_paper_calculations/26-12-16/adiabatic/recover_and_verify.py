"""Recover the failed adiabatic second-law points and tighten verification above 1000 m/s.

Reads adiabatic-second-law.npy (run_adiabatic_second_law.py, 2026-12-16) and, per ray:
  1. Rebuilds the ray from three points below the first point of interest with the
     production attempts (run_adiabatic_second_law.solve_point), so each point has its
     accepted ray neighbour's continuation_state.
  2. Failed points (unresolved / worker_died / timeout): an adaptive a(0+) continuation
     ladder with the prescribed closure at the target upstream state, uniform in
     log(1 - a(0+)), from the neighbour's a(0+) to the second-law a(0+), on
     n_mesh=1000, max_nodes=400000; each converged step seeds the next, a failed step
     halves the step. The second-law solve is then seeded by the last step and accepted
     with the production rules (run_adiabatic_second_law.acceptance, tol_bvp=1e-4).
  3. Every accepted point faster than VERIFY_ABOVE_M_S: re-solved from its own solution at
     tol_bvp = 1e-5 ... 1e-8 (each seeded by the previous; path_rtol tightened to 1e-7, 1e-8
     where the residual floor of the tables blocks a tighter tol_bvp), then on a finer 4000-node
     starting mesh at the tightest tolerance reached; the relative speed change against
     the production speed is recorded, with the entropy-flux jump and the minimum step of
     J_S/jB along the profile.

One process per ray, at most --ray-workers at a time, checkpoint after every point
(recovery/rays/ray_ii.pkl), resume after a killed process (the point is recorded as
worker_died), and an address-space cap per process (--mem-gb) so a runaway mesh raises
MemoryError instead of drawing the OOM killer.

Usage: python recover_and_verify.py [--ray-workers 4] [--mem-gb 3.5] [--rays 0 1 3]
Output: recovery/adiabatic-recovery.npy, recovery/profiles/i_j.npz (recovered points).
"""
# Tunable run parameters
VERIFY_ABOVE_M_S = 1000.0
REBUILD_BACK = 3                     # production points solved below the first point of interest
LADDER = dict(initial_steps=16, grow=1.3, max_failures=10)
TIGHT_TOLS = (1e-5, 1e-6, 1e-7, 1e-8)
TIGHT_PATH_RTOL = (1e-7, 1e-8)       # tables tightened when the residual floor blocks a tighter tol_bvp
FINE_MESH = 4000
POINT_TIMEOUT_S = 1800

import argparse
import multiprocessing as mp
import os
import resource
import signal
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_adiabatic_second_law as R  # noqa: E402  (sets sys.path, thread env, scipy runtime)
import numpy as np  # noqa: E402
from RMFsolver import phase_velocity as pv  # noqa: E402

OUT = HERE / "recovery"
FAILED = ("unresolved", "worker_died", "timeout")


def _alarm(signum, frame):
    raise R._Timeout()


def _table_ladder(**kw):
    """Call the adiabatic solver; on the EOS/diffusion-table failure retry with the production
    path_rtol ladder (x 0.5, 0.2, 0.1), as run_adiabatic_second_law.solve_point does."""
    base = kw.pop("path_rtol", R.SOLVER["path_rtol"])
    for factor in (1.0,) + R.TABLE_LADDER:
        f = R.with_seed_extension(pv.solve_front_adiabatic_slow, path_rtol=base * factor, **kw)
        if f.get("message") != R.TABLE_FAILURE:
            break
    f["path_rtol_used"] = base * factor
    return f


def _args(x, T):
    return dict(T_0minus=T, nB_0minus=x * R.N0_MEV3, B_one_forth=R.PHYSICS["B_one_forth"],
                ms=R.PHYSICS["ms"], NM_type=R.PHYSICS["NM_type"])


def solve_second_law(x, T, cont, **kw):
    return _table_ladder(**_args(x, T), interface_closure="second_law", return_profile=True,
                         return_continuation=True, continuation_guess=cont, **dict(R.SOLVER, **kw))


def ladder(x, T, cont, a_start):
    """Adaptive prescribed-closure a(0+) ladder at (x, T) from a_start to the second-law a(0+)."""
    a_target = R.classify(x, T)[1].get("a_0plus", np.nan)
    log_now, log_target = np.log1p(-a_start), np.log1p(-a_target)
    step = (log_target - log_now) / LADDER["initial_steps"]
    steps, failures = [], 0
    while log_now > log_target + 1e-13 and failures <= LADDER["max_failures"]:
        log_next = max(log_now + step, log_target)
        a_step = float(-np.expm1(log_next))
        g = _table_ladder(**_args(x, T), a_0plus=a_step, continuation_guess=cont, return_continuation=True,
                          **dict(R.SOLVER, **R.BIG_MESH))
        ok = bool(g.get("success"))
        steps.append((a_step, ok, g.get("bvp_nodes")))
        if ok:
            cont, log_now, step = g["continuation_state"], log_next, step * LADDER["grow"]
        else:
            step, failures = 0.5 * step, failures + 1
    reached = log_now <= log_target + 1e-13
    return cont, dict(a_target=float(a_target), a_start=float(a_start), reached=bool(reached), steps=steps)


def entropy_flux_profile(f):
    """J_S/jB along the profile: [h/nB(0-) - muB - muK jK/jB]/T (h u = const, so h u/jB = h/nB at 0-)."""
    h_over_nB_0minus = f["h"][0] * f["u"][0] / f["jB"]
    T = np.asarray(f["T"], float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (h_over_nB_0minus - np.asarray(f["muB"]) - np.asarray(f["muK"]) * np.asarray(f["jK"]) / f["jB"]) / T


def verify(x, T, f, speed):
    """Tighten tol_bvp from the point's own solution, then a finer starting mesh at the tightest tolerance.

    When the direct physical validation (whose residual bound is max(5 tol_bvp, 1e-7)) fails at a
    tighter tol_bvp, the EOS/diffusion tables are tightened (path_rtol 1e-7, then 1e-8) and the
    same tol_bvp is retried; the tighter tables are kept for the following steps.
    """
    cont, path_rtol = f["continuation_state"], R.SOLVER["path_rtol"]
    out = dict(tight=[], tol_reached=1e-4, path_rtol_reached=path_rtol)
    for tol in TIGHT_TOLS:
        for pr in [path_rtol] + [v for v in TIGHT_PATH_RTOL if v < path_rtol]:
            g = solve_second_law(x, T, cont, tol_bvp=tol, path_rtol=pr, **R.BIG_MESH)
            reason = R.acceptance(g, tol)
            out["tight"].append(dict(tol=tol, path_rtol=g["path_rtol_used"], reason=reason, nodes=g.get("bvp_nodes"),
                                     rel_speed=float(g.get("u_0minus", np.nan) * R.C_M_S / speed - 1),
                                     entropy_jump=float(g.get("entropy_flux_jump_per_baryon", np.nan))))
            if not reason:
                path_rtol = g["path_rtol_used"]
                break
        if reason:
            break
        cont, out["tol_reached"], out["path_rtol_reached"] = g["continuation_state"], tol, path_rtol
    if out["tol_reached"] < 1e-4:
        tol = out["tol_reached"]
        g = solve_second_law(x, T, cont, tol_bvp=tol, path_rtol=path_rtol, n_mesh=FINE_MESH,
                             max_nodes=R.BIG_MESH["max_nodes"])
        out["fine_mesh"] = dict(tol=tol, path_rtol=g["path_rtol_used"], reason=R.acceptance(g, tol),
                                nodes=g.get("bvp_nodes"),
                                rel_speed=float(g.get("u_0minus", np.nan) * R.C_M_S / speed - 1))
    accepted = [t["rel_speed"] for t in out["tight"] if not t["reason"]]
    if "fine_mesh" in out and not out["fine_mesh"]["reason"]:
        accepted.append(out["fine_mesh"]["rel_speed"])
    out["max_abs_rel_speed"] = float(np.max(np.abs(accepted))) if accepted else np.nan
    return out


def ray_targets(payload, i):
    recs = {r["j"]: r for r in payload["records"] if r["i"] == i}
    failed = sorted(j for j, r in recs.items() if r["status"] in FAILED)
    fast = sorted(j for j, r in recs.items() if r["status"] == "accepted" and r["speed_m_s"] > VERIFY_ABOVE_M_S)
    return recs, failed, fast


def _write(path, state):
    R._write_state(path, state)


def run_ray(i, payload, path):
    recs, failed, fast = ray_targets(payload, i)
    targets = sorted(set(failed) | set(fast))
    theta, edge = payload["theta"][i], payload["edges"][i]
    state = R._read_state(path) or dict(i=i, results={}, in_progress=None, done=False)
    if state["in_progress"] is not None and state["in_progress"] not in state["results"]:
        state["results"][state["in_progress"]] = dict(status="worker_died")
        state["in_progress"] = None
        _write(path, state)
    j0 = max(0, min(targets) - REBUILD_BACK)
    previous, a_previous = None, np.nan
    for j in range(j0, max(targets) + 1):
        rho = edge["rho_inner"] + R.FRACTIONS[j] * (edge["rho_outer"] - edge["rho_inner"])
        x, T = R.to_physical(rho, theta)
        if recs[j]["status"] == "outside_panel":
            continue
        if j in state["results"] and state["results"][j].get("status") == "worker_died":
            previous = None   # this point killed the process before; do not repeat it
            continue
        state["in_progress"] = j
        _write(path, state)
        started = time.perf_counter()
        res = dict(i=i, j=j, x=x, T=T, fraction=float(R.FRACTIONS[j]), old_status=recs[j]["status"],
                   old_speed_m_s=float(recs[j]["speed_m_s"]))
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(POINT_TIMEOUT_S)
        try:
            if j in failed and previous is not None:
                # Skip the production big-mesh attempts that failed or killed the process:
                # continuation from the ray neighbour, then the adaptive ladder.
                f = solve_second_law(x, T, previous)
                reason = R.acceptance(f, R.SOLVER["tol_bvp"])
                tried = [("continuation", reason)]
            else:
                f, tried = R.solve_point(x, T, previous, a_previous)
                reason = tried[-1][1] if tried else "no attempt"
            if reason and previous is not None and np.isfinite(a_previous):
                cont, info = ladder(x, T, previous, a_previous)
                res["ladder"] = info
                f = solve_second_law(x, T, cont, **R.BIG_MESH)
                reason = R.acceptance(f, R.SOLVER["tol_bvp"])
                tried.append(("adaptive_ladder", reason))
            res["attempts"] = tried
            if reason:
                res.update(status="unresolved", reason=reason)
                previous, a_previous = None, np.nan
            else:
                speed = float(f["u_0minus"]) * R.C_M_S
                js = entropy_flux_profile(f)
                res.update(status="accepted", speed_m_s=speed, rel_to_old=speed / res["old_speed_m_s"] - 1,
                           entropy_flux_jump_per_baryon=float(f["entropy_flux_jump_per_baryon"]),
                           js_min_step=float(np.nanmin(np.diff(js))), js_span=float(np.nanmax(js) - np.nanmin(js)),
                           bvp_nodes=int(f["bvp_nodes"]))
                for key in ("a_0plus", "T_0plus", "T_inf", "muB_0plus", "muK_0plus", "nB_0plus", "muB_0minus",
                            "jB", "u_0minus", "bvp_max_rms_residual", "closure_error_max",
                            "entropy_flux_per_baryon_0minus", "s_per_B_inf_equilibrium"):
                    value = f.get(key, np.nan)
                    res[key] = float(value) if np.isscalar(value) and value is not None else np.nan
                if j in failed:
                    s = np.asarray(f["s_coord"], float)
                    grid = np.linspace(s[0], s[-1], 256)
                    prof = {k: np.interp(grid, s, np.asarray(f[k], float)) for k in R.PROFILE_FIELDS}
                    prof["jB"] = float(f["jB"])
                    res["profile"] = prof
                if speed > VERIFY_ABOVE_M_S and j in targets:
                    res["verify"] = verify(x, T, f, speed)
                previous, a_previous = f["continuation_state"], float(f["a_0plus"])
        except R._Timeout:
            res.update(status="timeout")
            previous, a_previous = None, np.nan
        except (RuntimeError, ValueError, FloatingPointError, MemoryError) as exc:
            res.update(status="unresolved", reason=f"{type(exc).__name__}: {exc}"[:160])
            previous, a_previous = None, np.nan
        finally:
            signal.alarm(0)
        res["runtime_s"] = time.perf_counter() - started
        res["role"] = "failed" if j in failed else ("verify" if j in fast else "rebuild")
        state["results"][j] = res
        state["in_progress"] = None
        _write(path, state)
        print(f"ray {i} j {j} {res['role']}: {res['status']} {res.get('speed_m_s', np.nan):.1f} m/s "
              f"tol {res.get('verify', {}).get('tol_reached', '-')} {res['runtime_s']:.0f}s", flush=True)
    state["done"] = True
    _write(path, state)


def _ray_process(i, payload_path, path, mem_gb):
    if mem_gb > 0:
        limit = int(mem_gb * 2**30)
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    payload = np.load(payload_path, allow_pickle=True).item()
    run_ray(i, payload, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ray-workers", type=int, default=4)
    ap.add_argument("--mem-gb", type=float, default=3.5, help="address-space cap per ray process (0: none)")
    ap.add_argument("--rays", type=int, nargs="*", default=None)
    ap.add_argument("--out", default="recovery", help="output folder under this directory")
    a = ap.parse_args()
    global OUT
    OUT = HERE / a.out
    payload_path = HERE / "adiabatic-second-law.npy"
    payload = np.load(payload_path, allow_pickle=True).item()
    rays = a.rays if a.rays else [i for i in range(len(payload["theta"]))
                                  if any(ray_targets(payload, i)[1:])]
    (OUT / "rays").mkdir(parents=True, exist_ok=True)
    ctx, t0 = mp.get_context("fork"), time.time()
    pending, running, deaths = list(rays), {}, {}
    while pending or running:
        while pending and len(running) < a.ray_workers:
            i = pending.pop(0)
            path = OUT / "rays" / f"ray_{i:02d}.pkl"
            st = R._read_state(path)
            if st is not None and st.get("done"):
                continue
            proc = ctx.Process(target=_ray_process, args=(i, payload_path, path, a.mem_gb))
            proc.start()
            running[i] = (proc, path)
        time.sleep(1.0)
        for i, (proc, path) in list(running.items()):
            if proc.exitcode is None:
                continue
            proc.join()
            del running[i]
            st = R._read_state(path)
            if st is not None and st.get("done"):
                print(f"ray {i} done {time.time() - t0:.0f}s", flush=True)
                continue
            deaths[i] = deaths.get(i, 0) + 1
            print(f"ray {i} process died (exit {proc.exitcode}); restart {deaths[i]}", flush=True)
            if deaths[i] <= 5:
                pending.insert(0, i)
    results = []
    for i in rays:
        st = R._read_state(OUT / "rays" / f"ray_{i:02d}.pkl")
        if st is not None:
            results += [st["results"][j] for j in sorted(st["results"])]
    (OUT / "profiles").mkdir(exist_ok=True)
    for r in results:
        if "profile" in r:
            np.savez_compressed(OUT / "profiles" / f"{r['i']}_{r['j']}.npz", **r.pop("profile"))
    np.save(OUT / "adiabatic-recovery.npy",
            dict(created_unix=time.time(), runtime_s=time.time() - t0, identity=R.identity(),
                 settings=dict(verify_above_m_s=VERIFY_ABOVE_M_S, ladder=LADDER, tight_tols=TIGHT_TOLS,
                               fine_mesh=FINE_MESH, rebuild_back=REBUILD_BACK), rays=rays, results=results),
            allow_pickle=True)
    failed = [r for r in results if r["role"] == "failed"]
    print("failed points:", [(r["i"], r["j"], r["status"], round(r.get("speed_m_s", np.nan), 1)) for r in failed])
    print("done", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
