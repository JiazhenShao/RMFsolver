"""Extend the adiabatic second-law contour upward so the direct-udd region reaches the 1 n0 axis.

The 2026-12-16 run searched edges up to T(0-) = 160 MeV and drew the panel to 125 MeV. The
outer (direct udd) edge meets the 1 n0 axis at 160.11 MeV, so on the 90 deg ray it was never
found (outer_is_window). run_adiabatic_second_law.py now has WINDOW.T_max = 200 and
PANEL.T_max = 170 MeV; the mesh rule (polar transform, 30 rays, 23 fractions) is unchanged.

Remote stage (default):
  1. Recompute all edges (30 mesh rays, 91 dense rays) with the new window, cached in
     extension/edges-cache.pkl.
  2. Per mesh ray: if the new blue/inner/outer edges match the old ones to EDGE_MATCH_RTOL and
     neither is a window value, keep the old edge values exactly, so the old points are
     bitwise the same and their accepted records are reused. Otherwise (ray 29) every point is
     solved again on the new edges. Old outside_panel points that the new panel includes are solved.
  3. One process per ray (checkpoint after each point, resume after a killed process). A ray with
     reused points first re-solves its last reused accepted point with no continuation: it seeds
     the continuation and checks that the current solver reproduces the stored speed. Each new
     point: run_adiabatic_second_law.solve_point (plain, continuation, big mesh, fixed a(0+) ladder),
     then the adaptive a(0+) ladder of recover_and_verify.py if that fails. Accepted points get
     the J_S profile check, and points above 1000 m/s the tight-tolerance re-solve
     (recover_and_verify.verify), as on 2026-12-18.
Merge stage (--merge, on the Mac after fetch): backs up the old payload to
adiabatic-second-law-T125.npy (never overwritten) and the profiles it replaces to profiles-T125/,
then writes the extended adiabatic-second-law.npy and copies the new profiles.

Usage:
  python extend_highT.py [--workers 16] [--ray-workers 5]            # remote stage
  python extend_highT.py --smoke --rays 29 --max-points 3          # local check into extension-smoke/
  python extend_highT.py --merge [--dry-run]
interface_closure="second_law" is passed explicitly in every solve (via run_adiabatic_second_law).
"""
# Tunable run parameters
EDGE_MATCH_RTOL = 1e-9
POINT_TIMEOUT_S = 1800
VERIFY_TIMEOUT_S = 3600

import argparse
import multiprocessing as mp
import shutil
import signal
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_adiabatic_second_law as R  # noqa: E402  (sets sys.path, thread env, scipy runtime)
import recover_and_verify as RV  # noqa: E402
import numpy as np  # noqa: E402

CURRENT = HERE / "adiabatic-second-law.npy"
BACKUP = HERE / "adiabatic-second-law-T125.npy"
PROFILE_BACKUP = HERE / "profiles-T125"
EDGE_NAMES = ("blue", "inner", "outer")
RECORD_KEYS = ("a_0plus", "T_0plus", "T_inf", "muB_0plus", "muK_0plus", "nB_0plus", "muB_0minus", "jB", "u_0minus",
               "bvp_nodes", "bvp_max_rms_residual", "closure_error_max", "entropy_flux_jump_per_baryon",
               "entropy_flux_per_baryon_0minus", "s_per_B_inf_equilibrium")
GRID_KEYS = ("x", "T", "speed_m_s", "a_0plus", "T_0plus", "T_inf", "entropy_flux_jump_per_baryon")


def old_payload():
    return np.load(BACKUP if BACKUP.is_file() else CURRENT, allow_pickle=True).item()


def edges_match(old, new):
    if old["outer_is_window"] or new["outer_is_window"]:
        return False
    for name in EDGE_NAMES:
        a, b = old["rho_" + name], new["rho_" + name]
        if np.isnan(a) and np.isnan(b):
            continue
        if not abs(a - b) <= EDGE_MATCH_RTOL * max(1.0, abs(a)):
            return False
    return True


def in_panel(x, T):
    return x <= R.PANEL["x_max"] + 1e-12 and T <= R.PANEL["T_max"] + 1e-12


def plan_rays(old, new_edges, rays):
    """Per ray: the edge used, and which fractions are reused, solved, or outside the panel."""
    plans = []
    for i in rays:
        oe, ne = old["edges"][i], new_edges[i]
        same = edges_match(oe, ne)
        edge = oe if same else ne
        recs = {r["j"]: r for r in old["records"] if r["i"] == i}
        plan = dict(i=i, theta=float(old["theta"][i]), edge=edge, same=same, reuse=[], solve=[], outside=[],
                    d_rho={n: float(ne["rho_" + n] - oe["rho_" + n]) for n in EDGE_NAMES})
        for j, frac in enumerate(R.FRACTIONS):
            rho = edge["rho_inner"] + frac * (edge["rho_outer"] - edge["rho_inner"])
            if not np.isfinite(rho):
                plan["outside"].append(j)
                continue
            x, T = R.to_physical(rho, plan["theta"])
            if not in_panel(x, T):
                plan["outside"].append(j)
            elif same and recs[j]["status"] != "outside_panel":
                plan["reuse"].append(j)
            else:
                plan["solve"].append(j)
        plans.append(plan)
    return plans


def _alarm(signum, frame):
    raise R._Timeout()


def _point(plan, j):
    e = plan["edge"]
    rho = e["rho_inner"] + R.FRACTIONS[j] * (e["rho_outer"] - e["rho_inner"])
    return R.to_physical(rho, plan["theta"])


def solve_new_point(x, T, previous, a_previous):
    """Production attempts, then the adaptive a(0+) ladder; returns (f, attempts, ladder_info)."""
    f, tried = R.solve_point(x, T, previous, a_previous)
    if f.get("status") in ("no_endpoint", "nm_stable", "direct_udd"):
        return f, tried, None
    reason = tried[-1][1] if tried else "no attempt"
    info = None
    if reason and previous is not None and np.isfinite(a_previous):
        cont, info = RV.ladder(x, T, previous, a_previous)
        f = RV.solve_second_law(x, T, cont, **R.BIG_MESH)
        tried.append(("adaptive_ladder", R.acceptance(f, R.SOLVER["tol_bvp"])))
    return f, tried, info


def seed_ray(plan, old, state):
    """Re-solve the last reused accepted point below the first new one (no continuation)."""
    recs = {r["j"]: r for r in old["records"] if r["i"] == plan["i"]}
    below = [j for j in plan["reuse"] if j < min(plan["solve"]) and recs[j]["status"] == "accepted"]
    if not below:
        state["seed"] = dict(j=None)
        return
    j = max(below)
    x, T = _point(plan, j)
    started = time.perf_counter()
    f, tried = R.solve_point(x, T, None)
    reason = tried[-1][1] if tried else "no attempt"
    seed = dict(j=j, x=x, T=T, reason=reason, old_speed_m_s=float(recs[j]["speed_m_s"]),
                runtime_s=time.perf_counter() - started, attempts=tried)
    if not reason:
        seed["speed_m_s"] = float(f["u_0minus"]) * R.C_M_S
        seed["rel_speed"] = seed["speed_m_s"] / seed["old_speed_m_s"] - 1
        state.update(previous=f["continuation_state"], a_previous=float(f["a_0plus"]))
    state["seed"] = seed
    print(f"ray {plan['i']} seed j {j}: {reason or 'ok'} rel speed {seed.get('rel_speed', np.nan):.2e}", flush=True)


def run_ray(plan, old, path, max_points=None):
    state = R._read_state(path)
    if state is None or state.get("plan_edge") != plan["edge"]:
        state = dict(i=plan["i"], plan_edge=plan["edge"], results={}, profiles={}, previous=None,
                     a_previous=np.nan, in_progress=None, done=False)
    if state["in_progress"] is not None and state["in_progress"] not in state["results"]:
        j = state["in_progress"]
        x, T = _point(plan, j)
        state["results"][j] = dict(i=plan["i"], j=j, x=x, T=T, fraction=float(R.FRACTIONS[j]), status="worker_died",
                                   speed_m_s=np.nan)
        state.update(in_progress=None, previous=None, a_previous=np.nan)
        R._write_state(path, state)
    if "seed" not in state:
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(POINT_TIMEOUT_S)
        try:
            seed_ray(plan, old, state)
        except (R._Timeout, RuntimeError, ValueError, FloatingPointError, MemoryError) as exc:
            state["seed"] = dict(j=None, reason=f"{type(exc).__name__}: {exc}"[:160])
        finally:
            signal.alarm(0)
        R._write_state(path, state)
    todo = plan["solve"] if max_points is None else plan["solve"][:max_points]
    for j in todo:
        if j in state["results"]:
            continue
        state["in_progress"] = j
        R._write_state(path, state)
        x, T = _point(plan, j)
        rec = dict(i=plan["i"], j=j, x=x, T=T, fraction=float(R.FRACTIONS[j]), status="pending", speed_m_s=np.nan,
                   extension="2026-12-18 extend_highT.py")
        started = time.perf_counter()
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(POINT_TIMEOUT_S)
        try:
            f, tried, info = solve_new_point(x, T, state["previous"], state["a_previous"])
            signal.alarm(0)
            rec["attempts"] = tried
            if info is not None:
                rec["ladder"] = info
            reason = tried[-1][1] if tried else "no attempt"
            if f.get("status") in ("no_endpoint", "nm_stable", "direct_udd"):
                rec["status"] = "region_" + f["status"]
            elif reason:
                rec.update(status="unresolved", reason=reason)
                state.update(previous=None, a_previous=np.nan)
            else:
                speed = float(f["u_0minus"]) * R.C_M_S
                js = RV.entropy_flux_profile(f)
                rec.update(status="accepted", speed_m_s=speed, js_min_step=float(np.nanmin(np.diff(js))),
                           js_span=float(np.nanmax(js) - np.nanmin(js)))
                state.update(previous=f["continuation_state"], a_previous=float(f["a_0plus"]))
                s = np.asarray(f["s_coord"], float)
                grid = np.linspace(s[0], s[-1], 256)
                prof = {k: np.interp(grid, s, np.asarray(f[k], float)) for k in R.PROFILE_FIELDS}
                prof["jB"] = float(f["jB"])
                state["profiles"][(plan["i"], j)] = prof
                if speed > RV.VERIFY_ABOVE_M_S:
                    signal.alarm(VERIFY_TIMEOUT_S)
                    try:
                        rec["verify"] = RV.verify(x, T, f, speed)
                    except R._Timeout:
                        rec["verify"] = dict(timeout=True)
                    finally:
                        signal.alarm(0)
            for key in RECORD_KEYS:
                value = f.get(key, np.nan)
                rec[key] = float(value) if np.isscalar(value) and value is not None else np.nan
        except R._Timeout:
            rec.update(status="timeout")
            state.update(previous=None, a_previous=np.nan)
        except (RuntimeError, ValueError, FloatingPointError, MemoryError) as exc:
            rec.update(status="unresolved", reason=f"{type(exc).__name__}: {exc}"[:160])
            state.update(previous=None, a_previous=np.nan)
        finally:
            signal.alarm(0)
        rec["runtime_s"] = time.perf_counter() - started
        state["results"][j] = rec
        state["in_progress"] = None
        R._write_state(path, state)
        print(f"ray {plan['i']} j {j} ({x:.3f} n0, {T:.1f} MeV): {rec['status']} {rec['speed_m_s']:.1f} m/s "
              f"a {rec.get('a_0plus', np.nan):.4f} tol {rec.get('verify', {}).get('tol_reached', '-')} "
              f"{rec['runtime_s']:.0f}s", flush=True)
    state.update(done=True, previous=None)
    R._write_state(path, state)


def _ray_process(plan, path, max_points):
    signal.signal(signal.SIGALRM, _alarm)
    run_ray(plan, old_payload(), path, max_points)


def run_all(plans, ckpt_dir, workers, max_points):
    ctx = mp.get_context("fork")
    pending = [p for p in plans if p["solve"]]
    running, deaths = {}, {}
    while pending or running:
        while pending and len(running) < workers:
            plan = pending.pop(0)
            path = ckpt_dir / f"ray_{plan['i']:02d}.pkl"
            state = R._read_state(path)
            if state is not None and state["done"] and state.get("plan_edge") == plan["edge"]:
                continue
            proc = ctx.Process(target=_ray_process, args=(plan, path, max_points))
            proc.start()
            running[plan["i"]] = (proc, plan, path)
        time.sleep(1.0)
        for i, (proc, plan, path) in list(running.items()):
            if proc.exitcode is None:
                continue
            proc.join()
            del running[i]
            state = R._read_state(path)
            if state is not None and state["done"]:
                print(f"ray {i} done: {sum(r['status'] == 'accepted' for r in state['results'].values())}"
                      f"/{len(plan['solve'])} accepted", flush=True)
                continue
            deaths[i] = deaths.get(i, 0) + 1
            print(f"ray {i} process died (exit {proc.exitcode}); restart {deaths[i]}", flush=True)
            if deaths[i] <= len(plan["solve"]) + 1:
                pending.insert(0, plan)


def remote_stage(args):
    out = HERE / ("extension-smoke" if args.smoke else "extension")
    (out / "rays").mkdir(parents=True, exist_ok=True)
    old = old_payload()
    theta = np.asarray(old["theta"], float)
    rays = args.rays if args.rays else list(range(len(theta)))
    t0 = time.time()
    with mp.get_context("fork").Pool(args.workers) as pool:
        edges_sel = R.cached_edges(pool, [theta[i] for i in rays], out / "edges-cache.pkl")
        new_edges = dict(zip(rays, edges_sel))
        print(f"mesh edges {time.time() - t0:.0f}s", flush=True)
        dense = None
        if not args.smoke:
            dense = R.cached_edges(pool, np.linspace(0.0, np.pi / 2, args.boundary_rays), out / "edges-cache.pkl")
            print(f"dense edges {time.time() - t0:.0f}s", flush=True)
    plans = plan_rays(old, new_edges, rays)
    R._write_state(out / "plan.pkl", dict(plans=plans, new_edges=new_edges, dense_edges=dense, window=R.WINDOW,
                                          panel=R.PANEL, created_unix=time.time()))
    for p in plans:
        e = new_edges[p["i"]]
        print(f"ray {p['i']:2d} {np.degrees(p['theta']):5.1f} deg  same={p['same']!s:5}  "
              f"d_rho {max(abs(v) for v in p['d_rho'].values() if np.isfinite(v)):.1e}  "
              f"outer ({e['x_outer']:.4f}, {e['T_outer']:.3f}){' [window]' if e['outer_is_window'] else ''}  "
              f"reuse {len(p['reuse'])} solve {len(p['solve'])} outside {len(p['outside'])}", flush=True)
    run_all(plans, out / "rays", args.ray_workers, args.max_points)
    print(f"done {time.time() - t0:.0f}s", flush=True)


def merge(args):
    out = HERE / "extension"
    plan_state = R._read_state(out / "plan.pkl")
    plans, dense = plan_state["plans"], plan_state["dense_edges"]
    if not BACKUP.is_file() and not args.dry_run:
        shutil.copyfile(CURRENT, BACKUP)
    old = old_payload()
    old_records = {(r["i"], r["j"]): r for r in old["records"]}
    records, edges, seeds, new_profiles, verified = [], [], {}, {}, dict(old.get("tight_verification", {}))
    for plan in plans:
        i = plan["i"]
        edges.append(plan["edge"])
        state = R._read_state(out / "rays" / f"ray_{i:02d}.pkl") if plan["solve"] else None
        if state is not None:
            seeds[i] = state.get("seed")
            new_profiles.update(state["profiles"])
        for j in range(len(R.FRACTIONS)):
            if j in plan["reuse"]:
                records.append(old_records[(i, j)])
            elif j in plan["solve"]:
                rec = state["results"][j]
                if "verify" in rec and rec["status"] == "accepted" and "tol_reached" in rec["verify"]:
                    v = rec["verify"]
                    rec["tight_verification"] = verified[(i, j)] = dict(
                        speed_m_s=rec["speed_m_s"], tol_bvp_reached=v["tol_reached"],
                        path_rtol_reached=v["path_rtol_reached"], max_abs_rel_speed=v["max_abs_rel_speed"],
                        fine_mesh=v.get("fine_mesh"), steps=v["tight"])
                elif (i, j) in verified:
                    del verified[(i, j)]   # an old verification of a point that moved
                records.append(rec)
            else:
                x, T = _point(plan, j)
                records.append(dict(i=i, j=j, x=x, T=T, fraction=float(R.FRACTIONS[j]), status="outside_panel",
                                    speed_m_s=np.nan))
    shape = (len(plans), len(R.FRACTIONS))
    grids = {k: np.full(shape, np.nan) for k in GRID_KEYS}
    status = np.full(shape, "not_run", dtype=object)
    for r in records:
        for k in grids:
            grids[k][r["i"], r["j"]] = r.get(k, np.nan)
        status[r["i"], r["j"]] = r["status"]
    for plan in plans:   # reused rays must reproduce the stored grids exactly
        if not plan["solve"]:
            for k in GRID_KEYS:
                assert np.array_equal(grids[k][plan["i"]], old[k][plan["i"]], equal_nan=True), (plan["i"], k)
    identity = R.identity()
    identity["extension_script"] = "adiabatic/extend_highT.py"
    identity["window"], identity["panel"] = R.WINDOW, R.PANEL
    payload = dict(old)
    payload.update(identity=identity, created_unix=time.time(), edges=edges, dense_edges=dense, records=records,
                   status=status, tight_verification=verified, **grids)
    payload["extensions"] = list(old.get("extensions", [])) + [dict(
        date="2026-12-18", script="adiabatic/extend_highT.py", window=R.WINDOW, panel=R.PANEL,
        previous_identity=old["identity"], solved={p["i"]: p["solve"] for p in plans if p["solve"]},
        edge_changed=[p["i"] for p in plans if not p["same"]],
        d_rho={p["i"]: p["d_rho"] for p in plans}, seeds=seeds)]
    accepted = [r for r in records if r["status"] == "accepted"]
    new = [r for r in records if r.get("extension") and r["status"] == "accepted"]
    print("status", dict(zip(*np.unique(status.astype(str), return_counts=True))))
    print(f"max |dJ_S/jB| all accepted {max(abs(r['entropy_flux_jump_per_baryon']) for r in accepted):.2e}; "
          f"new accepted {len(new)}, min J_S step {min(r['js_min_step'] for r in new):.2e}")
    print("seeds", {i: (s.get("j"), s.get("rel_speed")) for i, s in seeds.items()})
    if args.dry_run:
        return
    PROFILE_BACKUP.mkdir(exist_ok=True)
    for (i, j), prof in new_profiles.items():
        target = HERE / "profiles" / f"{i}_{j}.npz"
        if target.is_file() and not (PROFILE_BACKUP / target.name).is_file():
            shutil.copyfile(target, PROFILE_BACKUP / target.name)
        np.savez_compressed(target, **prof)
    np.save(CURRENT, payload, allow_pickle=True)
    print("wrote", CURRENT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(R.os.environ.get("RCOMP_CPUS", "4")))
    ap.add_argument("--ray-workers", type=int, default=5, help="concurrent ray processes (each may hold ~2 GB)")
    ap.add_argument("--boundary-rays", type=int, default=91)
    ap.add_argument("--rays", type=int, nargs="*", default=None)
    ap.add_argument("--max-points", type=int, default=None, help="new points per ray (smoke test)")
    ap.add_argument("--smoke", action="store_true", help="write extension-smoke/, skip the dense edges")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    merge(args) if args.merge else remote_stage(args)


if __name__ == "__main__":
    main()
