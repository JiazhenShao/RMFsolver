"""Recompute the scan tables behind Figs. 6-9 and compare with paper/data.

    python paper/scan.py                     # quick check: a few points of every table
    python paper/scan.py --points 40         # more points per table
    python paper/scan.py --all --table adiabatic_numerical --workers 8

--all also writes the recomputed tables to paper/output/scan/; draw the figures
from them with: python paper/make_figures.py --data paper/output/scan

The tables in paper/data are the authors' original scan results, with the
points and tolerances they used. This script was checked on samples of every
table; the authors have not re-run it in full with --all.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
import time

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")    # one thread per worker process

import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

from common import BAG, C_M_S, N0, OUTPUT, T_0PLUS, pv, table, to_physical, to_polar  # noqa: E402

SPEED_TOLERANCE = 2e-3       # relative; the front solver's own boundary-value tolerance is 1e-4
EDGE_TOLERANCE = 2e-3        # n_0 for x, relative to 100 MeV for T
UNIT_FRACTION = 1 - 1e-9     # y_K = 1, approached from below
# Two extra starting points for the neutron-matter equations, needed by a few scan points.
EXTRA_PNM_SEEDS = ((35.0, 25.0, -3.0), (40.0, 30.0, -3.0))
CONTINUATION_START_RHO = (0.55, 0.52, 0.58, 0.6)
CONTINUATION_STEP_RHO, SMALLEST_STEP_RHO = 0.04, 5e-4
BEYOND_MODEL = 10.0          # stands for log(speed/level) where the formula has no solution
PATH_RTOL_RETRIES = (0.5, 0.2, 0.1)


# --- one front ---------------------------------------------------------------

def with_seed_retry(solve):
    """Call solve(); if the neutron-matter state was not confirmed, retry with more seeds."""
    seeds = pv._PNM_BRANCH_SEEDS
    try:
        try:
            result = solve()
            message = "" if not isinstance(result, dict) else str(result.get("message", ""))
        except RuntimeError as error:
            result, message = None, str(error)
            if "no two physical seeds agreed" not in message:
                raise
        if "no two physical seeds agreed" in message:
            pv._PNM_BRANCH_SEEDS = seeds + EXTRA_PNM_SEEDS
            result = solve()
        return result
    finally:
        pv._PNM_BRANCH_SEEDS = seeds


def solve_front(solver, T, x, path_rtol=1e-6, **options):
    """Solve one front, tightening the state table if it did not converge."""
    for factor in (1.0, *PATH_RTOL_RETRIES):
        front = with_seed_retry(lambda: solver(T, x * N0, BAG, tail_eps=1e-8, max_nodes=50000,
                                               path_rtol=factor * path_rtol, **options))
        if front.get("message") != "Slow-front EOS/diffusion table did not converge":
            break
    return front


def speed_and_fraction(front):
    return (front["u_0minus"] * C_M_S, front["a_0plus"]) if front.get("success") else (np.nan, np.nan)


def isothermal_front(x, T, n_mesh, path_rtol, tol_bvp, forced_shooting):
    return speed_and_fraction(solve_front(
        pv.solve_front_isothermal_slow, T, x, path_rtol=path_rtol, n_mesh=int(n_mesh),
        tol_bvp=tol_bvp, interface_closure="gibbs",
        initial_guess_mode="shooting" if forced_shooting else "auto"))


def isothermal_analytic(x, T):
    front = pv.analytic_velocity_isothermal_slow(T, x * N0, BAG, xi=0.0, interface_closure="gibbs")
    return (front["velocity_m_s"], front["a_0plus"]) if front.get("success") else (np.nan, np.nan)


def adiabatic_front(x, T):
    """Solve directly, or else step outward along the ray from a slower front.

    Fast fronts converge only from a good starting profile, so each step starts
    from the previous solution, with half the step after a failure.
    """
    def solve(rho, previous=None):
        x, T = to_physical(rho, theta)
        return solve_front(pv.solve_front_adiabatic_slow, T, x, n_mesh=300, tol_bvp=1e-4,
                           T_0plus=T_0PLUS, interface_closure="prescribed",
                           continuation_guess=previous, return_continuation=True)
    target, theta = to_polar(x, T)
    front = solve(target)
    if front.get("success"):
        return speed_and_fraction(front)
    for start in CONTINUATION_START_RHO:
        front = solve(start)
        if front.get("success"):
            break
    rho, step = start, CONTINUATION_STEP_RHO
    while front.get("success") and rho < target and step > SMALLEST_STEP_RHO:
        attempt = solve(min(rho + step, target), front["continuation_state"])
        if attempt.get("success"):
            front, rho = attempt, min(rho + step, target)
        else:
            step /= 2
    return speed_and_fraction(front) if rho >= target else (np.nan, np.nan)


def adiabatic_analytic_speed(rho, theta):
    x, T = to_physical(rho, theta)
    front = with_seed_retry(lambda: pv.analytic_velocity_adiabatic_slow(
        T, x * N0, BAG, T_0plus=0.0, xi=0.0, interface_closure="prescribed"))
    return front["velocity_m_s"] if front.get("success") else np.nan


# --- region edges ------------------------------------------------------------

def enthalpy_excess(rho, theta, edge):
    """h/n_B of neutron matter minus that of the cold quark matter at the edge, MeV."""
    x, T = to_physical(rho, theta)
    upstream = with_seed_retry(lambda: pv._isothermal_upstream_nuclear_state(
        T, x * N0, pv.para.paraQMCRMF3, "PNM"))
    pressure = upstream["P_0minus"]
    if edge == "inner":        # equilibrated quark matter, y_K = 0, at T(0+)
        cold = pv._slow_isobar_state(pressure, 0.0, T_0PLUS, BAG, 0.0)
    else:                      # quark matter with the flavor content of neutron matter, y_K = 1
        def excess_fraction(muK):
            return pv._slow_isobar_state(pressure, muK, 0.0, BAG, 0.0)["a"] - 1
        high = 50.0
        while excess_fraction(high) < 0:
            high *= 1.2
        muK = brentq(excess_fraction, 0.0, high)
        cold = pv._slow_isobar_state(pressure, muK, 0.0, BAG, 0.0)
    return upstream["h_0minus"] / (x * N0) - cold["h"] / cold["nB"]


def adiabatic_edge(theta, edge):
    low, high = (0.3, 0.7) if edge == "inner" else (0.7, 1.15)
    return brentq(enthalpy_excess, low, high, args=(theta, edge), xtol=1e-7)


def gibbs_excess(x, T, edge):
    """g of neutron matter minus that of the quark matter at the edge, MeV."""
    upstream = with_seed_retry(lambda: pv._validated_pnm_state_from_nB(x * N0, T))
    pressure, muB = upstream["P_0minus"], upstream["muB_0minus"]
    if edge == "inner":
        return muB - pv._slow_isobar_state(pressure, 0.0, T, BAG, 0.0)["muB"]
    muB_0plus, muK_0plus = pv._solve_interface_0plus_from_local_a_and_Pi(UNIT_FRACTION, pressure, 0.0, BAG, T)
    return muB - muB_0plus - UNIT_FRACTION * muK_0plus


def isothermal_edge(T, edge):
    low, high = (0.9, 3.2) if edge == "inner" else (0.9, 5.5)
    return brentq(gibbs_excess, low, high, args=(T, edge), xtol=1e-8)


# --- tables: list the points, solve one, compare ------------------------------

def adiabatic_contour_point(theta, level, rho_inner, rho_outer):
    """Where the analytic adiabatic speed equals level along one ray."""
    def excess(rho):
        speed = adiabatic_analytic_speed(rho, theta)
        return np.log(speed / level) if np.isfinite(speed) else BEYOND_MODEL
    # The speed rises steadily from the inner edge until the model ends near the outer one.
    low = rho_inner
    while excess(low) == BEYOND_MODEL:
        low += 0.002
    rho = brentq(excess, low, rho_outer, xtol=1e-9)
    return to_physical(rho, theta) if abs(excess(rho)) < 1e-3 else (np.nan, np.nan)


def solve_task(task):
    kind, index, arguments = task
    try:
        value = SOLVERS[kind](*arguments)
    except (RuntimeError, ValueError) as error:
        value = error
    return kind, index, value


SOLVERS = {"isothermal": isothermal_front, "isothermal_analytic": isothermal_analytic,
           "adiabatic": adiabatic_front, "adiabatic_analytic": adiabatic_contour_point,
           "isothermal_edge": isothermal_edge, "adiabatic_edge": adiabatic_edge}


def tasks_for(name, data):
    """[(kind, (output keys, index), arguments)] for one table."""
    tasks = []
    if name in ("isothermal_polar", "isothermal_rows"):
        for index in zip(*np.nonzero(np.isfinite(data["speed"]))):
            settings = (data[key][index] for key in ("n_mesh", "path_rtol", "tol_bvp", "forced_shooting"))
            tasks.append(("isothermal", (("speed", "y_K_0plus"), index),
                          (data["x"][index], data["T"][index], *settings)))
        for index in zip(*np.nonzero(np.isfinite(data["analytic_speed"]))):
            tasks.append(("isothermal_analytic", (("analytic_speed", "analytic_y_K_0plus"), index),
                          (data["x"][index], data["T"][index])))
    elif name == "adiabatic_numerical":
        for index in np.ndindex(data["x"].shape):
            tasks.append(("adiabatic", (("speed", "y_K_0plus"), index), (data["x"][index], data["T"][index])))
        for edge in ("inner", "outer"):
            tasks += [("adiabatic_edge", ((edge + "_rho",), (i,)), (theta, edge))
                      for i, theta in enumerate(data[edge + "_theta"])]
    elif name == "adiabatic_analytic":
        edges = table("adiabatic_numerical")
        for i, theta in enumerate(data["theta"]):
            inner, outer = (np.interp(theta, edges[e + "_theta"], edges[e + "_rho"]) for e in ("inner", "outer"))
            tasks += [("adiabatic_analytic", (("x", "T"), (i, j)), (theta, level, inner, outer))
                      for j, level in enumerate(data["levels"])]
    else:
        for edge in ("inner", "outer"):
            tasks += [("isothermal_edge", ((edge + "_x",), (i,)), (T, edge))
                      for i, T in enumerate(data[edge + "_T"])]
    return tasks


def difference(key, new, old):
    """Relative for speeds, absolute for densities and fractions, T per 100 MeV."""
    if "speed" in key:
        return abs(new / old - 1)
    return abs(new - old) / (100.0 if key == "T" else 1.0)


def spread(tasks, points):
    """The same small sample each time, spread evenly over each kind of task."""
    chosen = []
    for kind in dict.fromkeys(task[0] for task in tasks):
        group = [task for task in tasks if task[0] == kind]
        positions = np.linspace(0, len(group) - 1, min(points, len(group)) + 2)[1:-1]
        chosen += [group[int(i)] for i in positions]
    return chosen


TABLES = ("adiabatic_numerical", "adiabatic_analytic", "isothermal_boundaries", "isothermal_polar",
          "isothermal_rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", choices=TABLES, action="append", help="default: every table")
    parser.add_argument("--points", type=int, default=4, help="points per quantity to check (default 4)")
    parser.add_argument("--all", action="store_true", help="recompute every point (hours for the isothermal tables)")
    parser.add_argument("--workers", type=int, default=4, help="parallel processes (default 4)")
    options = parser.parse_args()

    failed = False
    with ProcessPoolExecutor(options.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for name in options.table or TABLES:
            start, data = time.time(), table(name)
            tasks = tasks_for(name, data)
            if not options.all:
                tasks = spread(tasks, options.points)
            new = {key: value.copy() for key, value in data.items()}
            worst, errors = {}, []
            jobs = [pool.submit(solve_task, task) for task in tasks]
            for done, job in enumerate(as_completed(jobs), 1):
                kind, (keys, index), values = job.result()
                if isinstance(values, Exception):
                    errors.append(f"{kind} {tuple(map(int, index))}: {values}")
                    values = np.full(len(keys), np.nan)
                elif not np.all(np.isfinite(values)):
                    errors.append(f"{kind} {tuple(map(int, index))}: no accepted solution")
                for key, value in zip(keys, np.atleast_1d(values)):
                    new[key][index] = value
                    if np.isfinite(data[key][index]):
                        change = difference(key, value, data[key][index])
                        worst[key] = max(worst.get(key, 0.0), change if np.isfinite(change) else np.inf)
                if options.all and done % 100 == 0:
                    print(f"  {name}: {done}/{len(jobs)} points, {time.time() - start:.0f} s", flush=True)
            print(f"{name}: {len(tasks)} points in {time.time() - start:.0f} s", flush=True)
            for key, change in worst.items():
                bad = change > (SPEED_TOLERANCE if "speed" in key else EDGE_TOLERANCE)
                failed |= bad
                print(f"  {key:20s} largest difference from paper/data: {change:.1e}{'  <-- CHECK' if bad else ''}")
            for error in errors:
                print("  failed:", error)
            if options.all:
                folder = OUTPUT / "scan"
                folder.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(folder / f"{name}.npz", **new)
                print(f"  wrote {folder / (name + '.npz')}")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
