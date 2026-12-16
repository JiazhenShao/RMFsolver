"""Retry entropy-closure BVP failures by continuation in a(0+) on a larger mesh."""
# Tunable recovery parameters
LADDER_START_FRACTION = 0.80
LADDER_STEPS = 12
RECOVERY_OPTS = dict(max_nodes=400000, n_mesh=1000)
POINT_TIMEOUT_S = 900
import sys, json, signal, time, multiprocessing as mp
sys.argv = sys.argv[:1] + [a for a in sys.argv[1:]]
import entropy_closure_scan as E
import numpy as np


def recover(r):
    signal.signal(signal.SIGALRM, E._alarm); signal.alarm(POINT_TIMEOUT_S)
    T, nB, a = r["T_0minus"], r["nB_n0"] * E.n0, r["a_0plus"]
    cont, trail = None, []
    try:
        for aa in np.linspace(LADDER_START_FRACTION * a, a, LADDER_STEPS):
            g = E.pv.solve_front_adiabatic_slow(T, nB, E.BAG, a_0plus=float(aa), continuation_guess=cont,
                                                return_continuation=True, **RECOVERY_OPTS)
            trail.append((float(aa), bool(g["success"])))
            if g["success"]:
                cont = g.get("continuation_state")
        ok = trail[-1][1] and np.isfinite(g.get("bvp_max_rms_residual", 0.0))
        r = dict(r, bvp_status="ok" if ok else "failed: recovery", u_m_s=g["u_0minus"] * E.C_M_S if ok else np.nan,
                 bvp_opts=dict(RECOVERY_OPTS, ladder=True) if ok else None, recovery_trail=trail)
    except E._Timeout:
        r = dict(r, bvp_status="failed: recovery timeout", recovery_trail=trail)
    except Exception as exc:
        r = dict(r, bvp_status=f"failed: recovery {type(exc).__name__}", recovery_trail=trail)
    finally:
        signal.alarm(0)
    return r


if __name__ == "__main__":
    path = "entropy_closure_scan.json"
    data = json.load(open("entropy_closure_scan_recovered.json"))
    todo = [i for i, r in enumerate(data["results"]) if r["outcome"] == "front" and r["bvp_status"] != "ok"]
    t0 = time.time()
    with mp.get_context("fork").Pool(10) as pool:
        for k, (i, r) in enumerate(zip(todo, pool.imap(recover, [data["results"][i] for i in todo]))):
            data["results"][i] = r
            if k % 20 == 0:
                print(k, len(todo), f"{time.time()-t0:.0f}s", flush=True)
    json.dump(data, open("entropy_closure_scan_recovered.json", "w"), indent=1, default=str)
    print("done", f"{time.time()-t0:.0f}s")
