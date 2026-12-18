"""Fold the 2026-12-18 failure recovery and tight verification into the 2026-12-16 payloads.

Adiabatic (adiabatic/recover_and_verify.py on jshaopc):
  adiabatic/recovery/              rays 0-20 (rays 0 and 4 there ran under a 3.5 GB address-space cap,
                                   which made SuperLU fail at the outer points)
  adiabatic/recovery-rays-0-4/     rays 0 and 4 rerun without the cap; these replace them.
  Recovered points become status "accepted" in adiabatic-second-law.npy (records and grids), with
  their profiles copied to adiabatic/profiles/. Every verified point (> 1000 m/s) gets
  record["tight_verification"]; payload["tight_verification"] summarises them.

Isothermal (isothermal/lowT/recover_failures.py on jshaopc):
  isothermal/lowT/recovery*/rows/row_ii.pkl (recovery-shooting: the backward-shooting fallback
  with tighter tables). Per point the first accepted result in ISO_FOLDERS order is kept. Accepted points replace their records in
  isothermal-lowT-numerical.npy, profiles go to isothermal-lowT-numerical-profiles/, and the pass is
  appended to payload["repairs"].

Run from anywhere: python new_paper_calculations/26-12-16/merge_recovery.py [--dry-run]
"""
import argparse
import pickle
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ADB = HERE / "adiabatic"
ISO = HERE / "isothermal" / "lowT"
ADB_FOLDERS = ("recovery", "recovery-rays-0-4")          # later folders override earlier ones per ray
ISO_FOLDERS = ("recovery", "recovery-rows-2-6", "recovery-rows-2-6b", "recovery-shooting")
GRID_FIELDS = ("speed_m_s", "a_0plus", "T_0plus", "T_inf", "entropy_flux_jump_per_baryon")
RECORD_FIELDS = ("a_0plus", "T_0plus", "T_inf", "muB_0plus", "muK_0plus", "nB_0plus", "muB_0minus", "jB",
                 "u_0minus", "bvp_nodes", "bvp_max_rms_residual", "closure_error_max",
                 "entropy_flux_jump_per_baryon", "entropy_flux_per_baryon_0minus", "s_per_B_inf_equilibrium")


def adiabatic_results():
    by_ray = {}
    for folder in ADB_FOLDERS:
        for path in sorted((ADB / folder / "rays").glob("ray_*.pkl")):
            state = pickle.load(open(path, "rb"))
            by_ray[state["i"]] = (folder, state)
    return by_ray


def merge_adiabatic(dry_run):
    path = ADB / "adiabatic-second-law.npy"
    payload = np.load(path, allow_pickle=True).item()
    index = {(r["i"], r["j"]): k for k, r in enumerate(payload["records"])}
    recovered, still_failed, verified = [], [], {}
    for i, (folder, state) in sorted(adiabatic_results().items()):
        for j, res in sorted(state["results"].items()):
            rec = payload["records"][index[(i, j)]]
            if res.get("role") == "failed" or (res.get("status") == "worker_died" and rec["status"] != "accepted"):
                if res.get("status") != "accepted":
                    still_failed.append((i, j, res.get("status"), res.get("reason")))
                    continue
                rec.update(status="accepted", speed_m_s=res["speed_m_s"], previous_status=rec["status"],
                           recovery=dict(date="2026-12-18", script="adiabatic/recover_and_verify.py",
                                         folder=folder, attempts=res["attempts"], ladder=res.get("ladder")),
                           js_min_step=res["js_min_step"], runtime_s=res["runtime_s"])
                for key in RECORD_FIELDS:
                    rec[key] = res.get(key, np.nan)
                payload["status"][i, j] = "accepted"
                for key in GRID_FIELDS:
                    payload[key][i, j] = res.get(key, np.nan)
                src = ADB / folder / "profiles" / f"{i}_{j}.npz"
                if not dry_run:
                    shutil.copyfile(src, ADB / "profiles" / f"{i}_{j}.npz")
                recovered.append((i, j, res["speed_m_s"]))
            if "verify" in res and res.get("status") == "accepted":
                v = res["verify"]
                summary = dict(speed_m_s=res["speed_m_s"], tol_bvp_reached=v["tol_reached"],
                               path_rtol_reached=v["path_rtol_reached"], max_abs_rel_speed=v["max_abs_rel_speed"],
                               fine_mesh=v.get("fine_mesh"), steps=v["tight"],
                               rebuild_rel_to_stored=res.get("rel_to_old", np.nan))
                rec["tight_verification"] = summary
                verified[(i, j)] = summary
    payload["tight_verification"] = verified
    payload.setdefault("recoveries", []).append(dict(
        time=time.time(), script="adiabatic/recover_and_verify.py", folders=ADB_FOLDERS,
        recovered=recovered, still_failed=still_failed, verified=len(verified)))
    if not dry_run:
        np.save(path, payload, allow_pickle=True)
    return recovered, still_failed, verified


def merge_isothermal(dry_run):
    path = ISO / "isothermal-lowT-numerical.npy"
    payload = np.load(path, allow_pickle=True).item()
    profiles = Path(path.with_name(path.stem + "-profiles"))
    rows = {}
    for folder in ISO_FOLDERS:
        for row_path in sorted((ISO / folder / "rows").glob("row_*.pkl")):
            state = pickle.load(open(row_path, "rb"))
            for j, res in state["results"].items():
                old = rows.get((state["i"], j))
                # An accepted result is never replaced; a collocation (earlier folder) wins over shooting.
                if old is None or (res["record"]["accepted"] and not old[1]["record"]["accepted"]):
                    rows[(state["i"], j)] = (folder, res)
    recovered, still_failed = [], []
    for (i, j), (folder, res) in sorted(rows.items()):
        record = res["record"]
        if not record["accepted"]:
            still_failed.append((i, j, record["status"], record.get("message")))
            continue
        record = dict(record, previous_status=str(payload["status"][i, j]), recovery_folder=folder)
        payload["records"][i, j] = record
        payload["status"][i, j] = "accepted"
        payload["speed_m_s"][i, j] = record["speed_m_s"]
        if not dry_run:
            np.savez(profiles / f"{i}_{j}.npz", **res["profile"])
        recovered.append((i, j, record["speed_m_s"]))
    payload.setdefault("repairs", []).append(dict(
        time=time.time(), evaluator="lowT/recover_failures.py (continuation a(0+) ladder)",
        statuses=("unresolved", "timeout"), points=[(i, j) for i, j, _ in recovered],
        still_failed=still_failed))
    if not dry_run:
        np.save(path, payload, allow_pickle=True)
    return recovered, still_failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", choices=("adiabatic", "isothermal"), default=None)
    a = ap.parse_args()
    if a.only in (None, "adiabatic"):
        recovered, failed, verified = merge_adiabatic(a.dry_run)
        print("adiabatic recovered:", [(i, j, round(v, 1)) for i, j, v in recovered])
        print("adiabatic still failed:", failed)
        tols = [v["tol_bvp_reached"] for v in verified.values()]
        print(f"adiabatic verified {len(verified)} points > 1000 m/s; tol_bvp reached",
              {t: tols.count(t) for t in sorted(set(tols))},
              "max |rel speed change|", max(v["max_abs_rel_speed"] for v in verified.values()))
    if a.only in (None, "isothermal"):
        recovered, failed = merge_isothermal(a.dry_run)
        print("isothermal recovered:", [(i, j, f"{v:.6g}") for i, j, v in recovered])
        print("isothermal still failed:", failed)


if __name__ == "__main__":
    sys.exit(main())
