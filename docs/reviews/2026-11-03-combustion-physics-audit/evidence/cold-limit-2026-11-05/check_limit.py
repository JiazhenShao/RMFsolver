"""Read-only positive-temperature limit audit; no production output is changed.

The independent scalar integrator uses the constrained EOS path, but neither
production shooting nor collocation to obtain its eigenvalue. Restricting the
cold path to a warm interface is exact for fixed upstream conserved quantities.
Fresh warm BVP paths and tighter tables check this reuse independently.
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from RMFsolver import constants as const, phase_velocity as pv

OUT = Path(__file__).resolve().parent
ROOT = Path.cwd()
BAG = 189.1565957288247
N0 = 0.16 * const.MeV_fm**3
CASES = [(10.0, 3.0), (70.6735943750199, 1.434488038438507)]
TEMPERATURES = [0.1, 0.01, 0.001, 1e-4, 1e-5, 1e-6, 1e-7,
                1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 0.0]
OPTIONS = dict(ms=0.0, NM_type="PNM", n_mesh=300, tol_bvp=1e-4,
               tail_eps=1e-8, max_nodes=50000, path_rtol=1e-6)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot():
    files = [ROOT / "RMFsolver/phase_velocity.py", ROOT / "RMFsolver/SQMsolver.py",
             ROOT / "RMFsolver/constants.py", ROOT / "Latex_writting/Main.tex",
             ROOT / "Latex_writting/Main.pdf"]
    files.extend(ROOT.glob("*.ipynb"))
    # Hash original audit data, which must not be overwritten either.
    files.extend(OUT.parent.glob("response-cold/*.json"))
    return {str(p.relative_to(ROOT)): digest(p) for p in files if p.is_file()}


def compact(result):
    names = ("success", "status", "message", "jB", "a_0plus", "T_0plus", "T_inf",
             "bvp_nodes", "bvp_max_rms_residual", "closure_error_max",
             "constitutive_residual_norm", "diffusion_integral_residual_norm",
             "reaction_residual_norm", "path_nodes", "path_error")
    row = {k: result[k] for k in names if k in result}
    row["speed_m_s"] = result.get("u_0minus", np.nan) * const.c_SI
    row["boundary_residual_max"] = float(np.max(np.abs(result.get("boundary_residuals", [np.nan]))))
    return row


class ScalarProblem:
    def __init__(self, path, density):
        self.path, self.density = path, density
        primitive = path.rate.antiderivative()
        self.scale = float(np.sqrt(2*path.r_scale*(primitive(1)-primitive(0))))

    def interface(self, temperature):
        if temperature == 0:
            return 1.0, self.path.interface
        # This is a restriction of one conserved path, not a cold approximation.
        w = np.sqrt(1-temperature**(1/3)/self.path.tau_inf)
        z = float((self.path.primitive(w)-self.path.primitive(0))/self.path.r_scale)
        return z, self.path.at_temperature(temperature)

    def shot(self, flux, temperature, rtol=2e-10, z_start=1e-10, method="DOP853"):
        p, scale = self.path, self.scale
        end, state = self.interface(temperature)
        discriminant = np.hypot(flux*p.da_dr, 2*np.sqrt(p.drate_dr))
        lam = 2*p.drate_dr/(discriminant+flux*p.da_dr)
        # State 1: q/(scale*z), q=JK-jB*a. State 2: derivative of state 1
        # with respect to dimensionless flux jB/scale. This supplies F_j.
        initial = [lam*p.r_scale/scale, -p.r_scale*p.da_dr*lam/discriminant]

        def rhs(t, y):
            z = np.exp(t)
            reaction = p.r_scale*float(p.rate(z))/(scale**2*z)
            a_z = float(p.fraction(z, 1))
            return [reaction/y[0]-flux/scale*a_z-y[0],
                    (-reaction/y[0]**2-1)*y[1]-a_z]

        sol = solve_ivp(rhs, (np.log(z_start), np.log(end)), initial,
                        method=method, rtol=rtol, atol=rtol*1e-3)
        if not sol.success or np.min(sol.y[0]) <= 0:
            raise RuntimeError("Independent scalar shot failed: "+sol.message)
        q = float(scale*end*sol.y[0, -1])
        a = float(p.fraction(end))
        mismatch = q-flux*(1-a)
        derivative = float(end*sol.y[1, -1]-(1-a))
        return dict(mismatch=mismatch, derivative=derivative, excess_current=q,
                    a=a, a_direct=state["a"], z_interface=end)

    def root(self, temperature, guess, **kwargs):
        flux = brentq(lambda j: self.shot(j, temperature, **kwargs)["mismatch"],
                      0.5*guess, 2*guess, xtol=1e-13, rtol=1e-12)
        row = self.shot(flux, temperature, **kwargs)
        row.update(T_0plus=temperature, jB=flux,
                   speed_m_s=flux/self.density*const.c_SI)
        return row


def run_case(temperature, density_ratio):
    started = time.monotonic()
    density = density_ratio*N0
    baseline = pv.solve_front_adiabatic_slow(temperature, density, BAG,
                                            T_0plus=0.0, **OPTIONS)
    if not baseline["success"]:
        raise RuntimeError(baseline["message"])

    def path_at(tolerance):
        return pv._slow_front_path("adiabatic", baseline["P_0minus"],
                baseline["h_0minus"]/density, temperature, BAG, 0.0,
                None, 0.0, tolerance)

    path = path_at(OPTIONS["path_rtol"])
    problem = ScalarProblem(path, density)
    cold = problem.root(0.0, baseline["jB"])
    row = dict(T_0minus=temperature, density_over_n0=density_ratio,
               baseline=compact(baseline), cold=cold, temperatures=[],
               table_refinements=[], bvp_checks=[], scalar_checks=[])
    for temp in TEMPERATURES:
        answer = cold if temp == 0 else problem.root(temp, cold["jB"])
        answer = dict(answer)
        answer["relative_deficit"] = 1-answer["jB"]/cold["jB"]
        answer["deficit_over_T_third"] = ((cold["speed_m_s"]-answer["speed_m_s"])/temp**(1/3)
                                            if temp > 0 else None)
        _, endpoint = problem.interface(temp)
        micro = pv._microphysics_from_quark_state_energy(endpoint["muB"], temp,
                                                        allow_zero_temperature=True)
        answer["endpoint_T_used"] = temp
        answer["endpoint_invD"] = micro["invD"]
        # This helper deliberately returns invD only, including exactly zero.
        answer["endpoint_D_is_infinite"] = bool(micro["invD"] == 0.0)
        answer["endpoint_pressure_error"] = path.pressure_error(endpoint)
        answer["endpoint_energy_error"] = path.energy_error(endpoint)
        row["temperatures"].append(answer)
        print(f"scalar {temperature:g}/{density_ratio:g}: Tplus={temp:g}, "
              f"u={answer['speed_m_s']:.12g}, deficit={answer['relative_deficit']:.6g}", flush=True)

    # Predicted first-order speed deficit, independent of a temperature fit.
    nb, nk = path.interface["nB"], path.interface["nK"]
    density_coefficient = (np.pi**(2/3)/2
        *(nb**(2/3)+(nb+nk)**(2/3)+(nb-nk)**(2/3))
        /((nb+nk)**(1/3)-(nb-nk)**(1/3)))
    invD_coefficient = (pv._TRANSPORT_D_PREFACTOR*pv._TRANSPORT_H_CONST
                       /(pv._TRANSPORT_QD_COEFF*path.interface["muB"]/3)**(2/3))
    dr_coefficient = 6*density_coefficient/invD_coefficient
    row["predicted_speed_deficit_over_T_third"] = (
        -float(path.rate(1))/cold["excess_current"]/cold["derivative"]
        *dr_coefficient/density*const.c_SI)
    # Fit only positive-temperature values; the intercept is unconstrained.
    for lower, upper in [(1e-6, 1e-3), (1e-12, 1e-6)]:
        points = [v for v in row["temperatures"] if lower <= v["T_0plus"] <= upper]
        x = np.array([v["T_0plus"]**(1/3) for v in points])
        y = np.array([v["speed_m_s"] for v in points])
        fit = np.polynomial.polynomial.polyfit(x, y, 2)
        row.setdefault("positive_only_extrapolations", []).append(dict(
            temperature_range=[lower, upper], degree=2, coefficients=fit.tolist(),
            cold_intercept_m_s=float(fit[0]), relative_to_cold=fit[0]/cold["speed_m_s"]-1))

    for temp in (0.0, 1e-6, 1e-12):
        refined = problem.root(temp, cold["jB"], rtol=2e-12, z_start=1e-12, method="Radau")
        reference = next(v for v in row["temperatures"] if v["T_0plus"] == temp)
        refined["relative_to_default_scalar"] = refined["jB"]/reference["jB"]-1
        row["scalar_checks"].append(refined)

    for tolerance in (2.5e-7, 1e-7):
        try:
            tighter = path_at(tolerance)
            refined = ScalarProblem(tighter, density)
            for temp in (0.0, 1e-6, 1e-12):
                answer = refined.root(temp, cold["jB"])
                reference = next(v for v in row["temperatures"] if v["T_0plus"] == temp)
                answer.update(path_rtol=tolerance, success=True,
                    path_nodes=tighter.table_nodes, path_error=tighter.table_error,
                    relative_to_default=answer["jB"]/reference["jB"]-1)
                row["table_refinements"].append(answer)
        except (RuntimeError, ValueError) as exc:
            row["table_refinements"].append(dict(path_rtol=tolerance, success=False, message=str(exc)))
        print(f"table refinement {temperature:g}/{density_ratio:g}: {tolerance:g}", flush=True)

    probes = [(temp, factor, "default") for temp in (1e-3, 1e-6, 1e-12)
              for factor in (0.1, 1.0, 10.0)]
    probes.extend((temp, 1.0, mode) for temp in (1e-6, 1e-12)
                  for mode in ("mesh", "tail", "path"))
    # Distinguish the default tolerance's small seed-dependent spread from
    # a continuum: rerun all three seeds at the smallest positive temperature.
    probes.extend((1e-12, factor, "tight_mesh") for factor in (0.1, 1.0, 10.0))
    for temp, factor, mode in probes:
        settings = dict(OPTIONS)
        if mode == "mesh":
            settings.update(n_mesh=600, tol_bvp=2.5e-5)
        if mode == "tail":
            settings.update(tail_eps=1e-10)
        if mode == "path":
            settings.update(path_rtol=2.5e-7)
        if mode == "tight_mesh":
            settings.update(n_mesh=1000, tol_bvp=1e-7, tail_eps=1e-10)
        reference = next(v for v in row["temperatures"] if v["T_0plus"] == temp)
        start = time.monotonic()
        answer = pv.solve_front_adiabatic_slow(temperature, density, BAG,
                    T_0plus=temp, jB_guess=factor*reference["jB"], **settings)
        result = compact(answer)
        result.update(T_0plus_requested=temp, seed_factor=factor, refinement=mode,
                      elapsed_seconds=time.monotonic()-start,
                      relative_to_scalar=answer.get("jB", np.nan)/reference["jB"]-1)
        row["bvp_checks"].append(result)
        print(f"BVP {temperature:g}/{density_ratio:g}: {temp:g}, seed={factor:g}, "
              f"{mode}, ok={answer['success']}, delta={result['relative_to_scalar']:.6g}", flush=True)
    row["elapsed_seconds"] = time.monotonic()-started
    return row


if __name__ == "__main__":
    started = time.monotonic()
    before = snapshot()
    output = dict(date="2026-11-05", source_hashes_before=before,
                  settings=dict(B_one_forth=BAG, n0=N0, **OPTIONS), cases=[])
    for inputs in CASES:
        output["cases"].append(run_case(*inputs))
        temporary = OUT / "limit-results.partial.json"
        temporary.write_text(json.dumps(output, indent=2)+"\n")
        temporary.replace(OUT / "limit-results.json")
    output["elapsed_seconds"] = time.monotonic()-started
    output["source_hashes_after"] = snapshot()
    output["protected_files_unchanged"] = before == output["source_hashes_after"]
    (OUT / "limit-results.json").write_text(json.dumps(output, indent=2)+"\n")
    print(f"Finished in {output['elapsed_seconds']:.1f}s; protected files unchanged: "
          f"{output['protected_files_unchanged']}", flush=True)
