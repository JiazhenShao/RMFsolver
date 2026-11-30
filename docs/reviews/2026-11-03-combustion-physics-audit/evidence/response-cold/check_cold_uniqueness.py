"""Read-only cold audit: independent scalar phase-plane shooting and BVP probes.

Uses the existing EOS path but does not call the production shooting routines.
All output stays beside this script. Run from the repository root with the
isolated SciPy PYTHONPATH documented in findings.md.
"""
import json
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from RMFsolver import phase_velocity as pv, constants as const

OUT = Path(__file__).resolve().parent
BAG = 189.1565957288247
N0 = 0.16 * const.MeV_fm**3
CASES = [(10.0, 3.0), (70.6735943750199, 1.434488038438507)]
OPTIONS = dict(ms=0.0, NM_type="PNM", n_mesh=300, tol_bvp=1e-4,
               tail_eps=1e-8, max_nodes=50000, path_rtol=1e-6)


def compact(result):
    keys = ("success", "status", "message", "jB", "a_0plus", "T_inf",
            "bvp_nodes", "bvp_max_rms_residual", "closure_error_max",
            "constitutive_residual_norm", "diffusion_integral_residual_norm",
            "reaction_residual_norm", "path_nodes", "path_error")
    out = {key: result[key] for key in keys if key in result}
    out["speed_m_s"] = result.get("u_0minus", np.nan) * const.c_SI
    out["max_boundary_residual"] = float(np.max(np.abs(result.get("boundary_residuals", [np.nan]))))
    return out


def check_case(temperature, density):
    result = pv.solve_front_adiabatic_slow(temperature, density*N0, BAG,
                                          T_0plus=0.0, return_profile=True, **OPTIONS)
    if not result["success"]:
        raise RuntimeError(result["message"])
    path = pv._slow_front_path("adiabatic", result["P_0minus"],
                               result["h_0minus"]/(density*N0), temperature,
                               BAG, 0.0, None, 0.0, OPTIONS["path_rtol"])
    primitive = path.rate.antiderivative()
    scale = np.sqrt(2*path.r_scale*(primitive(1.0)-primitive(0.0)))
    a0 = path.interface["a"]
    j_reference = result["jB"]

    def shot(j_flux, z_start=1e-10, rtol=2e-10, direct_transport=False):
        # q = J_K-jB*a = nB*g, w = q/(scale*z), t = log(z).
        # Log coordinate keeps the equilibrium initial condition resolved.
        lam = 2*path.drate_dr/(np.hypot(j_flux*path.da_dr,
                            2*np.sqrt(path.drate_dr))+j_flux*path.da_dr)

        def coefficients(t):
            z = np.exp(t)
            if direct_transport:
                # Exact interface avoids inverse-map endpoint roundoff
                # (observed T=-6e-46 MeV at z=1); no temperature floor.
                if z == 1.0:
                    muB, muK, temp = (path.interface[key] for key in ("muB", "muK", "T"))
                else:
                    muB, muK, temp = path.fields(z)
                if not np.isfinite(temp) or temp < 0:
                    raise RuntimeError(f"Direct path probe invalid: t={t}, z={z}, fields={(muB, muK, temp)}")
                gamma = (16/(5*np.pi**5)*const.G_Fermi**2
                         *np.sin(const.Cabibbo_angle_rad)**2
                         *np.cos(const.Cabibbo_angle_rad)**2
                         *(muB/3)**5*muK*(muK**2+4*np.pi**2*temp**2))
                invD = pv._microphysics_from_quark_state_energy(
                    muB, temp, allow_zero_temperature=True)["invD"]
                a_z = path.r_scale*invD/path.inf["nB"]
            else:
                gamma = float(path.rate(z))
                a_z = float(path.fraction(z, 1))
            return path.r_scale*gamma/(scale**2*z), j_flux/scale*a_z

        def rhs(t, state):
            reaction, advection = coefficients(t)
            return [reaction/state[0]-advection-state[0]]

        def jac(t, state):
            reaction, _ = coefficients(t)
            return [[-reaction/state[0]**2-1]]

        sol = solve_ivp(rhs, (np.log(z_start), 0.0), [lam*path.r_scale/scale],
                        method="Radau", rtol=rtol, atol=rtol*1e-3, jac=jac)
        if not sol.success or np.min(sol.y[0]) <= 0:
            raise RuntimeError("Scalar shot failed: "+sol.message)
        excess = float(scale*sol.y[0, -1])
        return excess-j_flux*(1-a0), excess

    j_root = brentq(lambda j: shot(j)[0], 0.5*j_reference, 2*j_reference,
                    xtol=2e-13, rtol=2e-13)
    j_tight = brentq(lambda j: shot(j, z_start=1e-12, rtol=2e-12)[0],
                    0.99*j_root, 1.01*j_root, xtol=2e-13, rtol=2e-13)
    j_direct = brentq(lambda j: shot(j, direct_transport=True)[0],
                     0.99*j_root, 1.01*j_root, xtol=2e-13, rtol=2e-13)
    factors = np.unique(np.r_[np.geomspace(1e-3, 1e3, 49), 1.0, 2.0, 5.0])
    scan = []
    gamma0 = float(path.rate(1.0))
    lam_root = 2*path.drate_dr/(np.hypot(j_root*path.da_dr,
                       2*np.sqrt(path.drate_dr))+j_root*path.da_dr)
    for factor in factors:
        mismatch, excess = shot(factor*j_root)
        scan.append(dict(jB_over_root=float(factor), jB=float(factor*j_root),
                         excess_current=excess, mismatch=mismatch,
                         mismatch_over_scale=mismatch/scale,
                         formal_plateau_length_m=-mismatch/gamma0*const.MeV_m,
                         formal_plateau_length_over_root_tail=-mismatch/gamma0*lam_root))
    z = np.r_[np.geomspace(1e-12, 0.01, 301), np.linspace(0.01, 1.0, 2001)]
    row = dict(T_0minus=temperature, density_over_n0=density, baseline=compact(result),
               endpoint={key:path.interface[key] for key in ("a", "nB", "nK", "muB", "muK", "T")},
               r_0plus=path.r_scale, Gamma_0plus=gamma0,
               flux_scale=float(scale), phase_plane_jB=j_root,
               phase_plane_speed_m_s=j_root/(density*N0)*const.c_SI,
               phase_plane_relative_to_bvp=j_root/j_reference-1,
               phase_plane_tight_relative=j_tight/j_root-1,
               direct_transport_relative=j_direct/j_root-1,
               min_rate=float(np.min(path.rate(z))),
               min_fraction_derivative_z=float(np.min(path.fraction(z, 1))),
               min_fraction_derivative_z_before_endpoint=float(np.min(path.fraction(z[z < 0.999], 1))),
               fraction_derivative_z_at_endpoint=float(path.fraction(1.0, 1)),
               equilibrium_da_dr=path.da_dr, equilibrium_dGamma_dr=path.drate_dr,
               nB_profile_relative_range=float(np.ptp(result["nB"])/np.mean(result["nB"])),
               mismatch_strictly_decreasing=bool(np.all(np.diff([v["mismatch"] for v in scan]) < 0)),
               scan=scan, seeds=[], temperatures=[], cold_scaling=[])
    for factor in (0.1, 0.5, 2.0, 10.0):
        seeded = pv.solve_front_adiabatic_slow(temperature, density*N0, BAG,
                    T_0plus=0.0, jB_guess=factor*j_root, **OPTIONS)
        item = dict(seed_factor=factor, **compact(seeded))
        item["jB_relative_to_scalar"] = seeded.get("jB", np.nan)/j_root-1
        row["seeds"].append(item)
    for temp in (0.1, 0.01, 0.001, 1e-5):
        warm = pv.solve_front_adiabatic_slow(temperature, density*N0, BAG,
                                           T_0plus=temp, **OPTIONS)
        item = dict(T_0plus=temp, **compact(warm))
        item["relative_to_cold"] = warm.get("jB", np.nan)/j_root-1
        row["temperatures"].append(item)
    nB, nK = path.interface["nB"], path.interface["nK"]
    # Exact T^2 coefficient from the neutral massless density EOS at T=0.
    cold_density_coefficient = (np.pi**(2/3)/2
        *(nB**(2/3)+(nB+nK)**(2/3)+(nB-nK)**(2/3))
        /((nB+nK)**(1/3)-(nB-nK)**(1/3)))
    cold_invD_coefficient = (pv._TRANSPORT_D_PREFACTOR*pv._TRANSPORT_H_CONST
                            /(pv._TRANSPORT_QD_COEFF*path.interface["muB"]/3)**(2/3))
    row["cold_density_drop_over_T2_prediction"] = cold_density_coefficient
    row["cold_r_drop_over_T_third_prediction"] = 6*cold_density_coefficient/cold_invD_coefficient
    for temp in (0.1, 0.03, 0.01, 0.003, 0.001, 1e-5):
        w = np.sqrt(1-temp**(1/3)/path.tau_inf)
        state = path.point(w)
        r_drop = float(path.primitive(1.0)-path.primitive(w))
        row["cold_scaling"].append(dict(T=temp,
            density_drop_over_T2=float((nK-state["nK"])/temp**2),
            r_drop_over_T_third=r_drop/temp**(1/3)))
    # Explicit inverse-D-only family at 2*j*: pointwise plateau residuals.
    mismatch, excess = shot(2*j_root)
    length = -mismatch/gamma0
    xx = np.linspace(0, length, 9)
    jj = 2*j_root-gamma0*xx
    row["formal_plateau_at_double_root"] = dict(jB=2*j_root,
        speed_m_s=2*j_root/(density*N0)*const.c_SI,
        length_m=length*const.MeV_m,
        inverse_D_density_residual_max=0.0,
        reaction_residual_max=0.0,
        integrated_constitutive_residual_over_jB_min=float(np.min(np.abs(2*j_root*a0-jj))/(2*j_root)),
        integrated_constitutive_residual_over_jB_max=float(np.max(np.abs(2*j_root*a0-jj))/(2*j_root)),
        end_current_match=bool(np.isclose(jj[-1], 2*j_root*a0+excess)))
    return row


def plot(report):
    # Tunable plotting parameters: readable when embedded at >=640 CSS px.
    FIGURE_SIZE = (7.2, 10.5)
    FIGURE_DPI = 180
    MINIMUM_DISPLAY_WIDTH_PX = 640
    BODY_TEXT_SIZE_PX = 20
    TITLE_FONT_SIZE = 19
    AXIS_LABEL_FONT_SIZE = 18
    TICK_LABEL_FONT_SIZE = 17
    LEGEND_FONT_SIZE = 17
    LINE_WIDTH = 1.8
    REFERENCE_LINE_WIDTH = 0.9
    COLORS = ("#2166ac", "#b2182b")
    REFERENCE_COLOR = "0.5"
    GRID_ALPHA = 0.2
    FLUX_LIMITS = (1e-3, 1e3)
    WAITING_FLUX_LIMITS = (1, 1e3)
    WAITING_LINEAR_THRESHOLD = 1e-7
    LEGEND_LOCATION = "lower left"
    EXPORT_FORMATS = ("png", "pdf")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=FIGURE_SIZE, dpi=FIGURE_DPI, layout="constrained")
    for row, color in zip(report["cases"], COLORS):
        scan = row["scan"]
        factors = np.array([v["jB_over_root"] for v in scan])
        label = f"T(0−) = {row['T_0minus']:.2f} MeV\nnB(0−)/n0 = {row['density_over_n0']:.3f}"
        axes[0].plot(factors, [v["mismatch_over_scale"] for v in scan], color=color, lw=LINE_WIDTH, label=label)
        valid = factors >= 1.0
        axes[1].plot(factors[valid], np.maximum(0, np.array([v["formal_plateau_length_m"] for v in scan])[valid]), color=color, lw=LINE_WIDTH)
    axes[0].axhline(0, color=REFERENCE_COLOR, lw=REFERENCE_LINE_WIDTH)
    axes[0].axvline(1, color=REFERENCE_COLOR, lw=REFERENCE_LINE_WIDTH, ls="--")
    axes[0].set(xscale="log", yscale="symlog", xlabel="Trial flux / regular cold flux", ylabel="Interface current mismatch\n/ flux scale", title="One root in the finite-current class")
    axes[0].set_xlim(*FLUX_LIMITS)
    axes[0].legend(fontsize=LEGEND_FONT_SIZE, loc=LEGEND_LOCATION)
    axes[1].set(xscale="log", xlabel="Trial flux / regular cold flux", ylabel="Waiting length [m]", title="Continuum in the inverse-D-only class")
    axes[1].set_yscale("symlog", linthresh=WAITING_LINEAR_THRESHOLD)
    axes[1].set_ylim(bottom=0)
    axes[1].set_xlim(*WAITING_FLUX_LIMITS)
    for ax in axes:
        ax.title.set_fontsize(TITLE_FONT_SIZE)
        ax.xaxis.label.set_fontsize(AXIS_LABEL_FONT_SIZE)
        ax.yaxis.label.set_fontsize(AXIS_LABEL_FONT_SIZE)
        ax.tick_params(axis="both", which="both", labelsize=TICK_LABEL_FONT_SIZE)
        ax.xaxis.get_offset_text().set_fontsize(TICK_LABEL_FONT_SIZE)
        ax.yaxis.get_offset_text().set_fontsize(TICK_LABEL_FONT_SIZE)
        ax.grid(True, alpha=GRID_ALPHA)
    minimum_font = min(TITLE_FONT_SIZE, AXIS_LABEL_FONT_SIZE, TICK_LABEL_FONT_SIZE, LEGEND_FONT_SIZE)
    displayed_font = minimum_font*MINIMUM_DISPLAY_WIDTH_PX/(72*FIGURE_SIZE[0])
    assert displayed_font >= BODY_TEXT_SIZE_PX
    for extension in EXPORT_FORMATS:
        fig.savefig(OUT/("cold-uniqueness."+extension), dpi=FIGURE_DPI)
    plt.close(fig)
    (OUT/"font-validation.json").write_text(json.dumps(dict(
        figure="cold-uniqueness", width_inches=FIGURE_SIZE[0], minimum_font_pt=minimum_font,
        minimum_display_width_px=MINIMUM_DISPLAY_WIDTH_PX,
        minimum_displayed_font_px=displayed_font, body_text_px=BODY_TEXT_SIZE_PX), indent=2)+"\n")


if __name__ == "__main__":
    start = time.monotonic()
    report = dict(bag=BAG, n0=N0, settings=OPTIONS, cases=[])
    for case in CASES:
        row = check_case(*case)
        report["cases"].append(row)
        (OUT/"cold-uniqueness.json").write_text(json.dumps(report, indent=2)+"\n")
        print(json.dumps({k:row[k] for k in ("T_0minus", "density_over_n0", "phase_plane_speed_m_s", "phase_plane_relative_to_bvp", "phase_plane_tight_relative", "direct_transport_relative", "mismatch_strictly_decreasing")}), flush=True)
    report["elapsed_s"] = time.monotonic()-start
    (OUT/"cold-uniqueness.json").write_text(json.dumps(report, indent=2)+"\n")
    plot(report)
