continuation_rows = []
profile_seed = None

for stage_aQstar in AQSTAR_CONTINUATION:
    stage_result = phase_velocity._solve_front_energy_conserving_nK_once(
        T_0minus=T_N,
        nB_0minus=nB_N,
        B_one_forth=B_ONE_FOURTH_MEV,
        a_0plus=stage_aQstar,
        ms=M_S,
        param=para.paraQMCRMF3,
        NM_type=NM_TYPE,
        tail_eps=TAIL_EPS,
        compact_scale=None if profile_seed is None else profile_seed["compact_scale"],
        n_mesh=N_MESH,
        tol_bvp=TOL_BVP,
        max_nodes=MAX_NODES,
        jB_guess=INITIAL_JB_GUESS if profile_seed is None else profile_seed["jB"],
        jB_bounds=JB_BOUNDS,
        return_profile=True,
        return_raw_bvp_grid=False,
        verb=False,
        profile_guess=profile_seed,
    )
    if not bool(stage_result.get("success")):
        raise RuntimeError(
            f"Local-nK continuation failed at aQstar={stage_aQstar:.7f}: "
            f"{stage_result.get('message')}"
        )

    continuation_rows.append(
        {
            "aQstar": float(stage_aQstar),
            "T_Qstar_MeV": float(stage_result["T_profile"][0]),
            "jB": float(stage_result["jB"]),
            "bvp_nodes": int(stage_result["bvp_nodes"]),
        }
    )
    profile_seed = stage_result

profile_result = profile_seed
T_QSTAR_ACTUAL = float(profile_result["T_profile"][0])
A_QSTAR_ACTUAL = float(profile_result["a"][0])


P_N = float(phase_velocity.PNM_n(nB_N, T_N, param=para.paraQMCRMF3, NM_type=NM_TYPE))
e_N = float(phase_velocity.edensNM_n(nB_N, T_N, param=para.paraQMCRMF3))
h_N = P_N + e_N

upstream_profile = pd.DataFrame(
    [
        {
            "dummy": 0.0,
            "x": 0.0,
            "a": 1.0,
            "u": float(profile_result["u_0minus"]),
            "P": P_N,
            "e": e_N,
            "h": h_N,
            "nB": nB_N,
            "nK": nB_N,
            "muB": np.nan,
            "muK": np.nan,
            "T": T_N,
            "h_over_nB": h_N / nB_N,
            "P_over_e": P_N / e_N,
            "D": np.nan,
            "gamma": np.nan,
            "eta": np.nan,
        }
    ]
)

quark_energy_density = profile_result["h_profile"] - profile_result["P_profile"]
quark_profile = pd.DataFrame(
    {
        "dummy": np.zeros_like(profile_result["x"]),
        "x": profile_result["x"],
        "a": profile_result["a"],
        "u": profile_result["u"],
        "P": profile_result["P_profile"],
        "e": quark_energy_density,
        "h": profile_result["h_profile"],
        "nB": profile_result["nB"],
        "nK": profile_result["nK"],
        "muB": profile_result["muB"],
        "muK": profile_result["muK"],
        "T": profile_result["T_profile"],
        "h_over_nB": profile_result["h_profile"] / profile_result["nB"],
        "P_over_e": profile_result["P_profile"] / quark_energy_density,
        "D": 1.0 / profile_result["invD_profile"],
        "gamma": np.full_like(profile_result["x"], np.nan),
        "eta": np.full_like(profile_result["x"], np.nan),
    }
)

generated_profile = pd.concat(
    [upstream_profile, quark_profile],
    ignore_index=True,
)
generated_profile.to_csv(LOCAL_PROFILE_CSV, index=False)

display(pd.DataFrame(continuation_rows))
print(f"Saved local profile: {LOCAL_PROFILE_CSV}")
print(f"T_N = {T_N:.6f} MeV")
print(f"nB_N/n0 = {nB_N / n0_mev3:.6f}")
print(f"a_N = {upstream_profile['a'].iloc[0]:.6f}")
print(f"a_Qstar = {A_QSTAR_ACTUAL:.7f}")
print(f"T_Qstar = {T_QSTAR_ACTUAL:.6f} MeV")
print(f"T_Qstar target = {T_QSTAR_TARGET:.6f} MeV")
print(f"T_Qstar actual = {T_QSTAR_ACTUAL:.6f} MeV")
