import sys, time, warnings
sys.path.insert(0, "local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64")
warnings.simplefilter("ignore")
import numpy as np
from RMFsolver import phase_velocity as pv, constants as const
n0 = 1229360.5098323745; B14 = 189.1565957288247; T = 0.01
c = const.c_km * 1e3

def path_for(res):
    return pv._slow_front_path("isothermal", float(res["P_0minus"]), float(res["h_0minus"] / res["nB_0minus"]),
                               T, B14, 0.0, float(res["a_0plus"]), None, 1e-6)

def direct_derivs(path):
    # Linear regime: muK << 2*pi*T. Richardson on two tiny imbalances.
    inf, mk0 = path.inf, path.interface["muK"]
    invD0 = pv._microphysics_from_quark_state_energy(inf["muB"], T)["invD"]
    out = []
    for w in (1e-7, 2e-7):
        st = path.isobar(w * mk0, T, inf["muB"])
        dr = (st["nK"] - inf["nK"]) / invD0           # r = int D dnK, D frozen at equilibrium
        G = pv._exact_kaon_transport_rate(st["muB"], st["muK"], T)["Gamma_K"]
        out.append((G / dr, (st["a"] - inf["a"]) / dr))
    (g1, a1), (g2, a2) = out
    return 2 * g1 - g2, 2 * a1 - a2

if __name__ == "__main__":
  for x in (3.05, 3.5, 4.8):
      t = time.perf_counter()
      an = pv.analytic_velocity_isothermal_slow(T, x * n0, B14, xi=-0.85, interface_closure="gibbs")
      r = pv.solve_front_isothermal_slow(T, x * n0, B14, jB_guess=an["jB"] if an["success"] else None, interface_closure="gibbs")
      dt = time.perf_counter() - t
      print(f"\nnB={x} n0: numerical success={r['success']} status={r['status']} ({dt:.1f}s) msg={r['message'][:90]}")
      if r["success"]:
          print(f"   u = {r['u_0minus']*c:.4g} m/s; analytic {an['velocity_m_s']:.4g} m/s")
      else:
          print(f"   analytic {an['velocity_m_s']:.4g} m/s, a0+={an['a_0plus']:.4f}")
      if "P_0minus" not in r or not np.isfinite(r.get("a_0plus", np.nan)):
          continue
      p = path_for(r)
      gd, ad = direct_derivs(p)
      print(f"   table nodes {p.table_nodes}; muK(0+)={p.interface['muK']:.2f} MeV vs 2piT={2*np.pi*T:.3f} MeV")
      print(f"   drate_dr table {p.drate_dr:.4e} direct {gd:.4e} rel err {p.drate_dr/gd-1:+.3f}")
      print(f"   da_dr    table {p.da_dr:.4e} direct {ad:.4e} rel err {p.da_dr/ad-1:+.2e}")
      # lambda_inf with table vs direct derivative at the converged or analytic flux
      jB = r["jB"] if r["success"] else an["jB"]
      for lab, A, B in (("table", jB * p.da_dr, p.drate_dr), ("direct", jB * ad, gd)):
          lam = (-A + np.sqrt(A * A + 4 * B)) / 2
          print(f"   lambda_inf[{lab}] = {lam:.4e} MeV  -> 1/lambda = {const.MeV_fm/lam*1e-6:.4g} nm")
