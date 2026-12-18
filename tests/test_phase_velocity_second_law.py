"""Second-law interface closures for the isobaric slow-front solvers.

Reference values: 2026-12-15 entropy-flux scans (wiki physics/interface-second-law,
physics/entropy-flux-interface-closure), cold-3n0 bag calibration, massless quarks.
"""
import unittest

import numpy as np

from RMFsolver import phase_velocity as pv
from RMFsolver import constants as const

N0 = 0.16 * const.MeV_fm**3
BAG = 189.1565957288247
C_M_S = const.c / 100


class IsothermalSecondLawTests(unittest.TestCase):
    def test_affinity_ceiling_has_zero_interface_entropy_jump(self):
        f = pv.solve_front_isothermal_slow(10.0, 3 * N0, BAG, interface_closure="second_law",
                                           initial_guess_mode="auto")
        self.assertTrue(f["success"])
        self.assertEqual(f["interface_closure"], "second_law")
        self.assertAlmostEqual(f["a_0plus"], 0.010749, places=5)
        self.assertLess(abs(f["entropy_flux_jump_per_baryon"]), 1e-9)
        self.assertAlmostEqual(f["u_0minus"] * C_M_S, 1.0664, places=3)
        self.assertAlmostEqual(f["muB_0minus"], f["muB_0plus"] + f["muK_0plus"], places=7)

    def test_legacy_gibbs_ceiling_is_unchanged(self):
        f = pv.solve_front_isothermal_slow(10.0, 3 * N0, BAG, initial_guess_mode="auto",
                                           interface_closure="gibbs")
        self.assertTrue(f["success"])
        self.assertEqual(f["interface_closure"], "gibbs")
        self.assertAlmostEqual(f["a_0plus"], 0.1461088, places=6)
        self.assertAlmostEqual(f["u_0minus"] * C_M_S, 16.9933, places=3)
        self.assertAlmostEqual(f["entropy_flux_jump_per_baryon"], -3.3176, places=3)

    def test_criteria_share_their_boundaries(self):
        up = pv._isothermal_upstream_nuclear_state(10.0, 3 * N0, pv.para.paraQMCRMF3, "PNM")
        gibbs = pv._solve_a_0plus_max(up["muB_0minus"], up["P_0minus"], 10.0, BAG)
        affinity = pv._solve_a_0plus_max(up["muB_0minus"], up["P_0minus"], 10.0, BAG,
                                         criterion="affinity")
        self.assertEqual(gibbs["status"], affinity["status"])
        self.assertLess(affinity["a_0plus_max"], gibbs["a_0plus_max"])

    def test_second_law_rejects_prescribed_fraction(self):
        with self.assertRaises(ValueError):
            pv.solve_front_isothermal_slow(10.0, 3 * N0, BAG, a_0plus=0.05,
                                           interface_closure="second_law")

    def test_default_closure_resolution(self):
        # v4.11.0: second law by default; an explicit a(0+) keeps the legacy label and result.
        self.assertEqual(pv._resolve_interface_closure("isothermal", None, False, "PNM"), "second_law")
        self.assertEqual(pv._resolve_interface_closure("isothermal", None, True, "SYM"), "gibbs")
        self.assertEqual(pv._resolve_interface_closure("adiabatic", None, True, "PNM"), "prescribed")
        with self.assertRaises(ValueError):
            pv._resolve_interface_closure("adiabatic", None, False, "Beta_eq")
        with self.assertRaises(ValueError):
            pv._resolve_interface_closure("isothermal", "prescribed", False, "PNM")
        f = pv.solve_front_isothermal_slow(10.0, 3 * N0, BAG, initial_guess_mode="auto")
        self.assertEqual(f["interface_closure"], "second_law")
        self.assertAlmostEqual(f["a_0plus"], 0.010749, places=5)
        explicit = pv.solve_front_isothermal_slow(10.0, 3 * N0, BAG, a_0plus=0.05)
        self.assertEqual(explicit["interface_closure"], "gibbs")


class AdiabaticSecondLawTests(unittest.TestCase):
    def solve(self, nB_over_n0, T):
        return pv.solve_front_adiabatic_slow(T, nB_over_n0 * N0, BAG, interface_closure="second_law")

    def test_manuscript_example(self):
        f = self.solve(3.5, 10.0)
        self.assertTrue(f["success"])
        self.assertEqual(f["a_0plus_source"], "second_law")
        self.assertAlmostEqual(f["a_0plus"], 0.242286, places=5)
        self.assertAlmostEqual(f["T_0plus"], 28.4751, places=3)
        self.assertAlmostEqual(f["u_0minus"] * C_M_S, 31.075, places=2)
        self.assertLess(abs(f["entropy_flux_jump_per_baryon"]), 1e-9)

    def test_near_equilibrium_interface(self):
        f = self.solve(3.0, 10.0)
        self.assertTrue(f["success"])
        self.assertAlmostEqual(f["a_0plus"], 0.006407, places=5)

    def test_no_front_classifications(self):
        self.assertEqual(self.solve(1.3, 75.0)["status"], "nm_stable")
        self.assertEqual(self.solve(5.4, 5.0)["status"], "direct_udd")
        self.assertEqual(self.solve(2.5, 30.0)["status"], "no_endpoint")

    def test_default_is_second_law(self):
        f = pv.solve_front_adiabatic_slow(10.0, 3.5 * N0, BAG)
        self.assertEqual(f["interface_closure"], "second_law")
        self.assertAlmostEqual(f["a_0plus"], 0.242286, places=5)
        with self.assertRaises(ValueError):
            pv.solve_front_adiabatic_slow(10.0, 3.5 * N0, BAG, NM_type="SYM")

    def test_prescribed_inferred_and_argument_errors(self):
        legacy = pv.solve_front_adiabatic_slow(10.0, 3.5 * N0, BAG, T_0plus=0.1)
        self.assertTrue(legacy["success"])
        self.assertEqual(legacy["interface_closure"], "prescribed")
        self.assertAlmostEqual(legacy["u_0minus"] * C_M_S, 189.3885, places=3)
        self.assertLess(legacy["entropy_flux_jump_per_baryon"], -700)
        with self.assertRaises(ValueError):
            pv.solve_front_adiabatic_slow(10.0, 3.5 * N0, BAG, T_0plus=0.1,
                                          interface_closure="second_law")
        with self.assertRaises(ValueError):
            pv.solve_front_adiabatic_slow(10.0, 3.5 * N0, BAG, interface_closure="gibbs")


class IsothermalAnalyticSecondLawTests(unittest.TestCase):
    """analytic_velocity_isothermal_slow with the affinity choice of y_K(0+) (2026-12-18)."""

    @classmethod
    def setUpClass(cls):
        cls.gibbs, cls.law = {}, {}
        for T in (10.0, 1.0):
            cls.gibbs[T] = pv.analytic_velocity_isothermal_slow(T, 3 * N0, BAG, interface_closure="gibbs")
            cls.law[T] = pv.analytic_velocity_isothermal_slow(T, 3 * N0, BAG,
                                                              interface_closure="second_law")

    def test_default_is_second_law_and_explicit_fraction_is_legacy(self):
        f = pv.analytic_velocity_isothermal_slow(10.0, 3 * N0, BAG)
        self.assertEqual(f["interface_closure"], "second_law")
        self.assertEqual(f["a_0plus"], self.law[10.0]["a_0plus"])
        self.assertEqual(f["velocity_m_s"], self.law[10.0]["velocity_m_s"])
        g = self.gibbs[10.0]
        explicit = pv.analytic_velocity_isothermal_slow(10.0, 3 * N0, BAG, a_0plus=g["a_0plus"])
        self.assertEqual(explicit["interface_closure"], "gibbs")
        self.assertAlmostEqual(explicit["velocity_m_s"] / g["velocity_m_s"], 1.0, places=8)

    def test_legacy_gibbs_values_are_unchanged(self):
        g = self.gibbs[10.0]
        self.assertTrue(g["success"])
        self.assertEqual(g["interface_closure"], "gibbs")
        self.assertAlmostEqual(g["a_0plus"], 0.1461088, places=6)
        self.assertAlmostEqual(g["velocity_m_s"], 20.30619, places=4)
        self.assertAlmostEqual(g["entropy_flux_jump_per_baryon"], -3.3176, places=3)

    def test_second_law_ceiling_has_zero_interface_entropy_jump(self):
        for T, a_expected in ((10.0, 0.0107486), (1.0, 1.0705e-4)):
            f = self.law[T]
            self.assertTrue(f["success"] and f["front_exists"])
            self.assertEqual(f["interface_closure"], "second_law")
            self.assertAlmostEqual(f["a_0plus"] / a_expected, 1.0, places=4)
            self.assertLess(abs(f["entropy_flux_jump_per_baryon"]), 1e-9)
            self.assertLess(abs(f["a_0plus_max_residual"]), 1e-8)
            self.assertAlmostEqual(f["muB_0minus"], f["muB_0plus"] + f["muK_0plus"], places=7)

    def test_speed_ratios_and_leading_order_ceiling(self):
        # Near the stability edge Y_K(second law) ~ Y_K(Gibbs)^2/2, and u ~ y_K while y_K^2 << 2 eta.
        for T, ratio in ((10.0, 0.06303), (1.0, 0.006659)):
            g, f = self.gibbs[T], self.law[T]
            self.assertAlmostEqual(f["velocity_m_s"] / g["velocity_m_s"] / ratio, 1.0, places=3)
            self.assertAlmostEqual(f["a_0plus"] / (g["a_0plus"]**2 / 2), 1.0, delta=0.01)

    def test_matches_numerical_second_law_interface(self):
        numerical = pv.solve_front_isothermal_slow(10.0, 3 * N0, BAG, interface_closure="second_law",
                                                   initial_guess_mode="auto")
        self.assertTrue(numerical["success"])
        f = self.law[10.0]
        self.assertAlmostEqual(f["a_0plus"], numerical["a_0plus"], places=10)
        self.assertAlmostEqual(f["muB_0plus"], numerical["muB_0plus"], places=6)

    def test_second_law_rejects_prescribed_fraction_and_bad_closure(self):
        with self.assertRaises(ValueError):
            pv.analytic_velocity_isothermal_slow(10.0, 3 * N0, BAG, a_0plus=0.05,
                                                 interface_closure="second_law")
        with self.assertRaises(ValueError):
            pv.analytic_velocity_isothermal_slow(10.0, 3 * N0, BAG, interface_closure="prescribed")



class PnmUpstreamBranchTests(unittest.TestCase):
    def test_lowest_free_energy_branch_when_two_seeds_agree_off_branch(self):
        # Two seeds agree on sigma = 195 MeV here; the stable state has sigma = 77.7 MeV and
        # lies between its neighbours at 4.281 n0 (77.2) and 4.398 n0 (78.0) (2026-12-17).
        state = pv._validated_pnm_state_from_nB(4.35938 * N0, 45.6450)
        self.assertAlmostEqual(state["sigma_0minus"], 77.709, places=2)
        self.assertGreater(state["P_0minus"], 1.8e9)


if __name__ == "__main__":
    unittest.main()
