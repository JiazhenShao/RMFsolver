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



class AdiabaticAnalyticSecondLawTests(unittest.TestCase):
    """Adiabatic analytic and semi-analytic speeds at the second-law interface (v4.12.0)."""

    @classmethod
    def setUpClass(cls):
        cls.analytic = pv.analytic_velocity_adiabatic_slow(10.0, 3.5 * N0, BAG)
        cls.semi = pv.semi_analytic_velocity_adiabatic_slow(10.0, 3.5 * N0, BAG)

    def test_closed_form_has_zero_model_entropy_flux_jump(self):
        f = self.analytic
        self.assertTrue(f["success"] and f["front_exists"])
        self.assertEqual(f["interface_closure"], "second_law")
        self.assertEqual(f["a_0plus_source"], "second_law")
        self.assertLess(abs(f["entropy_flux_jump_per_baryon"]), 1e-10)
        # Model flux sqrt(2) pi (A^2 - y)/sqrt(A^2 - y^2) equals s/nB(0-).
        A, y = f["A_adb"], f["a_0plus"]
        flux = np.sqrt(2) * np.pi * (A**2 - y) / np.sqrt(A**2 - y**2)
        self.assertAlmostEqual(flux / f["s_per_B_0minus"], 1.0, places=12)
        # T(0+) lies on the quadratic ellipse.
        self.assertAlmostEqual(f["T_0plus"]**2 / f["T_inf"]**2, 1 - (y / A)**2, places=12)

    def test_cold_upstream_gives_A_squared(self):
        f = pv.analytic_velocity_adiabatic_slow(0.0, 3.5 * N0, BAG)
        self.assertTrue(f["success"])
        self.assertEqual(f["s_per_B_0minus"], 0.0)
        self.assertAlmostEqual(f["a_0plus"] / f["A_adb"]**2, 1.0, places=12)
        A = f["A_adb"]
        T_expected = np.sqrt(2) * f["muB_inf"] * A * np.sqrt(1 - A**2) / (9 * np.pi)
        self.assertAlmostEqual(f["T_0plus"] / T_expected, 1.0, places=10)

    def test_model_outcomes(self):
        law = pv._quadratic_second_law_fraction
        edge = np.sqrt(2) * np.pi * 0.5
        self.assertEqual(law(0.5, edge)["status"], "nm_stable")
        self.assertEqual(law(0.5, edge * (1 + 1e-9))["status"], "nm_stable")
        inside = law(0.5, edge * (1 - 1e-6))
        self.assertEqual(inside["status"], "interior")
        self.assertTrue(0 < inside["a_0plus"] < 1e-5)
        # A > 1: the flux minimum sqrt(2) pi sqrt(A^2 - 1) sits at y = 1.
        minimum = np.sqrt(2) * np.pi * np.sqrt(1.2**2 - 1)
        self.assertEqual(law(1.2, minimum * (1 - 1e-9))["status"], "direct_udd")
        below_udd = law(1.2, minimum * 1.01)
        self.assertEqual(below_udd["status"], "interior")
        self.assertTrue(0.9 < below_udd["a_0plus"] < 1)
        self.assertEqual(law(0.5, 0.0)["a_0plus"], 0.25)
        for nB_over_n0, T, status in ((1.3, 75.0, "nm_stable"), (5.4, 5.0, "direct_udd"),
                                      (2.5, 30.0, "no_endpoint")):
            for api in (pv.analytic_velocity_adiabatic_slow, pv.semi_analytic_velocity_adiabatic_slow):
                f = api(T, nB_over_n0 * N0, BAG)
                self.assertFalse(f["success"] or f["front_exists"])
                self.assertEqual(f["status"], status, (api.__name__, nB_over_n0, T))

    def test_default_resolution_and_legacy_values(self):
        # Golden v4.11.0 values (new_paper_calculations/26-12-19/golden_v4_11.json, SciPy 1.18.1).
        # Pre/post-edit outputs are bitwise identical within one SciPy build; builds differ ~1e-11.
        for api, u_legacy in ((pv.analytic_velocity_adiabatic_slow, 6.022940456755978e-07),
                              (pv.semi_analytic_velocity_adiabatic_slow, 5.184140994825089e-07)):
            legacy = api(10.0, 3.5 * N0, BAG, T_0plus=0.1)
            self.assertEqual(legacy["interface_closure"], "prescribed")
            self.assertEqual(legacy["a_0plus_source"], "temperature")
            self.assertAlmostEqual(legacy["u_0minus"] / u_legacy, 1.0, delta=1e-9)
            pinned = api(10.0, 3.5 * N0, BAG, T_0plus=0.1, interface_closure="prescribed")
            self.assertEqual(pinned["u_0minus"], legacy["u_0minus"])
            self.assertLess(legacy["entropy_flux_jump_per_baryon"], -100)
            with self.assertRaises(ValueError):
                api(10.0, 3.5 * N0, BAG, T_0plus=0.1, interface_closure="second_law")
            with self.assertRaises(ValueError):
                api(10.0, 3.5 * N0, BAG, interface_closure="prescribed")
            with self.assertRaises(ValueError):
                api(10.0, 3.5 * N0, BAG, interface_closure="gibbs")
            with self.assertRaises(ValueError):
                api(10.0, 3.5 * N0, BAG, NM_type="SYM")

    def test_semi_interface_equals_numerical_interface(self):
        numerical = pv.solve_front_adiabatic_slow(10.0, 3.5 * N0, BAG)
        f = self.semi
        self.assertTrue(f["success"])
        self.assertEqual(f["second_law_outcome"], "interior")
        self.assertAlmostEqual(f["a_0plus"], numerical["a_0plus"], delta=1e-8 * numerical["a_0plus"])
        self.assertAlmostEqual(f["T_0plus"], numerical["T_0plus"], places=8)
        self.assertLess(abs(f["entropy_flux_jump_per_baryon"]), 1e-9)

    def test_numerical_solver_unchanged_by_shared_helper(self):
        # v4.11.0 output after factoring out _adiabatic_second_law_path (bitwise within one
        # SciPy build; 1e-9 here covers the 1.15.2 vs 1.18.1 roundoff).
        f = pv.solve_front_adiabatic_slow(10.0, 3.5 * N0, BAG)
        self.assertAlmostEqual(f["u_0minus"] / 1.0365486535477206e-07, 1.0, delta=1e-9)
        self.assertAlmostEqual(f["a_0plus"] / 0.24228602167099256, 1.0, delta=1e-9)
        self.assertEqual(f["path_nodes"], 89)
        self.assertEqual(f["second_law_outcome"], "interior")

    def test_example_speeds(self):
        self.assertAlmostEqual(self.analytic["a_0plus"], 0.2433952, places=6)
        self.assertAlmostEqual(self.analytic["T_0plus"], 27.61216, places=4)
        self.assertAlmostEqual(self.analytic["velocity_m_s"], 40.0959, places=3)
        self.assertAlmostEqual(self.semi["velocity_m_s"], 31.0092, places=3)
        # xi enters only through 1 + xi y_K(0+).
        g = pv.analytic_velocity_adiabatic_slow(10.0, 3.5 * N0, BAG, xi=-0.85)
        y = self.analytic["a_0plus"]
        self.assertAlmostEqual(g["u_0minus"] / self.analytic["u_0minus"],
                               1 / np.sqrt(1 - 0.85 * y), places=12)


class PnmUpstreamBranchTests(unittest.TestCase):
    def test_lowest_free_energy_branch_when_two_seeds_agree_off_branch(self):
        # Two seeds agree on sigma = 195 MeV here; the stable state has sigma = 77.7 MeV and
        # lies between its neighbours at 4.281 n0 (77.2) and 4.398 n0 (78.0) (2026-12-17).
        state = pv._validated_pnm_state_from_nB(4.35938 * N0, 45.6450)
        self.assertAlmostEqual(state["sigma_0minus"], 77.709, places=2)
        self.assertGreater(state["P_0minus"], 1.8e9)


if __name__ == "__main__":
    unittest.main()
