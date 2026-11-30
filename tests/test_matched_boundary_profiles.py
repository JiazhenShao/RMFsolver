"""The two boundary overviews use fresh, matched slow-front calculations."""

import ast
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "local_analysis_results/All_Plots_new"


class MatchedBoundaryProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        notebook = nbformat.read(ROOT / "All_Plots_new.ipynb", as_version=4)
        cls.cells = {cell.id: cell for cell in notebook.cells}

    def test_generator_prescribes_adiabatic_temperature(self):
        self.assertTrue("matched-boundary-profile-solves" in self.cells, "Missing paired solver cell")
        source = self.cells["matched-boundary-profile-solves"].source
        for closure in ("adiabatic", "isothermal"):
            self.assertIn(f"solve_front_{closure}_slow", source)
        self.assertIn("T_0PLUS_MEV = 0.1", source)   # as in the speed plots (MGA, 2026-11-09)
        self.assertIn("ADIABATIC_NB_0MINUS_OVER_N0 = 3.5", source)
        self.assertIn('ISOTHERMAL_INTERFACE = "chemical_potential_matching"', source)
        self.assertIn("COLD_TRANSITION_NB_OVER_N0 = 3.0", source)
        self.assertNotIn("_solve_front_energy_conserving_nK_once", source)
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Name):
                self.assertFalse(node.id.endswith(("_N", "_Qstar", "_Q")), node.id)

    def test_matched_provenance_and_conservation(self):
        path = RESULTS / "matched_boundary_profiles.json"
        self.assertTrue(path.is_file(), "Missing current-solver profile provenance")
        metadata = json.loads(path.read_text())
        self.assertEqual(metadata["inputs"].get("T_0plus_adiabatic_MeV"), 0.1)
        self.assertEqual(metadata["inputs"]["adiabatic_nB_0minus_over_n0"], 3.5)
        self.assertEqual(metadata["inputs"]["T_0minus_MeV"], 10.0)
        self.assertEqual(metadata["inputs"]["nB_0minus_over_n0"], 3.0)
        self.assertAlmostEqual(metadata["inputs"]["U_bag_one_fourth_MeV"], 189.1565957288247, places=6)
        self.assertEqual(metadata["inputs"]["cold_transition_nB_over_n0"], 3.0)
        self.assertLess(abs(metadata["cold_calibration"]["relative_pressure_residual"]), 1e-12)
        for name, digest in metadata["source_sha256"].items():
            self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), digest)
        for closure in ("adiabatic", "isothermal"):
            result = metadata["results"][closure]
            self.assertTrue(result["success"])
            self.assertEqual(result["solver"], f"solve_front_{closure}_slow")
            self.assertEqual(result["hydrodynamic_model"], "nonrelativistic_isobaric")
            self.assertEqual(result["rate_approximation"], "madsen_muB_over_3")
            self.assertEqual(result["alpha_s"], 0.4)
            np.testing.assert_allclose(result["u_0minus_m_s"], result["u_0minus"] * 299792458.0,
                                       rtol=1e-14)
            self.assertLess(max(result["conservation_errors"].values()), 1e-8)
            self.assertLess(result["bvp_max_rms_residual"], metadata["controls"]["tol_bvp"])
            data = np.genfromtxt(ROOT / result["csv"], delimiter=",", names=True)
            upstream, profile = data[0], data[1:]
            expected_density = 3.5 if closure == "adiabatic" else 3.0
            np.testing.assert_allclose(upstream["nB"], expected_density * 0.16 * 197.326960**3, rtol=1e-10)
            np.testing.assert_allclose(profile["nB"] * profile["u"], result["jB"], rtol=1e-12)
            np.testing.assert_allclose(profile["P"], upstream["P"], rtol=1e-8)
            if closure == "isothermal":
                self.assertAlmostEqual(profile["a"][0], 0.1461088, places=6)
                # Chemical-potential matching uses the K-weighted quark value.
                self.assertAlmostEqual((profile["muB"][0] + profile["a"][0] * profile["muK"][0])
                                       / upstream["muB"], 1.0, places=8)
                np.testing.assert_allclose(profile["T"], 10.0, atol=1e-12)
            else:
                self.assertAlmostEqual(profile["T"][0], 0.1, places=8)
                np.testing.assert_allclose(profile["h"] * profile["u"],
                                           upstream["h"] * upstream["u"], rtol=1e-8)

    def test_figures_four_and_five_share_profile(self):
        trajectory = next(cell for cell in self.cells.values()
                          if cell.cell_type == "code" and "OUTPUT_PDF =" in cell.source
                          and "Plots/T_a_constant_pressure.pdf" in cell.source)
        def csv_setting(cell):
            return next(ast.literal_eval(node.value) for node in ast.parse(cell.source).body
                        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                        and node.targets[0].id == "PROFILE_CSV")
        self.assertEqual(csv_setting(trajectory), csv_setting(self.cells["adiabatic-boundary-profile"]))

    def test_isothermal_trajectory_uses_same_numerical_profile(self):
        metadata = json.loads((RESULTS / "matched_boundary_profiles.json").read_text())
        profile = np.genfromtxt(ROOT / metadata["results"]["isothermal"]["csv"],
                                delimiter=",", names=True)[1:]
        with np.load(RESULTS / "isothermal_mu_plane_plot_data.npz") as cache:
            np.testing.assert_allclose(cache["muB_profile"], profile["muB"], rtol=1e-14)
            np.testing.assert_allclose(cache["muK_profile"], profile["muK"], rtol=1e-14)
            self.assertEqual(float(cache["B_one_forth"]), metadata["inputs"]["U_bag_one_fourth_MeV"])

    def test_matching_styles_and_no_clipped_visible_profiles(self):
        self.assertTrue("isothermal-boundary-profile" in self.cells, "Missing isothermal plotting cell")
        scopes = []
        with tempfile.TemporaryDirectory() as directory:
            for closure in ("adiabatic", "isothermal"):
                source = self.cells[f"{closure}-boundary-profile"].source
                self.assertTrue(source.startswith("# Tunable plotting parameters"))
                tree = ast.parse(source)
                for node in tree.body:
                    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                        name = node.targets[0].id
                        if name in ("OUTPUT_PDF", "OUTPUT_PNG"):
                            node.value = ast.Constant(str(Path(directory) / (closure + Path(ast.literal_eval(node.value)).suffix)))
                scope = {}
                with contextlib.redirect_stdout(io.StringIO()):
                    exec(compile(ast.fix_missing_locations(tree), closure, "exec"), scope)
                self.assertEqual(len(scope["axes"]), 4)
                for axis, line in zip(scope["axes"], scope["profile_lines"]):
                    self.assertFalse(axis.spines["top"].get_visible())
                    self.assertFalse(axis.spines["right"].get_visible())
                    left, right = axis.get_xlim()
                    self.assertAlmostEqual(-left / (right - left), 0.4)
                    values = line.get_ydata()[line.get_xdata() <= right]
                    self.assertGreaterEqual(values.min(), axis.get_ylim()[0])
                    self.assertLessEqual(values.max(), axis.get_ylim()[1])
                scopes.append(scope)
                plt.close(scope["fig"])
        for setting in ("FIGURE_SIZE", "FONT_FAMILY", "MATH_FONT_SET", "PROFILE_COLORS",
                        "AXIS_LABEL_FONT_SIZE", "TICK_LABEL_FONT_SIZE", "LINE_WIDTH",
                        ):
            self.assertEqual(scopes[0][setting], scopes[1][setting], setting)


if __name__ == "__main__":
    unittest.main()
