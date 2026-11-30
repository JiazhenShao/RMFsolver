"""Read-only checks for the dated three-method contour visualization."""
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
import numpy as np


class ThreeMethodComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        notebook = nbformat.read(root / "26-10-26.ipynb", as_version=4)
        cls.namespace = {}
        with patch("matplotlib.figure.Figure.savefig"), patch("matplotlib.pyplot.show"), redirect_stdout(io.StringIO()):
            for index in (1, 8, 14):
                exec(compile(notebook.cells[index].source, f"<dated-cell-{index}>", "exec"), cls.namespace)

    @classmethod
    def tearDownClass(cls):
        plt.close("all")

    def test_gray_regions_use_full_eos_boundaries(self):
        n = self.namespace
        self.assertTrue(n["SHADE_EXCLUSIONS"])
        self.assertEqual(n.get("EXCLUSION_METHOD"), "semi_analytic")
        polygons = list(n["excluded_polygons"](n["cold"], "semi_analytic", n["X_LIMITS"], n["Y_LIMITS_MEV"]))
        self.assertEqual(len(polygons), 2)
        self.assertEqual(len(n["exclusion_patches"]), len(polygons))
        for patch_artist, expected in zip(n["exclusion_patches"], polygons):
            np.testing.assert_allclose(patch_artist.get_xy()[:-1], expected, rtol=0, atol=0)

    def test_full_analytical_uses_validated_plus007_without_changing_semi(self):
        n = self.namespace
        self.assertEqual(n.get("FULL_ANALYTICAL_XI"), .07)
        self.assertEqual(n.get("SEMI_ANALYTICAL_XI"), -.85)
        root = Path(__file__).resolve().parents[1]
        saved = np.load(root / "new_paper_calculations/26-10-26/xi_fit/cached-anchor-200.npy",
                        allow_pickle=True).item()
        self.assertTrue(n["comparison_data"]["analytic"]["directly_validated"])
        self.assertIs(n["comparison_data"]["semi_analytic"], n["cold"])
        for method, payload in (("analytic", saved), ("semi_analytic", n["cold"])):
            for level in n["LEVELS_M_S"]:
                expected = n["segments"](payload, method, level)
                actual = n["method_contour_lines"][(method, level)]
                self.assertEqual(len(actual), len(expected))
                for line, vertices in zip(actual, expected):
                    np.testing.assert_array_equal(line.get_xydata(), vertices)
        self.assertIn("+0.07", n["METHOD_LABELS"]["analytic"])
        self.assertIn("-0.85", n["METHOD_LABELS"]["semi_analytic"])

    def test_both_analytical_methods_have_all_seven_bands(self):
        n = self.namespace
        expected = {(method, level) for method in ("analytic", "semi_analytic") for level in n["LEVELS_M_S"]}
        self.assertEqual(set(n.get("band_patches", {})), expected)
        self.assertTrue(all(n["band_patches"][key] for key in expected))
        figure, axis = plt.subplots()
        reference = axis.contour(*n["NR_OUTER_STRIP"], levels=[5000.])
        self.assertEqual(len(n["numerical_segments"][5000.]), len(reference.allsegs[0]))
        for actual, expected_vertices in zip(n["numerical_segments"][5000.], reference.allsegs[0]):
            np.testing.assert_allclose(actual, expected_vertices, rtol=0, atol=0)

    def test_gray_line_styles_still_identify_method_and_boundary(self):
        n = self.namespace
        expected = {(method, boundary) for method in ("analytic", "semi_analytic")
                    for boundary in ("stable_matter", "composition_ceiling")}
        self.assertEqual(set(n.get("boundary_lines", {})), expected)
        for (method, boundary), lines in n["boundary_lines"].items():
            curves = n["boundary_segments"](n["cold"], method, boundary)
            for line, curve in zip(lines, curves):
                self.assertEqual(line.get_linestyle(), n["METHOD_STYLES"][method])
                np.testing.assert_allclose(line.get_xydata(), curve, rtol=0, atol=0)

    def test_band_geometry_clips_without_extrapolation(self):
        n = self.namespace
        self.assertTrue("comparison_band_polygon" in n, "Missing contour-band geometry helper")
        transform = dict(density_origin_over_n0=1., density_scale_over_n0=1., temperature_scale_MeV=1.)
        first = np.array([[3., 0.], [2., 1.]])
        second = np.array([[4., 0.], [1., 3.]])
        polygon = n["comparison_band_polygon"](first, second, transform, 1e-10)
        np.testing.assert_allclose(polygon, [[3., 0.], [2., 1.], [2.5, 1.5], [4., 0.]])
        reversed_polygon = n["comparison_band_polygon"](first[::-1], second, transform, 1e-10)
        np.testing.assert_allclose(polygon, reversed_polygon)
        disjoint = np.array([[1.5, 2.], [1., 3.]])
        self.assertIsNone(n["comparison_band_polygon"](first, disjoint, transform, 1e-10))


if __name__ == "__main__":
    unittest.main()
