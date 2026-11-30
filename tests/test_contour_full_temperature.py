"""Display-only contour changes must preserve the two saved meshes and their gaps."""
import sys
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "new_paper_calculations/26-10-27/isothermal"))
import _iso_plot as plot
import _iso_common as common
from update_all_plots_new import CONTOUR_PALETTES


class FullTemperatureContours(unittest.TestCase):
    def test_notebook_panels_use_distinct_fills_and_full_log_range(self):
        from tests.test_manuscript_figure_fonts import contour_cells, constants
        import matplotlib
        for cell in contour_cells():
            settings = constants(cell.source)
            colors = next(v for k, v in settings.items() if k.endswith("CONTOUR_COLORS"))
            self.assertEqual(colors, CONTOUR_PALETTES[len(colors)])   # replaced cividis (MGA, 2026-11-08)
            self.assertEqual(next(v for k, v in settings.items() if k.endswith("INNER_REGION_COLOR")), "#dceaf3")
            self.assertEqual(next(v for k, v in settings.items() if k.endswith("OUTER_REGION_COLOR")), "#f4dcc8")
            if "full_temperature_contour_lines" in cell.source:
                self.assertEqual(next(v for k, v in settings.items() if k.endswith("Y_LIMITS")), (0.01, 100.))
                self.assertEqual(next(v for k, v in settings.items() if k.endswith("BOX_ASPECT")), 1.)
                self.assertIn('iso_payloads["numerical_highT"]', cell.source)

    def test_clip_crossings_without_bridging_disjoint_runs(self):
        line = np.array([[0., 5.], [1., 15.], [2., 5.], [3., 15.]])
        result = plot.clip_temperature_segments([line], 10., above=True)
        self.assertEqual(len(result), 2)
        np.testing.assert_allclose(result[0], [[.5, 10.], [1., 15.], [1.5, 10.]])
        np.testing.assert_allclose(result[1], [[2.5, 10.], [3., 15.]])
        below = plot.clip_temperature_segments([line], 10., above=False)
        self.assertEqual(len(below), 2)
        self.assertTrue(all(np.all(segment[:, 1] <= 10.) for segment in below))

    def test_merged_contours_include_saved_high_temperature_results(self):
        folder = ROOT / "new_paper_calculations/26-10-27/isothermal"
        low = common.load(folder / "lowT/isothermal-lowT-numerical.npy")
        high = common.load(folder / "highT/isothermal-highT-numerical.npy")
        levels = (100., 1000., 10000.)
        merged = plot.full_temperature_contour_lines(low, high, levels, upsample=2)
        for level in levels:
            self.assertTrue(any(np.max(segment[:, 1]) > 10. for segment in merged[level]))
            self.assertTrue(any(np.min(segment[:, 1]) < 10. for segment in merged[level]))
            self.assertTrue(all(np.all(segment[:, 1] <= 10.) or np.all(segment[:, 1] >= 10.)
                                for segment in merged[level]))


if __name__ == "__main__":
    unittest.main()
