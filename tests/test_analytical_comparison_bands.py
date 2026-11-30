"""Geometry checks for the notebook's numerical-to-analytical contour bands."""
import ast
import importlib.util
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import nbformat
import numpy as np


class ContourBandTests(unittest.TestCase):
    def setUp(self):
        notebook = nbformat.read(Path(__file__).resolve().parents[1] / 'All_Plots_new.ipynb', as_version=4)
        cell = next(c for c in notebook.cells if c.get('id') == 't0plus0p1-three-method')
        self.cell_source = cell.source
        functions = [node for node in ast.parse(cell.source).body
                     if isinstance(node, ast.FunctionDef) and node.name in
                     ('comparison_band_polygon',)]
        self.assertEqual(len(functions), 1, 'Missing contour band geometry helper')
        namespace = dict(np=np, BAND_ANGLE_TOLERANCE=1e-10,
                         transform=dict(density_origin_over_n0=1., density_scale_over_n0=1.,
                                        temperature_scale_MeV=1.))
        exec(compile(ast.Module(body=functions, type_ignores=[]), '<notebook-band>', 'exec'), namespace)
        self.polygon = namespace['comparison_band_polygon']
        self.namespace = namespace

    def test_requested_xi_and_levels(self):
        settings = {node.targets[0].id: ast.literal_eval(node.value)
                    for node in ast.parse(self.cell_source).body
                    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id in ('XI', 'VELOCITY_CONTOUR_LEVELS_M_S')}
        self.assertEqual(settings.get('XI'), .07)
        self.assertEqual(settings.get('VELOCITY_CONTOUR_LEVELS_M_S'),
                         (50., 100., 200., 500., 1000., 2000., 5000.))

    def test_5000_band_uses_resolved_outer_strip(self):
        import matplotlib.pyplot as plt
        plt.switch_backend('Agg')
        namespace = {}
        try:
            with patch('matplotlib.figure.Figure.savefig'), patch('matplotlib.pyplot.show'), redirect_stdout(io.StringIO()):
                exec(compile(self.cell_source, '<comparison-notebook>', 'exec'), namespace)
            self.assertIn(5000., namespace['band_patches'])
            self.assertTrue(namespace['band_patches'][5000.])
            figure, axis = plt.subplots()
            reference = axis.contour(*namespace['NR_OUTER_STRIP'], levels=[5000.])
            actual = namespace['numerical_segments'][5000.]
            self.assertEqual(len(actual), len(reference.allsegs[0]))
            for observed, expected in zip(actual, reference.allsegs[0]):
                np.testing.assert_allclose(observed, expected, rtol=0, atol=0)
            self.assertEqual(set(namespace['band_patches']),
                             {50., 100., 200., 500., 1000., 2000., 5000.})
        finally:
            plt.close('all')

    def test_banded_labels_are_translucent_and_plain_labels_boxed_as_numerical_cell(self):
        from matplotlib.text import Text
        tree = ast.parse(self.cell_source)
        helpers = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                   and node.name == 'comparison_label_background']
        self.assertEqual(len(helpers), 1)
        settings = [node for node in tree.body if isinstance(node, ast.Assign)
                    and any(isinstance(target, ast.Name) and target.id.startswith(
                        ('BANDED_CONTOUR_LABEL_', 'CONTOUR_LABEL_')) for target in node.targets)]
        namespace = {}
        exec(compile(ast.Module(body=settings+helpers, type_ignores=[]), '<label-style>', 'exec'), namespace)
        # one contour-label size for every contour figure (13 pt at 7.2 in, user 2026-10-30);
        # see tests/test_manuscript_figure_fonts.py
        self.assertEqual(namespace['BANDED_CONTOUR_LABEL_FONT_SIZE'], 13)
        label = Text(text='500')
        namespace['comparison_label_background']([label], True)
        box = label.get_bbox_patch()
        self.assertIsNotNone(box)
        self.assertAlmostEqual(box.get_alpha(), .85)
        self.assertEqual(box.get_linewidth(), 0.)
        self.assertGreater(label.get_zorder(), 2)
        plain = Text(text='500')
        namespace['comparison_label_background']([plain], False)
        # without bands the dashed analytical curves cross the numerical labels; box them
        # opaque white and square, as in the numerical contour cell
        plain_box = plain.get_bbox_patch()
        self.assertIsNotNone(plain_box)
        self.assertEqual(plain_box.get_alpha(), 1.)
        self.assertEqual(type(plain_box.get_boxstyle()).__name__, 'Square')
        self.assertGreater(plain.get_zorder(), 3)

    def test_no_semi_analytical_curves_or_fallback(self):
        self.assertNotIn('SEMI_ANALYTIC_LINE', self.cell_source)
        self.assertNotIn('BAND_ALLOW_SEMI', self.cell_source)
        self.assertIn('cached-anchor-200.npy', self.cell_source)
        self.assertIn('Contour-diff-meth-0.1-band.pdf', self.cell_source)

    def test_all_contour_region_labels_updated(self):
        root = Path(__file__).resolve().parents[1]
        for name in ('All_Plots_new.ipynb', '26-10-26.ipynb'):
            notebook = nbformat.read(root / name, as_version=4)
            for index, cell in enumerate(notebook.cells):
                if cell.cell_type != 'code':
                    continue
                self.assertNotIn('Stable Neutron', cell.source, (name, index))
                for node in ast.parse(cell.source).body:
                    if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                        key = getattr(node.targets[0], 'id', '')
                        if key in ('A_REGION_TEXT', 'OUTER_REGION_TEXT',
                                   'NUMERICAL_OUTER_REGION_TEXT', 'CEILING_LABEL'):
                            self.assertIn('udd', node.value.value, (name, index))
                            # All_Plots_new renamed the region on 2026-11-10 (user); 26-10-26 keeps the old name.
                            expected = 'Direct conversion' if name == 'All_Plots_new.ipynb' else 'favored'
                            self.assertIn(expected, node.value.value, (name, index))

    def test_primary_numerical_uses_nonrel_data(self):
        root = Path(__file__).resolve().parents[1]
        notebook = nbformat.read(root / 'All_Plots_new.ipynb', as_version=4)
        source = notebook.cells[14].source
        self.assertIn('26-10-24/T0plus0p1-adiabatic-slow.npy', source)
        self.assertIn('26-10-26/nonrel-contour-extension.npy', source)
        self.assertIn('nonrelativistic_isobaric', source)
        self.assertIn('Latex_writting/Hydrodynamical combustion/Plots/Numerical-contour.pdf', source)

    def test_contour_titles_identify_regime_and_method_not_interface_temperature(self):
        root = Path(__file__).resolve().parents[1]
        expected = {
            'All_Plots_new.ipynb': {14: 'Adiabatic numerical', 16: 'Adiabatic comparison',
                                   18: 'Adiabatic numerical', 21: 'Isothermal numerical',
                                   24: 'Isothermal numerical'},
            '26-10-26.ipynb': {3: 'Adiabatic numerical', 5: 'Adiabatic numerical',
                              10: 'Adiabatic analytical', 12: 'Adiabatic semi-analytical',
                              14: 'Adiabatic comparison', 18: 'Adiabatic analytical',
                              19: 'Adiabatic comparison', 22: 'Adiabatic comparison',
                              25: 'Adiabatic comparison'},
        }
        for name, cells in expected.items():
            notebook = nbformat.read(root / name, as_version=4)
            for index, prefix in cells.items():
                titles = [ast.literal_eval(node.value) for node in ast.parse(notebook.cells[index].source).body
                          if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                          and node.targets[0].id in ('TITLE', 'NUMERICAL_TITLE', 'FIGURE_TITLE')]
                self.assertEqual(len(titles), 1, (name, index))
                self.assertTrue(titles[0].startswith(prefix), (name, index, titles[0]))
                self.assertNotIn('T(0^+)', titles[0])
                self.assertNotIn('\n', titles[0])
                self.assertIn('u(0^-)', titles[0])

    def test_saved_nonrel_grid_matches_independent_notebook_loader(self):
        root = Path(__file__).resolve().parents[1]
        helper_path = root / 'new_paper_calculations/26-10-26/shared/nonrel_plot.py'
        spec = importlib.util.spec_from_file_location('nonrel_plot_test', helper_path)
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
        base_path = root / 'new_paper_calculations/26-10-24/T0plus0p1-adiabatic-slow.npy'
        domain_path = root / 'new_paper_calculations/26-10-24/T0plus0p1-domain.npy'
        extension_path = root / 'new_paper_calculations/26-10-26/nonrel-contour-extension.npy'
        result = helper.load_contour_data(base_path, domain_path, extension_path, .1)
        self.assertEqual(result['base_points'], 540)
        self.assertEqual(result['extra_points'], 209)
        # Independent loader is retained in the dated notebook, not imported
        # from the helper used by the publication notebook.
        notebook = nbformat.read(root / '26-10-26.ipynb', as_version=4)
        namespace = {}
        exec(compile(notebook.cells[1].source, '<dated-notebook-loader>', 'exec'), namespace)
        for actual, expected in zip(result['body'], namespace['NR_GRID']):
            np.testing.assert_array_equal(actual, expected)
        for actual, expected in zip(result['outer'], namespace['NR_OUTER_STRIP']):
            np.testing.assert_array_equal(actual, expected)
        with self.assertRaises(AssertionError):
            helper.load_contour_data(base_path, domain_path, extension_path, 1.)

    def test_complete_curves_keep_their_actual_vertices(self):
        first = np.array([[3., 0.], [2., 1.], [1., 2.]])
        second = np.array([[4., 0.], [2.5, 1.5], [1., 3.]])
        np.testing.assert_allclose(self.polygon(first, second), np.vstack((first, second[::-1])))

    def test_reversed_path_has_same_polygon(self):
        first = np.array([[3., 0.], [2., 1.], [1., 2.]])
        second = np.array([[4., 0.], [2.5, 1.5], [1., 3.]])
        np.testing.assert_allclose(self.polygon(first[::-1], second), self.polygon(first, second))

    def test_partial_path_clips_other_curve_without_extrapolation(self):
        first = np.array([[3., 0.], [2., 1.]])
        second = np.array([[4., 0.], [1., 3.]])
        polygon = self.polygon(first, second)
        np.testing.assert_allclose(polygon, [[3., 0.], [2., 1.], [2.5, 1.5], [4., 0.]])
        self.assertLessEqual(np.max(np.arctan2(polygon[:, 1], polygon[:, 0] - 1.)), np.pi / 4)

    def test_disjoint_or_empty_paths_produce_no_band(self):
        first = np.array([[3., 0.], [2., 1.]])
        second = np.array([[1.5, 2.], [1., 3.]])
        self.assertIsNone(self.polygon(first, second))
        self.assertIsNone(self.polygon(first, np.empty((0, 2))))


if __name__ == '__main__':
    unittest.main()
