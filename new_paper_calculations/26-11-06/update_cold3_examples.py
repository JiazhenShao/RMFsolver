"""Apply the common cold-transition calibration to the example figure cells."""
from pathlib import Path
import re
import nbformat

ROOT = Path(__file__).resolve().parents[2]
path = ROOT / "All_Plots_new.ipynb"
nb = nbformat.read(path, as_version=4)
cells = {cell.id: cell for cell in nb.cells}
cells["matched-boundary-profile-solves"].source = (
    ROOT / "new_paper_calculations/26-10-27/matched_boundary_profiles.py").read_text()
cells["matched-boundary-profiles-intro"].source = (
    "# Current-solver boundary profiles\n\n"
    "Both examples use T(0-) = 10 MeV. The adiabatic example uses nB(0-) = 3.5 n0; "
    "the isothermal example retains nB(0-) = 3 n0. The bag constant is calibrated "
    "by equal cold nuclear and equilibrated quark pressures at nuclear density 3 n0, "
    "giving U_bag^(1/4) = 189.1566 MeV. Quarks are massless and nuclear matter is QMCRMF3 PNM. "
    "The adiabatic example prescribes T(0+) = 5 MeV; the isothermal example uses chemical-potential "
    "matching to determine a(0+), with T = 10 MeV throughout. Both use the current nonrelativistic "
    "solvers, the approximate modified Madsen rate with (muB/3)^5 and alpha_s = 0.4.\n\n"
    "Run the next cell to regenerate the profiles, Figure 3 isobar cache, and source-hash provenance. "
    "Figures 4 and 5 use the same adiabatic CSV. Historical calculations below are labeled separately.")
cells["adiabatic-boundary-profile-provenance"].source = (
    "# Numerical adiabatic boundary profile\n\n"
    "The cold-3n0-calibrated solution uses nB(0-) = 3.5 n0 and T(0+) = 5 MeV, determining a(0+) "
    "from the EOS and conserved fluxes. The panels show the first 600 nm, not an artificial "
    "equilibrium endpoint. The export overwrites `Plots/boundary_schematic_real.pdf` (Figure 5).")
cells["isothermal-boundary-profile-intro"].source = (
    "# Numerical isothermal boundary profile\n\n"
    "This retains nB(0-) = 3 n0 and the common cold-3n0 bag calibration, "
    "with T = 10 MeV and a(0+) fixed by isothermal chemical-potential matching. "
    "The Figure 3 trajectory uses this same numerical solution.")


def settings(cell, values):
    for name, value in values.items():
        cell.source, count = re.subn(rf"^{name} = .*?$", f"{name} = {value}", cell.source, flags=re.M)
        assert count == 1, (cell.id, name, count)


for closure, tag in (("adiabatic", "T0plus5"), ("isothermal", "muMatched")):
    cell = cells[f"{closure}-boundary-profile"]
    density_tag = "3p5" if closure == "adiabatic" else "3"
    settings(cell, {
        "PROFILE_CSV": repr(f"local_analysis_results/All_Plots_new/{closure}_slow_T10_nB{density_tag}n0_cold3n0_{tag}.csv"),
        "Y_LIMITS": "((0.0, 6.0), (0.0, 22.0), (-0.06, 1.12), (0.0, 13.0))",
        "Y_TICKS": "((0.0, 3.0, 5.0), (0.0, 10.0, 20.0), (0.0, 0.5, 1.0), (0.0, 5.0, 10.0))",
        "X_LIMITS_NM": "(-4000.0, 6000.0)",
        "X_TICKS_NM": "(-3000.0, 0.0, 3000.0, 6000.0)",
        "PHASE_LABEL_X_NM": "(-2000.0, 3000.0)",
        "FLOW_ARROW_EXTENTS_NM": "((-2900.0, -1100.0), (2100.0, 3900.0))",
        "PANEL_LABEL_POSITIONS": "((0.98, 0.30), (0.98, 0.77), (0.98, 0.77), (0.98, 0.22))",
        "MANUSCRIPT_BODY_FONT_SIZE_PT": "10.1",
        "LABEL_FIT_ITERATIONS": "6",
    })

boundary = cells["adiabatic-boundary-profile"]
settings(boundary, {
    "Y_LIMITS": "((0.0, 7.0), (0.0, 160.0), (-0.06, 1.12), (0.0, 36.0))",
    "Y_TICKS": "((0.0, 3.5, 6.0), (0.0, 75.0, 150.0), (0.0, 0.5, 1.0), (0.0, 15.0, 30.0))",
    "X_LIMITS_NM": "(-400.0, 600.0)",
    "X_TICKS_NM": "(-400.0, -200.0, 0.0, 200.0, 400.0, 600.0)",
    "PHASE_LABEL_X_NM": "(-200.0, 300.0)",
    "FLOW_ARROW_EXTENTS_NM": "((-290.0, -110.0), (210.0, 390.0))",
})
boundary.source = re.sub(r'^JUMP_LINE_WIDTH = .*\n', '', boundary.source, flags=re.M)
boundary.source = boundary.source.replace('jump_lines = []\n', '')
boundary.source = boundary.source.replace(
    '        jump, = axis.plot([0.0, 0.0], [upstream[field] * scale, profile[field][0] * scale],\n'
    '                          color=color, linewidth=JUMP_LINE_WIDTH, linestyle=PROFILE_LINE_STYLE)\n', '')
boundary.source = boundary.source.replace('        jump_lines.append(jump)\n', '')

trajectory = cells["d2fe5fc9"]
settings(trajectory, {
    "PROFILE_CSV": repr("local_analysis_results/All_Plots_new/adiabatic_slow_T10_nB3p5n0_cold3n0_T0plus5.csv"),
    "X_LIMITS": "(0.0, 0.65)", "Y_LIMITS": "(0.0, 44.0)",
    "X_TICKS": "(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)", "Y_TICKS": "(0.0, 10.0, 20.0, 30.0, 40.0)",
    "INTERFACE_LABEL_OFFSET": "(-70, 12)",
})
iso = next(cell for cell in nb.cells if cell.cell_type == "code"
           and 'OUTPUT_PDF = "Latex_writting/Hydrodynamical combustion/Plots/isothermal_muB_muK_plane.pdf"' in cell.source)
# Always use the regenerated cache; an old in-memory dictionary must not supersede it.
start = iso.source.index('plot_data = globals().get(') if 'plot_data = globals().get(' in iso.source else iso.source.index('with np.load(PLOT_DATA_PATH)')
stop = iso.source.index('\nmuB_isobar =', start)
iso.source = iso.source[:start] + '''with np.load(PLOT_DATA_PATH) as cached_data:
    plot_data = {name: cached_data[name].copy() for name in cached_data.files}
''' + iso.source[stop:]
settings(iso, {"MANUSCRIPT_BODY_FONT_SIZE_PT": "10.1", "LABEL_FIT_ITERATIONS": "6"})
nbformat.validate(nb)
nbformat.write(nb, path)
print("Updated calibrated generation and Figures 3-5; isothermal plot cell:", iso.id)
