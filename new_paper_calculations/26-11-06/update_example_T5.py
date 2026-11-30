"""Update only the example-profile inputs and the two requested figure cells."""
from pathlib import Path
import re
import nbformat

ROOT = Path(__file__).resolve().parents[2]
path = ROOT / "All_Plots_new.ipynb"
nb = nbformat.read(path, as_version=4)
cells = {cell.id: cell for cell in nb.cells}
cells["matched-boundary-profile-solves"].source = (ROOT / "new_paper_calculations/26-10-27/matched_boundary_profiles.py").read_text()
cells["matched-boundary-profiles-intro"].source = (
    "# Current-solver boundary profiles\n\n"
    "Both profiles use T(0-) = 10 MeV, nB(0-) = 3 n0, U_bag^(1/4) = 180 MeV, "
    "massless quarks and QMCRMF3 pure neutron matter. The adiabatic example prescribes "
    "T(0+) = 5 MeV and solves for a(0+); the separate isothermal example retains "
    "a(0+) = 0.538 and T = 10 MeV. Both use the current nonrelativistic solvers, "
    "the approximate modified Madsen rate with (muB/3)^5 and alpha_s = 0.4.\n\n"
    "Run the next cell to regenerate the saved CSV/NPZ profiles and source-hash provenance. "
    "Figures 4 and 5 use the same new adiabatic CSV. Other trajectory calculations below are historical.")
cells["adiabatic-boundary-profile-provenance"].source = (
    "# Numerical adiabatic boundary profile\n\n"
    "The current nonrelativistic solution has prescribed T(0+) = 5 MeV, with a(0+) "
    "determined by the EOS and conserved fluxes. The four panels retain the original "
    "layout and show the first 600 nm, not an artificial equilibrium endpoint. "
    "The export overwrites `Plots/boundary_schematic_real.pdf` (Figure 5).")
cells["isothermal-boundary-profile-intro"].source = cells["isothermal-boundary-profile-intro"].source.replace(
    "The same upstream state, bag parameter and interface fraction are used, but T = 10 MeV throughout.",
    "The same upstream state and bag parameter are used, with the original prescribed a(0+) = 0.538 and T = 10 MeV throughout.")
csv = "local_analysis_results/All_Plots_new/adiabatic_slow_T10_nB3n0_Ubag180_T0plus5.csv"
boundary = cells["adiabatic-boundary-profile"]
boundary.source = re.sub(r'^PROFILE_CSV = .*$', f'PROFILE_CSV = "{csv}"', boundary.source, flags=re.M)
trajectory = next(cell for cell in nb.cells if cell.cell_type == "code"
                  and 'OUTPUT_PDF = "Latex_writting/Hydrodynamical combustion/Plots/T_a_constant_pressure.pdf"' in cell.source)
trajectory.source = re.sub(r'^PROFILE_CSV = .*$', f'PROFILE_CSV = "{csv}"', trajectory.source, flags=re.M)
# Update endpoint identifiers in the edited cell without changing its plot recipe.
for old, new in (("QSTAR", "INTERFACE"), ("QBAR", "EQUILIBRIUM"),
                 ("qstar", "interface"), ("qbar", "equilibrium"), ("T_Q", "T_inf"), ("muB_Q", "muB_inf")):
    trajectory.source = trajectory.source.replace(old, new)
trajectory.source = trajectory.source.replace("# The first row after sorting is the equilibrated downstream endpoint.",
    "# Use the saved EOS equilibrium endpoint, rather than the last finite-x sample.")
start = trajectory.source.index('# Use the saved EOS equilibrium endpoint')
stop = trajectory.source.index('# A is the zero-temperature endpoint', start)
trajectory.source = trajectory.source[:start] + '''# Use the saved EOS equilibrium endpoint, rather than the last finite-x sample.
import json
saved_endpoint = json.loads(Path("local_analysis_results/All_Plots_new/matched_boundary_profiles.json").read_text())["results"]["adiabatic"]
equilibrium = profile.iloc[0].copy()
equilibrium["a"] = 0.0
equilibrium["T"] = saved_endpoint["T_inf"]
equilibrium["muB"] = saved_endpoint["muB_inf"]
interface = profile.iloc[-1]
T_inf = float(equilibrium["T"])
muB_inf = float(equilibrium["muB"])

''' + trajectory.source[stop:]
# Keep nominal text sizes at least as large as the embedded body text.
for cell in (boundary, trajectory):
    cell.source = cell.source.replace("LABEL_FIT_ITERATIONS = 4", "LABEL_FIT_ITERATIONS = 6")
    cell.source = cell.source.replace("MANUSCRIPT_BODY_FONT_SIZE_PT = 10.0", "MANUSCRIPT_BODY_FONT_SIZE_PT = 10.1")
    if cell is trajectory:
        legend_fit = ('    for text in list(ax.texts) + list(ax.get_legend().get_texts()):\n'
                      '        text.set_fontsize(max(text.get_fontsize(), MANUSCRIPT_BODY_FONT_SIZE_PT * page_width_pt / MANUSCRIPT_LINE_WIDTH_PT))\n')
        cell.source = cell.source.replace(legend_fit, '')
        cell.source = cell.source.replace('    fig.tight_layout()\nfig.savefig(',
            legend_fit +
            '    fig.tight_layout()\nfig.savefig(')
nbformat.validate(nb)
nbformat.write(nb, path)
print("Updated generator, profile descriptions and the two requested plotting cells:", trajectory.id)
