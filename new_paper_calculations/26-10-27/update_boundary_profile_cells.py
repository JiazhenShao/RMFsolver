"""Install the matched profile cells without altering other notebook outputs."""
from pathlib import Path
import nbformat


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "All_Plots_new.ipynb"
GENERATOR = Path(__file__).with_name("matched_boundary_profiles.py")
notebook = nbformat.read(NOTEBOOK, as_version=4)
cells = {cell.id: cell for cell in notebook.cells}
adiabatic = cells["adiabatic-boundary-profile"]
source = adiabatic.source
old_csv = "local_analysis_results/All_Plots_new/energy_conserving_nK_TN10_TQstar3_nBN3n0_B180.csv"
new_csv = "local_analysis_results/All_Plots_new/adiabatic_slow_T10_nB3n0_Ubag180_a0p538.csv"
source = source.replace(old_csv, new_csv)
source = source.replace('Y_TICKS = ((0.0, 3.0, 4.5), (0.0, 90.0, 135.0), (0.0, 0.5, 1.0), (0.0, 30.0))',
                        'Y_TICKS = ((0.0, 3.0, 4.5), (0.0, 75.0, 150.0), (0.0, 0.5, 1.0), (0.0, 10.0, 30.0))')
if "PROFILE_METADATA =" not in source:
    source = source.replace('OUTPUT_PDF =',
        'PROFILE_METADATA = "local_analysis_results/All_Plots_new/matched_boundary_profiles.json"\n'
        'PROFILE_CLOSURE = "adiabatic"\nOUTPUT_PDF =', 1)
    source = source.replace('from pathlib import Path',
                            'import hashlib\nimport json\nfrom pathlib import Path', 1)
    source = source.replace('# The legacy filename is retained for compatibility; the table contains T(0+) = 6.99 MeV.',
        '''# Refuse stale profiles after solver changes or accidental cache replacement.
provenance = json.loads(Path(PROFILE_METADATA).read_text())
saved = provenance["results"][PROFILE_CLOSURE]
if (Path(saved["csv"]).resolve() != Path(PROFILE_CSV).resolve()
        or hashlib.sha256(Path(PROFILE_CSV).read_bytes()).hexdigest() != saved["csv_sha256"]):
    raise RuntimeError("Profile/provenance mismatch: rerun the matched solver cell")
for source_path, digest in provenance["source_sha256"].items():
    if hashlib.sha256(Path(source_path).read_bytes()).hexdigest() != digest:
        raise RuntimeError("Solver source changed: rerun the matched solver cell")''')
source = source.replace('Path(saved["csv"]) != Path(PROFILE_CSV)',
                        'Path(saved["csv"]).resolve() != Path(PROFILE_CSV).resolve()')
source = source.replace('print(f"Quark samples: {len(profile)}; plotted through x = {x_nm[-1]:.2f} nm (not infinity)")',
    'print(f"Quark samples: {len(profile)}; saved through x = {x_nm[-1]:.2f} nm (not infinity)")\n'
    'print(f"Displayed window: x = {X_LIMITS_NM[0]:g} to {X_LIMITS_NM[1]:g} nm; "\n'
    '      f"a at right edge = {np.interp(X_LIMITS_NM[1], x_nm, profile[\'a\']):.6g}")\n'
    'print(f"Solver: {saved[\'solver\']}; rate: {saved[\'rate_approximation\']}; alpha_s = {saved[\'alpha_s\']}")')
adiabatic.source = source

isothermal_source = source.replace('PROFILE_CLOSURE = "adiabatic"', 'PROFILE_CLOSURE = "isothermal"')
isothermal_source = isothermal_source.replace('adiabatic_slow_T10', 'isothermal_slow_T10')
isothermal_source = isothermal_source.replace('boundary_schematic_real.pdf', 'boundary_schematic_isothermal_real.pdf')
isothermal_source = isothermal_source.replace('adiabatic_boundary_profile.png', 'isothermal_boundary_profile.png')
isothermal_source = isothermal_source.replace('PANEL_LABEL_POSITIONS = ((0.98, 0.30), (0.98, 0.77), (0.98, 0.77), (0.98, 0.30))',
    'PANEL_LABEL_POSITIONS = ((0.98, 0.30), (0.98, 0.77), (0.98, 0.77), (0.98, 0.77))')
isothermal_source = isothermal_source.replace('X_LIMITS_NM = (-400.0, 600.0)', 'X_LIMITS_NM = (-4000.0, 6000.0)')
isothermal_source = isothermal_source.replace('X_TICKS_NM = (-400.0, -200.0, 0.0, 200.0, 400.0, 600.0)',
    'X_TICKS_NM = (-3000.0, 0.0, 3000.0, 6000.0)')
isothermal_source = isothermal_source.replace('PHASE_LABEL_X_NM = (-200.0, 300.0)', 'PHASE_LABEL_X_NM = (-2000.0, 3000.0)')
isothermal_source = isothermal_source.replace('FLOW_ARROW_EXTENTS_NM = ((-290.0, -110.0), (210.0, 390.0))',
    'FLOW_ARROW_EXTENTS_NM = ((-2900.0, -1100.0), (2100.0, 3900.0))')

introduction = nbformat.v4.new_markdown_cell(
    "# Matched current-solver boundary profiles\n\n"
    "Both four-panel figures use fresh calls to `solve_front_adiabatic_slow` and "
    "`solve_front_isothermal_slow`, with T(0-) = 10 MeV, nB(0-) = 3 n0, "
    "U_bag^(1/4) = 180 MeV, a(0+) = 0.538, massless quarks and QMCRMF3 pure neutron matter. "
    "The interface fraction is prescribed in both cases, not independently maximized. "
    "The current microphysics uses the approximate modified Madsen rate with (muB/3)^5 "
    "and alpha_s = 0.4, not the exact phase-space rate.\n\n"
    "Run the next cell to recompute both profiles. The plotting cells also run from the saved "
    "CSV files, but reject them if the solver sources or data hashes have changed. "
    "The older trajectory calculations are retained separately below.",
    id="matched-boundary-profiles-intro")
generator = nbformat.v4.new_code_cell(GENERATOR.read_text(), id="matched-boundary-profile-solves")
adiabatic_intro = cells[notebook.cells[next(i for i, c in enumerate(notebook.cells) if c.id == adiabatic.id) - 1].id]
adiabatic_intro.source = (
    "# Numerical adiabatic boundary profile\n\n"
    "The four panels show the current nonrelativistic solution, including the interface jumps. "
    "T(0+) is solved from the conserved pressure and enthalpy per baryon; it is not set to 10 MeV. "
    "Density and speed are constant on the quark side for this massless adiabatic EOS. "
    "All numerical samples are retained; the axis shows the first 600 nm, not an artificial "
    "equilibrium endpoint. This overwrites `Plots/boundary_schematic_real.pdf` used by Main.tex.")
isothermal_intro = nbformat.v4.new_markdown_cell(
    "# Numerical isothermal boundary profile\n\n"
    "The same upstream state, bag parameter and interface fraction are used, but T = 10 MeV "
    "throughout. Pressure and baryon flux are conserved; quark density and fluid speed can vary "
    "as the composition relaxes. The colors, fonts, vertical scales and 40:60 phase split match "
    "the adiabatic figure. The horizontal range is ten times wider because this solution has a "
    "longer relaxation tail. The curve is not forced to reach equilibrium at the plot edge. "
    "The new export is `Plots/boundary_schematic_isothermal_real.pdf`.",
    id="isothermal-boundary-profile-intro")
isothermal = nbformat.v4.new_code_cell(isothermal_source, id="isothermal-boundary-profile")
cells["generate-local-nk-profile-intro"].source = (
    "# Legacy trajectory-profile calculation\n\n"
    "These older moving-flux solver cells are retained for the constant-pressure trajectory "
    "figures below. They do not supply either four-panel boundary profile above. "
    "Their inputs are T(0-) = 10 MeV, nB(0-) = 3 n0, U_bag^(1/4) = 180 MeV, "
    "and a(0+) = 0.538; the legacy CSV filename retains an earlier temperature target.")
front_cells = [introduction, generator, adiabatic_intro, adiabatic, isothermal_intro, isothermal]
front_ids = {cell.id for cell in front_cells}
notebook.cells = front_cells + [cell for cell in notebook.cells if cell.id not in front_ids]
nbformat.validate(notebook)
nbformat.write(notebook, NOTEBOOK)
print("Installed matched solver and profile cells; other cell contents/outputs preserved.")
